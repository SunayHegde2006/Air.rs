//! Checkpoint-backed diffusion and flow-matching pipelines for non-AR families:
//! - Masked discrete diffusion LMs (`LLaDA`, `Dream`): iterative confidence-ranked unmasking
//! - Flow-matching / DiT velocity models (`Flux`, `SDXL`, `LTX-Video`): adaLN-Zero + Euler ODE

use crate::error::{AirError, Result};
use crate::model::safetensors::SafeTensorModel;
use crate::ops::forward::{
    dit_adaln_modulate, run_flow_matching_euler, run_masked_diffusion_steps,
};
use crate::ops::math::rms_norm;
use crate::types::TokenId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionKind {
    MaskedLm,
    FlowMatching,
}

/// Compact, checkpoint-loaded diffusion/flow pipeline runnable without external frameworks.
#[derive(Debug, Clone)]
pub struct DiffusionPipeline {
    pub kind: DiffusionKind,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub norm_w: Vec<f32>,
    /// Masked-LM token embedding `[vocab_size, hidden_dim]` or DiT input projection `[hidden_dim, hidden_dim]`.
    pub proj_in: Vec<f32>,
    /// Masked-LM unembedding head `[vocab_size, hidden_dim]` or DiT velocity head `[hidden_dim, hidden_dim]`.
    pub proj_out: Vec<f32>,
    /// Optional DiT adaLN-Zero shift/scale modulation `[hidden_dim]` each.
    pub adaln_shift: Vec<f32>,
    pub adaln_scale: Vec<f32>,
}

impl DiffusionPipeline {
    /// Auto-detects and loads either a masked diffusion LM (`LLaDA`/`Dream`) or
    /// flow-matching DiT (`Flux`/`SDXL`/`LTX-Video`) checkpoint from SafeTensors.
    pub fn from_safetensors(model: &SafeTensorModel) -> Result<Option<Self>> {
        // 1) Masked diffusion LM keys (`LLaDA`, `Dream`)
        if let Some(emb) = model
            .get("diffusion.embed_tokens.weight")
            .or_else(|| model.get("model.embed_tokens.weight"))
        {
            if let Some(head) = model
                .get("diffusion.lm_head.weight")
                .or_else(|| model.get("lm_head.weight"))
            {
                if emb.shape.len() == 2 && head.shape.len() == 2 && emb.shape[1] == head.shape[1] {
                    let vocab_size = emb.shape[0];
                    let hidden_dim = emb.shape[1];
                    let norm_w = model
                        .get("diffusion.norm.weight")
                        .or_else(|| model.get("model.norm.weight"))
                        .map(|t| t.read_f32_vec())
                        .transpose()?
                        .unwrap_or_else(|| vec![1.0; hidden_dim]);
                    return Ok(Some(Self {
                        kind: DiffusionKind::MaskedLm,
                        hidden_dim,
                        vocab_size,
                        norm_w,
                        proj_in: emb.read_f32_vec()?,
                        proj_out: head.read_f32_vec()?,
                        adaln_shift: Vec::new(),
                        adaln_scale: Vec::new(),
                    }));
                }
            }
        }

        // 2) Flow-matching / DiT velocity keys (`Flux`, `SDXL`, `LTX-Video`)
        let in_info = model
            .get("dit.proj_in.weight")
            .or_else(|| model.get("img_in.weight"))
            .or_else(|| model.get("x_embedder.proj.weight"));
        let out_info = model
            .get("dit.proj_out.weight")
            .or_else(|| model.get("proj_out.linear.weight"))
            .or_else(|| model.get("final_layer.linear.weight"));
        if let (Some(in_t), Some(out_t)) = (in_info, out_info) {
            if in_t.shape.len() == 2 && out_t.shape.len() == 2 {
                let hidden_dim = in_t.shape[0];
                let norm_w = model
                    .get("dit.norm.weight")
                    .or_else(|| model.get("norm_out.weight"))
                    .map(|t| t.read_f32_vec())
                    .transpose()?
                    .unwrap_or_else(|| vec![1.0; hidden_dim]);
                let adaln_shift = model
                    .get("dit.adaln_shift.weight")
                    .or_else(|| model.get("norm_out.linear.bias"))
                    .map(|t| t.read_f32_vec())
                    .transpose()?
                    .unwrap_or_else(|| vec![0.0; hidden_dim]);
                let adaln_scale = model
                    .get("dit.adaln_scale.weight")
                    .or_else(|| model.get("norm_out.linear.weight"))
                    .map(|t| t.read_f32_vec())
                    .transpose()?
                    .unwrap_or_else(|| vec![0.0; hidden_dim]);
                return Ok(Some(Self {
                    kind: DiffusionKind::FlowMatching,
                    hidden_dim,
                    vocab_size: 0,
                    norm_w,
                    proj_in: in_t.read_f32_vec()?,
                    proj_out: out_t.read_f32_vec()?,
                    adaln_shift,
                    adaln_scale,
                }));
            }
        }
        Ok(None)
    }

    /// Runs iterative confidence-ranked unmasking (`LLaDA`/`Dream`) over `token_ids`.
    pub fn generate_masked(
        &self,
        token_ids: &mut [TokenId],
        mask_token_id: TokenId,
        steps: usize,
    ) -> Result<usize> {
        if self.kind != DiffusionKind::MaskedLm {
            return Err(AirError::Engine(
                "Pipeline is not a MaskedLm diffusion model".into(),
            ));
        }
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let norm_w = &self.norm_w;
        let revealed = run_masked_diffusion_steps(token_ids, v, mask_token_id, steps, |cur| {
            let mut logits = vec![0.0f32; cur.len() * v];
            let mut normed = vec![0.0f32; h];
            for (pos, &tok) in cur.iter().enumerate() {
                let tid = (tok as usize) % v;
                let emb = &self.proj_in[tid * h..(tid + 1) * h];
                rms_norm(emb, norm_w, &mut normed, 1e-5);
                let dst = &mut logits[pos * v..(pos + 1) * v];
                for (o, slot) in dst.iter_mut().enumerate() {
                    let row = &self.proj_out[o * h..(o + 1) * h];
                    *slot = normed.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                }
            }
            logits
        });
        Ok(revealed)
    }

    /// Runs adaLN-Zero modulated Euler flow-matching integration (`Flux`/`SDXL`/`LTX-Video`).
    pub fn generate_flow(&self, latents: &mut [f32], steps: usize) -> Result<()> {
        if self.kind != DiffusionKind::FlowMatching {
            return Err(AirError::Engine(
                "Pipeline is not a FlowMatching DiT model".into(),
            ));
        }
        let h = self.hidden_dim;
        if h == 0 || !latents.len().is_multiple_of(h) {
            return Err(AirError::InvalidShape {
                expected: vec![h],
                actual: vec![latents.len()],
            });
        }
        let seq_len = latents.len() / h;
        let shift = if self.adaln_shift.len() >= h {
            &self.adaln_shift[..h]
        } else {
            &vec![0.0; h]
        };
        let scale = if self.adaln_scale.len() >= h {
            &self.adaln_scale[..h]
        } else {
            &vec![0.0; h]
        };
        let in_dim = self.proj_in.len() / h;
        let out_rows = self.proj_out.len() / h;
        let mut ok = true;
        run_flow_matching_euler(latents, steps, |cur, t| {
            if in_dim != h || out_rows != h {
                ok = false;
                return vec![0.0; cur.len()];
            }
            // Time-conditioned adaLN-Zero shift/scale modulation
            let t_shift: Vec<f32> = shift.iter().map(|v| v * (1.0 - t)).collect();
            let t_scale: Vec<f32> = scale.iter().map(|v| v * t).collect();
            let mut hidden = vec![0.0f32; seq_len * h];
            for s in 0..seq_len {
                let xr = &cur[s * h..(s + 1) * h];
                let dst = &mut hidden[s * h..(s + 1) * h];
                for (o, slot) in dst.iter_mut().enumerate() {
                    let wr = &self.proj_in[o * h..(o + 1) * h];
                    *slot = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                }
            }
            let modulated = dit_adaln_modulate(&hidden, seq_len, h, &t_shift, &t_scale);
            let mut vel = vec![0.0f32; seq_len * h];
            for s in 0..seq_len {
                let xr = &modulated[s * h..(s + 1) * h];
                let dst = &mut vel[s * h..(s + 1) * h];
                for (o, slot) in dst.iter_mut().enumerate() {
                    let wr = &self.proj_out[o * h..(o + 1) * h];
                    *slot = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                }
            }
            vel
        });
        if !ok {
            return Err(AirError::InvalidShape {
                expected: vec![h, h],
                actual: vec![self.proj_in.len(), self.proj_out.len()],
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::safetensors::parse_safetensors_auto;

    fn write_st(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::<u8>::new();
        for (name, shape, vals) in tensors {
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let hb = serde_json::to_vec(&header).unwrap();
        let mut buf = Vec::with_capacity(8 + hb.len() + data.len());
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hb);
        buf.extend_from_slice(&data);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn test_diffusion_masked_and_flow_pipelines_load_from_safetensors() {
        let dir = std::env::temp_dir().join(format!("air_diff_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let mask_path = dir.join("llada.safetensors");
        let (v, h) = (8usize, 4usize);
        let mut eye_emb = vec![0.0f32; v * h];
        for i in 0..h {
            eye_emb[i * h + i] = 1.0;
        }
        write_st(
            &mask_path,
            &[
                ("diffusion.embed_tokens.weight", vec![v, h], eye_emb.clone()),
                ("diffusion.lm_head.weight", vec![v, h], eye_emb),
            ],
        );
        let st_m = parse_safetensors_auto(&mask_path).unwrap();
        let pipe_m = DiffusionPipeline::from_safetensors(&st_m)
            .unwrap()
            .expect("MaskedLm should load");
        assert_eq!(pipe_m.kind, DiffusionKind::MaskedLm);
        let mut tokens = vec![7u32, 7, 1, 7];
        let revealed = pipe_m.generate_masked(&mut tokens, 7, 2).unwrap();
        assert_eq!(revealed, 3);
        assert!(tokens.iter().all(|&t| t != 7));

        let flow_path = dir.join("flux.safetensors");
        let mut id4 = vec![0.0f32; h * h];
        for i in 0..h {
            id4[i * h + i] = 1.0;
        }
        write_st(
            &flow_path,
            &[
                ("dit.proj_in.weight", vec![h, h], id4.clone()),
                ("dit.proj_out.weight", vec![h, h], id4),
                ("dit.adaln_shift.weight", vec![h], vec![0.5; h]),
                ("dit.adaln_scale.weight", vec![h], vec![0.25; h]),
            ],
        );
        let st_f = parse_safetensors_auto(&flow_path).unwrap();
        let pipe_f = DiffusionPipeline::from_safetensors(&st_f)
            .unwrap()
            .expect("FlowMatching should load");
        assert_eq!(pipe_f.kind, DiffusionKind::FlowMatching);
        let mut latents = vec![1.0f32, 2.0, -1.0, 0.5];
        pipe_f.generate_flow(&mut latents, 4).unwrap();
        assert!(latents.iter().all(|v| v.is_finite()));
        assert!(
            (latents[0] - 1.0).abs() > 0.1,
            "flow integration must update latents"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
