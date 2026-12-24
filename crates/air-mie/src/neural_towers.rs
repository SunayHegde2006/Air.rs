//! Native neural tower primitives for multimodal & generative architectures:
//! - Packed `WeightMatrix` (`F32` | `BF16` | `F16` | `Q8_0`): avoids full-tensor FP32 expansion on CPU
//!   (`BF16`/`F16` = 2× less RAM, `Q8_0` = 3.76× less RAM than FP32)
//! - `VisionTower` (`Qwen4`/`Qwen3-VL`/`Step3-VL`/`Gemma 4`/`Llama 4`): loads SafeTensors AND `mmproj-*.gguf`
//! - `AudioEncoder` (`Whisper`/`Gemma 4` audio): loads SafeTensors in compact dtype
//! - `TtsAcousticDecoder` (`Kokoro`/`IstftNet`): AdaIN + dilated res-conv + SafeTensors loader

use air_core::error::{AirError, Result};
use air_core::model::gguf_parser::{dequantize_q8_0_blocks, GgufFile};
use air_core::model::safetensors::{SafeTensorInfo, SafeTensorModel};
use air_core::ops::math::softmax;
use air_core::types::DType;
use half::{bf16, f16};

/// Compact packed matrix stored natively in `F32`, `BF16`, `F16`, or `Q8_0`.
/// Multiplies row-by-row through a tiny L1 scratch row instead of expanding weights to FP32.
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    F32(Vec<f32>),
    BF16(Vec<u8>),
    F16(Vec<u8>),
    Q8_0(Vec<u8>),
}

impl WeightMatrix {
    pub fn from_f32(vals: Vec<f32>) -> Self {
        Self::F32(vals)
    }

    pub fn from_safetensor(info: &SafeTensorInfo) -> Result<Self> {
        match info.dtype {
            DType::BF16 => Ok(Self::BF16(info.read_raw_bytes()?)),
            DType::F16 => Ok(Self::F16(info.read_raw_bytes()?)),
            _ => Ok(Self::F32(info.read_f32_vec()?)),
        }
    }

    pub fn from_gguf_tensor(gguf: &GgufFile, name: &str) -> Result<Self> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| AirError::GgufParse(format!("Missing GGUF tensor '{name}'")))?;
        match info.tensor_type {
            DType::BF16 => Ok(Self::BF16(gguf.read_tensor_bytes(name)?)),
            DType::F16 => Ok(Self::F16(gguf.read_tensor_bytes(name)?)),
            DType::Q8_0 => Ok(Self::Q8_0(gguf.read_tensor_bytes(name)?)),
            _ => Ok(Self::F32(gguf.read_tensor_f32(name)?)),
        }
    }

    pub fn dtype_label(&self) -> &'static str {
        match self {
            Self::F32(_) => "F32",
            Self::BF16(_) => "BF16",
            Self::F16(_) => "F16",
            Self::Q8_0(_) => "Q8_0",
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::BF16(b) | Self::F16(b) | Self::Q8_0(b) => b.len(),
        }
    }

    /// Computes dot product between `x` (`in_dim`) and row `row_idx` using a reusable `scratch` buffer.
    #[inline]
    fn dot_row(&self, row_idx: usize, in_dim: usize, x: &[f32], scratch: &mut [f32]) -> f32 {
        match self {
            Self::F32(w) => {
                let wr = &w[row_idx * in_dim..(row_idx + 1) * in_dim];
                x.iter().zip(wr.iter()).map(|(a, b)| a * b).sum()
            }
            Self::BF16(bytes) => {
                let rb = in_dim * 2;
                let row = &bytes[row_idx * rb..(row_idx + 1) * rb];
                for (s, c) in scratch.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                    *s = bf16::from_le_bytes(*c).to_f32();
                }
                x.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum()
            }
            Self::F16(bytes) => {
                let rb = in_dim * 2;
                let row = &bytes[row_idx * rb..(row_idx + 1) * rb];
                for (s, c) in scratch.iter_mut().zip(row.as_chunks::<2>().0.iter()) {
                    *s = f16::from_le_bytes(*c).to_f32();
                }
                x.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum()
            }
            Self::Q8_0(bytes) => {
                let blocks = in_dim / 32;
                let rb = blocks * 34;
                let row = &bytes[row_idx * rb..(row_idx + 1) * rb];
                dequantize_q8_0_blocks(row, scratch);
                x.iter().zip(scratch.iter()).map(|(a, b)| a * b).sum()
            }
        }
    }

    pub fn identity(d: usize) -> Self {
        let mut m = vec![0.0f32; d * d];
        for i in 0..d {
            m[i * d + i] = 1.0;
        }
        Self::F32(m)
    }

    pub fn zeros(len: usize) -> Self {
        Self::F32(vec![0.0f32; len])
    }
}

#[derive(Debug, Clone)]
pub struct TowerLayerWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub w_q: WeightMatrix,
    pub w_k: WeightMatrix,
    pub w_v: WeightMatrix,
    pub w_o: WeightMatrix,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w_fc1: WeightMatrix,
    pub w_fc2: WeightMatrix,
    pub mlp_dim: usize,
}

impl TowerLayerWeights {
    pub fn deterministic(seed: u64, hidden: usize, mlp_dim: usize) -> Self {
        Self {
            ln1_w: vec![1.0; hidden],
            ln1_b: vec![0.0; hidden],
            w_q: WeightMatrix::from_f32(det_vec(seed + 1, hidden * hidden, 0.12)),
            w_k: WeightMatrix::from_f32(det_vec(seed + 2, hidden * hidden, 0.12)),
            w_v: WeightMatrix::from_f32(det_vec(seed + 3, hidden * hidden, 0.12)),
            w_o: WeightMatrix::from_f32(det_vec(seed + 4, hidden * hidden, 0.12)),
            ln2_w: vec![1.0; hidden],
            ln2_b: vec![0.0; hidden],
            w_fc1: WeightMatrix::from_f32(det_vec(seed + 5, mlp_dim * hidden, 0.10)),
            w_fc2: WeightMatrix::from_f32(det_vec(seed + 6, hidden * mlp_dim, 0.10)),
            mlp_dim,
        }
    }

    fn total_bytes(&self) -> usize {
        self.w_q.byte_len()
            + self.w_k.byte_len()
            + self.w_v.byte_len()
            + self.w_o.byte_len()
            + self.w_fc1.byte_len()
            + self.w_fc2.byte_len()
    }
}

/// Patch-based Vision Transformer tower with spatial token merger (`Qwen4`/`Qwen3-VL`/`Gemma 4`/`Llama 4`).
/// Supports packed `BF16` / `F16` / `Q8_0` / `F32` weights directly from SafeTensors or `mmproj-*.gguf`.
#[derive(Debug, Clone)]
pub struct VisionTower {
    pub patch_dim: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub out_dim: usize,
    pub merge_factor: usize,
    pub patch_proj: WeightMatrix,
    pub pos_embed: Vec<f32>,
    pub max_patches: usize,
    pub layers: Vec<TowerLayerWeights>,
    pub merger_w: WeightMatrix,
}

impl VisionTower {
    /// Total packed weight bytes held in memory (excludes small 1D norms/pos_embed).
    pub fn weight_bytes(&self) -> usize {
        self.patch_proj.byte_len()
            + self.merger_w.byte_len()
            + self
                .layers
                .iter()
                .map(TowerLayerWeights::total_bytes)
                .sum::<usize>()
    }

    pub fn weight_dtype_label(&self) -> &'static str {
        self.patch_proj.dtype_label()
    }

    pub fn forward(&self, patches: &[f32], num_patches: usize) -> Result<Vec<f32>> {
        if num_patches == 0 || patches.len() != num_patches * self.patch_dim {
            return Err(AirError::InvalidShape {
                expected: vec![num_patches, self.patch_dim],
                actual: vec![patches.len()],
            });
        }
        let d = self.hidden_dim;
        let mut h = matmul_t(patches, num_patches, self.patch_dim, &self.patch_proj, d);
        for t in 0..num_patches {
            let p = t.min(self.max_patches.saturating_sub(1));
            for c in 0..d {
                h[t * d + c] += self.pos_embed[p * d + c];
            }
        }
        for layer in &self.layers {
            h = transformer_encoder_block(&h, num_patches, d, self.num_heads, layer)?;
        }
        let mf = self.merge_factor.max(1);
        let merged_n = num_patches.div_ceil(mf);
        let merged_in = mf * d;
        let mut merged = vec![0.0f32; merged_n * merged_in];
        for m in 0..merged_n {
            for k in 0..mf {
                let src_t = m * mf + k;
                if src_t < num_patches {
                    let s = &h[src_t * d..(src_t + 1) * d];
                    let dst = &mut merged[m * merged_in + k * d..m * merged_in + (k + 1) * d];
                    dst.copy_from_slice(s);
                }
            }
        }
        Ok(matmul_t(
            &merged,
            merged_n,
            merged_in,
            &self.merger_w,
            self.out_dim,
        ))
    }

    /// Loads real ViT weights from a HuggingFace SafeTensors checkpoint, keeping `BF16`/`F16` packed.
    pub fn from_safetensors(model: &SafeTensorModel) -> Result<Option<Self>> {
        let prefixes = [
            "visual",
            "model.visual",
            "vision_tower",
            "model.vision_tower",
            "vision_model",
            "model.vision_model",
        ];
        let mut chosen = None;
        for p in prefixes {
            let k1 = format!("{p}.patch_embed.proj.weight");
            let k2 = format!("{p}.embeddings.patch_embedding.weight");
            let k3 = format!("{p}.patch_proj.weight");
            if let Some(info) = model
                .get(&k1)
                .or_else(|| model.get(&k2))
                .or_else(|| model.get(&k3))
            {
                chosen = Some((p, info));
                break;
            }
        }
        let Some((prefix, proj_info)) = chosen else {
            return Ok(None);
        };
        let hidden_dim = proj_info.shape[0];
        let patch_dim: usize = proj_info.shape[1..].iter().product();
        let patch_proj = WeightMatrix::from_safetensor(proj_info)?;

        let pos_info = model
            .get(&format!("{prefix}.pos_embed.weight"))
            .or_else(|| model.get(&format!("{prefix}.embeddings.position_embedding.weight")));
        let (max_patches, pos_embed) = if let Some(pi) = pos_info {
            (
                pi.shape.first().copied().unwrap_or(1).max(1),
                pi.read_f32_vec()?,
            )
        } else {
            (1, vec![0.0f32; hidden_dim])
        };

        let mut layers = Vec::new();
        for idx in 0..64usize {
            let lp = format!("{prefix}.blocks.{idx}");
            let lp_alt = format!("{prefix}.encoder.layers.{idx}");
            let q_opt = model
                .get(&format!("{lp}.attn.q.weight"))
                .or_else(|| model.get(&format!("{lp_alt}.self_attn.q_proj.weight")));
            let Some(q_info) = q_opt else {
                break;
            };
            let base = if model.contains(&format!("{lp}.attn.q.weight")) {
                lp
            } else {
                lp_alt
            };
            let w_q = WeightMatrix::from_safetensor(q_info)?;
            let w_k = read_opt_mat(
                model,
                &[
                    &format!("{base}.attn.k.weight"),
                    &format!("{base}.self_attn.k_proj.weight"),
                ],
            )?
            .unwrap_or_else(|| w_q.clone());
            let w_v = read_opt_mat(
                model,
                &[
                    &format!("{base}.attn.v.weight"),
                    &format!("{base}.self_attn.v_proj.weight"),
                ],
            )?
            .unwrap_or_else(|| w_q.clone());
            let w_o = read_opt_mat(
                model,
                &[
                    &format!("{base}.attn.proj.weight"),
                    &format!("{base}.self_attn.out_proj.weight"),
                ],
            )?
            .unwrap_or_else(|| WeightMatrix::identity(hidden_dim));
            let ln1_w = read_opt_f32(
                model,
                &[
                    &format!("{base}.norm1.weight"),
                    &format!("{base}.layer_norm1.weight"),
                ],
            )?
            .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln1_b = read_opt_f32(
                model,
                &[
                    &format!("{base}.norm1.bias"),
                    &format!("{base}.layer_norm1.bias"),
                ],
            )?
            .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let ln2_w = read_opt_f32(
                model,
                &[
                    &format!("{base}.norm2.weight"),
                    &format!("{base}.layer_norm2.weight"),
                ],
            )?
            .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln2_b = read_opt_f32(
                model,
                &[
                    &format!("{base}.norm2.bias"),
                    &format!("{base}.layer_norm2.bias"),
                ],
            )?
            .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let fc1_info = model
                .get(&format!("{base}.mlp.fc1.weight"))
                .or_else(|| model.get(&format!("{base}.mlp.up_proj.weight")));
            let (mlp_dim, w_fc1, w_fc2) = if let Some(f1) = fc1_info {
                let md = f1.shape[0];
                let f1_m = WeightMatrix::from_safetensor(f1)?;
                let f2_m = read_opt_mat(
                    model,
                    &[
                        &format!("{base}.mlp.fc2.weight"),
                        &format!("{base}.mlp.down_proj.weight"),
                    ],
                )?
                .unwrap_or_else(|| WeightMatrix::zeros(hidden_dim * md));
                (md, f1_m, f2_m)
            } else {
                (
                    hidden_dim,
                    WeightMatrix::identity(hidden_dim),
                    WeightMatrix::identity(hidden_dim),
                )
            };
            layers.push(TowerLayerWeights {
                ln1_w,
                ln1_b,
                w_q,
                w_k,
                w_v,
                w_o,
                ln2_w,
                ln2_b,
                w_fc1,
                w_fc2,
                mlp_dim,
            });
        }

        let merger_info = model
            .get(&format!("{prefix}.merger.weight"))
            .or_else(|| model.get(&format!("{prefix}.merger.mlp.0.weight")))
            .or_else(|| model.get("multi_modal_projector.linear.weight"));
        let (out_dim, merge_factor, merger_w) = if let Some(mi) = merger_info {
            let od = mi.shape[0];
            let in_m: usize = mi.shape[1..].iter().product();
            let mf = (in_m / hidden_dim.max(1)).max(1);
            (od, mf, WeightMatrix::from_safetensor(mi)?)
        } else {
            (hidden_dim, 1, WeightMatrix::identity(hidden_dim))
        };

        let num_heads = (1..=16)
            .rev()
            .find(|&nh| hidden_dim.is_multiple_of(nh))
            .unwrap_or(1);
        Ok(Some(Self {
            patch_dim,
            hidden_dim,
            num_heads,
            out_dim,
            merge_factor,
            patch_proj,
            pos_embed,
            max_patches,
            layers,
            merger_w,
        }))
    }

    /// Loads `llama.cpp` / `mtmd` multimodal projector GGUF files (`mmproj-BF16.gguf`,
    /// `mmproj-Q8_0.gguf`, `mmproj-F16.gguf`), keeping tensors natively packed without FP32 bloat.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Option<Self>> {
        let Some(proj_info) = gguf.tensors.get("v.patch_embd.weight") else {
            return Ok(None);
        };
        // GGUF stores dims reversed relative to PyTorch: [in_dim, out_dim]
        let patch_dim = if proj_info.dimensions.len() >= 2 {
            proj_info.dimensions[..proj_info.dimensions.len() - 1]
                .iter()
                .map(|&d| d as usize)
                .product::<usize>()
        } else {
            return Ok(None);
        };
        let hidden_dim = *proj_info.dimensions.last().unwrap_or(&0) as usize;
        if patch_dim == 0 || hidden_dim == 0 {
            return Ok(None);
        }
        let patch_proj = WeightMatrix::from_gguf_tensor(gguf, "v.patch_embd.weight")?;

        let (max_patches, pos_embed) = if let Some(pi) = gguf.tensors.get("v.position_embd.weight")
        {
            let mp = pi.dimensions.get(1).copied().unwrap_or(1).max(1) as usize;
            (mp, gguf.read_tensor_f32("v.position_embd.weight")?)
        } else {
            (1, vec![0.0f32; hidden_dim])
        };

        let mut layers = Vec::new();
        for idx in 0..64usize {
            let b = format!("v.blk.{idx}");
            let q_name = format!("{b}.attn_q.weight");
            if !gguf.tensors.contains_key(&q_name) {
                break;
            }
            let w_q = WeightMatrix::from_gguf_tensor(gguf, &q_name)?;
            let w_k =
                gguf_opt_mat(gguf, &format!("{b}.attn_k.weight"))?.unwrap_or_else(|| w_q.clone());
            let w_v =
                gguf_opt_mat(gguf, &format!("{b}.attn_v.weight"))?.unwrap_or_else(|| w_q.clone());
            let w_o = gguf_opt_mat(gguf, &format!("{b}.attn_out.weight"))?
                .unwrap_or_else(|| WeightMatrix::identity(hidden_dim));
            let ln1_w = gguf_opt_f32(gguf, &format!("{b}.ln1.weight"))?
                .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln1_b = gguf_opt_f32(gguf, &format!("{b}.ln1.bias"))?
                .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let ln2_w = gguf_opt_f32(gguf, &format!("{b}.ln2.weight"))?
                .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln2_b = gguf_opt_f32(gguf, &format!("{b}.ln2.bias"))?
                .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let (mlp_dim, w_fc1, w_fc2) =
                if let Some(f1_info) = gguf.tensors.get(&format!("{b}.ffn_up.weight")) {
                    let md = *f1_info.dimensions.last().unwrap_or(&(hidden_dim as u64)) as usize;
                    let f1 = WeightMatrix::from_gguf_tensor(gguf, &format!("{b}.ffn_up.weight"))?;
                    let f2 = gguf_opt_mat(gguf, &format!("{b}.ffn_down.weight"))?
                        .unwrap_or_else(|| WeightMatrix::zeros(hidden_dim * md));
                    (md, f1, f2)
                } else {
                    (
                        hidden_dim,
                        WeightMatrix::identity(hidden_dim),
                        WeightMatrix::identity(hidden_dim),
                    )
                };
            layers.push(TowerLayerWeights {
                ln1_w,
                ln1_b,
                w_q,
                w_k,
                w_v,
                w_o,
                ln2_w,
                ln2_b,
                w_fc1,
                w_fc2,
                mlp_dim,
            });
        }

        let mm_key = ["mm.0.weight", "mm.2.weight", "v.merger.weight"]
            .into_iter()
            .find(|k| gguf.tensors.contains_key(*k));
        let (out_dim, merge_factor, merger_w) = if let Some(mk) = mm_key {
            let mi = &gguf.tensors[mk];
            let in_m = mi.dimensions.first().copied().unwrap_or(hidden_dim as u64) as usize;
            let od = mi.dimensions.get(1).copied().unwrap_or(hidden_dim as u64) as usize;
            let mf = (in_m / hidden_dim.max(1)).max(1);
            (od, mf, WeightMatrix::from_gguf_tensor(gguf, mk)?)
        } else {
            (hidden_dim, 1, WeightMatrix::identity(hidden_dim))
        };

        let num_heads = (1..=16)
            .rev()
            .find(|&nh| hidden_dim.is_multiple_of(nh))
            .unwrap_or(1);
        Ok(Some(Self {
            patch_dim,
            hidden_dim,
            num_heads,
            out_dim,
            merge_factor,
            patch_proj,
            pos_embed,
            max_patches,
            layers,
            merger_w,
        }))
    }
}

/// Whisper / Gemma 4 style audio encoder (2x Conv1d+GELU stem + sinusoidal pos + bidirectional blocks).
#[derive(Debug, Clone)]
pub struct AudioEncoder {
    pub n_mels: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub conv1_w: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub layers: Vec<TowerLayerWeights>,
    pub out_ln_w: Vec<f32>,
    pub out_ln_b: Vec<f32>,
}

impl AudioEncoder {
    pub fn forward(&self, mel_frames: &[f32], num_frames: usize) -> Result<Vec<f32>> {
        if num_frames == 0 || mel_frames.len() != num_frames * self.n_mels {
            return Err(AirError::InvalidShape {
                expected: vec![num_frames, self.n_mels],
                actual: vec![mel_frames.len()],
            });
        }
        let d = self.hidden_dim;
        let mut x = conv1d_same_gelu(mel_frames, num_frames, self.n_mels, &self.conv1_w, d, 3, 1);
        let ds_len = num_frames.div_ceil(2);
        x = conv1d_same_gelu(&x, num_frames, d, &self.conv2_w, d, 3, 2);

        for t in 0..ds_len {
            for i in 0..(d / 2) {
                let freq = (t as f32) / 10_000f32.powf((2 * i) as f32 / d.max(1) as f32);
                x[t * d + 2 * i] += freq.sin();
                x[t * d + 2 * i + 1] += freq.cos();
            }
        }
        for layer in &self.layers {
            x = transformer_encoder_block(&x, ds_len, d, self.num_heads, layer)?;
        }
        Ok(layer_norm(&x, ds_len, d, &self.out_ln_w, &self.out_ln_b))
    }

    /// Loads real Whisper/Gemma-4 style audio encoder weights from SafeTensors, keeping `BF16`/`F16` packed.
    pub fn from_safetensors(model: &SafeTensorModel) -> Result<Option<Self>> {
        let prefixes = ["audio_tower", "model.audio_encoder", "encoder"];
        let mut chosen = None;
        for p in prefixes {
            let k1 = format!("{p}.conv1.weight");
            if let Some(info) = model.get(&k1) {
                chosen = Some((p, info));
                break;
            }
        }
        let Some((prefix, c1_info)) = chosen else {
            return Ok(None);
        };
        if c1_info.shape.len() != 3 {
            return Ok(None);
        }
        let hidden_dim = c1_info.shape[0];
        let n_mels = c1_info.shape[1];
        let conv1_w = c1_info.read_f32_vec()?;
        let Some(conv2_w) = read_opt_f32(model, &[&format!("{prefix}.conv2.weight")])? else {
            return Ok(None);
        };
        let mut layers = Vec::new();
        for idx in 0..64usize {
            let base = format!("{prefix}.layers.{idx}");
            let Some(q_info) = model.get(&format!("{base}.self_attn.q_proj.weight")) else {
                break;
            };
            let w_q = WeightMatrix::from_safetensor(q_info)?;
            let w_k = read_opt_mat(model, &[&format!("{base}.self_attn.k_proj.weight")])?
                .unwrap_or_else(|| w_q.clone());
            let w_v = read_opt_mat(model, &[&format!("{base}.self_attn.v_proj.weight")])?
                .unwrap_or_else(|| w_q.clone());
            let w_o = read_opt_mat(model, &[&format!("{base}.self_attn.out_proj.weight")])?
                .unwrap_or_else(|| WeightMatrix::identity(hidden_dim));
            let ln1_w = read_opt_f32(model, &[&format!("{base}.self_attn_layer_norm.weight")])?
                .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln1_b = read_opt_f32(model, &[&format!("{base}.self_attn_layer_norm.bias")])?
                .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let ln2_w = read_opt_f32(model, &[&format!("{base}.final_layer_norm.weight")])?
                .unwrap_or_else(|| vec![1.0; hidden_dim]);
            let ln2_b = read_opt_f32(model, &[&format!("{base}.final_layer_norm.bias")])?
                .unwrap_or_else(|| vec![0.0; hidden_dim]);
            let (mlp_dim, w_fc1, w_fc2) = if let Some(f1) = model.get(&format!("{base}.fc1.weight"))
            {
                let md = f1.shape[0];
                (
                    md,
                    WeightMatrix::from_safetensor(f1)?,
                    read_opt_mat(model, &[&format!("{base}.fc2.weight")])?
                        .unwrap_or_else(|| WeightMatrix::zeros(hidden_dim * md)),
                )
            } else {
                (
                    hidden_dim,
                    WeightMatrix::identity(hidden_dim),
                    WeightMatrix::identity(hidden_dim),
                )
            };
            layers.push(TowerLayerWeights {
                ln1_w,
                ln1_b,
                w_q,
                w_k,
                w_v,
                w_o,
                ln2_w,
                ln2_b,
                w_fc1,
                w_fc2,
                mlp_dim,
            });
        }
        let out_ln_w = read_opt_f32(model, &[&format!("{prefix}.layer_norm.weight")])?
            .unwrap_or_else(|| vec![1.0; hidden_dim]);
        let out_ln_b = read_opt_f32(model, &[&format!("{prefix}.layer_norm.bias")])?
            .unwrap_or_else(|| vec![0.0; hidden_dim]);
        let num_heads = (1..=16)
            .rev()
            .find(|&nh| hidden_dim.is_multiple_of(nh))
            .unwrap_or(1);
        Ok(Some(Self {
            n_mels,
            hidden_dim,
            num_heads,
            conv1_w,
            conv2_w,
            layers,
            out_ln_w,
            out_ln_b,
        }))
    }
}

/// Kokoro / IstftNet-style acoustic TTS decoder (AdaIN style conditioning + dilated res-conv + head).
#[derive(Debug, Clone)]
pub struct TtsAcousticDecoder {
    pub latent_dim: usize,
    pub style_dim: usize,
    pub hidden_dim: usize,
    pub frame_samples: usize,
    pub in_proj: WeightMatrix,
    pub style_gamma: WeightMatrix,
    pub style_beta: WeightMatrix,
    pub res_conv_w: Vec<f32>,
    pub out_proj: WeightMatrix,
}

impl TtsAcousticDecoder {
    pub fn forward(&self, latents: &[f32], num_frames: usize, style: &[f32]) -> Result<Vec<f32>> {
        if num_frames == 0 || latents.len() != num_frames * self.latent_dim {
            return Err(AirError::InvalidShape {
                expected: vec![num_frames, self.latent_dim],
                actual: vec![latents.len()],
            });
        }
        if style.len() != self.style_dim {
            return Err(AirError::InvalidShape {
                expected: vec![self.style_dim],
                actual: vec![style.len()],
            });
        }
        let d = self.hidden_dim;
        let mut h = matmul_t(latents, num_frames, self.latent_dim, &self.in_proj, d);
        let gamma = matmul_t(style, 1, self.style_dim, &self.style_gamma, d);
        let beta = matmul_t(style, 1, self.style_dim, &self.style_beta, d);
        for t in 0..num_frames {
            let row = &mut h[t * d..(t + 1) * d];
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv_std = 1.0 / (var + 1e-5).sqrt();
            for c in 0..d {
                row[c] = (row[c] - mean) * inv_std * (1.0 + gamma[c]) + beta[c];
            }
        }
        let conv_out = conv1d_same_gelu(&h, num_frames, d, &self.res_conv_w, d, 3, 1);
        for (a, &b) in h.iter_mut().zip(conv_out.iter()) {
            *a += b;
        }
        let mut samples = matmul_t(&h, num_frames, d, &self.out_proj, self.frame_samples);
        for s in &mut samples {
            *s = s.tanh();
        }
        Ok(samples)
    }

    /// Loads Kokoro / IstftNet acoustic TTS decoder weights from SafeTensors (`decoder.*` / `acoustic_decoder.*`).
    pub fn from_safetensors(model: &SafeTensorModel) -> Result<Option<Self>> {
        let prefixes = ["decoder", "acoustic_decoder", "tts_decoder"];
        let mut chosen = None;
        for p in prefixes {
            if let Some(info) = model.get(&format!("{p}.in_proj.weight")) {
                chosen = Some((p, info));
                break;
            }
        }
        let Some((prefix, in_info)) = chosen else {
            return Ok(None);
        };
        if in_info.shape.len() != 2 {
            return Ok(None);
        }
        let hidden_dim = in_info.shape[0];
        let latent_dim = in_info.shape[1];
        let Some(sg_info) = model.get(&format!("{prefix}.style_gamma.weight")) else {
            return Ok(None);
        };
        let style_dim = sg_info.shape[1];
        let Some(sb_info) = model.get(&format!("{prefix}.style_beta.weight")) else {
            return Ok(None);
        };
        let Some(rc_w) = read_opt_f32(model, &[&format!("{prefix}.res_conv.weight")])? else {
            return Ok(None);
        };
        let Some(out_info) = model.get(&format!("{prefix}.out_proj.weight")) else {
            return Ok(None);
        };
        let frame_samples = out_info.shape[0];
        Ok(Some(Self {
            latent_dim,
            style_dim,
            hidden_dim,
            frame_samples,
            in_proj: WeightMatrix::from_safetensor(in_info)?,
            style_gamma: WeightMatrix::from_safetensor(sg_info)?,
            style_beta: WeightMatrix::from_safetensor(sb_info)?,
            res_conv_w: rc_w,
            out_proj: WeightMatrix::from_safetensor(out_info)?,
        }))
    }
}

fn read_opt_f32(model: &SafeTensorModel, names: &[&str]) -> Result<Option<Vec<f32>>> {
    for n in names {
        if let Some(info) = model.get(n) {
            return Ok(Some(info.read_f32_vec()?));
        }
    }
    Ok(None)
}

fn read_opt_mat(model: &SafeTensorModel, names: &[&str]) -> Result<Option<WeightMatrix>> {
    for n in names {
        if let Some(info) = model.get(n) {
            return Ok(Some(WeightMatrix::from_safetensor(info)?));
        }
    }
    Ok(None)
}

fn gguf_opt_f32(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(gguf.read_tensor_f32(name)?))
    } else {
        Ok(None)
    }
}

fn gguf_opt_mat(gguf: &GgufFile, name: &str) -> Result<Option<WeightMatrix>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(WeightMatrix::from_gguf_tensor(gguf, name)?))
    } else {
        Ok(None)
    }
}

fn transformer_encoder_block(
    x: &[f32],
    seq_len: usize,
    d: usize,
    n_heads: usize,
    w: &TowerLayerWeights,
) -> Result<Vec<f32>> {
    if n_heads == 0 || !d.is_multiple_of(n_heads) {
        return Err(AirError::InvalidShape {
            expected: vec![n_heads],
            actual: vec![d],
        });
    }
    let hd = d / n_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let normed = layer_norm(x, seq_len, d, &w.ln1_w, &w.ln1_b);
    let q = matmul_t(&normed, seq_len, d, &w.w_q, d);
    let k = matmul_t(&normed, seq_len, d, &w.w_k, d);
    let v = matmul_t(&normed, seq_len, d, &w.w_v, d);

    let mut attn = vec![0.0f32; seq_len * d];
    let mut scores = vec![0.0f32; seq_len];
    for t in 0..seq_len {
        for h in 0..n_heads {
            let qo = t * d + h * hd;
            for (s, sc) in scores.iter_mut().enumerate().take(seq_len) {
                let ko = s * d + h * hd;
                let dot: f32 = (0..hd).map(|i| q[qo + i] * k[ko + i]).sum();
                *sc = dot * scale;
            }
            softmax(&mut scores);
            let ao = t * d + h * hd;
            for (s, &p) in scores.iter().enumerate() {
                let vo = s * d + h * hd;
                for i in 0..hd {
                    attn[ao + i] += p * v[vo + i];
                }
            }
        }
    }
    let proj = matmul_t(&attn, seq_len, d, &w.w_o, d);
    let mut h1: Vec<f32> = x.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();

    let n2 = layer_norm(&h1, seq_len, d, &w.ln2_w, &w.ln2_b);
    let mut ffn = matmul_t(&n2, seq_len, d, &w.w_fc1, w.mlp_dim);
    for v in &mut ffn {
        *v = gelu(*v);
    }
    let ffn_out = matmul_t(&ffn, seq_len, w.mlp_dim, &w.w_fc2, d);
    for (a, &b) in h1.iter_mut().zip(ffn_out.iter()) {
        *a += b;
    }
    Ok(h1)
}

fn conv1d_same_gelu(
    x: &[f32],
    seq_len: usize,
    in_c: usize,
    weight: &[f32],
    out_c: usize,
    kernel: usize,
    stride: usize,
) -> Vec<f32> {
    let out_len = seq_len.div_ceil(stride);
    let pad = kernel / 2;
    let mut out = vec![0.0f32; out_len * out_c];
    for ot in 0..out_len {
        let base_t = ot * stride;
        for oc in 0..out_c {
            let mut acc = 0.0f32;
            for ic in 0..in_c {
                for ki in 0..kernel {
                    let it = (base_t + ki) as isize - pad as isize;
                    if it >= 0 && (it as usize) < seq_len {
                        let w_idx = (oc * in_c + ic) * kernel + ki;
                        acc += x[it as usize * in_c + ic] * weight[w_idx];
                    }
                }
            }
            out[ot * out_c + oc] = gelu(acc);
        }
    }
    out
}

fn layer_norm(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mean = src.iter().sum::<f32>() / dim as f32;
        let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for c in 0..dim {
            dst[c] = (src[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn matmul_t(x: &[f32], rows: usize, in_dim: usize, w: &WeightMatrix, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    let mut scratch = if matches!(w, WeightMatrix::F32(_)) {
        Vec::new()
    } else {
        vec![0.0f32; in_dim]
    };
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dst = &mut out[r * out_dim..(r + 1) * out_dim];
        for (o, slot) in dst.iter_mut().enumerate() {
            *slot = w.dot_row(o, in_dim, xr, &mut scratch);
        }
    }
    out
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_audio_and_tts_neural_towers_execute() {
        let vit = VisionTower {
            patch_dim: 12,
            hidden_dim: 16,
            num_heads: 4,
            out_dim: 8,
            merge_factor: 2,
            patch_proj: WeightMatrix::from_f32(det_vec(1, 16 * 12, 0.1)),
            pos_embed: det_vec(2, 8 * 16, 0.05),
            max_patches: 8,
            layers: vec![TowerLayerWeights::deterministic(10, 16, 32)],
            merger_w: WeightMatrix::from_f32(det_vec(3, 8 * 32, 0.1)),
        };
        let patches: Vec<f32> = (0..4 * 12).map(|i| (i as f32 * 0.1).sin()).collect();
        let v_out = vit.forward(&patches, 4).unwrap();
        assert_eq!(v_out.len(), 2 * 8);
        assert!(v_out.iter().all(|v| v.is_finite()));

        let audio = AudioEncoder {
            n_mels: 8,
            hidden_dim: 16,
            num_heads: 4,
            conv1_w: det_vec(20, 16 * 8 * 3, 0.08),
            conv2_w: det_vec(21, 16 * 16 * 3, 0.08),
            layers: vec![TowerLayerWeights::deterministic(30, 16, 32)],
            out_ln_w: vec![1.0; 16],
            out_ln_b: vec![0.0; 16],
        };
        let mel: Vec<f32> = (0..6 * 8).map(|i| (i as f32 * 0.2).cos()).collect();
        let a_out = audio.forward(&mel, 6).unwrap();
        assert_eq!(a_out.len(), 3 * 16);
        assert!(a_out.iter().all(|v| v.is_finite()));

        let tts = TtsAcousticDecoder {
            latent_dim: 8,
            style_dim: 4,
            hidden_dim: 16,
            frame_samples: 10,
            in_proj: WeightMatrix::from_f32(det_vec(40, 16 * 8, 0.1)),
            style_gamma: WeightMatrix::from_f32(det_vec(41, 16 * 4, 0.2)),
            style_beta: WeightMatrix::from_f32(det_vec(42, 16 * 4, 0.1)),
            res_conv_w: det_vec(43, 16 * 16 * 3, 0.08),
            out_proj: WeightMatrix::from_f32(det_vec(44, 10 * 16, 0.15)),
        };
        let lat: Vec<f32> = (0..5 * 8).map(|i| (i as f32 * 0.15).sin()).collect();
        let wav_a = tts.forward(&lat, 5, &[0.5, -0.2, 0.8, 0.1]).unwrap();
        let wav_b = tts.forward(&lat, 5, &[-0.9, 0.7, -0.3, 0.4]).unwrap();
        assert_eq!(wav_a.len(), 50);
        assert!(wav_a
            .iter()
            .all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));
        let diff: f32 = wav_a
            .iter()
            .zip(wav_b.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-2, "style vector must modulate TTS waveform");
    }
}
