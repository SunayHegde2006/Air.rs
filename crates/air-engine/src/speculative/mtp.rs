use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use std::path::Path;

/// Multi-Token Prediction (MTP) Strategy (DeepSeek-V3 / Nemotron style).
/// Sequential MTP modules combine RMSNorm(h_prev) and RMSNorm(embed(tok_k))
/// through a 2H -> H linear projection before predicting the next token.
pub struct MtpStrategy {
    num_layers: usize,
    hidden_dim: usize,
    vocab_size: usize,
    eh_projs: Vec<Vec<f32>>, // each [hidden_dim, 2 * hidden_dim]
    lm_head: Vec<f32>,
    embed_w: Vec<f32>,
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for MtpStrategy {
    fn default() -> Self {
        Self::with_dims(4, 32, 256)
    }
}

impl MtpStrategy {
    pub fn with_dims(num_layers: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let l = num_layers.max(1);
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let scale = 1.0 / ((2 * h) as f32).sqrt();
        let eh_projs = (0..l)
            .map(|idx| deterministic_weights(0x37B0_0000 + idx as u64, h * (2 * h), scale))
            .collect();
        Self {
            num_layers: l,
            hidden_dim: h,
            vocab_size: v,
            eh_projs,
            lm_head: deterministic_weights(0x37B0_1000, v * h, 1.0 / (h as f32).sqrt()),
            embed_w: deterministic_weights(0x37B0_2000, v * h, 1.0 / (h as f32).sqrt()),
            has_real_weights: false,
            tracker: AcceptanceTracker::default(),
        }
    }

    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        eh_projs: Vec<Vec<f32>>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if eh_projs
            .iter()
            .all(|w| w.len() == hidden_dim * 2 * hidden_dim)
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.num_layers = eh_projs.len().max(1);
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.eh_projs = eh_projs;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.has_real_weights = true;
        }
    }
}

impl SpeculativeStrategy for MtpStrategy {
    fn name(&self) -> &'static str {
        "MTP"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let mut eh_projs = Vec::new();
        for idx in 0..16usize {
            let k1 = format!("mtp.layers.{idx}.eh_proj.weight");
            let k2 = format!("mtp.eh_proj.{idx}.weight");
            if let Some(w) = read_tensor_exact(&model, &[&k1, &k2], h * 2 * h)? {
                eh_projs.push(w);
            } else {
                break;
            }
        }
        if eh_projs.is_empty() {
            return Ok(false);
        }
        let Some(lm_head) = read_tensor_exact(
            &model,
            &["mtp.layers.0.shared_head.head.weight", "lm_head.weight"],
            v * h,
        )?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            &model,
            &["embed_tokens.weight", "model.embed_tokens.weight"],
            v * h,
        )?
        else {
            return Ok(false);
        };
        self.set_weights(h, v, eh_projs, lm_head, embed_w);
        Ok(true)
    }

    fn generate_draft(&mut self, history: &[TokenId], gamma: usize) -> Vec<TokenId> {
        self.generate_draft_with_hidden(history, None, gamma)
    }

    fn generate_draft_with_hidden(
        &mut self,
        history: &[TokenId],
        hidden_state: Option<&[f32]>,
        gamma: usize,
    ) -> Vec<TokenId> {
        if !self.tracker.is_enabled() || gamma == 0 {
            return Vec::new();
        }
        let mut h = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };
        let mut cur_tok = history.last().copied().unwrap_or(0);
        let count = gamma.min(self.num_layers);
        let mut drafts = Vec::with_capacity(count);

        for proj_w in self.eh_projs.iter().take(count) {
            let tid = (cur_tok as usize) % self.vocab_size;
            let emb = &self.embed_w[tid * self.hidden_dim..(tid + 1) * self.hidden_dim];
            let norm_e = rms_norm_vec(emb);
            let norm_h = rms_norm_vec(&h);
            let mut concat = Vec::with_capacity(self.hidden_dim * 2);
            concat.extend_from_slice(&norm_e);
            concat.extend_from_slice(&norm_h);

            let fused = matvec(&concat, proj_w, self.hidden_dim, self.hidden_dim * 2);
            for d in 0..self.hidden_dim {
                h[d] = silu(fused[d]) + 0.5 * h[d];
            }
            let logits = matvec(&h, &self.lm_head, self.vocab_size, self.hidden_dim);
            cur_tok = argmax_token(&logits);
            drafts.push(cur_tok);
        }
        drafts
    }

    fn observe_accepted(&mut self, drafted: usize, accepted: usize) {
        self.tracker.record_counts(drafted, accepted);
    }

    fn is_enabled(&self) -> bool {
        self.tracker.is_enabled()
    }

    fn acceptance_rate(&self) -> f32 {
        self.tracker.average()
    }
}
