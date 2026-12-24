use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use std::path::Path;

/// Medusa Multi-Head Speculative Decoding Strategy.
/// Maintains `K` parallel residual ResBlock heads over the target hidden state.
pub struct MedusaStrategy {
    num_heads: usize,
    hidden_dim: usize,
    vocab_size: usize,
    head_weights: Vec<Vec<f32>>,
    lm_head: Vec<f32>,
    embed_w: Vec<f32>,
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for MedusaStrategy {
    fn default() -> Self {
        Self::with_dims(4, 32, 256)
    }
}

impl MedusaStrategy {
    pub fn with_dims(num_heads: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let k = num_heads.max(1);
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let scale = 1.0 / (h as f32).sqrt();
        let head_weights = (0..k)
            .map(|idx| deterministic_weights(0x4ED0_5A00 + idx as u64, h * h, scale))
            .collect();
        Self {
            num_heads: k,
            hidden_dim: h,
            vocab_size: v,
            head_weights,
            lm_head: deterministic_weights(0x4ED0_5B00, v * h, scale),
            embed_w: deterministic_weights(0x4ED0_5C00, v * h, scale),
            has_real_weights: false,
            tracker: AcceptanceTracker::default(),
        }
    }

    pub fn set_heads(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        head_weights: Vec<Vec<f32>>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if head_weights
            .iter()
            .all(|w| w.len() == hidden_dim * hidden_dim)
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.num_heads = head_weights.len().max(1);
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.head_weights = head_weights;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.has_real_weights = true;
        }
    }
}

impl SpeculativeStrategy for MedusaStrategy {
    fn name(&self) -> &'static str {
        "Medusa"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let mut heads = Vec::new();
        for idx in 0..16usize {
            let k1 = format!("medusa_head.{idx}.0.linear.weight");
            let k2 = format!("medusa.heads.{idx}.weight");
            if let Some(w) = read_tensor_exact(&model, &[&k1, &k2], h * h)? {
                heads.push(w);
            } else {
                break;
            }
        }
        if heads.is_empty() {
            return Ok(false);
        }
        let Some(lm_head) =
            read_tensor_exact(&model, &["medusa.lm_head.weight", "lm_head.weight"], v * h)?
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
        self.set_heads(h, v, heads, lm_head, embed_w);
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
        let h = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };

        let count = gamma.min(self.num_heads);
        let mut drafts = Vec::with_capacity(count);
        for w in self.head_weights.iter().take(count) {
            let delta = matvec(&h, w, self.hidden_dim, self.hidden_dim);
            let mut head_h = vec![0.0_f32; self.hidden_dim];
            for d in 0..self.hidden_dim {
                head_h[d] = h[d] + silu(delta[d]);
            }
            let logits = matvec(&head_h, &self.lm_head, self.vocab_size, self.hidden_dim);
            drafts.push(argmax_token(&logits));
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
