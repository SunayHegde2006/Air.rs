use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use std::path::Path;

/// DSpark Lightweight Bottleneck Speculative Drafter.
/// Compresses target hidden states through a low-rank bottleneck MLP (`H -> r -> H`)
/// to fit within tight VRAM budgets while retaining context-conditioned drafting.
pub struct DSparkStrategy {
    gamma: usize,
    hidden_dim: usize,
    bottleneck_dim: usize,
    vocab_size: usize,
    down_proj: Vec<f32>, // [bottleneck_dim, hidden_dim]
    up_proj: Vec<f32>,   // [hidden_dim, bottleneck_dim]
    lm_head: Vec<f32>,   // [vocab_size, hidden_dim]
    embed_w: Vec<f32>,   // [vocab_size, hidden_dim]
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for DSparkStrategy {
    fn default() -> Self {
        Self::with_dims(4, 32, 256)
    }
}

impl DSparkStrategy {
    pub fn with_dims(gamma: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let h = hidden_dim.max(8);
        let r = (h / 4).max(4);
        let v = vocab_size.max(8);
        let s_down = 1.0 / (h as f32).sqrt();
        let s_up = 1.0 / (r as f32).sqrt();
        Self {
            gamma: gamma.max(1),
            hidden_dim: h,
            bottleneck_dim: r,
            vocab_size: v,
            down_proj: deterministic_weights(0xD59A_1001, r * h, s_down),
            up_proj: deterministic_weights(0xD59A_1002, h * r, s_up),
            lm_head: deterministic_weights(0xD59A_1003, v * h, s_down),
            embed_w: deterministic_weights(0xD59A_1004, v * h, s_down),
            has_real_weights: false,
            tracker: AcceptanceTracker::default(),
        }
    }

    pub fn bottleneck_dim(&self) -> usize {
        self.bottleneck_dim
    }

    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        down_proj: Vec<f32>,
        up_proj: Vec<f32>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if hidden_dim > 0
            && vocab_size > 0
            && !down_proj.is_empty()
            && down_proj.len().is_multiple_of(hidden_dim)
        {
            let bottleneck_dim = down_proj.len() / hidden_dim;
            if up_proj.len() == hidden_dim * bottleneck_dim
                && lm_head.len() == vocab_size * hidden_dim
                && embed_w.len() == vocab_size * hidden_dim
            {
                self.hidden_dim = hidden_dim;
                self.bottleneck_dim = bottleneck_dim;
                self.vocab_size = vocab_size;
                self.down_proj = down_proj;
                self.up_proj = up_proj;
                self.lm_head = lm_head;
                self.embed_w = embed_w;
                self.has_real_weights = true;
            }
        }
    }
}

impl SpeculativeStrategy for DSparkStrategy {
    fn name(&self) -> &'static str {
        "DSpark"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let down_info = model
            .get("dspark.down_proj.weight")
            .or_else(|| model.get("down_proj.weight"));
        let Some(down_info) = down_info else {
            return Ok(false);
        };
        let down_len = down_info.num_elements();
        if down_len == 0 || !down_len.is_multiple_of(h) {
            return Ok(false);
        }
        let r = down_len / h;
        let down_proj = down_info.read_f32_vec()?;
        let Some(up_proj) =
            read_tensor_exact(&model, &["dspark.up_proj.weight", "up_proj.weight"], h * r)?
        else {
            return Ok(false);
        };
        let Some(lm_head) =
            read_tensor_exact(&model, &["dspark.lm_head.weight", "lm_head.weight"], v * h)?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            &model,
            &[
                "dspark.embed_tokens.weight",
                "embed_tokens.weight",
                "model.embed_tokens.weight",
            ],
            v * h,
        )?
        else {
            return Ok(false);
        };
        self.set_weights(h, v, down_proj, up_proj, lm_head, embed_w);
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
        if !self.tracker.is_enabled() {
            return Vec::new();
        }
        let steps = if gamma == 0 { self.gamma } else { gamma };
        let mut h = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };

        let mut drafts = Vec::with_capacity(steps);
        for _ in 0..steps {
            let normed = rms_norm_vec(&h);
            let mut z = matvec(
                &normed,
                &self.down_proj,
                self.bottleneck_dim,
                self.hidden_dim,
            );
            for v in &mut z {
                *v = silu(*v);
            }
            let up = matvec(&z, &self.up_proj, self.hidden_dim, self.bottleneck_dim);
            for d in 0..self.hidden_dim {
                h[d] += up[d];
            }
            let logits = matvec(&h, &self.lm_head, self.vocab_size, self.hidden_dim);
            let tok = argmax_token(&logits);
            drafts.push(tok);

            let tid = (tok as usize) % self.vocab_size;
            let emb = &self.embed_w[tid * self.hidden_dim..(tid + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                h[d] = 0.75 * h[d] + 0.25 * emb[d];
            }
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
