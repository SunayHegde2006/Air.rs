//! EAGLE-3 speculative drafting (SafeAI Lab / Microsoft Research, 2025).
//!
//! Replaces next-feature prediction with multi-layer feature fusion (`[low, mid, high]`
//! hidden states projected into one draft state) and direct token prediction via `lm_head`.

use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use std::path::Path;

pub struct Eagle3Strategy {
    gamma: usize,
    hidden_dim: usize,
    vocab_size: usize,
    /// Fuses concatenated `[low, mid, high]` features (`3 * H -> H`).
    fusion_w: Vec<f32>,
    /// Direct token prediction head (`V x H`).
    lm_head: Vec<f32>,
    embed_w: Vec<f32>,
    multilayer_hidden: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for Eagle3Strategy {
    fn default() -> Self {
        Self::new(4)
    }
}

impl Eagle3Strategy {
    pub fn new(gamma: usize) -> Self {
        Self::with_dims(gamma, 32, 256)
    }

    pub fn with_dims(gamma: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let scale = 1.0 / ((h * 3) as f32).sqrt();
        Self {
            gamma: gamma.max(1),
            hidden_dim: h,
            vocab_size: v,
            fusion_w: deterministic_weights(0xEA61_E301, h * (h * 3), scale),
            lm_head: deterministic_weights(0xEA61_E302, v * h, 1.0 / (h as f32).sqrt()),
            embed_w: deterministic_weights(0xEA61_E303, v * h, 1.0 / (h as f32).sqrt()),
            multilayer_hidden: None,
            has_real_weights: false,
            tracker: AcceptanceTracker::new(20),
        }
    }

    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        fusion_w: Vec<f32>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if fusion_w.len() == hidden_dim * (hidden_dim * 3)
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.fusion_w = fusion_w;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.multilayer_hidden = None;
            self.has_real_weights = true;
        }
    }

    pub fn set_multilayer_hidden(&mut self, low: Vec<f32>, mid: Vec<f32>, high: Vec<f32>) {
        if low.len() == self.hidden_dim
            && mid.len() == self.hidden_dim
            && high.len() == self.hidden_dim
        {
            self.multilayer_hidden = Some((low, mid, high));
        }
    }

    /// Fuses three target hidden layers (`low`, `mid`, `high`) into one draft state.
    pub fn fuse_multilayer_features(&self, low: &[f32], mid: &[f32], high: &[f32]) -> Vec<f32> {
        let h = self.hidden_dim;
        let mut concat = Vec::with_capacity(h * 3);
        for slice in [low, mid, high] {
            for i in 0..h {
                concat.push(slice.get(i).copied().unwrap_or(0.0));
            }
        }
        let mut fused = matvec(&concat, &self.fusion_w, h, h * 3);
        for v in &mut fused {
            *v = silu(*v);
        }
        rms_norm_vec(&fused)
    }

    /// Generates draft tokens directly from fused multi-layer hidden states.
    pub fn draft_from_multilayer(
        &mut self,
        history: &[TokenId],
        low: &[f32],
        mid: &[f32],
        high: &[f32],
        gamma: usize,
    ) -> Vec<TokenId> {
        if !self.tracker.is_enabled() {
            return Vec::new();
        }
        let n = gamma.max(1).min(self.gamma.max(gamma));
        let mut state = self.fuse_multilayer_features(low, mid, high);
        let h = self.hidden_dim;
        let mut drafts = Vec::with_capacity(n);
        let mut prev_tok = history.last().copied().unwrap_or(0);
        for _ in 0..n {
            let logits = matvec(&state, &self.lm_head, self.vocab_size, h);
            let next = argmax_token(&logits);
            drafts.push(next);
            let emb_off = ((next as usize) % self.vocab_size) * h;
            let prev_off = ((prev_tok as usize) % self.vocab_size) * h;
            for (i, s) in state.iter_mut().enumerate().take(h) {
                *s = silu(*s + 0.5 * self.embed_w[emb_off + i] - 0.1 * self.embed_w[prev_off + i]);
            }
            state = rms_norm_vec(&state);
            prev_tok = next;
        }
        drafts
    }
}

impl SpeculativeStrategy for Eagle3Strategy {
    fn name(&self) -> &'static str {
        "EAGLE-3"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let Some(fusion_w) = read_tensor_exact(
            &model,
            &["eagle3.fc.weight", "fc.weight", "fusion.weight"],
            h * (h * 3),
        )?
        else {
            return Ok(false);
        };
        let Some(lm_head) =
            read_tensor_exact(&model, &["eagle3.lm_head.weight", "lm_head.weight"], v * h)?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            &model,
            &[
                "eagle3.embed_tokens.weight",
                "embed_tokens.weight",
                "model.embed_tokens.weight",
            ],
            v * h,
        )?
        else {
            return Ok(false);
        };
        self.set_weights(h, v, fusion_w, lm_head, embed_w);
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
        if let Some((low, mid, high)) = self.multilayer_hidden.clone() {
            return self.draft_from_multilayer(history, &low, &mid, &high, gamma);
        }
        let base = match hidden_state {
            Some(hs) if hs.len() >= self.hidden_dim => hs[..self.hidden_dim].to_vec(),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };
        let mut mid = vec![0.0f32; self.hidden_dim];
        let mut low = vec![0.0f32; self.hidden_dim];
        for i in 0..self.hidden_dim {
            mid[i] = base[(i + 1) % self.hidden_dim] * 0.85;
            low[i] = base[(i + 3) % self.hidden_dim] * 0.65;
        }
        self.draft_from_multilayer(history, &low, &mid, &base, gamma)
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
