use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use std::path::Path;

/// DFlash Parallel Block-Diffusion Speculative Drafter.
/// Conditions the target hidden state with per-offset positional embeddings to emit
/// `gamma` candidate tokens in a single parallel block pass.
pub struct DFlashStrategy {
    max_block: usize,
    hidden_dim: usize,
    vocab_size: usize,
    block_proj: Vec<f32>, // [hidden_dim, hidden_dim]
    pos_embed: Vec<f32>,  // [max_block, hidden_dim]
    lm_head: Vec<f32>,    // [vocab_size, hidden_dim]
    embed_w: Vec<f32>,    // [vocab_size, hidden_dim]
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for DFlashStrategy {
    fn default() -> Self {
        Self::with_dims(8, 32, 256)
    }
}

impl DFlashStrategy {
    pub fn with_dims(max_block: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let b = max_block.max(1);
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let scale = 1.0 / (h as f32).sqrt();
        Self {
            max_block: b,
            hidden_dim: h,
            vocab_size: v,
            block_proj: deterministic_weights(0xDF1A_5001, h * h, scale),
            pos_embed: deterministic_weights(0xDF1A_5002, b * h, scale),
            lm_head: deterministic_weights(0xDF1A_5003, v * h, scale),
            embed_w: deterministic_weights(0xDF1A_5004, v * h, scale),
            has_real_weights: false,
            tracker: AcceptanceTracker::default(),
        }
    }

    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        block_proj: Vec<f32>,
        pos_embed: Vec<f32>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if block_proj.len() == hidden_dim * hidden_dim
            && !pos_embed.is_empty()
            && pos_embed.len().is_multiple_of(hidden_dim)
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.max_block = pos_embed.len() / hidden_dim;
            self.block_proj = block_proj;
            self.pos_embed = pos_embed;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.has_real_weights = true;
        }
    }
}

impl SpeculativeStrategy for DFlashStrategy {
    fn name(&self) -> &'static str {
        "DFlash"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let b = self.max_block;
        let Some(block_proj) = read_tensor_exact(
            &model,
            &["dflash.block_proj.weight", "block_proj.weight"],
            h * h,
        )?
        else {
            return Ok(false);
        };
        let Some(lm_head) =
            read_tensor_exact(&model, &["dflash.lm_head.weight", "lm_head.weight"], v * h)?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            &model,
            &[
                "dflash.embed_tokens.weight",
                "embed_tokens.weight",
                "model.embed_tokens.weight",
            ],
            v * h,
        )?
        else {
            return Ok(false);
        };
        let pos_embed = read_tensor_exact(
            &model,
            &["dflash.pos_embed.weight", "pos_embed.weight"],
            b * h,
        )?
        .unwrap_or_else(|| self.pos_embed.clone());
        self.set_weights(h, v, block_proj, pos_embed, lm_head, embed_w);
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
        let base_h = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };

        let steps = gamma.min(self.max_block);
        let mut drafts = Vec::with_capacity(steps);
        for slot in 0..steps {
            let pos = &self.pos_embed[slot * self.hidden_dim..(slot + 1) * self.hidden_dim];
            let mut slot_in = vec![0.0_f32; self.hidden_dim];
            for d in 0..self.hidden_dim {
                slot_in[d] = base_h[d] + pos[d];
            }
            let proj = matvec(&slot_in, &self.block_proj, self.hidden_dim, self.hidden_dim);
            let mut slot_h = vec![0.0_f32; self.hidden_dim];
            for d in 0..self.hidden_dim {
                slot_h[d] = slot_in[d] + silu(proj[d]);
            }
            let logits = matvec(&slot_h, &self.lm_head, self.vocab_size, self.hidden_dim);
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
