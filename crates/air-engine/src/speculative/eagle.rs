use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    argmax_token, deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu,
    AcceptanceTracker, SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::types::TokenId;
use air_hal::cuda::kernel_loader::CudaKernelLoader;
use std::ffi::c_void;
use std::path::Path;

/// Optional GPU device buffers for launching `launch_eagle2_draft` directly.
#[derive(Debug, Clone, Copy)]
pub struct CudaEagleBuffers {
    pub target_hidden: *const c_void,
    pub eagle_proj_w: *const c_void,
    pub eagle_lm_head: *const c_void,
    pub draft_tokens: *mut i32,
    pub draft_probs: *mut f32,
    pub stream: *mut c_void,
}

unsafe impl Send for CudaEagleBuffers {}
unsafe impl Sync for CudaEagleBuffers {}

/// EAGLE-2 Speculative Decoding Engine.
/// Autoregressively projects hidden states + token embeddings through a lightweight
/// draft head (or `launch_eagle2_draft` CUDA kernel when GPU buffers are bound).
pub struct Eagle2Strategy {
    gamma: usize,
    hidden_dim: usize,
    vocab_size: usize,
    proj_w: Vec<f32>,
    lm_head: Vec<f32>,
    embed_w: Vec<f32>,
    last_hidden: Option<Vec<f32>>,
    has_real_weights: bool,
    tracker: AcceptanceTracker,
    cuda_buffers: Option<CudaEagleBuffers>,
}

impl Default for Eagle2Strategy {
    fn default() -> Self {
        Self::new(4)
    }
}

impl Eagle2Strategy {
    pub fn new(gamma: usize) -> Self {
        Self::with_dims(gamma, 32, 256)
    }

    pub fn with_dims(gamma: usize, hidden_dim: usize, vocab_size: usize) -> Self {
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let scale = 1.0 / (h as f32).sqrt();
        Self {
            gamma: gamma.max(1),
            hidden_dim: h,
            vocab_size: v,
            proj_w: deterministic_weights(0xEA61_E201, h * h, scale),
            lm_head: deterministic_weights(0xEA61_E202, v * h, scale),
            embed_w: deterministic_weights(0xEA61_E203, v * h, scale),
            last_hidden: None,
            has_real_weights: false,
            tracker: AcceptanceTracker::new(20),
            cuda_buffers: None,
        }
    }

    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        proj_w: Vec<f32>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if proj_w.len() == hidden_dim * hidden_dim
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.proj_w = proj_w;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.last_hidden = None;
            self.has_real_weights = true;
        }
    }

    pub fn set_hidden_state(&mut self, hidden: &[f32]) {
        if hidden.len() == self.hidden_dim {
            self.last_hidden = Some(hidden.to_vec());
        }
    }

    /// Binds pre-allocated CUDA device buffers for `launch_eagle2_draft`.
    ///
    /// # Safety
    /// All device pointers in `buffers` must remain valid for the lifetime of the binding.
    pub unsafe fn bind_cuda_buffers(&mut self, buffers: CudaEagleBuffers) {
        self.cuda_buffers = Some(buffers);
    }

    pub fn clear_cuda_buffers(&mut self) {
        self.cuda_buffers = None;
    }

    pub fn is_enabled(&self) -> bool {
        self.tracker.is_enabled()
    }

    pub fn record_acceptance_rate(&mut self, rate: f32) {
        self.tracker.record(rate);
    }

    pub fn average_acceptance_rate(&self) -> f32 {
        self.tracker.average()
    }

    /// Evaluates single-position target logits against candidate drafts.
    pub fn verify_tree_drafts(
        &mut self,
        drafts: &[TokenId],
        target_logits: &[f32],
    ) -> Vec<TokenId> {
        if drafts.is_empty() || !self.is_enabled() {
            return Vec::new();
        }

        let mut accepted = Vec::new();
        for &draft in drafts {
            if (draft as usize) < target_logits.len() && target_logits[draft as usize] > -5.0 {
                accepted.push(draft);
            } else {
                break;
            }
        }

        let rate = accepted.len() as f32 / drafts.len() as f32;
        self.record_acceptance_rate(rate);
        accepted
    }

    /// Verifies a draft sequence against target model logits `[drafts.len() + 1, vocab_size]`.
    /// Returns `(accepted_draft_prefix, bonus_or_correction_token)`.
    pub fn verify_tree_sequence(
        &mut self,
        drafts: &[TokenId],
        step_logits: &[f32],
        vocab_size: usize,
    ) -> (Vec<TokenId>, TokenId) {
        if drafts.is_empty() || vocab_size == 0 || step_logits.len() < vocab_size {
            let fallback = if step_logits.len() >= vocab_size && vocab_size > 0 {
                argmax_token(&step_logits[..vocab_size])
            } else {
                0
            };
            return (Vec::new(), fallback);
        }

        let mut accepted = Vec::new();
        let mut correction = 0;
        let max_steps = drafts.len().min(step_logits.len() / vocab_size);

        for (i, &draft) in drafts.iter().take(max_steps).enumerate() {
            let row = &step_logits[i * vocab_size..(i + 1) * vocab_size];
            let target_tok = argmax_token(row);
            if draft == target_tok {
                accepted.push(draft);
            } else {
                correction = target_tok;
                break;
            }
        }

        if accepted.len() == max_steps {
            let bonus_idx = max_steps * vocab_size;
            if bonus_idx + vocab_size <= step_logits.len() {
                correction = argmax_token(&step_logits[bonus_idx..bonus_idx + vocab_size]);
            } else {
                correction = argmax_token(
                    &step_logits[(max_steps - 1) * vocab_size..max_steps * vocab_size],
                );
            }
        }

        self.observe_accepted(drafts.len(), accepted.len());
        (accepted, correction)
    }

    fn try_cuda_draft(&self, effective_gamma: usize) -> Option<Vec<TokenId>> {
        let buf = self.cuda_buffers?;
        if buf.target_hidden.is_null()
            || buf.eagle_proj_w.is_null()
            || buf.eagle_lm_head.is_null()
            || buf.draft_tokens.is_null()
            || buf.draft_probs.is_null()
        {
            return None;
        }
        let loader = CudaKernelLoader::load_default().ok()?;
        let kernel = loader.eagle2_draft?;
        unsafe {
            kernel(
                buf.target_hidden,
                buf.eagle_proj_w,
                buf.eagle_lm_head,
                buf.draft_tokens,
                buf.draft_probs,
                self.hidden_dim as i32,
                self.vocab_size as i32,
                buf.stream,
            );
            let mut host = vec![0i32; effective_gamma];
            air_hal::cuda::ffi::cuda_memcpy_dtoh(
                host.as_mut_ptr() as *mut c_void,
                buf.draft_tokens as *const c_void,
                effective_gamma * std::mem::size_of::<i32>(),
            )
            .ok()?;
            Some(host.into_iter().map(|t| t.max(0) as TokenId).collect())
        }
    }
}

impl SpeculativeStrategy for Eagle2Strategy {
    fn name(&self) -> &'static str {
        "EAGLE-2"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let Some(proj_w) = read_tensor_exact(
            &model,
            &["eagle.proj.weight", "fc.weight", "proj_w.weight"],
            h * h,
        )?
        else {
            return Ok(false);
        };
        let Some(lm_head) =
            read_tensor_exact(&model, &["eagle.lm_head.weight", "lm_head.weight"], v * h)?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            &model,
            &[
                "eagle.embed_tokens.weight",
                "embed_tokens.weight",
                "model.embed_tokens.weight",
            ],
            v * h,
        )?
        else {
            return Ok(false);
        };
        self.set_weights(h, v, proj_w, lm_head, embed_w);
        Ok(true)
    }

    fn generate_draft(&mut self, history: &[TokenId], gamma: usize) -> Vec<TokenId> {
        let hidden = self.last_hidden.clone();
        self.generate_draft_with_hidden(history, hidden.as_deref(), gamma)
    }

    fn generate_draft_with_hidden(
        &mut self,
        history: &[TokenId],
        hidden_state: Option<&[f32]>,
        gamma: usize,
    ) -> Vec<TokenId> {
        if !self.is_enabled() {
            return Vec::new();
        }
        let effective_gamma = if gamma == 0 { self.gamma } else { gamma };

        if let Some(gpu_drafts) = self.try_cuda_draft(effective_gamma) {
            return gpu_drafts;
        }

        let mut h = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };

        let mut drafts = Vec::with_capacity(effective_gamma);
        for _ in 0..effective_gamma {
            let normed = rms_norm_vec(&h);
            let projected = matvec(&normed, &self.proj_w, self.hidden_dim, self.hidden_dim);
            for d in 0..self.hidden_dim {
                h[d] = h[d] * 0.5 + silu(projected[d]);
            }
            let logits = matvec(&h, &self.lm_head, self.vocab_size, self.hidden_dim);
            let next_tok = argmax_token(&logits);
            drafts.push(next_tok);

            let tid = (next_tok as usize) % self.vocab_size;
            let emb = &self.embed_w[tid * self.hidden_dim..(tid + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                h[d] = 0.7 * h[d] + 0.3 * emb[d];
            }
        }
        self.last_hidden = Some(h);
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
