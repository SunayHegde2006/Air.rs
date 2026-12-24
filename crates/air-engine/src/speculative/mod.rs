pub mod dflash;
pub mod dflash2;
pub mod dspark;
pub mod eagle;
pub mod eagle3;
pub mod loader;
pub mod lookahead;
pub mod medusa;
pub mod mtp;
pub mod ngram;

pub use dflash::*;
pub use dflash2::*;
pub use dspark::*;
pub use eagle::*;
pub use eagle3::*;
pub use lookahead::*;
pub use medusa::*;
pub use mtp::*;
pub use ngram::*;

use air_core::arch::primitives::{ArchSpec, Flags};
use air_core::types::TokenId;
use air_hal::attention::tree_attn::TreeMask;
use std::collections::VecDeque;

pub trait SpeculativeStrategy: Send + Sync {
    fn name(&self) -> &'static str;
    fn generate_draft(&mut self, history: &[TokenId], gamma: usize) -> Vec<TokenId>;

    fn generate_draft_with_hidden(
        &mut self,
        history: &[TokenId],
        _hidden_state: Option<&[f32]>,
        gamma: usize,
    ) -> Vec<TokenId> {
        self.generate_draft(history, gamma)
    }

    fn observe_accepted(&mut self, _drafted: usize, _accepted: usize) {}

    fn is_enabled(&self) -> bool {
        true
    }

    fn acceptance_rate(&self) -> f32 {
        1.0
    }

    /// Returns `true` when the strategy requires no learned weights (N-gram / Lookahead)
    /// or has loaded trained checkpoint weights from disk / caller.
    fn has_real_weights(&self) -> bool {
        false
    }

    /// Loads trained draft weights from a SafeTensors file or model directory.
    /// Returns `Ok(true)` when matching weights were loaded.
    fn load_checkpoint(&mut self, _path: &std::path::Path) -> air_core::error::Result<bool> {
        Ok(false)
    }

    fn build_tree_mask(&self, num_candidates: usize) -> TreeMask {
        causal_tree_mask(num_candidates)
    }
}

/// Selects the speculative decoding strategy based on available VRAM, model
/// MTP head availability, and hidden dimension (16.md §3.2 / §4).
pub fn auto_select_strategy(
    vram_free_bytes: usize,
    model_has_mtp: bool,
    hidden_dim: usize,
) -> Box<dyn SpeculativeStrategy> {
    select_strategy_inner(vram_free_bytes, model_has_mtp, hidden_dim, 256)
}

/// Selects the speculative decoding strategy from an `ArchSpec` (using `Flags::MTP_HEADS`),
/// available VRAM, hidden dimension, and vocabulary size.
pub fn auto_select_strategy_for_spec(
    vram_free_bytes: usize,
    spec: &ArchSpec,
    hidden_dim: usize,
    vocab_size: usize,
) -> Box<dyn SpeculativeStrategy> {
    select_strategy_inner(
        vram_free_bytes,
        spec.flags.contains(Flags::MTP_HEADS),
        hidden_dim,
        vocab_size,
    )
}

fn select_strategy_inner(
    vram_free_bytes: usize,
    model_has_mtp: bool,
    hidden_dim: usize,
    vocab_size: usize,
) -> Box<dyn SpeculativeStrategy> {
    let eff_dim = hidden_dim.max(16);
    let eff_vocab = vocab_size.max(8);
    if model_has_mtp {
        return Box::new(MtpStrategy::with_dims(4, eff_dim, eff_vocab));
    }

    // Estimate draft head footprint: EAGLE-2 uses ~4 * H^2 + H * V * 2 bytes (fp16)
    let eagle_est_bytes = eff_dim
        .saturating_mul(eff_dim)
        .saturating_mul(8)
        .max(512 * 1024 * 1024);

    if vram_free_bytes >= eagle_est_bytes {
        Box::new(Eagle2Strategy::with_dims(4, eff_dim, eff_vocab))
    } else if vram_free_bytes >= 128 * 1024 * 1024 {
        Box::new(DSparkStrategy::with_dims(4, eff_dim, eff_vocab))
    } else {
        Box::new(NgramStrategy::new(3))
    }
}

/// Rolling acceptance-rate tracker that disables speculative drafting when
/// average acceptance drops below 20% over >= 10 verification rounds.
#[derive(Debug, Clone)]
pub struct AcceptanceTracker {
    window: VecDeque<f32>,
    enabled: bool,
    capacity: usize,
}

impl Default for AcceptanceTracker {
    fn default() -> Self {
        Self::new(20)
    }
}

impl AcceptanceTracker {
    pub fn new(capacity: usize) -> Self {
        Self {
            window: VecDeque::with_capacity(capacity.max(1)),
            enabled: true,
            capacity: capacity.max(1),
        }
    }

    pub fn record(&mut self, rate: f32) {
        if self.window.len() >= self.capacity {
            self.window.pop_front();
        }
        self.window.push_back(rate.clamp(0.0, 1.0));
        if self.window.len() >= 10 && self.average() < 0.20 {
            self.enabled = false;
        }
    }

    pub fn record_counts(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            self.record(accepted as f32 / drafted as f32);
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn average(&self) -> f32 {
        if self.window.is_empty() {
            0.75
        } else {
            self.window.iter().sum::<f32>() / self.window.len() as f32
        }
    }
}

pub(crate) fn causal_tree_mask(num_candidates: usize) -> TreeMask {
    let mut mask = vec![false; num_candidates * num_candidates];
    for q in 0..num_candidates {
        for k in 0..=q {
            mask[q * num_candidates + k] = true;
        }
    }
    TreeMask::new(num_candidates, mask)
}

pub(crate) fn deterministic_weights(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

pub(crate) fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    for (o, dst) in out.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0_f32;
        for (a, b) in x.iter().zip(row.iter()) {
            acc += a * b;
        }
        *dst = acc;
    }
    out
}

pub(crate) fn rms_norm_vec(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sq / x.len() as f32 + 1e-5).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub(crate) fn hidden_from_history(
    history: &[TokenId],
    embed_w: &[f32],
    hidden_dim: usize,
    vocab_size: usize,
) -> Vec<f32> {
    if history.is_empty() || hidden_dim == 0 || vocab_size == 0 {
        return vec![0.0_f32; hidden_dim];
    }
    let mut h = vec![0.0_f32; hidden_dim];
    let tail = &history[history.len().saturating_sub(4)..];
    for (pos, &tok) in tail.iter().enumerate() {
        let tid = (tok as usize) % vocab_size;
        let row = &embed_w[tid * hidden_dim..(tid + 1) * hidden_dim];
        let weight = 1.0 / (tail.len() - pos) as f32;
        for d in 0..hidden_dim {
            h[d] += row[d] * weight;
        }
    }
    rms_norm_vec(&h)
}

pub(crate) fn argmax_token(logits: &[f32]) -> TokenId {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as TokenId
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
