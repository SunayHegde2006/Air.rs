//! DFlash 2 Block-Parallel Speculative Drafter (Z Lab / Inco AI, 2026).
//!
//! Upgrades DFlash v1 with the two core DFlash 2 mechanisms that eliminate suffix decay:
//! 1. **Two-tap grouped dynamic convolutions** around both the mixing and MLP sublayers:
//!    each block slot `t` computes input-dependent `[w_prev, w_cur]` softmax gates per group
//!    and blends its local hidden state with its immediate predecessor `t - 1` (slot `0` uses
//!    the last verified anchor hidden state).
//! 2. **Pairwise top-k path selector**: retains top-`k` unary token candidates per slot and
//!    runs Viterbi DP with low-rank bilinear transition compatibility `<P_L e_a, P_R e_b>`
//!    to emit the single most coherent draft sequence.

use super::loader::{load_safetensors_model, read_tensor_exact};
use super::{
    deterministic_weights, hidden_from_history, matvec, rms_norm_vec, silu, AcceptanceTracker,
    SpeculativeStrategy,
};
use air_core::error::Result;
use air_core::model::safetensors::SafeTensorModel;
use air_core::types::TokenId;
use std::path::Path;

pub struct DFlash2Strategy {
    max_block: usize,
    hidden_dim: usize,
    vocab_size: usize,
    num_groups: usize,
    top_k: usize,
    pair_rank: usize,
    /// Block mixing projection `[H, H]`.
    mix_proj: Vec<f32>,
    /// MLP projection `[H, H]`.
    mlp_proj: Vec<f32>,
    /// Per-slot positional embeddings `[B, H]`.
    pos_embed: Vec<f32>,
    /// Two-tap dynamic conv gate weights around mixing sublayer `[2 * G, H]`.
    conv_mix_gate: Vec<f32>,
    /// Two-tap dynamic conv gate weights around MLP sublayer `[2 * G, H]`.
    conv_mlp_gate: Vec<f32>,
    /// Low-rank pairwise transition left projection `[R, H]`.
    pair_left: Vec<f32>,
    /// Low-rank pairwise transition right projection `[R, H]`.
    pair_right: Vec<f32>,
    /// Output LM head `[V, H]`.
    lm_head: Vec<f32>,
    /// Token embedding table `[V, H]`.
    embed_w: Vec<f32>,
    has_real_weights: bool,
    tracker: AcceptanceTracker,
}

impl Default for DFlash2Strategy {
    fn default() -> Self {
        Self::with_dims(8, 32, 256, 4)
    }
}

impl DFlash2Strategy {
    pub fn with_dims(max_block: usize, hidden_dim: usize, vocab_size: usize, top_k: usize) -> Self {
        let b = max_block.max(1);
        let h = hidden_dim.max(8);
        let v = vocab_size.max(8);
        let g = (1..=8).rev().find(|&g| h.is_multiple_of(g)).unwrap_or(1);
        let r = (h / 4).max(4);
        let k = top_k.clamp(1, v);
        let scale = 1.0 / (h as f32).sqrt();
        Self {
            max_block: b,
            hidden_dim: h,
            vocab_size: v,
            num_groups: g,
            top_k: k,
            pair_rank: r,
            mix_proj: deterministic_weights(0xDF20_0001, h * h, scale),
            mlp_proj: deterministic_weights(0xDF20_0002, h * h, scale),
            pos_embed: deterministic_weights(0xDF20_0003, b * h, scale),
            conv_mix_gate: deterministic_weights(0xDF20_0004, 2 * g * h, scale),
            conv_mlp_gate: deterministic_weights(0xDF20_0005, 2 * g * h, scale),
            pair_left: deterministic_weights(0xDF20_0006, r * h, scale),
            pair_right: deterministic_weights(0xDF20_0007, r * h, scale),
            lm_head: deterministic_weights(0xDF20_0008, v * h, scale),
            embed_w: deterministic_weights(0xDF20_0009, v * h, scale),
            has_real_weights: false,
            tracker: AcceptanceTracker::default(),
        }
    }

    pub fn load_from_safetensors(&mut self, model: &SafeTensorModel) -> Result<bool> {
        let h = self.hidden_dim;
        let v = self.vocab_size;
        let b = self.max_block;
        let g = self.num_groups;
        let r = self.pair_rank;

        let Some(mix_proj) = read_tensor_exact(
            model,
            &["dflash2.mix_proj.weight", "mix_proj.weight"],
            h * h,
        )?
        else {
            return Ok(false);
        };
        let Some(mlp_proj) = read_tensor_exact(
            model,
            &["dflash2.mlp_proj.weight", "mlp_proj.weight"],
            h * h,
        )?
        else {
            return Ok(false);
        };
        let Some(lm_head) =
            read_tensor_exact(model, &["dflash2.lm_head.weight", "lm_head.weight"], v * h)?
        else {
            return Ok(false);
        };
        let Some(embed_w) = read_tensor_exact(
            model,
            &[
                "dflash2.embed_tokens.weight",
                "embed_tokens.weight",
                "model.embed_tokens.weight",
            ],
            v * h,
        )?
        else {
            return Ok(false);
        };

        self.mix_proj = mix_proj;
        self.mlp_proj = mlp_proj;
        self.lm_head = lm_head;
        self.embed_w = embed_w;

        if let Some(pos) = read_tensor_exact(
            model,
            &["dflash2.pos_embed.weight", "pos_embed.weight"],
            b * h,
        )? {
            self.pos_embed = pos;
        }
        if let Some(cm) = read_tensor_exact(
            model,
            &["dflash2.conv_mix_gate.weight", "conv_mix_gate.weight"],
            2 * g * h,
        )? {
            self.conv_mix_gate = cm;
        }
        if let Some(cf) = read_tensor_exact(
            model,
            &["dflash2.conv_mlp_gate.weight", "conv_mlp_gate.weight"],
            2 * g * h,
        )? {
            self.conv_mlp_gate = cf;
        }
        if let Some(pl) = read_tensor_exact(
            model,
            &["dflash2.pair_left.weight", "pair_left.weight"],
            r * h,
        )? {
            self.pair_left = pl;
        }
        if let Some(pr) = read_tensor_exact(
            model,
            &["dflash2.pair_right.weight", "pair_right.weight"],
            r * h,
        )? {
            self.pair_right = pr;
        }

        self.has_real_weights = true;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_weights(
        &mut self,
        hidden_dim: usize,
        vocab_size: usize,
        num_groups: usize,
        pair_rank: usize,
        mix_proj: Vec<f32>,
        mlp_proj: Vec<f32>,
        pos_embed: Vec<f32>,
        conv_mix_gate: Vec<f32>,
        conv_mlp_gate: Vec<f32>,
        pair_left: Vec<f32>,
        pair_right: Vec<f32>,
        lm_head: Vec<f32>,
        embed_w: Vec<f32>,
    ) {
        if num_groups > 0
            && hidden_dim.is_multiple_of(num_groups)
            && mix_proj.len() == hidden_dim * hidden_dim
            && mlp_proj.len() == hidden_dim * hidden_dim
            && pos_embed.len().is_multiple_of(hidden_dim)
            && !pos_embed.is_empty()
            && conv_mix_gate.len() == 2 * num_groups * hidden_dim
            && conv_mlp_gate.len() == 2 * num_groups * hidden_dim
            && pair_left.len() == pair_rank * hidden_dim
            && pair_right.len() == pair_rank * hidden_dim
            && lm_head.len() == vocab_size * hidden_dim
            && embed_w.len() == vocab_size * hidden_dim
        {
            self.hidden_dim = hidden_dim;
            self.vocab_size = vocab_size;
            self.num_groups = num_groups;
            self.pair_rank = pair_rank;
            self.max_block = pos_embed.len() / hidden_dim;
            self.top_k = self.top_k.clamp(1, vocab_size);
            self.mix_proj = mix_proj;
            self.mlp_proj = mlp_proj;
            self.pos_embed = pos_embed;
            self.conv_mix_gate = conv_mix_gate;
            self.conv_mlp_gate = conv_mlp_gate;
            self.pair_left = pair_left;
            self.pair_right = pair_right;
            self.lm_head = lm_head;
            self.embed_w = embed_w;
            self.has_real_weights = true;
        }
    }

    /// Stateless two-tap grouped dynamic convolution over block slots `[steps, H]`,
    /// mixing each slot with its predecessor (slot `0` uses `anchor`).
    pub fn apply_two_tap_dynamic_conv(
        &self,
        slots: &[Vec<f32>],
        anchor: &[f32],
        gate_w: &[f32],
    ) -> Vec<Vec<f32>> {
        let h = self.hidden_dim;
        let g = self.num_groups.max(1);
        let group_dim = h / g;
        let mut out = Vec::with_capacity(slots.len());

        for (t, cur) in slots.iter().enumerate() {
            let prev = if t == 0 { anchor } else { &slots[t - 1] };
            let raw_gates = matvec(cur, gate_w, 2 * g, h);
            let mut mixed = vec![0.0f32; h];
            for gi in 0..g {
                // Numerically stable 2-way softmax over [w_prev, w_cur]
                let a = raw_gates[2 * gi];
                let b = raw_gates[2 * gi + 1];
                let m = a.max(b);
                let ea = (a - m).exp();
                let eb = (b - m).exp();
                let inv = 1.0 / (ea + eb);
                let w_prev = ea * inv;
                let w_cur = eb * inv;
                let start = gi * group_dim;
                for d in start..start + group_dim {
                    mixed[d] = w_prev * prev[d] + w_cur * cur[d];
                }
            }
            out.push(mixed);
        }
        out
    }

    /// Pairwise Viterbi path selector over per-slot logits `[steps][V]`.
    /// Maximizes `sum_t unary(t, c_t) + sum_{t>0} <P_L e(c_{t-1}), P_R e(c_t)>`.
    pub fn select_pairwise_path(&self, per_slot_logits: &[Vec<f32>]) -> Vec<TokenId> {
        let steps = per_slot_logits.len();
        if steps == 0 {
            return Vec::new();
        }
        let k = self.top_k.clamp(1, self.vocab_size);
        let mut cands: Vec<Vec<(TokenId, f32)>> = Vec::with_capacity(steps);
        for logits in per_slot_logits {
            let mut ranked: Vec<(TokenId, f32)> = logits
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_nan())
                .map(|(i, &v)| (i as TokenId, v))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked.truncate(k);
            if ranked.is_empty() {
                ranked.push((0, 0.0));
            }
            cands.push(ranked);
        }

        let mut dp_prev: Vec<f32> = cands[0].iter().map(|&(_, s)| s).collect();
        let mut back: Vec<Vec<usize>> = Vec::with_capacity(steps.saturating_sub(1));

        for t in 1..steps {
            let prev_c = &cands[t - 1];
            let cur_c = &cands[t];
            let prev_proj: Vec<Vec<f32>> = prev_c
                .iter()
                .map(|&(tok, _)| {
                    let row = self.token_embed(tok);
                    matvec(row, &self.pair_left, self.pair_rank, self.hidden_dim)
                })
                .collect();
            let cur_proj: Vec<Vec<f32>> = cur_c
                .iter()
                .map(|&(tok, _)| {
                    let row = self.token_embed(tok);
                    matvec(row, &self.pair_right, self.pair_rank, self.hidden_dim)
                })
                .collect();

            let mut dp_cur = vec![f32::NEG_INFINITY; cur_c.len()];
            let mut bp = vec![0usize; cur_c.len()];
            let inv_r = 1.0 / (self.pair_rank as f32).sqrt();
            for (j, &(_, unary_j)) in cur_c.iter().enumerate() {
                for (i, &prev_score) in dp_prev.iter().enumerate() {
                    let compat: f32 = prev_proj[i]
                        .iter()
                        .zip(cur_proj[j].iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * inv_r;
                    let total = prev_score + compat + unary_j;
                    if total > dp_cur[j] {
                        dp_cur[j] = total;
                        bp[j] = i;
                    }
                }
            }
            back.push(bp);
            dp_prev = dp_cur;
        }

        let mut best_j = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (j, &s) in dp_prev.iter().enumerate() {
            if s > best_s {
                best_s = s;
                best_j = j;
            }
        }
        let mut path = vec![0u32; steps];
        path[steps - 1] = cands[steps - 1][best_j].0;
        let mut cur_j = best_j;
        for t in (0..steps - 1).rev() {
            cur_j = back[t][cur_j];
            path[t] = cands[t][cur_j].0;
        }
        path
    }

    #[inline]
    fn token_embed(&self, tok: TokenId) -> &[f32] {
        let tid = (tok as usize) % self.vocab_size;
        &self.embed_w[tid * self.hidden_dim..(tid + 1) * self.hidden_dim]
    }
}

impl SpeculativeStrategy for DFlash2Strategy {
    fn name(&self) -> &'static str {
        "DFlash2"
    }

    fn has_real_weights(&self) -> bool {
        self.has_real_weights
    }

    fn load_checkpoint(&mut self, path: &Path) -> Result<bool> {
        let model = load_safetensors_model(path)?;
        self.load_from_safetensors(&model)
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
        let anchor = match hidden_state {
            Some(hs) if hs.len() == self.hidden_dim => rms_norm_vec(hs),
            _ => hidden_from_history(history, &self.embed_w, self.hidden_dim, self.vocab_size),
        };
        let steps = gamma.min(self.max_block);
        let h = self.hidden_dim;

        // Parallel slot initialization (anchor + positional embedding)
        let mut slots: Vec<Vec<f32>> = (0..steps)
            .map(|t| {
                let pos = &self.pos_embed[t * h..(t + 1) * h];
                (0..h).map(|d| anchor[d] + pos[d]).collect()
            })
            .collect();

        // Sublayer 1: two-tap dynamic conv -> mixing projection
        let conv1 = self.apply_two_tap_dynamic_conv(&slots, &anchor, &self.conv_mix_gate);
        for (slot, c) in slots.iter_mut().zip(conv1.iter()) {
            let n = rms_norm_vec(c);
            let p = matvec(&n, &self.mix_proj, h, h);
            for d in 0..h {
                slot[d] = c[d] + silu(p[d]);
            }
        }

        // Sublayer 2: two-tap dynamic conv -> MLP projection
        let conv2 = self.apply_two_tap_dynamic_conv(&slots, &anchor, &self.conv_mlp_gate);
        for (slot, c) in slots.iter_mut().zip(conv2.iter()) {
            let n = rms_norm_vec(c);
            let p = matvec(&n, &self.mlp_proj, h, h);
            for d in 0..h {
                slot[d] = c[d] + silu(p[d]);
            }
        }

        // Compute per-slot logits & run pairwise top-k Viterbi path selector
        let per_slot_logits: Vec<Vec<f32>> = slots
            .iter()
            .map(|s| matvec(s, &self.lm_head, self.vocab_size, h))
            .collect();
        self.select_pairwise_path(&per_slot_logits)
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
