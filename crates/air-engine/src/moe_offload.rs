//! KTransformers / PowerInfer-2 style active CPU+GPU hybrid MoE placement.
//!
//! Pins attention, router, shared experts, and the hottest routed experts in GPU VRAM,
//! while keeping cold routed experts in host RAM and computing them directly on CPU with
//! `air_core::ops::forward::dot_f32_fast` (avoiding PCIe weight transfers per token).

use air_core::ops::forward::dot_f32_fast;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    GpuVram,
    CpuRamCoCompute,
}

#[derive(Debug, Clone)]
pub struct HybridMoePlacement {
    pub num_experts: usize,
    pub hot_mask: Vec<bool>,
    pub bytes_per_expert: usize,
    pub gpu_vram_budget_bytes: usize,
}

impl HybridMoePlacement {
    /// Assigns up to `gpu_vram_budget_bytes / bytes_per_expert` highest-frequency experts to VRAM
    /// and keeps the remaining experts in host RAM for active CPU co-compute.
    pub fn from_routing_counts(
        counts: &[u64],
        bytes_per_expert: usize,
        gpu_vram_budget_bytes: usize,
    ) -> Self {
        let num_experts = counts.len();
        let max_hot = gpu_vram_budget_bytes
            .checked_div(bytes_per_expert)
            .map_or(num_experts, |q| q.min(num_experts));
        let mut order: Vec<usize> = (0..num_experts).collect();
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
        let mut hot_mask = vec![false; num_experts];
        for idx in order.into_iter().take(max_hot) {
            hot_mask[idx] = true;
        }
        Self {
            num_experts,
            hot_mask,
            bytes_per_expert,
            gpu_vram_budget_bytes,
        }
    }

    pub fn tier(&self, expert_id: usize) -> ExpertTier {
        if self.hot_mask.get(expert_id).copied().unwrap_or(false) {
            ExpertTier::GpuVram
        } else {
            ExpertTier::CpuRamCoCompute
        }
    }

    /// PCIe bytes avoided on a single token's selected experts by computing cold experts on CPU.
    pub fn pcie_bytes_saved(&self, selected_experts: &[usize]) -> usize {
        selected_experts
            .iter()
            .filter(|&&id| self.tier(id) == ExpertTier::CpuRamCoCompute)
            .count()
            * self.bytes_per_expert
    }

    /// Executes one routed expert projection (`out_dim x in_dim`) directly on host RAM
    /// using runtime-dispatched AVX-512F/AVX2/NEON `dot_f32_fast`.
    pub fn eval_cold_expert_linear(
        x: &[f32],
        w: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            *dst = dot_f32_fast(x, row);
        }
        out
    }
}
