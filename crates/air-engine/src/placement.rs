//! Architecture-aware heterogeneous tiered placement across GPU VRAM, CPU SIMD, System RAM,
//! and NVMe SSD — inspired by Strata / KTransformers / PowerInfer-2 / DeepSeek Engram,
//! extended across every `ArchSpec` family in Air.rs:
//!
//! 1. **Per-layer Hybrid Zero-KV**: recurrent/conv layers (`GatedDeltaNet`, `Mamba2`,
//!    `LightningAttn`, `ShortConv`, `Rwkv`) and KV-shared tail layers allocate `0` KV bytes,
//!    reclaiming VRAM for more hot routed experts and active attention KV.
//! 2. **Per-head DuoAttention + TurboQuant KV**: Retrieval heads keep active KV in VRAM and
//!    overflow pages in System RAM (~3.5–4.5 bpw rotated+QJL); Streaming heads hold only
//!    constant `sink + local` tokens (`>3.6x` smaller at long context).
//! 3. **Shared-Expert Pinning + Zipfian Hot-Expert Cache**: Always pins attention, routers,
//!    shared experts, and MTP heads in GPU VRAM; packs highest-frequency routed experts into
//!    remaining VRAM; executes cold routed experts directly in System RAM via CPU SIMD
//!    (`AVX-512F`/`AVX2`/`NEON`) with **zero PCIe weight transfers per token**.
//! 4. **Deterministic Lookup Tables (`N-gram` / `Engram` / `PLE`)**: Addressed strictly by
//!    token IDs -> pinned to NVMe SSD / mmap System RAM with zero VRAM footprint.
//! 5. **Packed Multimodal Towers (`mmproj` `Q8_0`/`BF16`)**: Placed on CPU SIMD when VRAM is
//!    tight (saving 490–903 MiB VRAM for hot experts & active KV), or promoted to VRAM when spare.

use air_core::arch::primitives::{Ffn, Mixer};
use air_core::ops::forward::ForwardConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwareTier {
    GpuVram,
    CpuSimd,
    SystemRam,
    NvmeSsd,
}

impl HardwareTier {
    pub const ALL: [Self; 4] = [Self::GpuVram, Self::CpuSimd, Self::SystemRam, Self::NvmeSsd];

    pub fn next(self) -> Self {
        match self {
            Self::GpuVram => Self::CpuSimd,
            Self::CpuSimd => Self::SystemRam,
            Self::SystemRam => Self::NvmeSsd,
            Self::NvmeSsd => Self::GpuVram,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::GpuVram => Self::NvmeSsd,
            Self::CpuSimd => Self::GpuVram,
            Self::SystemRam => Self::CpuSimd,
            Self::NvmeSsd => Self::SystemRam,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::GpuVram => "GPU VRAM",
            Self::CpuSimd => "CPU SIMD",
            Self::SystemRam => "System RAM",
            Self::NvmeSsd => "NVMe SSD",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareBudget {
    pub gpu_name: String,
    pub vram_bytes: u64,
    /// Fraction of VRAM kept free for OS/driver/activations (default 0.88 usable).
    pub vram_usable_ratio: f64,
    pub ram_bytes: u64,
    pub cpu_threads: usize,
    /// Measured or estimated host->GPU PCIe bandwidth (GB/s).
    pub pcie_h2d_gbps: f64,
    /// Measured or estimated CPU SIMD RAM-resident compute bandwidth (GB/s).
    pub cpu_ram_gbps: f64,
}

impl Default for HardwareBudget {
    fn default() -> Self {
        Self {
            gpu_name: "RTX 3060 12GB".to_string(),
            vram_bytes: 12 * 1024 * 1024 * 1024,
            vram_usable_ratio: 0.88,
            ram_bytes: 23 * 1024 * 1024 * 1024,
            cpu_threads: 12,
            pcie_h2d_gbps: 12.5,
            cpu_ram_gbps: 38.0,
        }
    }
}

impl HardwareBudget {
    pub fn usable_vram_bytes(&self) -> u64 {
        (self.vram_bytes as f64 * self.vram_usable_ratio.clamp(0.1, 0.98)) as u64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentPlacement {
    pub component: String,
    pub tier: HardwareTier,
    /// Hardware-optimal default tier before any user override.
    pub recommended_tier: HardwareTier,
    pub bytes: u64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineComparison {
    pub naive_vram_kv_bytes: u64,
    pub strata_vram_kv_bytes: u64,
    pub air_vram_kv_bytes: u64,
    pub strata_hot_experts_pct: f64,
    pub air_hot_experts_pct: f64,
    pub strata_zipf_hit_pct: f64,
    pub air_zipf_hit_pct: f64,
    /// Analytical weight-streaming PCIe traffic if cold experts are copied to GPU per token.
    pub naive_pcie_mb_per_tok: f64,
    /// Real bidirectional GPU<->CPU hidden-state activation PCIe traffic (f16 D2H+H2D + indices)
    /// when cold experts are computed in-place on CPU SIMD (NEVER literally 0 when cold experts exist!).
    pub air_pcie_mb_per_tok: f64,
    /// Strata-style bidirectional activation PCIe traffic under the same hybrid rule.
    pub strata_pcie_mb_per_tok: f64,
    pub vram_saved_vs_strata_bytes: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatLevel {
    Native,
    GenericFallback,
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatibilityReport {
    pub level: CompatLevel,
    pub arch_note: String,
    pub quant_note: String,
    pub action_hint: String,
}

/// Evaluates whether ANY HuggingFace model/repo (existing or future) is natively supported,
/// falls back safely to generic `ArchSpec` primitives, or requires a new format/kernel.
pub fn assess_hf_compatibility(repo_id: &str, filenames: &[String]) -> CompatibilityReport {
    let low = repo_id.to_ascii_lowercase();
    let known_arches = [
        "llama",
        "qwen",
        "gemma",
        "deepseek",
        "glm",
        "kimi",
        "mistral",
        "ministral",
        "phi",
        "olmo",
        "cohere",
        "command",
        "mamba",
        "jamba",
        "bamba",
        "zamba",
        "nemotron",
        "granite",
        "falcon",
        "minimax",
        "lfm",
        "rwkv",
        "bonsai",
        "inkling",
        "gpt-oss",
        "gpt_oss",
        "step3",
        "exaone",
        "smollm",
        "ernie",
        "hunyuan",
        "seed",
        "modernbert",
        "bert",
        "afmoe",
        "llada",
        "dream",
        "flux",
        "sdxl",
        "ltx",
    ];
    let arch_known = known_arches.iter().any(|k| low.contains(k));
    let known_quants = [
        "q1_0", "ptq1_0", "pq2_0", "q2_k", "q3_k", "q4_0", "q4_1", "q4_k", "q5_0", "q5_1", "q5_k",
        "q6_k", "q8_0", "q8_k", "iq1_", "iq2_", "iq3_", "iq4_", "f16", "bf16", "f32", "fp8",
        "nvfp4", "mxfp4", "mxfp6", "mxfp8", "awq", "gptq", "nf4", "bitnet", "exl2", "hqq",
    ];
    let mut unknown_quant: Option<String> = None;
    let mut has_gguf_or_st = false;
    for f in filenames {
        let fl = f.to_ascii_lowercase();
        if fl.ends_with(".gguf") || fl.ends_with(".safetensors") {
            has_gguf_or_st = true;
            if fl.contains("mmproj") || fl.contains("mtp") || fl.contains("dflash") {
                continue;
            }
            if !known_quants.iter().any(|q| fl.contains(q))
                && (fl.contains("-iq") || fl.contains("-tq") || fl.contains("-q"))
            {
                unknown_quant = Some(f.clone());
            }
        }
    }

    if let Some(uq) = unknown_quant {
        return CompatibilityReport {
            level: CompatLevel::Unsupported,
            arch_note: if arch_known {
                "Known architecture".into()
            } else {
                "New architecture (would use ArchSpec fallback)".into()
            },
            quant_note: format!("Unrecognized quant token in '{uq}'"),
            action_hint: "Pick a standard quant (Q4_K_M / Q8_0 / BF16 / PTQ1_0) or update air-uqe"
                .into(),
        };
    }

    if arch_known {
        CompatibilityReport {
            level: CompatLevel::Native,
            arch_note: "Native ArchSpec family matched".into(),
            quant_note: if has_gguf_or_st {
                "Supported GGUF/SafeTensors formats".into()
            } else {
                "Inspect repo files before download".into()
            },
            action_hint: "Ready for zero-config download & run".into(),
        }
    } else {
        CompatibilityReport {
            level: CompatLevel::GenericFallback,
            arch_note: "New/unlisted arch — auto-composes from config.json ArchSpec primitives"
                .into(),
            quant_note: "Standard GGUF/SafeTensors dtypes supported".into(),
            action_hint: "Downloads cleanly; verify output with air-rs perplexity".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPlacementPlan {
    pub model_name: String,
    pub arch_summary: String,
    pub data_source: String,
    pub context_len: usize,
    pub weight_bpw: f64,
    pub kv_layers: usize,
    pub recurrent_or_shared_layers: usize,
    pub total_routed_experts: usize,
    pub hot_vram_experts: usize,
    pub cold_ram_experts: usize,
    pub components: Vec<ComponentPlacement>,
    pub comparison: BaselineComparison,
    pub fits_all_vram: bool,
}

impl ModelPlacementPlan {
    /// Applies user per-component tier overrides without losing `recommended_tier`.
    pub fn apply_overrides(&mut self, overrides: &HashMap<String, HardwareTier>) {
        for c in &mut self.components {
            if let Some(&t) = overrides.get(&c.component) {
                c.tier = t;
            }
        }
    }

    pub fn vram_used_bytes(&self) -> u64 {
        self.components
            .iter()
            .filter(|c| c.tier == HardwareTier::GpuVram)
            .map(|c| c.bytes)
            .sum()
    }

    pub fn ram_or_cpu_bytes(&self) -> u64 {
        self.components
            .iter()
            .filter(|c| matches!(c.tier, HardwareTier::CpuSimd | HardwareTier::SystemRam))
            .map(|c| c.bytes)
            .sum()
    }

    pub fn nvme_bytes(&self) -> u64 {
        self.components
            .iter()
            .filter(|c| c.tier == HardwareTier::NvmeSsd)
            .map(|c| c.bytes)
            .sum()
    }
}

/// Fraction of routed-expert lookups hitting the top `k` out of `n` experts under a Zipf(s) distribution.
pub fn zipf_hit_rate(hot_k: usize, total_n: usize, skew: f64) -> f64 {
    if total_n == 0 || hot_k == 0 {
        return 0.0;
    }
    let k = hot_k.min(total_n);
    let total: f64 = (1..=total_n).map(|r| 1.0 / (r as f64).powf(skew)).sum();
    let hit: f64 = (1..=k).map(|r| 1.0 / (r as f64).powf(skew)).sum();
    (hit / total).clamp(0.0, 1.0)
}

#[inline]
fn is_recurrent(m: Mixer) -> bool {
    matches!(
        m,
        Mixer::GatedDeltaNet { .. }
            | Mixer::Mamba2 { .. }
            | Mixer::LightningAttn { .. }
            | Mixer::ShortConv { .. }
            | Mixer::Rwkv { .. }
    )
}

/// Computes an optimal component-by-component hardware placement plan for any `ArchSpec` model.
#[allow(clippy::too_many_arguments)]
pub fn plan_placement(
    model_name: impl Into<String>,
    cfg: &ForwardConfig,
    hw: &HardwareBudget,
    context_len: usize,
    weight_bpw: f64,
    vision_bytes: u64,
    ngram_bytes: u64,
    mtp_bytes: u64,
) -> ModelPlacementPlan {
    let bpw = weight_bpw.clamp(1.0, 16.0);
    let bytes_per_param = bpw / 8.0;
    let h = cfg.hidden_size.max(64) as u64;
    let d_ff = cfg.intermediate_size.max(cfg.hidden_size) as u64;
    let n_layers = cfg.num_hidden_layers.max(1);
    let n_heads = cfg.num_attention_heads.max(1);
    let n_kv_heads = cfg.num_key_value_heads.max(1);
    let hd = cfg.head_dim.max(16) as u64;
    let vocab = cfg.vocab_size.max(256) as u64;
    let ctx = context_len.max(128) as u64;

    // 1. Classify layers: real KV layers vs zero-KV recurrent / KV-shared tail layers
    let shared_start = n_layers.saturating_sub(cfg.num_kv_shared_layers);
    let mut kv_layers = 0usize;
    let mut zero_kv_layers = 0usize;
    for l in 0..n_layers {
        let m = cfg.spec.mixer_for_layer(l);
        if l >= shared_start || is_recurrent(m) {
            zero_kv_layers += 1;
        } else {
            kv_layers += 1;
        }
    }

    // 2. Estimate weights per architectural component
    let embed_bytes = (vocab as f64 * h as f64 * bytes_per_param) as u64;
    let attn_per_layer_params = match cfg.spec.mixer {
        Mixer::Mla { d_latent, d_rope } => 2 * h * (d_latent as u64 + d_rope as u64) + 2 * h * h,
        _ => (2 * h * h) + (2 * h * (n_kv_heads as u64 * hd)),
    };
    let attn_bytes = (n_layers as f64 * attn_per_layer_params as f64 * bytes_per_param) as u64;

    let (n_routed, n_shared, active_k, moe_d_ff) = match cfg.spec.ffn {
        Ffn::MoeTopK { n_experts, k, .. } => (
            n_experts.max(1),
            0usize,
            k.max(1),
            cfg.moe
                .as_ref()
                .map(|m| m.moe_intermediate_size as u64)
                .filter(|&v| v > 0)
                .unwrap_or(d_ff),
        ),
        Ffn::MoeShared {
            n_routed,
            n_shared,
            k,
            ..
        } => (
            n_routed.max(1),
            n_shared,
            k.max(1),
            cfg.moe
                .as_ref()
                .map(|m| m.moe_intermediate_size as u64)
                .filter(|&v| v > 0)
                .unwrap_or(d_ff),
        ),
        Ffn::MoeLatent {
            n_experts,
            k,
            d_latent,
        } => (n_experts.max(1), 0usize, k.max(1), d_latent as u64),
        _ => (0usize, 0usize, 0usize, d_ff),
    };

    let expert_bytes_each = (3.0 * h as f64 * moe_d_ff as f64 * bytes_per_param) as u64;
    let shared_ffn_bytes = if n_routed > 0 {
        (n_layers as f64 * n_shared as f64 * expert_bytes_each as f64) as u64
    } else {
        (n_layers as f64 * 3.0 * h as f64 * d_ff as f64 * bytes_per_param) as u64
    };
    let router_bytes = if n_routed > 0 {
        (n_layers as u64) * h * (n_routed as u64) * 2
    } else {
        0
    };
    let total_routed_experts = n_layers * n_routed;
    let total_routed_bytes = total_routed_experts as u64 * expert_bytes_each;
    let ple_bytes = cfg
        .ple_dim
        .map(|pd| (n_layers as u64) * vocab * (pd as u64) * 2)
        .unwrap_or(0);

    // 3. KV cache footprint comparison:
    //    - Naive: FP16 (2 bytes) across ALL layers and ALL heads
    //    - Strata-style: INT8 (1 byte) across KV layers, active window in VRAM
    //    - Air.rs: TurboQuant (0.5625 B = 4.5 bpw) + DuoAttention (25% retrieval full, 75% streaming 516 tok)
    //              and 0 KV blocks on recurrent / KV-shared tail layers!
    let full_kv_per_layer_fp16 = 2 * (n_kv_heads as u64) * hd * ctx * 2;
    let naive_vram_kv_bytes = (n_layers as u64) * full_kv_per_layer_fp16;

    let active_ctx = ctx.min(4096);
    let strata_vram_kv_bytes = (kv_layers as u64) * 2 * (n_kv_heads as u64) * hd * active_ctx;

    let retrieval_heads = (n_heads as u64).div_ceil(4); // 25% retrieval
    let streaming_heads = (n_heads as u64).saturating_sub(retrieval_heads);
    let duo_eff_tok = (retrieval_heads * ctx + streaming_heads * ctx.min(516)) / (n_heads as u64);
    let kv_dim_bytes_turbo = match cfg.spec.mixer {
        Mixer::Mla { d_latent, d_rope } => ((d_latent + d_rope) as f64 * (4.5 / 8.0)) as u64,
        _ => (2.0 * n_kv_heads as f64 * hd as f64 * (4.5 / 8.0)) as u64,
    };
    let air_kv_all_bytes = (kv_layers as u64) * kv_dim_bytes_turbo * duo_eff_tok;
    let air_vram_kv_bytes = (kv_layers as u64) * kv_dim_bytes_turbo * duo_eff_tok.min(4096);
    let air_ram_kv_bytes = air_kv_all_bytes.saturating_sub(air_vram_kv_bytes);

    // 4. Budget VRAM for GPU-critical components first, then hot routed experts!
    let usable_vram = hw.usable_vram_bytes();
    let mut components = Vec::new();
    let mut vram_used = 0u64;

    let mut push_gpu_or_ram = |name: &str, bytes: u64, gpu_reason: &str, ram_reason: &str| {
        if bytes == 0 {
            return;
        }
        if vram_used.saturating_add(bytes) <= usable_vram {
            vram_used += bytes;
            components.push(ComponentPlacement {
                component: name.to_string(),
                tier: HardwareTier::GpuVram,
                recommended_tier: HardwareTier::GpuVram,
                bytes,
                reason: gpu_reason.to_string(),
            });
        } else {
            components.push(ComponentPlacement {
                component: name.to_string(),
                tier: HardwareTier::SystemRam,
                recommended_tier: HardwareTier::SystemRam,
                bytes,
                reason: ram_reason.to_string(),
            });
        }
    };

    // Always prioritize attention, routers, shared experts/dense FFN, active KV, and MTP head
    push_gpu_or_ram(
        "Attention + Mixers + Norms",
        attn_bytes,
        "Compute-bound on every token",
        "VRAM exhausted; layer offload",
    );
    if router_bytes > 0 {
        push_gpu_or_ram(
            "MoE Routers",
            router_bytes,
            "Tiny, executed every token to pick experts",
            "RAM fallback",
        );
    }
    push_gpu_or_ram(
        if n_routed > 0 {
            "Shared Experts"
        } else {
            "Dense FFN Layers"
        },
        shared_ffn_bytes,
        if n_routed > 0 {
            "100% hit rate on every token"
        } else {
            "Active every token"
        },
        "Host RAM CPU SIMD fallback",
    );
    push_gpu_or_ram(
        "Active Reading KV (TurboQuant + DuoAttn)",
        air_vram_kv_bytes,
        "Hot attention span; 0 blocks on recurrent/shared layers",
        "Overflow to RAM",
    );
    if mtp_bytes > 0 {
        push_gpu_or_ram(
            "MTP / Drafter Head",
            mtp_bytes,
            "Runs every decode step for speculative speedup",
            "RAM fallback",
        );
    }
    if air_ram_kv_bytes > 0 {
        components.push(ComponentPlacement {
            component: "Warm / Historical KV Pages".to_string(),
            tier: HardwareTier::SystemRam,
            recommended_tier: HardwareTier::SystemRam,
            bytes: air_ram_kv_bytes,
            reason: "Compressed 4.5 bpw paged KV outside active window".to_string(),
        });
    }

    // Embeddings: GPU if ample headroom, else mmap System RAM (O(1) single-row lookup!)
    let emb_on_gpu = vram_used.saturating_add(embed_bytes) + total_routed_bytes / 4 <= usable_vram;
    if emb_on_gpu {
        vram_used += embed_bytes;
        components.push(ComponentPlacement {
            component: "Token Embeddings / LM Head".to_string(),
            tier: HardwareTier::GpuVram,
            recommended_tier: HardwareTier::GpuVram,
            bytes: embed_bytes,
            reason: "Headroom available for fast LM head matvec".to_string(),
        });
    } else {
        components.push(ComponentPlacement {
            component: "Token Embeddings (lookup)".to_string(),
            tier: HardwareTier::SystemRam,
            recommended_tier: HardwareTier::SystemRam,
            bytes: embed_bytes,
            reason: "O(1) row lookup; frees VRAM for hot experts".to_string(),
        });
    }

    // Vision tower (`mmproj-BF16.gguf` / `Q8_0`): CPU SIMD when VRAM is tight (exact Strata win!)
    if vision_bytes > 0 {
        if total_routed_bytes > 0 || vram_used.saturating_add(vision_bytes) > usable_vram {
            components.push(ComponentPlacement {
                component: "Vision Tower (mmproj packed BF16/Q8_0)".to_string(),
                tier: HardwareTier::CpuSimd,
                recommended_tier: HardwareTier::CpuSimd,
                bytes: vision_bytes,
                reason: "Runs once per image; frees VRAM for hot experts & KV".to_string(),
            });
        } else {
            vram_used += vision_bytes;
            components.push(ComponentPlacement {
                component: "Vision Tower (mmproj)".to_string(),
                tier: HardwareTier::GpuVram,
                recommended_tier: HardwareTier::GpuVram,
                bytes: vision_bytes,
                reason: "Spare VRAM available for GPU image encoding".to_string(),
            });
        }
    }

    // Deterministic lookup tables (Engram / N-gram / PLE) -> NVMe SSD (zero VRAM!)
    if ngram_bytes > 0 {
        components.push(ComponentPlacement {
            component: "N-gram / Engram Lookup Table".to_string(),
            tier: HardwareTier::NvmeSsd,
            recommended_tier: HardwareTier::NvmeSsd,
            bytes: ngram_bytes,
            reason: "Deterministic token-ID lookup; prefetched via OS/NVMe".to_string(),
        });
    }
    if ple_bytes > 0 {
        components.push(ComponentPlacement {
            component: "Per-Layer Embeddings (PLE)".to_string(),
            tier: HardwareTier::NvmeSsd,
            recommended_tier: HardwareTier::NvmeSsd,
            bytes: ple_bytes,
            reason: "Token-ID addressed; keeps VRAM free for attention & KV".to_string(),
        });
    }

    // 5. Pack remaining VRAM with frequency-ranked hot routed experts!
    let vram_for_experts = usable_vram.saturating_sub(vram_used);
    let (hot_vram_experts, cold_ram_experts) = if total_routed_experts > 0 && expert_bytes_each > 0
    {
        let hot = ((vram_for_experts / expert_bytes_each) as usize).min(total_routed_experts);
        let cold = total_routed_experts.saturating_sub(hot);
        if hot > 0 {
            components.push(ComponentPlacement {
                component: format!("Hot Routed Experts ({hot}/{total_routed_experts})"),
                tier: HardwareTier::GpuVram,
                recommended_tier: HardwareTier::GpuVram,
                bytes: hot as u64 * expert_bytes_each,
                reason: "Zipf-ranked highest-frequency experts cached in VRAM".to_string(),
            });
        }
        if cold > 0 {
            components.push(ComponentPlacement {
                component: format!("Cold Routed Experts ({cold}/{total_routed_experts})"),
                tier: HardwareTier::CpuSimd,
                recommended_tier: HardwareTier::CpuSimd,
                bytes: cold as u64 * expert_bytes_each,
                reason: "Computed in-place on CPU SIMD (activation-only PCIe)".to_string(),
            });
        }
        (hot, cold)
    } else {
        (0, 0)
    };

    // Compare Air.rs vs Strata-style (INT8 KV, no DuoAttn, no TurboQuant; same emb placement!) vs Naive
    let emb_vram = if emb_on_gpu { embed_bytes } else { 0 };
    let strata_vram_overhead =
        attn_bytes + router_bytes + shared_ffn_bytes + strata_vram_kv_bytes + mtp_bytes + emb_vram;
    let strata_vram_for_exp = usable_vram.saturating_sub(strata_vram_overhead);
    let strata_hot = if total_routed_experts > 0 && expert_bytes_each > 0 {
        ((strata_vram_for_exp / expert_bytes_each) as usize).min(total_routed_experts)
    } else {
        0
    };
    let strata_hot_pct = if total_routed_experts > 0 {
        (strata_hot as f64 / total_routed_experts as f64) * 100.0
    } else {
        100.0
    };
    let air_hot_pct = if total_routed_experts > 0 {
        (hot_vram_experts as f64 / total_routed_experts as f64) * 100.0
    } else {
        100.0
    };
    let strata_zipf_hit = if total_routed_experts > 0 {
        zipf_hit_rate(strata_hot / n_layers, n_routed, 1.1) * 100.0
    } else {
        100.0
    };
    let air_zipf_hit = if total_routed_experts > 0 {
        zipf_hit_rate(hot_vram_experts / n_layers, n_routed, 1.1) * 100.0
    } else {
        100.0
    };
    // Naive layer-split streams uncached active experts over PCIe per token; Air.rs computes them on CPU SIMD (0 MB!)
    let active_expert_bytes_per_tok = (n_layers * active_k) as u64 * expert_bytes_each;
    let naive_miss_frac = if total_routed_experts > 0 {
        1.0 - zipf_hit_rate(strata_hot / n_layers, n_routed, 1.1)
    } else {
        0.0
    };
    let naive_pcie_mb_per_tok =
        (active_expert_bytes_per_tok as f64 * naive_miss_frac) / (1024.0 * 1024.0);
    // Real bidirectional activation PCIe traffic (NOT literally 0 when cold experts exist!):
    // Each layer with >= 1 missed active expert sends hidden state x (f16) GPU->CPU and output y (f16) CPU->GPU,
    // plus active_k u16 routing IDs (~2*H*2 + 2*k bytes per layer hitting CPU).
    let act_bytes_per_layer = 2 * h * 2 + (active_k as u64) * 2;
    let air_miss_p = if total_routed_experts > 0 {
        1.0 - zipf_hit_rate(hot_vram_experts / n_layers, n_routed, 1.1)
    } else {
        0.0
    };
    let strata_miss_p = if total_routed_experts > 0 {
        1.0 - zipf_hit_rate(strata_hot / n_layers, n_routed, 1.1)
    } else {
        0.0
    };
    let p_layer_hits_cpu = |miss_p: f64| 1.0 - (1.0 - miss_p).powi(active_k as i32);
    let air_pcie_mb_per_tok = if cold_ram_experts > 0 {
        (n_layers as f64 * p_layer_hits_cpu(air_miss_p) * act_bytes_per_layer as f64)
            / (1024.0 * 1024.0)
    } else {
        0.0
    };
    let strata_pcie_mb_per_tok = if strata_hot < total_routed_experts {
        (n_layers as f64 * p_layer_hits_cpu(strata_miss_p) * act_bytes_per_layer as f64)
            / (1024.0 * 1024.0)
    } else {
        0.0
    };

    let total_vram_needed = attn_bytes
        + router_bytes
        + shared_ffn_bytes
        + air_vram_kv_bytes
        + mtp_bytes
        + total_routed_bytes;

    let arch_summary = format!(
        "{:?} · {:?} · {n_layers}L ({kv_layers} KV, {zero_kv_layers} 0-KV)",
        cfg.spec.mixer, cfg.spec.ffn
    );

    ModelPlacementPlan {
        model_name: model_name.into(),
        arch_summary,
        data_source: "ANALYTICAL MODEL (arch dims + Zipf skew=1.1; not live 35B/671B weights)"
            .to_string(),
        context_len,
        weight_bpw: bpw,
        kv_layers,
        recurrent_or_shared_layers: zero_kv_layers,
        total_routed_experts,
        hot_vram_experts,
        cold_ram_experts,
        components,
        comparison: BaselineComparison {
            naive_vram_kv_bytes,
            strata_vram_kv_bytes,
            air_vram_kv_bytes,
            strata_hot_experts_pct: strata_hot_pct,
            air_hot_experts_pct: air_hot_pct,
            strata_zipf_hit_pct: strata_zipf_hit,
            air_zipf_hit_pct: air_zipf_hit,
            naive_pcie_mb_per_tok,
            air_pcie_mb_per_tok,
            strata_pcie_mb_per_tok,
            vram_saved_vs_strata_bytes: strata_vram_kv_bytes as i64 - air_vram_kv_bytes as i64,
        },
        fits_all_vram: total_vram_needed <= usable_vram,
    }
}

pub fn format_placement_table(plan: &ModelPlacementPlan) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Hardware-Aware Placement: {} (ctx={}) ===\n",
        plan.model_name, plan.context_len
    ));
    out.push_str(&format!(
        "Arch: {} | {:.2} bpw\n\n",
        plan.arch_summary, plan.weight_bpw
    ));
    out.push_str(&format!(
        "{:<42} {:<12} {:>10}  {}\n",
        "Component", "Tier", "Size", "Why"
    ));
    out.push_str(&format!("{}\n", "-".repeat(96)));
    for c in &plan.components {
        out.push_str(&format!(
            "{:<42} {:<12} {:>10}  {}\n",
            c.component,
            c.tier.label(),
            air_core::format_bytes(c.bytes),
            c.reason
        ));
    }
    let cmp = &plan.comparison;
    out.push_str(&format!(
        "\nKV VRAM: Naive FP16 {} -> Strata INT8 {} -> Air.rs TurboQuant+DuoAttn {}\n",
        air_core::format_bytes(cmp.naive_vram_kv_bytes),
        air_core::format_bytes(cmp.strata_vram_kv_bytes),
        air_core::format_bytes(cmp.air_vram_kv_bytes),
    ));
    if plan.total_routed_experts > 0 {
        out.push_str(&format!(
            "Hot Experts in VRAM: Strata {:.1}% (Zipf hit {:.1}%) -> Air.rs {:.1}% (Zipf hit {:.1}%)\n",
            cmp.strata_hot_experts_pct,
            cmp.strata_zipf_hit_pct,
            cmp.air_hot_experts_pct,
            cmp.air_zipf_hit_pct,
        ));
        out.push_str(&format!(
            "PCIe Traffic/Token: Naive weights {:.1} MB/tok -> Air.rs real activations {:.2} MB/tok (f16 D2H+H2D)\n",
            cmp.naive_pcie_mb_per_tok, cmp.air_pcie_mb_per_tok
        ));
    }
    out.push_str(&format!("Note: {}\n", plan.data_source));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use air_core::arch::primitives::{
        ArchSpec, Flags, Gate, KvSharing, LayerPattern, LogitXform, Norm, NormPlace, Position,
        Router,
    };

    fn qwen4_35b_cfg() -> ForwardConfig {
        let spec = ArchSpec {
            mixer: Mixer::GatedDeltaNet {
                d_state: 128,
                channel_gate: false,
            },
            kv_sharing: KvSharing::Grouped(8),
            position: Position::RopePartial {
                theta: 1_000_000.0,
                dim: 32,
            },
            norm: Norm::RmsNormZeroCentered,
            norm_place: NormPlace::Pre,
            ffn: Ffn::MoeShared {
                n_routed: 128,
                n_shared: 1,
                k: 8,
                router: Router::Softmax,
            },
            gate: Gate::OutputGate,
            logit_xform: LogitXform::None,
            flags: Flags::QK_NORM | Flags::MTP_HEADS,
            layer_pattern: LayerPattern::Periodic {
                period: 4,
                global_at: 3,
            },
        };
        let mut fc = ForwardConfig::new(spec, 151936, 2048, 768, 40, 16, 2, 128);
        fc.moe = Some(air_core::ops::forward::MoeDims {
            moe_intermediate_size: 768,
            shared_intermediate_size: 768,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        });
        fc
    }

    #[test]
    fn test_qwen4_35b_placement_beats_naive_and_strata_kv() {
        let hw = HardwareBudget::default(); // RTX 3060 12GB + 23GB RAM
        let plan = plan_placement(
            "Qwen4-35B-A3B",
            &qwen4_35b_cfg(),
            &hw,
            32768,
            4.5,
            902_822_144, // real mmproj-BF16.gguf
            2_000_000_000,
            680_000_000,
        );
        // 30 of 40 layers are GatedDeltaNet -> 0 KV blocks!
        assert_eq!(plan.kv_layers, 10);
        assert_eq!(plan.recurrent_or_shared_layers, 30);
        // Air.rs KV strictly beats both Naive FP16 and Strata INT8
        assert!(plan.comparison.air_vram_kv_bytes < plan.comparison.strata_vram_kv_bytes);
        assert!(plan.comparison.strata_vram_kv_bytes < plan.comparison.naive_vram_kv_bytes);
        // Vision on CPU SIMD, N-gram on NVMe SSD, Cold experts on CPU SIMD (0 PCIe!)
        assert!(plan
            .components
            .iter()
            .any(|c| c.component.contains("Vision") && c.tier == HardwareTier::CpuSimd));
        assert!(plan
            .components
            .iter()
            .any(|c| c.component.contains("N-gram") && c.tier == HardwareTier::NvmeSsd));
        assert!(plan.components.iter().any(
            |c| c.component.contains("Cold Routed Experts") && c.tier == HardwareTier::CpuSimd
        ));
        assert!(
            plan.comparison.air_pcie_mb_per_tok > 0.0
                && plan.comparison.air_pcie_mb_per_tok
                    < plan.comparison.naive_pcie_mb_per_tok / 20.0,
            "real activation PCIe must be > 0 and >20x smaller than naive weight streaming: {}",
            plan.comparison.air_pcie_mb_per_tok
        );
        assert!(
            plan.comparison.naive_pcie_mb_per_tok > 0.0,
            "naive streaming must incur positive PCIe traffic"
        );
        assert!(plan.comparison.air_zipf_hit_pct >= plan.comparison.strata_zipf_hit_pct);
        let tbl = format_placement_table(&plan);
        assert!(tbl.contains("GPU VRAM") && tbl.contains("CPU SIMD") && tbl.contains("NVMe SSD"));

        // Per-component user override + future/unknown repo compatibility checks
        let mut custom = plan.clone();
        let mut ov = HashMap::new();
        ov.insert(
            "Vision Tower (mmproj packed BF16/Q8_0)".to_string(),
            HardwareTier::GpuVram,
        );
        custom.apply_overrides(&ov);
        let vis = custom
            .components
            .iter()
            .find(|c| c.component.contains("Vision"))
            .unwrap();
        assert_eq!(vis.tier, HardwareTier::GpuVram);
        assert_eq!(vis.recommended_tier, HardwareTier::CpuSimd);

        assert_eq!(
            assess_hf_compatibility("unsloth/Qwen4-35B-A3B-GGUF", &["Qwen4-Q4_K_M.gguf".into()])
                .level,
            CompatLevel::Native
        );
        assert_eq!(
            assess_hf_compatibility("acme/FutureModel-70B-GGUF", &["Future-Q4_K_M.gguf".into()])
                .level,
            CompatLevel::GenericFallback
        );
        assert_eq!(
            assess_hf_compatibility(
                "acme/FutureModel-70B-GGUF",
                &["Future-IQ9_ULTRA.gguf".into()]
            )
            .level,
            CompatLevel::Unsupported
        );
    }
}
