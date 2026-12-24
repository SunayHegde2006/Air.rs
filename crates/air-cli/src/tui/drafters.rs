//! Catalog of all 9 native speculative strategies + popular HuggingFace drafter checkpoints
//! for the `[8] Drafters` TUI tab.

#[derive(Debug, Clone, Copy)]
pub struct StrategyEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: &'static str,
    pub needs_weights: bool,
    pub notes: &'static str,
}

pub const STRATEGIES: &[StrategyEntry] = &[
    StrategyEntry {
        id: "ngram",
        name: "N-gram",
        kind: "Lookup",
        needs_weights: false,
        notes: "Training-free prompt suffix lookup; zero extra VRAM.",
    },
    StrategyEntry {
        id: "lookahead",
        name: "Lookahead",
        kind: "Jacobi",
        needs_weights: false,
        notes: "Training-free Jacobi n-gram pool cache; zero extra VRAM.",
    },
    StrategyEntry {
        id: "mtp",
        name: "MTP",
        kind: "Built-in",
        needs_weights: true,
        notes: "Uses embedded mtp.layers.* or sidecar checkpoint (--draft-model).",
    },
    StrategyEntry {
        id: "dflash2",
        name: "DFlash 2",
        kind: "Diffusion",
        needs_weights: true,
        notes: "Two-tap dynamic conv + pairwise top-k Viterbi DP path selector.",
    },
    StrategyEntry {
        id: "dflash",
        name: "DFlash (v1)",
        kind: "Diffusion",
        needs_weights: true,
        notes: "Single-pass parallel block-diffusion drafter.",
    },
    StrategyEntry {
        id: "eagle3",
        name: "EAGLE-3",
        kind: "Fusion",
        needs_weights: true,
        notes: "Multi-layer [low, mid, high] feature fusion + direct token head.",
    },
    StrategyEntry {
        id: "eagle",
        name: "EAGLE-2",
        kind: "Tree",
        needs_weights: true,
        notes: "Autoregressive hidden-state drafter with CUDA kernel hook.",
    },
    StrategyEntry {
        id: "dspark",
        name: "DSpark",
        kind: "Bottleneck",
        needs_weights: true,
        notes: "Low-rank bottleneck MLP drafter; auto-infers rank from checkpoint.",
    },
    StrategyEntry {
        id: "medusa",
        name: "Medusa",
        kind: "Multi-head",
        needs_weights: true,
        notes: "Parallel residual ResBlock heads over target hidden state.",
    },
];

#[derive(Debug, Clone, Copy)]
pub struct HfDrafterEntry {
    pub label: &'static str,
    pub strategy_id: &'static str,
    pub repo_id: &'static str,
    pub target_family: &'static str,
}

/// Curated HuggingFace speculative drafter checkpoints verified for 2025–2026 models.
pub const HF_DRAFTERS: &[HfDrafterEntry] = &[
    HfDrafterEntry {
        label: "Qwen3.8-27B DFlash2",
        strategy_id: "dflash2",
        repo_id: "incoai/Qwen3.8-27B-DFlash2",
        target_family: "Qwen 3.8 27B",
    },
    HfDrafterEntry {
        label: "Qwen3.8-27B DFlash2 (GGUF)",
        strategy_id: "dflash2",
        repo_id: "z-lab/Qwen3.8-27B-DFlash2-GGUF",
        target_family: "Qwen 3.8 27B",
    },
    HfDrafterEntry {
        label: "GLM-5.3-Flash DFlash2",
        strategy_id: "dflash2",
        repo_id: "incoai/GLM-5.3-Flash-DFlash2",
        target_family: "GLM-5.3 Flash",
    },
    HfDrafterEntry {
        label: "LFM3-VL-2B DFlash2",
        strategy_id: "dflash2",
        repo_id: "LiquidAI/LFM3-VL-2B-DFlash2",
        target_family: "LFM3-VL 2B",
    },
    HfDrafterEntry {
        label: "Qwen3-32B EAGLE-3",
        strategy_id: "eagle3",
        repo_id: "RedHatAI/Qwen3-32B-speculator.eagle3",
        target_family: "Qwen 3 32B",
    },
    HfDrafterEntry {
        label: "Gemma-4-31B EAGLE-3",
        strategy_id: "eagle3",
        repo_id: "RedHatAI/gemma-4-31B-it-speculator.eagle3",
        target_family: "Gemma 4 31B",
    },
    HfDrafterEntry {
        label: "MiniMax-M2.5 EAGLE-3",
        strategy_id: "eagle3",
        repo_id: "thoughtworks/MiniMax-M2.5-Eagle3",
        target_family: "MiniMax M2.5",
    },
    HfDrafterEntry {
        label: "GPT-OSS-120B EAGLE-3",
        strategy_id: "eagle3",
        repo_id: "nvidia/gpt-oss-120b-Eagle3-long-context",
        target_family: "GPT-OSS 120B",
    },
];
