use crate::error::{AirError, Result};
use serde::{Deserialize, Serialize};

/// Orthogonal architectural specification decomposing a model family into composable primitives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArchSpec {
    pub mixer: Mixer,
    pub kv_sharing: KvSharing,
    pub position: Position,
    pub norm: Norm,
    pub norm_place: NormPlace,
    pub ffn: Ffn,
    pub gate: Gate,
    pub logit_xform: LogitXform,
    pub flags: Flags,
    pub layer_pattern: LayerPattern,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecayKind {
    Scalar,
    HeadWise,
    ChannelWise,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SlopeKind {
    Standard,
    Custom(Vec<f32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mixer {
    Sdpa,
    Mla {
        d_latent: usize,
        d_rope: usize,
    },
    SlidingWindow {
        window: usize,
    },
    LearnedSparse {
        indexer_dim: usize,
        top_k: usize,
    },
    GatedDeltaNet {
        d_state: usize,
        channel_gate: bool,
    },
    LightningAttn {
        decay: DecayKind,
    },
    Mamba2 {
        d_state: usize,
        d_conv: usize,
        n_groups: usize,
    },
    Rwkv {
        version: u8,
    },
    ShortConv {
        kernel: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvSharing {
    Full,
    Grouped(usize),
    Single,
    Latent(usize),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Position {
    None,
    Rope {
        theta: f32,
    },
    RopePartial {
        theta: f32,
        dim: usize,
    },
    Yarn {
        theta: f32,
        factor: f32,
        orig_ctx: usize,
    },
    LongRope {
        theta: f32,
        short: Vec<f32>,
        long: Vec<f32>,
    },
    NtkDynamic {
        theta: f32,
        alpha: f32,
    },
    Alibi {
        slopes: SlopeKind,
    },
    MRope {
        sections: [usize; 3],
    },
}

#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Norm {
    RmsNorm,
    LayerNorm,
    RmsNormZeroCentered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormPlace {
    Pre,
    Post,
    Sandwich,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ffn {
    SwiGlu,
    GeGlu,
    Gelu,
    Relu2,
    MoeTopK {
        n_experts: usize,
        k: usize,
        router: Router,
    },
    MoeShared {
        n_routed: usize,
        n_shared: usize,
        k: usize,
        router: Router,
    },
    MoeLatent {
        n_experts: usize,
        k: usize,
        d_latent: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Router {
    Softmax,
    SigmoidBias,
    GroupLimitedGreedy { n_groups: usize, topk_groups: usize },
}

#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Gate {
    None,
    OutputGate,
    QkGate,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LogitXform {
    None,
    Softcap { attn: f32, final_: f32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Flags(u32);

impl Flags {
    pub const TIED_EMBEDDINGS: Self = Self(1 << 0);
    pub const QK_NORM: Self = Self(1 << 1);
    pub const MTP_HEADS: Self = Self(1 << 2);
    pub const ATTN_RESIDUAL: Self = Self(1 << 3);
    pub const BIDIRECTIONAL: Self = Self(1 << 4);

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & 0x1F)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    pub fn from_flag_name(name: &str) -> Option<Self> {
        match name.trim() {
            "TIED_EMBEDDINGS" => Some(Self::TIED_EMBEDDINGS),
            "QK_NORM" => Some(Self::QK_NORM),
            "MTP_HEADS" => Some(Self::MTP_HEADS),
            "ATTN_RESIDUAL" => Some(Self::ATTN_RESIDUAL),
            "BIDIRECTIONAL" => Some(Self::BIDIRECTIONAL),
            _ => Option::None,
        }
    }
}

impl Serialize for Flags {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0)
    }
}

impl<'de> Deserialize<'de> for Flags {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct FlagsVisitor;
        impl<'de> serde::de::Visitor<'de> for FlagsVisitor {
            type Value = Flags;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "integer bitmask or sequence of flag names")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Flags, E> {
                Ok(Flags::from_bits_truncate(v as u32))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Flags, E> {
                Ok(Flags::from_bits_truncate(v.max(0) as u32))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Flags, A::Error> {
                let mut acc = Flags::empty();
                while let Some(name) = seq.next_element::<String>()? {
                    if let Some(flag) = Flags::from_flag_name(&name) {
                        acc |= flag;
                    }
                }
                Ok(acc)
            }
        }
        deserializer.deserialize_any(FlagsVisitor)
    }
}

impl std::ops::BitOr for Flags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for Flags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for Flags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl std::ops::BitAndAssign for Flags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerPattern {
    Uniform,
    Periodic { period: usize, global_at: usize },
    Explicit(Vec<Mixer>),
}

/// Optional looped-transformer execution schedule (e.g. Inkling2-Loop / Ouro / Ring).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopSchedule {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

const WRAPPER_MODEL_TYPES: &[&str] = &[
    "bonsai",
    "prism_hadamard_qwen35",
    "inkling2",
    "inkling2_loop",
    "gemma4",
    "llama4",
    "mistral3",
    "qwen3_5",
    "qwen3_6",
    "qwen3_6_moe",
    "qwen3_8",
    "qwen4",
    "qwen4_moe",
    "qwen4_exp",
    "qwen3_vl",
    "qwen2_5_vl",
    "lfm2_vl",
    "step3_vl",
    "zamba2_vl",
];

/// Unwraps optional `text_config` from a multimodal HuggingFace `config.json` root object,
/// returning `(text_obj, root_obj)` so callers can read text-specific keys with root fallback.
pub fn unwrap_text_config(
    root: &serde_json::Map<String, serde_json::Value>,
) -> (
    &serde_json::Map<String, serde_json::Value>,
    &serde_json::Map<String, serde_json::Value>,
) {
    let text_obj = root
        .get("text_config")
        .and_then(|v| v.as_object())
        .unwrap_or(root);
    (text_obj, root)
}

/// Resolves canonical lowercased `model_type` while preserving known multimodal/wrapper hints.
pub fn resolve_model_type(
    text_obj: &serde_json::Map<String, serde_json::Value>,
    root_obj: &serde_json::Map<String, serde_json::Value>,
) -> String {
    if let Some(root_mt) = root_obj.get("model_type").and_then(|v| v.as_str()) {
        let lower = root_mt.to_ascii_lowercase();
        if WRAPPER_MODEL_TYPES.contains(&lower.as_str()) {
            return lower;
        }
    }
    text_obj
        .get("model_type")
        .or_else(|| root_obj.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_ascii_lowercase()
}

impl ArchSpec {
    /// Returns the mixer primitive active at `layer`.
    pub fn mixer_for_layer(&self, layer: usize) -> Mixer {
        match &self.layer_pattern {
            LayerPattern::Uniform => self.mixer,
            LayerPattern::Periodic { period, global_at } => {
                if *period > 0 && layer % *period == *global_at {
                    Mixer::Sdpa
                } else {
                    self.mixer
                }
            }
            LayerPattern::Explicit(mixers) => mixers.get(layer).copied().unwrap_or(self.mixer),
        }
    }

    /// Parses an optional `LoopSchedule` from a HuggingFace `config.json` string.
    pub fn parse_loop_schedule(json_str: &str) -> Result<Option<LoopSchedule>> {
        let val: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| AirError::Config(format!("invalid HF config JSON: {e}")))?;
        Ok(Self::parse_loop_schedule_value(&val))
    }

    /// Parses an optional `LoopSchedule` from a parsed HuggingFace `config.json` value.
    pub fn parse_loop_schedule_value(val: &serde_json::Value) -> Option<LoopSchedule> {
        let root = val.as_object()?;
        let (text, root) = unwrap_text_config(root);
        let mt = resolve_model_type(text, root);
        let ls_obj = json_val(text, root, "loop_schedule")
            .or_else(|| json_val(text, root, "loop_config"))
            .and_then(|v| v.as_object());

        let has_explicit = ls_obj.is_some()
            || json_val(text, root, "num_passes").is_some()
            || json_val(text, root, "num_loops").is_some()
            || json_val(text, root, "loop_count").is_some()
            || json_val(text, root, "core_start").is_some()
            || json_val(text, root, "loop_core_start").is_some();

        if !has_explicit && mt != "inkling2_loop" {
            return None;
        }

        let num_layers = json_usize(text, root, "num_hidden_layers")
            .or_else(|| json_usize(text, root, "num_layers"))
            .unwrap_or(0);
        let get_ls_usize = |k1: &str, k2: &str| {
            ls_obj
                .and_then(|o| o.get(k1).or_else(|| o.get(k2)).and_then(|v| v.as_u64()))
                .map(|n| n as usize)
                .or_else(|| json_usize(text, root, k1))
                .or_else(|| json_usize(text, root, k2))
        };
        let core_start = get_ls_usize("core_start", "loop_core_start").unwrap_or(0);
        let core_end = get_ls_usize("core_end", "loop_core_end").unwrap_or(num_layers);
        let num_passes = get_ls_usize("num_passes", "num_loops")
            .or_else(|| get_ls_usize("loop_count", "num_recurrent_passes"))
            .unwrap_or(if mt == "inkling2_loop" { 2 } else { 1 });
        let gate_rank = get_ls_usize("gate_rank", "loop_gate_rank").unwrap_or(0);
        let is_varloop = ls_obj
            .and_then(|o| o.get("is_varloop").or_else(|| o.get("varloop")))
            .and_then(|v| v.as_bool())
            .or_else(|| json_bool(text, root, "is_varloop"))
            .or_else(|| json_bool(text, root, "varloop"))
            .unwrap_or(mt == "inkling2_loop");

        Some(LoopSchedule {
            core_start,
            core_end,
            num_passes,
            gate_rank,
            is_varloop,
        })
    }

    /// Construct an `ArchSpec` from a HuggingFace `config.json` string.
    pub fn from_hf_config_json(json_str: &str) -> Result<Self> {
        let val: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| AirError::Config(format!("invalid HF config JSON: {e}")))?;
        Self::from_hf_config_value(&val)
    }

    /// Construct an `ArchSpec` from a parsed HuggingFace `config.json` value.
    pub fn from_hf_config_value(val: &serde_json::Value) -> Result<Self> {
        let root_raw = val
            .as_object()
            .ok_or_else(|| AirError::Config("HF config root must be a JSON object".into()))?;
        let (text, root) = unwrap_text_config(root_raw);
        let model_type = resolve_model_type(text, root);

        let hidden_size = json_usize(text, root, "hidden_size").unwrap_or(4096);
        let n_heads = json_usize(text, root, "num_attention_heads")
            .or_else(|| json_usize(text, root, "num_heads"))
            .unwrap_or(32);
        let n_kv_heads = json_usize(text, root, "num_key_value_heads").unwrap_or(n_heads);
        let head_dim = json_usize(text, root, "head_dim")
            .unwrap_or_else(|| hidden_size.checked_div(n_heads).unwrap_or(64));

        let kv_sharing = if n_kv_heads == 1 && n_heads > 1 {
            KvSharing::Single
        } else if n_kv_heads < n_heads && n_kv_heads > 0 {
            KvSharing::Grouped(n_heads / n_kv_heads)
        } else {
            KvSharing::Full
        };

        let rope_theta = json_f32(text, root, "rope_theta")
            .or_else(|| {
                json_val(text, root, "rope_parameters")
                    .and_then(|v| v.as_object())
                    .and_then(|o| o.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .map(|f| f as f32)
            })
            .unwrap_or(match model_type.as_str() {
                "gemma3"
                | "gemma3_text"
                | "gemma4"
                | "gemma4_text"
                | "qwen3"
                | "qwen2"
                | "qwen3_moe"
                | "qwen2_moe"
                | "qwen3_vl"
                | "qwen2_5_vl"
                | "qwen3_next"
                | "qwen3_5"
                | "qwen3_5_text"
                | "qwen3_5_moe"
                | "qwen3_6"
                | "qwen3_6_text"
                | "qwen3_6_moe"
                | "qwen3_8"
                | "qwen4"
                | "qwen4_text"
                | "qwen4_moe"
                | "bonsai"
                | "prism_hadamard_qwen35"
                | "qwen4_exp"
                | "inkling2"
                | "inkling2_loop" => 1_000_000.0,
                "llama" | "llama4" | "llama4_text" => 500_000.0,
                "gpt_oss" => 150_000.0,
                _ => 10_000.0,
            });

        let position = parse_position(text, root, &model_type, head_dim, rope_theta);

        let mut flags = Flags::empty();
        let default_tied = matches!(
            model_type.as_str(),
            "gemma2"
                | "gemma3"
                | "gemma3_text"
                | "gemma4"
                | "gemma4_text"
                | "gemma"
                | "gpt2"
                | "bert"
                | "roberta"
        );
        if json_bool(text, root, "tie_word_embeddings").unwrap_or(default_tied) {
            flags |= Flags::TIED_EMBEDDINGS;
        }
        if json_usize(text, root, "num_nextn_predict_layers").unwrap_or(0) > 0 {
            flags |= Flags::MTP_HEADS;
        }
        if json_bool(text, root, "use_attn_residual") == Some(true)
            || json_bool(text, root, "attention_residual") == Some(true)
            || json_bool(text, root, "hyper_connection") == Some(true)
            || json_usize(text, root, "num_hc_streams").unwrap_or(0) > 1
        {
            flags |= Flags::ATTN_RESIDUAL;
        }

        let window_default = json_usize(text, root, "sliding_window").unwrap_or(1024);
        let gdn_d_state = json_usize(text, root, "linear_key_head_dim").unwrap_or(128);
        let mamba_d_state = json_usize(text, root, "ssm_state_size")
            .or_else(|| json_usize(text, root, "mamba_d_state"))
            .or_else(|| json_usize(text, root, "state_size"))
            .unwrap_or(128);
        let mamba_d_conv = json_usize(text, root, "conv_kernel")
            .or_else(|| json_usize(text, root, "mamba_d_conv"))
            .unwrap_or(4);
        let mamba_n_groups = json_usize(text, root, "n_groups")
            .or_else(|| json_usize(text, root, "mamba_n_groups"))
            .unwrap_or(1);
        let sconv_kernel = json_usize(text, root, "conv_L_cache")
            .or_else(|| json_usize(text, root, "sconv_kernel_size"))
            .or_else(|| json_usize(text, root, "conv_kernel"))
            .unwrap_or(3);
        let sparse_dim = json_usize(text, root, "index_head_dim").unwrap_or(128);
        let sparse_topk = json_usize(text, root, "index_topk").unwrap_or(2048);

        let explicit_pattern = parse_explicit_layer_pattern(
            text,
            root,
            window_default,
            gdn_d_state,
            mamba_d_state,
            mamba_d_conv,
            mamba_n_groups,
            sconv_kernel,
            sparse_dim,
            sparse_topk,
        );

        let spec = match model_type.as_str() {
            "gemma2" => {
                let window = json_usize(text, root, "sliding_window").unwrap_or(4096);
                let attn_cap = json_f32(text, root, "attn_logit_softcapping").unwrap_or(50.0);
                let final_cap = json_f32(text, root, "final_logit_softcapping").unwrap_or(30.0);
                Self {
                    mixer: Mixer::SlidingWindow { window },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Sandwich,
                    ffn: Ffn::GeGlu,
                    gate: Gate::None,
                    logit_xform: LogitXform::Softcap {
                        attn: attn_cap,
                        final_: final_cap,
                    },
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Periodic {
                        period: 2,
                        global_at: 1,
                    }),
                }
            }
            "gemma3" | "gemma3_text" | "gemma3n" | "gemma4" | "gemma4_text" => {
                let period = json_usize(text, root, "sliding_window_pattern").unwrap_or(6);
                let global_at = period.saturating_sub(1);
                flags |= Flags::QK_NORM;
                let ffn = if model_type.starts_with("gemma4") {
                    parse_ffn(text, root, Ffn::GeGlu, 0)
                } else {
                    Ffn::GeGlu
                };
                Self {
                    mixer: Mixer::SlidingWindow {
                        window: window_default,
                    },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Sandwich,
                    ffn,
                    gate: Gate::None,
                    logit_xform: parse_softcap(text, root),
                    flags,
                    layer_pattern: explicit_pattern
                        .unwrap_or(LayerPattern::Periodic { period, global_at }),
                }
            }
            "qwen3_next"
            | "qwen3_8"
            | "qwen3_omni"
            | "bonsai"
            | "prism_hadamard_qwen35"
            | "qwen4"
            | "qwen4_text"
            | "qwen4_moe"
            | "qwen4_exp"
            | "qwen3_6"
            | "qwen3_6_text"
            | "qwen3_6_moe"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe" => {
                let interval = json_usize(text, root, "full_attention_interval").unwrap_or(4);
                flags |= Flags::QK_NORM;
                let ffn = parse_ffn(text, root, Ffn::SwiGlu, 0);
                let partial_pos = match position {
                    Position::Rope { theta } => {
                        let factor = json_f32(text, root, "partial_rotary_factor").unwrap_or(0.25);
                        let dim = ((head_dim as f32) * factor).round().max(2.0) as usize;
                        Position::RopePartial { theta, dim }
                    }
                    other => other,
                };
                Self {
                    mixer: Mixer::GatedDeltaNet {
                        d_state: gdn_d_state,
                        channel_gate: false,
                    },
                    kv_sharing,
                    position: partial_pos,
                    norm: Norm::RmsNormZeroCentered,
                    norm_place: NormPlace::Pre,
                    ffn,
                    gate: Gate::OutputGate,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Periodic {
                        period: interval,
                        global_at: interval.saturating_sub(1),
                    }),
                }
            }
            "qwen3" | "qwen3_moe" | "qwen2_moe" | "qwen3_vl" | "qwen2_5_vl" => {
                if model_type.starts_with("qwen3") {
                    flags |= Flags::QK_NORM;
                }
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "inkling2" | "inkling2_loop" => {
                let period = json_usize(text, root, "sliding_window_pattern").unwrap_or(6);
                flags |= Flags::QK_NORM;
                Self {
                    mixer: Mixer::SlidingWindow {
                        window: window_default,
                    },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Periodic {
                        period,
                        global_at: period.saturating_sub(1),
                    }),
                }
            }
            "llama4" | "llama4_text" => {
                if json_bool(text, root, "use_qk_norm") == Some(true) {
                    flags |= Flags::QK_NORM;
                }
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 1),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "gpt_oss" => {
                let has_sw = json_usize(text, root, "sliding_window").is_some();
                let mixer = if has_sw {
                    Mixer::SlidingWindow {
                        window: window_default,
                    }
                } else {
                    Mixer::Sdpa
                };
                let layer_pattern = explicit_pattern.unwrap_or(if has_sw {
                    LayerPattern::Periodic {
                        period: 2,
                        global_at: 1,
                    }
                } else {
                    LayerPattern::Uniform
                });
                Self {
                    mixer,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern,
                }
            }
            "deepseek_v2" | "deepseek_v3" | "deepseek_v32" | "deepseek_v4" | "glm4_moe"
            | "glm_moe_dsa" | "glm5" | "kimi_k2" | "kimi_k25" => {
                let (mixer, kv_sh, pos) =
                    if let Some(d_latent) = json_usize(text, root, "kv_lora_rank") {
                        let is_dsa = model_type == "glm_moe_dsa"
                            || model_type == "glm5"
                            || json_usize(text, root, "index_topk").is_some()
                            || json_usize(text, root, "index_head_dim").is_some();
                        if is_dsa {
                            (
                                Mixer::LearnedSparse {
                                    indexer_dim: sparse_dim,
                                    top_k: sparse_topk,
                                },
                                KvSharing::Latent(d_latent),
                                position,
                            )
                        } else {
                            let d_rope = json_usize(text, root, "qk_rope_head_dim").unwrap_or(64);
                            (
                                Mixer::Mla { d_latent, d_rope },
                                KvSharing::Latent(d_latent),
                                Position::RopePartial {
                                    theta: rope_theta,
                                    dim: d_rope,
                                },
                            )
                        }
                    } else {
                        if json_bool(text, root, "use_qk_norm") == Some(true) {
                            flags |= Flags::QK_NORM;
                        }
                        (Mixer::Sdpa, kv_sharing, position)
                    };
                let ffn = parse_ffn(text, root, Ffn::SwiGlu, 1);
                Self {
                    mixer,
                    kv_sharing: kv_sh,
                    position: pos,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn,
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "lfm2" | "lfm2_moe" | "lfm2_vl" => {
                flags |= Flags::QK_NORM;
                Self {
                    mixer: Mixer::ShortConv {
                        kernel: sconv_kernel,
                    },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "mimo" | "mimo_v2" | "step3" | "step3_vl" | "afmoe" => {
                flags |= Flags::QK_NORM;
                let has_sw = json_usize(text, root, "sliding_window").is_some();
                let mixer = if has_sw {
                    Mixer::SlidingWindow {
                        window: window_default,
                    }
                } else {
                    Mixer::Sdpa
                };
                let layer_pattern = explicit_pattern.unwrap_or_else(|| {
                    if let Some(p) = json_usize(text, root, "sliding_window_pattern") {
                        LayerPattern::Periodic {
                            period: p,
                            global_at: p.saturating_sub(1),
                        }
                    } else {
                        LayerPattern::Uniform
                    }
                });
                Self {
                    mixer,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 1),
                    gate: Gate::None,
                    logit_xform: parse_softcap(text, root),
                    flags,
                    layer_pattern,
                }
            }
            "nemotron_h" | "nemotron_3" | "granite_moe_hybrid" | "granite4" | "falcon_h1"
            | "jamba" | "zamba2" | "zamba2_vl" | "bamba" => {
                let hidden_act = json_str(text, root, "hidden_act")
                    .or_else(|| json_str(text, root, "hidden_activation"))
                    .unwrap_or("");
                let default_dense = if (model_type == "nemotron_h" || model_type == "nemotron_3")
                    && hidden_act == "relu2"
                {
                    Ffn::Relu2
                } else {
                    Ffn::SwiGlu
                };
                Self {
                    mixer: Mixer::Mamba2 {
                        d_state: mamba_d_state,
                        d_conv: mamba_d_conv,
                        n_groups: mamba_n_groups,
                    },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, default_dense, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "minimax_m1" | "minimax_m2" | "minimax_text_01" => {
                flags |= Flags::QK_NORM;
                Self {
                    mixer: Mixer::LightningAttn {
                        decay: DecayKind::HeadWise,
                    },
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "cohere2" | "command_a" => {
                let norm = if json_f32(text, root, "rms_norm_eps").is_some()
                    && json_f32(text, root, "layer_norm_eps").is_none()
                {
                    Norm::RmsNorm
                } else {
                    Norm::LayerNorm
                };
                let mixer = if json_usize(text, root, "sliding_window").is_some() {
                    Mixer::SlidingWindow {
                        window: window_default,
                    }
                } else {
                    Mixer::Sdpa
                };
                let layer_pattern = explicit_pattern.unwrap_or_else(|| {
                    if let Some(p) = json_usize(text, root, "sliding_window_pattern") {
                        LayerPattern::Periodic {
                            period: p,
                            global_at: p.saturating_sub(1),
                        }
                    } else {
                        LayerPattern::Uniform
                    }
                });
                Self {
                    mixer,
                    kv_sharing,
                    position,
                    norm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: parse_softcap(text, root),
                    flags,
                    layer_pattern,
                }
            }
            "exaone4" => {
                flags |= Flags::QK_NORM;
                let has_sw = json_usize(text, root, "sliding_window").is_some();
                let mixer = if has_sw {
                    Mixer::SlidingWindow {
                        window: window_default,
                    }
                } else {
                    Mixer::Sdpa
                };
                let layer_pattern = explicit_pattern.unwrap_or_else(|| {
                    if let Some(p) = json_usize(text, root, "sliding_window_pattern") {
                        LayerPattern::Periodic {
                            period: p,
                            global_at: p.saturating_sub(1),
                        }
                    } else {
                        LayerPattern::Uniform
                    }
                });
                Self {
                    mixer,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern,
                }
            }
            "mamba2" => Self {
                mixer: Mixer::Mamba2 {
                    d_state: mamba_d_state,
                    d_conv: mamba_d_conv,
                    n_groups: mamba_n_groups,
                },
                kv_sharing: KvSharing::Single,
                position: Position::None,
                norm: Norm::RmsNorm,
                norm_place: NormPlace::Pre,
                ffn: Ffn::SwiGlu,
                gate: Gate::None,
                logit_xform: LogitXform::None,
                flags,
                layer_pattern: LayerPattern::Uniform,
            },
            "rwkv" | "rwkv6" | "rwkv7" => Self {
                mixer: Mixer::Rwkv {
                    version: if model_type == "rwkv7" {
                        7
                    } else if model_type == "rwkv6" {
                        6
                    } else {
                        5
                    },
                },
                kv_sharing: KvSharing::Single,
                position: Position::None,
                norm: Norm::LayerNorm,
                norm_place: NormPlace::Pre,
                ffn: parse_ffn(text, root, Ffn::Relu2, 0),
                gate: Gate::None,
                logit_xform: LogitXform::None,
                flags,
                layer_pattern: LayerPattern::Uniform,
            },
            "modernbert" => {
                flags |= Flags::BIDIRECTIONAL;
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing: KvSharing::Full,
                    position: Position::Rope {
                        theta: json_f32(text, root, "global_rope_theta").unwrap_or(160_000.0),
                    },
                    norm: Norm::LayerNorm,
                    norm_place: NormPlace::Pre,
                    ffn: Ffn::GeGlu,
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: LayerPattern::Uniform,
                }
            }
            "bert" | "roberta" | "xlm-roberta" | "camembert" | "bge" | "mpnet" => {
                flags |= Flags::BIDIRECTIONAL;
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing: KvSharing::Full,
                    position: Position::None,
                    norm: Norm::LayerNorm,
                    norm_place: NormPlace::Post,
                    ffn: Ffn::Gelu,
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: LayerPattern::Uniform,
                }
            }
            "llada" | "dream" => {
                // Masked diffusion language models (bidirectional denoising transformer).
                flags |= Flags::BIDIRECTIONAL;
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "flux" | "sdxl" | "ltx_video" => {
                // Flow-matching / latent diffusion transformers (DiT) and video backbones.
                flags |= Flags::BIDIRECTIONAL;
                Self {
                    mixer: Mixer::Sdpa,
                    kv_sharing: KvSharing::Full,
                    position: if model_type == "sdxl" {
                        Position::None
                    } else {
                        position
                    },
                    norm: Norm::LayerNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::GeGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
            "gpt2" | "mpt" => Self {
                mixer: Mixer::Sdpa,
                kv_sharing: KvSharing::Full,
                position: if model_type == "mpt" {
                    Position::Alibi {
                        slopes: SlopeKind::Standard,
                    }
                } else {
                    Position::None
                },
                norm: Norm::LayerNorm,
                norm_place: NormPlace::Pre,
                ffn: Ffn::Gelu,
                gate: Gate::None,
                logit_xform: LogitXform::None,
                flags,
                layer_pattern: LayerPattern::Uniform,
            },
            "falcon" => Self {
                mixer: Mixer::Sdpa,
                kv_sharing: if n_kv_heads == 1 {
                    KvSharing::Single
                } else {
                    kv_sharing
                },
                position: if json_bool(text, root, "alibi").unwrap_or(false) {
                    Position::Alibi {
                        slopes: SlopeKind::Standard,
                    }
                } else {
                    position
                },
                norm: Norm::LayerNorm,
                norm_place: NormPlace::Pre,
                ffn: Ffn::Gelu,
                gate: Gate::None,
                logit_xform: LogitXform::None,
                flags,
                layer_pattern: LayerPattern::Uniform,
            },
            _ => {
                // Default Llama / Mistral3 / Ministral3 / SmolLM3 / OLMo / Ernie4.5 / Hunyuan / Seed-OSS / Phi4
                let mixer = match json_usize(text, root, "sliding_window") {
                    Some(w) if w > 0 => Mixer::SlidingWindow { window: w },
                    _ => Mixer::Sdpa,
                };
                if model_type == "olmo2"
                    || model_type == "olmo3"
                    || json_bool(text, root, "use_qk_norm") == Some(true)
                {
                    flags |= Flags::QK_NORM;
                }
                Self {
                    mixer,
                    kv_sharing,
                    position,
                    norm: Norm::RmsNorm,
                    norm_place: NormPlace::Pre,
                    ffn: parse_ffn(text, root, Ffn::SwiGlu, 0),
                    gate: Gate::None,
                    logit_xform: LogitXform::None,
                    flags,
                    layer_pattern: explicit_pattern.unwrap_or(LayerPattern::Uniform),
                }
            }
        };

        Ok(spec)
    }
}

fn json_val<'a>(
    text: &'a serde_json::Map<String, serde_json::Value>,
    root: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    text.get(key).or_else(|| root.get(key))
}

fn json_usize(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<usize> {
    json_val(text, root, key)
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
}

fn json_f32(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<f32> {
    json_val(text, root, key)
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
}

fn json_bool(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<bool> {
    json_val(text, root, key).and_then(|v| v.as_bool())
}

fn json_str<'a>(
    text: &'a serde_json::Map<String, serde_json::Value>,
    root: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a str> {
    json_val(text, root, key).and_then(|v| v.as_str())
}

fn parse_softcap(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
) -> LogitXform {
    match (
        json_f32(text, root, "attn_logit_softcapping"),
        json_f32(text, root, "final_logit_softcapping"),
    ) {
        (Some(a), Some(f)) => LogitXform::Softcap { attn: a, final_: f },
        (Some(a), None) => LogitXform::Softcap {
            attn: a,
            final_: 0.0,
        },
        (None, Some(f)) => LogitXform::Softcap {
            attn: 0.0,
            final_: f,
        },
        (None, None) => LogitXform::None,
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_explicit_layer_pattern(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    window: usize,
    gdn_d_state: usize,
    mamba_d_state: usize,
    mamba_d_conv: usize,
    mamba_n_groups: usize,
    sconv_kernel: usize,
    sparse_dim: usize,
    sparse_topk: usize,
) -> Option<LayerPattern> {
    let map_name = |name: &str| -> Mixer {
        match name.to_ascii_lowercase().as_str() {
            "linear_attention" | "gated_deltanet" | "gdn" => Mixer::GatedDeltaNet {
                d_state: gdn_d_state,
                channel_gate: false,
            },
            "sliding_attention" | "local_attention" | "sliding_window" | "swa" => {
                Mixer::SlidingWindow { window }
            }
            "conv" | "short_conv" => Mixer::ShortConv {
                kernel: sconv_kernel,
            },
            "mamba" | "mamba2" => Mixer::Mamba2 {
                d_state: mamba_d_state,
                d_conv: mamba_d_conv,
                n_groups: mamba_n_groups,
            },
            "lightning" | "lightning_attention" => Mixer::LightningAttn {
                decay: DecayKind::HeadWise,
            },
            "sparse" | "dsa" | "sparse_attention" => Mixer::LearnedSparse {
                indexer_dim: sparse_dim,
                top_k: sparse_topk,
            },
            "rwkv" => Mixer::Rwkv { version: 7 },
            // "full_attention" | "attention" | "global_attention" | "chunked_attention" | "mlp" | "ffn"
            _ => Mixer::Sdpa,
        }
    };

    if let Some(arr) = json_val(text, root, "layer_types").and_then(|v| v.as_array()) {
        if !arr.is_empty() {
            return Some(LayerPattern::Explicit(
                arr.iter()
                    .map(|v| v.as_str().map(map_name).unwrap_or(Mixer::Sdpa))
                    .collect(),
            ));
        }
    }

    if let Some(pat) = json_str(text, root, "hybrid_override_pattern") {
        if !pat.is_empty() {
            let mixers = pat
                .chars()
                .map(|c| match c {
                    'M' => Mixer::Mamba2 {
                        d_state: mamba_d_state,
                        d_conv: mamba_d_conv,
                        n_groups: mamba_n_groups,
                    },
                    // '*' (attention), '-' (dense FFN-only), 'E' (MoE FFN-only)
                    _ => Mixer::Sdpa,
                })
                .collect();
            return Some(LayerPattern::Explicit(mixers));
        }
    }

    if let Some(arr) = json_val(text, root, "layers_block_type").and_then(|v| v.as_array()) {
        if !arr.is_empty() {
            return Some(LayerPattern::Explicit(
                arr.iter()
                    .map(|v| v.as_str().map(map_name).unwrap_or(Mixer::Sdpa))
                    .collect(),
            ));
        }
    }

    // Jamba / hybrid Mamba-2+Attention: attn_layer_period + attn_layer_offset
    if let Some(period) = json_usize(text, root, "attn_layer_period") {
        if period > 0 {
            let offset = json_usize(text, root, "attn_layer_offset").unwrap_or(0);
            if let Some(n_layers) = json_usize(text, root, "num_hidden_layers")
                .or_else(|| json_usize(text, root, "num_layers"))
            {
                if n_layers > 0 {
                    return Some(LayerPattern::Explicit(
                        (0..n_layers)
                            .map(|i| {
                                if i % period == offset % period {
                                    Mixer::Sdpa
                                } else {
                                    Mixer::Mamba2 {
                                        d_state: mamba_d_state,
                                        d_conv: mamba_d_conv,
                                        n_groups: mamba_n_groups,
                                    }
                                }
                            })
                            .collect(),
                    ));
                }
            }
        }
    }

    // Bamba / Nemotron / Granite: explicit attn_layer_indices inside a Mamba-2 backbone
    if let Some(attn_ids) = json_val(text, root, "attn_layer_indices").and_then(|v| v.as_array()) {
        if let Some(n_layers) = json_usize(text, root, "num_hidden_layers")
            .or_else(|| json_usize(text, root, "num_layers"))
        {
            if n_layers > 0 {
                let mut is_attn = vec![false; n_layers];
                for v in attn_ids {
                    if let Some(idx) = v.as_u64() {
                        if (idx as usize) < n_layers {
                            is_attn[idx as usize] = true;
                        }
                    }
                }
                return Some(LayerPattern::Explicit(
                    is_attn
                        .into_iter()
                        .map(|a| {
                            if a {
                                Mixer::Sdpa
                            } else {
                                Mixer::Mamba2 {
                                    d_state: mamba_d_state,
                                    d_conv: mamba_d_conv,
                                    n_groups: mamba_n_groups,
                                }
                            }
                        })
                        .collect(),
                ));
            }
        }
    }

    if let Some(local_ids) = json_val(text, root, "local_layer_ids").and_then(|v| v.as_array()) {
        if let Some(n_layers) = json_usize(text, root, "num_hidden_layers")
            .or_else(|| json_usize(text, root, "num_layers"))
        {
            if n_layers > 0 {
                let mut is_local = vec![false; n_layers];
                for v in local_ids {
                    if let Some(idx) = v.as_u64() {
                        if (idx as usize) < n_layers {
                            is_local[idx as usize] = true;
                        }
                    }
                }
                return Some(LayerPattern::Explicit(
                    is_local
                        .into_iter()
                        .map(|loc| {
                            if loc {
                                Mixer::SlidingWindow { window }
                            } else {
                                Mixer::Sdpa
                            }
                        })
                        .collect(),
                ));
            }
        }
    }

    None
}

fn parse_ffn(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    default_dense: Ffn,
    default_shared_on_moe: usize,
) -> Ffn {
    let n_experts = json_usize(text, root, "num_local_experts")
        .or_else(|| json_usize(text, root, "num_experts"))
        .or_else(|| json_usize(text, root, "n_routed_experts"))
        .or_else(|| json_usize(text, root, "moe_num_experts"))
        .unwrap_or(0);
    if n_experts > 1 {
        let k = json_usize(text, root, "num_experts_per_tok")
            .or_else(|| json_usize(text, root, "moe_k"))
            .unwrap_or(2);
        if let Some(d_latent) = json_usize(text, root, "moe_latent_size")
            .or_else(|| json_usize(text, root, "latent_moe_dim"))
            .or_else(|| json_usize(text, root, "expert_latent_dim"))
            .filter(|&d| d > 0)
        {
            return Ffn::MoeLatent {
                n_experts,
                k,
                d_latent,
            };
        }
        let n_shared = json_usize(text, root, "n_shared_experts")
            .or_else(|| json_usize(text, root, "num_shared_experts"))
            .or_else(|| {
                if json_val(text, root, "shared_expert_intermediate_size").is_some() {
                    Some(1)
                } else {
                    None
                }
            })
            .unwrap_or(default_shared_on_moe);
        let scoring = json_str(text, root, "scoring_func").unwrap_or("softmax");
        let n_groups = json_usize(text, root, "n_group").unwrap_or(1);
        let topk_groups = json_usize(text, root, "topk_group").unwrap_or(1);
        let router = if n_groups > 1 {
            Router::GroupLimitedGreedy {
                n_groups,
                topk_groups,
            }
        } else if scoring == "sigmoid" {
            Router::SigmoidBias
        } else {
            Router::Softmax
        };
        if n_shared > 0 {
            Ffn::MoeShared {
                n_routed: n_experts,
                n_shared,
                k,
                router,
            }
        } else {
            Ffn::MoeTopK {
                n_experts,
                k,
                router,
            }
        }
    } else {
        let act = json_str(text, root, "hidden_act")
            .or_else(|| json_str(text, root, "hidden_activation"))
            .unwrap_or("");
        match act {
            "relu2" => Ffn::Relu2,
            "geglu" => Ffn::GeGlu,
            _ => default_dense,
        }
    }
}

fn parse_position(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    model_type: &str,
    head_dim: usize,
    rope_theta: f32,
) -> Position {
    let parse_mrope = |arr: &Vec<serde_json::Value>| -> Option<Position> {
        if arr.len() >= 3 {
            Some(Position::MRope {
                sections: [
                    arr[0].as_u64().unwrap_or(0) as usize,
                    arr[1].as_u64().unwrap_or(0) as usize,
                    arr[2].as_u64().unwrap_or(0) as usize,
                ],
            })
        } else {
            None
        }
    };

    if let Some(scaling) = json_val(text, root, "rope_scaling")
        .or_else(|| json_val(text, root, "rope_parameters"))
        .and_then(|v| v.as_object())
    {
        let kind = scaling
            .get("rope_type")
            .or_else(|| scaling.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        match kind {
            "yarn" => {
                let factor = scaling
                    .get("factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                let orig_ctx = scaling
                    .get("original_max_position_embeddings")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4096) as usize;
                return Position::Yarn {
                    theta: rope_theta,
                    factor,
                    orig_ctx,
                };
            }
            "longrope" => {
                let short = scaling
                    .get("short_factor")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                    .unwrap_or_default();
                let long = scaling
                    .get("long_factor")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                    .unwrap_or_default();
                return Position::LongRope {
                    theta: rope_theta,
                    short,
                    long,
                };
            }
            "dynamic" => {
                let alpha = scaling
                    .get("factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                return Position::NtkDynamic {
                    theta: rope_theta,
                    alpha,
                };
            }
            _ => {
                if let Some(mrope) = scaling.get("mrope_section").and_then(|v| v.as_array()) {
                    if let Some(pos) = parse_mrope(mrope) {
                        return pos;
                    }
                }
            }
        }
    }

    if let Some(mrope) = json_val(text, root, "mrope_section").and_then(|v| v.as_array()) {
        if let Some(pos) = parse_mrope(mrope) {
            return pos;
        }
    }

    if let Some(factor) = json_f32(text, root, "partial_rotary_factor") {
        if factor > 0.0 && factor < 1.0 {
            let dim = ((head_dim as f32) * factor).round().max(2.0) as usize;
            return Position::RopePartial {
                theta: rope_theta,
                dim,
            };
        }
    }

    if matches!(
        model_type,
        "bert" | "roberta" | "xlm-roberta" | "camembert" | "bge" | "mpnet" | "gpt2" | "mamba2"
    ) {
        Position::None
    } else {
        Position::Rope { theta: rope_theta }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unwrap_text_config_and_wrapper_model_types() {
        let json = r#"{
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "vocab_size": 262144,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "sliding_window": 1024,
                "sliding_window_pattern": 6
            }
        }"#;
        let spec = ArchSpec::from_hf_config_json(json).unwrap();
        assert_eq!(spec.norm_place, NormPlace::Sandwich);
        assert_eq!(spec.ffn, Ffn::GeGlu);
        assert!(spec.flags.contains(Flags::QK_NORM));
        assert!(spec.flags.contains(Flags::TIED_EMBEDDINGS));
        assert_eq!(spec.logit_xform, LogitXform::None);
        assert_eq!(
            spec.mixer_for_layer(0),
            Mixer::SlidingWindow { window: 1024 }
        );
        assert_eq!(spec.mixer_for_layer(5), Mixer::Sdpa);

        // Wrapper hint preserved for bonsai wrapping qwen3_5_text
        let bonsai_json = r#"{
            "model_type": "bonsai",
            "vocab_size": 1024,
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 64,
                "num_attention_heads": 4,
                "head_dim": 16,
                "linear_key_head_dim": 16
            }
        }"#;
        let val: serde_json::Value = serde_json::from_str(bonsai_json).unwrap();
        let (text, root) = unwrap_text_config(val.as_object().unwrap());
        assert_eq!(resolve_model_type(text, root), "bonsai");
        let bonsai = ArchSpec::from_hf_config_value(&val).unwrap();
        assert_eq!(bonsai.norm, Norm::RmsNormZeroCentered);
        assert_eq!(bonsai.gate, Gate::OutputGate);
    }

    #[test]
    fn test_latest_presets_and_layer_patterns() {
        // Inkling2-loop with local_layer_ids and loop_schedule
        let ink_json = r#"{
            "model_type": "inkling2_loop",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "sliding_window": 512,
            "local_layer_ids": [0, 1, 2],
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 8,
            "is_varloop": true
        }"#;
        let ink = ArchSpec::from_hf_config_json(ink_json).unwrap();
        assert_eq!(ink.mixer_for_layer(0), Mixer::SlidingWindow { window: 512 });
        assert_eq!(ink.mixer_for_layer(3), Mixer::Sdpa);
        assert!(matches!(
            ink.ffn,
            Ffn::MoeTopK {
                n_experts: 16,
                k: 4,
                ..
            }
        ));
        let ls = ArchSpec::parse_loop_schedule(ink_json).unwrap().unwrap();
        assert_eq!(
            ls,
            LoopSchedule {
                core_start: 1,
                core_end: 3,
                num_passes: 3,
                gate_rank: 8,
                is_varloop: true,
            }
        );

        // Nemotron-H with hybrid_override_pattern + relu2
        let nem_json = r#"{
            "model_type": "nemotron_h",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "hidden_act": "relu2",
            "hybrid_override_pattern": "M-*E",
            "ssm_state_size": 32
        }"#;
        let nem = ArchSpec::from_hf_config_json(nem_json).unwrap();
        assert!(matches!(
            nem.mixer_for_layer(0),
            Mixer::Mamba2 { d_state: 32, .. }
        ));
        assert_eq!(nem.mixer_for_layer(1), Mixer::Sdpa);
        assert_eq!(nem.mixer_for_layer(2), Mixer::Sdpa);
        assert_eq!(nem.ffn, Ffn::Relu2);

        // GLM-MoE-DSA -> LearnedSparse + MoeShared
        let dsa_json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "kv_lora_rank": 16,
            "index_head_dim": 32,
            "index_topk": 8,
            "n_routed_experts": 8,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sigmoid"
        }"#;
        let dsa = ArchSpec::from_hf_config_json(dsa_json).unwrap();
        assert_eq!(
            dsa.mixer,
            Mixer::LearnedSparse {
                indexer_dim: 32,
                top_k: 8
            }
        );
        assert_eq!(
            dsa.ffn,
            Ffn::MoeShared {
                n_routed: 8,
                n_shared: 1,
                k: 2,
                router: Router::SigmoidBias
            }
        );

        // LFM2 with layer_types
        let lfm_json = r#"{
            "model_type": "lfm2",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "conv_L_cache": 3,
            "layer_types": ["conv", "full_attention", "lightning", "rwkv"]
        }"#;
        let lfm = ArchSpec::from_hf_config_json(lfm_json).unwrap();
        assert_eq!(lfm.mixer_for_layer(0), Mixer::ShortConv { kernel: 3 });
        assert_eq!(lfm.mixer_for_layer(1), Mixer::Sdpa);
        assert_eq!(
            lfm.mixer_for_layer(2),
            Mixer::LightningAttn {
                decay: DecayKind::HeadWise
            }
        );
        assert_eq!(lfm.mixer_for_layer(3), Mixer::Rwkv { version: 7 });

        // Qwen3-VL MRope + Llama4 QK_NORM + Cohere2 LayerNorm
        let vl_json = r#"{
            "model_type": "qwen3_vl",
            "text_config": {
                "hidden_size": 64,
                "num_attention_heads": 4,
                "head_dim": 16,
                "rope_scaling": { "mrope_section": [2, 3, 3] }
            }
        }"#;
        let vl = ArchSpec::from_hf_config_json(vl_json).unwrap();
        assert_eq!(
            vl.position,
            Position::MRope {
                sections: [2, 3, 3]
            }
        );
        assert!(vl.flags.contains(Flags::QK_NORM));

        let l4_json = r#"{"model_type":"llama4","hidden_size":64,"num_attention_heads":4,"num_local_experts":4,"use_qk_norm":true}"#;
        let l4 = ArchSpec::from_hf_config_json(l4_json).unwrap();
        assert!(l4.flags.contains(Flags::QK_NORM));
        assert!(matches!(
            l4.ffn,
            Ffn::MoeShared {
                n_routed: 4,
                n_shared: 1,
                ..
            }
        ));

        let coh_json = r#"{"model_type":"cohere2","hidden_size":64,"num_attention_heads":4,"layer_norm_eps":1e-5}"#;
        let coh = ArchSpec::from_hf_config_json(coh_json).unwrap();
        assert_eq!(coh.norm, Norm::LayerNorm);

        // New v2.1.0 popular local model presets
        let fh1 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"falcon_h1","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(matches!(fh1.mixer, Mixer::Mamba2 { .. }));

        let g3n = ArchSpec::from_hf_config_json(
            r#"{"model_type":"gemma3n","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(matches!(g3n.mixer, Mixer::SlidingWindow { .. }));
        assert_eq!(g3n.norm_place, NormPlace::Sandwich);

        let g5 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"glm5","hidden_size":64,"num_attention_heads":4,"kv_lora_rank":32,"index_topk":8}"#,
        )
        .unwrap();
        assert!(matches!(g5.mixer, Mixer::LearnedSparse { top_k: 8, .. }));

        let mm1 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"minimax_m1","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(matches!(mm1.mixer, Mixer::LightningAttn { .. }));

        let rw7 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"rwkv7","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert_eq!(rw7.mixer, Mixer::Rwkv { version: 7 });

        let mbert = ArchSpec::from_hf_config_json(
            r#"{"model_type":"modernbert","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(mbert.flags.contains(Flags::BIDIRECTIONAL));
        assert_eq!(mbert.ffn, Ffn::GeGlu);
        assert!(matches!(mbert.position, Position::Rope { .. }));

        let qomni = ArchSpec::from_hf_config_json(
            r#"{"model_type":"qwen3_omni","hidden_size":64,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(matches!(qomni.mixer, Mixer::GatedDeltaNet { .. }));

        // Qwen4-35B-A3B & Qwen3.6-35B-A3B (GatedDeltaNet + MoeShared + MTP + ATTN_RESIDUAL)
        let qwen4 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"qwen4_moe","hidden_size":64,"num_attention_heads":4,"num_experts":64,"num_experts_per_tok":4,"n_shared_experts":1,"num_nextn_predict_layers":1,"num_hc_streams":4,"full_attention_interval":4}"#,
        )
        .unwrap();
        assert!(matches!(qwen4.mixer, Mixer::GatedDeltaNet { .. }));
        assert_eq!(qwen4.mixer_for_layer(3), Mixer::Sdpa);
        assert!(matches!(
            qwen4.ffn,
            Ffn::MoeShared {
                n_routed: 64,
                k: 4,
                ..
            }
        ));
        assert!(qwen4.flags.contains(Flags::MTP_HEADS));
        assert!(qwen4.flags.contains(Flags::ATTN_RESIDUAL));

        let qwen36 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"qwen3_6_moe","hidden_size":64,"num_attention_heads":4,"num_experts":128,"num_experts_per_tok":8,"n_shared_experts":1}"#,
        )
        .unwrap();
        assert!(matches!(qwen36.mixer, Mixer::GatedDeltaNet { .. }));
        assert!(matches!(qwen36.ffn, Ffn::MoeShared { n_routed: 128, .. }));

        // Jamba (attn_layer_period + offset)
        let jamba = ArchSpec::from_hf_config_json(
            r#"{"model_type":"jamba","hidden_size":64,"num_hidden_layers":8,"num_attention_heads":4,"attn_layer_period":4,"attn_layer_offset":2,"mamba_d_state":16}"#,
        )
        .unwrap();
        assert!(matches!(
            jamba.mixer_for_layer(0),
            Mixer::Mamba2 { d_state: 16, .. }
        ));
        assert_eq!(jamba.mixer_for_layer(2), Mixer::Sdpa);
        assert_eq!(jamba.mixer_for_layer(6), Mixer::Sdpa);

        // Bamba (attn_layer_indices)
        let bamba = ArchSpec::from_hf_config_json(
            r#"{"model_type":"bamba","hidden_size":64,"num_hidden_layers":6,"num_attention_heads":4,"attn_layer_indices":[1,4]}"#,
        )
        .unwrap();
        assert!(matches!(bamba.mixer_for_layer(0), Mixer::Mamba2 { .. }));
        assert_eq!(bamba.mixer_for_layer(1), Mixer::Sdpa);
        assert_eq!(bamba.mixer_for_layer(4), Mixer::Sdpa);

        // Zamba2 (layers_block_type)
        let zamba = ArchSpec::from_hf_config_json(
            r#"{"model_type":"zamba2","hidden_size":64,"num_attention_heads":4,"layers_block_type":["mamba","mamba","hybrid"]}"#,
        )
        .unwrap();
        assert!(matches!(zamba.mixer_for_layer(0), Mixer::Mamba2 { .. }));
        assert_eq!(zamba.mixer_for_layer(2), Mixer::Sdpa);

        // Nemotron-3 LatentMoE auto-detection
        let nem3 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"nemotron_3","hidden_size":64,"num_attention_heads":4,"num_experts":32,"num_experts_per_tok":4,"moe_latent_size":16}"#,
        )
        .unwrap();
        assert!(matches!(nem3.mixer, Mixer::Mamba2 { .. }));
        assert_eq!(
            nem3.ffn,
            Ffn::MoeLatent {
                n_experts: 32,
                k: 4,
                d_latent: 16
            }
        );

        // DeepSeek-V4 (MLA + ATTN_RESIDUAL + MTP)
        let ds4 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"deepseek_v4","hidden_size":64,"num_attention_heads":4,"kv_lora_rank":16,"num_nextn_predict_layers":1,"hyper_connection":true}"#,
        )
        .unwrap();
        assert!(matches!(ds4.mixer, Mixer::Mla { d_latent: 16, .. }));
        assert!(ds4.flags.contains(Flags::ATTN_RESIDUAL));
        assert!(ds4.flags.contains(Flags::MTP_HEADS));

        // MiMo-V2, Step3, AFMoE
        let mimo = ArchSpec::from_hf_config_json(
            r#"{"model_type":"mimo_v2","hidden_size":64,"num_attention_heads":4,"sliding_window":512,"sliding_window_pattern":4,"num_experts":16,"num_experts_per_tok":2}"#,
        )
        .unwrap();
        assert!(matches!(
            mimo.mixer_for_layer(0),
            Mixer::SlidingWindow { window: 512 }
        ));
        assert_eq!(mimo.mixer_for_layer(3), Mixer::Sdpa);
        assert!(matches!(mimo.ffn, Ffn::MoeShared { .. }));

        let step3 = ArchSpec::from_hf_config_json(
            r#"{"model_type":"step3_vl","text_config":{"hidden_size":64,"num_attention_heads":4,"num_experts":16,"num_experts_per_tok":2}}"#,
        )
        .unwrap();
        assert!(step3.flags.contains(Flags::QK_NORM));
        assert!(matches!(step3.ffn, Ffn::MoeShared { .. }));

        let afmoe = ArchSpec::from_hf_config_json(
            r#"{"model_type":"afmoe","hidden_size":64,"num_attention_heads":4,"num_experts":32,"num_experts_per_tok":4,"n_group":8,"topk_group":2}"#,
        )
        .unwrap();
        assert!(matches!(
            afmoe.ffn,
            Ffn::MoeShared {
                router: Router::GroupLimitedGreedy {
                    n_groups: 8,
                    topk_groups: 2
                },
                ..
            }
        ));
    }
}
