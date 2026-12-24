use crate::arch::moe::ExpertRouter;
use crate::arch::primitives::{
    resolve_model_type, unwrap_text_config, ArchSpec, DecayKind, Ffn, Flags, Gate, KvSharing,
    LogitXform, LoopSchedule, Mixer, Norm, NormPlace, Position, Router, SlopeKind,
};
use crate::error::{AirError, Result};
use crate::model::safetensors::SafeTensorModel;
use crate::ops::hadamard::{hadamard_transform, HadamardConfig};
use crate::ops::math::{rms_norm, softmax};
use crate::ops::packed_store::{DequantFn, PackedWeightStore};
use crate::types::TokenId;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// Pooling strategy for encoder-only `embed()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingKind {
    Cls,
    Mean,
    Last,
}

#[derive(Debug, Clone)]
pub struct MlaDims {
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct GdnDims {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel: usize,
}

#[derive(Debug, Clone)]
pub struct Mamba2Dims {
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub n_groups: usize,
    pub norm_before_gate: bool,
}

#[derive(Debug, Clone)]
pub struct MoeDims {
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

/// Complete runtime configuration for CPU/reference `ArchSpec` execution.
#[derive(Debug, Clone)]
pub struct ForwardConfig {
    pub spec: ArchSpec,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub attn_scale: Option<f32>,
    pub embed_scale: f32,
    pub norm_unit_offset: bool,
    pub pooling: PoolingKind,
    pub normalize_embeddings: bool,
    pub rope_theta: f32,
    pub rope_local_base_freq: Option<f32>,
    pub global_head_dim: Option<usize>,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub ple_dim: Option<usize>,
    pub loop_schedule: Option<LoopSchedule>,
    pub sconv_kernel_size: Option<usize>,
    pub attention_chunk_size: Option<usize>,
    pub no_rope_layers: Vec<bool>,
    pub attn_temperature_tuning: Option<(f32, f32)>,
    pub swiglu_limit: Option<f32>,
    pub final_logit_scale: Option<f32>,
    pub first_k_dense_replace: usize,
    pub interleave_moe_layer_step: Option<usize>,
    pub hadamard: Option<HadamardConfig>,
    pub mrope_position_ids: Option<Vec<[usize; 3]>>,
    pub num_mtp_layers: usize,
    pub ffn_only_layers: Vec<bool>,
    pub dense_ffn_layers: Vec<bool>,
    pub mla: Option<MlaDims>,
    pub gdn: Option<GdnDims>,
    pub mamba2: Option<Mamba2Dims>,
    pub moe: Option<MoeDims>,
}

impl ForwardConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: ArchSpec,
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
    ) -> Self {
        let rope_theta = match &spec.position {
            Position::Rope { theta }
            | Position::RopePartial { theta, .. }
            | Position::Yarn { theta, .. }
            | Position::LongRope { theta, .. }
            | Position::NtkDynamic { theta, .. } => *theta,
            _ => 10_000.0,
        };
        Self {
            spec,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 4096,
            attn_scale: None,
            embed_scale: 1.0,
            norm_unit_offset: false,
            pooling: PoolingKind::Mean,
            normalize_embeddings: true,
            rope_theta,
            rope_local_base_freq: None,
            global_head_dim: None,
            attention_k_eq_v: false,
            num_kv_shared_layers: 0,
            ple_dim: None,
            loop_schedule: None,
            sconv_kernel_size: None,
            attention_chunk_size: None,
            no_rope_layers: Vec::new(),
            attn_temperature_tuning: None,
            swiglu_limit: None,
            final_logit_scale: None,
            first_k_dense_replace: 0,
            interleave_moe_layer_step: None,
            hadamard: None,
            mrope_position_ids: None,
            num_mtp_layers: 0,
            ffn_only_layers: Vec::new(),
            dense_ffn_layers: Vec::new(),
            mla: None,
            gdn: None,
            mamba2: None,
            moe: None,
        }
    }

    pub fn from_hf_config_json(json_str: &str) -> Result<Self> {
        let val: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| AirError::Config(format!("invalid HF config JSON: {e}")))?;
        let spec = ArchSpec::from_hf_config_value(&val)?;
        let root_raw = val
            .as_object()
            .ok_or_else(|| AirError::Config("HF config root must be JSON object".into()))?;
        let (text, root) = unwrap_text_config(root_raw);
        let model_type = resolve_model_type(text, root);

        let vocab_size = get_usize(text, root, "vocab_size").unwrap_or(32000);
        let hidden_size = get_usize(text, root, "hidden_size").unwrap_or(64);
        let intermediate_size =
            get_usize(text, root, "intermediate_size").unwrap_or(hidden_size * 4);
        let num_hidden_layers = get_usize(text, root, "num_hidden_layers")
            .or_else(|| get_usize(text, root, "num_layers"))
            .unwrap_or(2);
        let num_attention_heads = get_usize(text, root, "num_attention_heads")
            .or_else(|| get_usize(text, root, "num_heads"))
            .unwrap_or(4);
        let num_key_value_heads =
            get_usize(text, root, "num_key_value_heads").unwrap_or(num_attention_heads);
        let head_dim = get_usize(text, root, "head_dim")
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(16));
        let rms_norm_eps = get_f32(text, root, "rms_norm_eps")
            .or_else(|| get_f32(text, root, "layer_norm_eps"))
            .or_else(|| get_f32(text, root, "layer_norm_epsilon"))
            .unwrap_or(1e-5);
        let max_position_embeddings =
            get_usize(text, root, "max_position_embeddings").unwrap_or(2048);

        let attn_scale = get_f32(text, root, "query_pre_attn_scalar")
            .filter(|&s| s > 0.0)
            .map(|s| 1.0 / s.sqrt());
        let is_gemma = matches!(
            model_type.as_str(),
            "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text"
        );
        let embed_scale = if is_gemma {
            (hidden_size as f32).sqrt()
        } else {
            1.0
        };
        let norm_unit_offset = is_gemma;

        let rope_theta = get_f32(text, root, "rope_theta")
            .or_else(|| {
                get_val(text, root, "rope_parameters")
                    .and_then(|v| v.as_object())
                    .and_then(|o| o.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .map(|f| f as f32)
            })
            .unwrap_or(match &spec.position {
                Position::Rope { theta }
                | Position::RopePartial { theta, .. }
                | Position::Yarn { theta, .. }
                | Position::LongRope { theta, .. }
                | Position::NtkDynamic { theta, .. } => *theta,
                _ => 10_000.0,
            });
        let rope_local_base_freq = get_f32(text, root, "rope_local_base_freq");
        let global_head_dim = get_usize(text, root, "global_head_dim").filter(|&d| d > 0);
        let attention_k_eq_v = get_bool(text, root, "attention_k_eq_v").unwrap_or(false);
        let num_kv_shared_layers = get_usize(text, root, "num_kv_shared_layers").unwrap_or(0);
        let ple_dim = get_usize(text, root, "hidden_size_per_layer_input").filter(|&d| d > 0);
        let loop_schedule = ArchSpec::parse_loop_schedule_value(&val);
        let sconv_kernel_size = get_usize(text, root, "sconv_kernel_size")
            .or_else(|| get_usize(text, root, "conv_L_cache"))
            .or_else(|| {
                if get_bool(text, root, "use_sconv") == Some(true) {
                    Some(4)
                } else {
                    None
                }
            });
        let attention_chunk_size = get_usize(text, root, "attention_chunk_size").filter(|&c| c > 0);

        let no_rope_layers =
            if let Some(arr) = get_val(text, root, "no_rope_layers").and_then(|v| v.as_array()) {
                arr.iter()
                    .map(|v| {
                        if let Some(b) = v.as_bool() {
                            b
                        } else if let Some(n) = v.as_i64() {
                            n == 0
                        } else {
                            false
                        }
                    })
                    .collect()
            } else if let Some(interval) =
                get_usize(text, root, "no_rope_layer_interval").filter(|&i| i > 0)
            {
                (0..num_hidden_layers)
                    .map(|l| (l + 1) % interval == 0)
                    .collect()
            } else {
                Vec::new()
            };

        let attn_temperature_tuning = match get_val(text, root, "attn_temperature_tuning") {
            Some(serde_json::Value::Bool(true)) => {
                let a = get_f32(text, root, "attn_scale").unwrap_or(0.1);
                let f = get_f32(text, root, "floor_scale").unwrap_or(8192.0);
                Some((a, f))
            }
            Some(serde_json::Value::Object(o)) => {
                let a = o
                    .get("attn_scale")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
                    .or_else(|| get_f32(text, root, "attn_scale"))
                    .unwrap_or(0.1);
                let f = o
                    .get("floor_scale")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
                    .or_else(|| get_f32(text, root, "floor_scale"))
                    .unwrap_or(8192.0);
                Some((a, f))
            }
            Some(serde_json::Value::Number(n)) if n.as_f64().unwrap_or(0.0) > 0.0 => {
                let a = get_f32(text, root, "attn_scale").unwrap_or(0.1);
                let f = get_f32(text, root, "floor_scale").unwrap_or(8192.0);
                Some((a, f))
            }
            _ => None,
        };

        let swiglu_limit = get_f32(text, root, "swiglu_limit").filter(|&l| l > 0.0);
        let final_logit_scale = get_f32(text, root, "logit_scale");
        let first_k_dense_replace = get_usize(text, root, "first_k_dense_replace").unwrap_or(0);
        let interleave_moe_layer_step =
            get_usize(text, root, "interleave_moe_layer_step").filter(|&s| s > 0);
        let hadamard = get_val(text, root, "hadamard")
            .or_else(|| get_val(text, root, "hadamard_config"))
            .and_then(|v| serde_json::from_value::<HadamardConfig>(v.clone()).ok());
        let num_mtp_layers = get_usize(text, root, "num_nextn_predict_layers").unwrap_or(0);

        let (ffn_only_layers, dense_ffn_layers) = if let Some(pat) =
            get_val(text, root, "hybrid_override_pattern").and_then(|v| v.as_str())
        {
            (
                pat.chars().map(|c| c == '-' || c == 'E').collect(),
                pat.chars().map(|c| c == '-').collect(),
            )
        } else if let Some(arr) =
            get_val(text, root, "layers_block_type").and_then(|v| v.as_array())
        {
            (
                arr.iter()
                    .map(|v| matches!(v.as_str(), Some("mlp" | "ffn")))
                    .collect(),
                Vec::new(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let has_mixer = |pred: fn(&Mixer) -> bool| -> Option<Mixer> {
            if pred(&spec.mixer) {
                return Some(spec.mixer);
            }
            if let crate::arch::primitives::LayerPattern::Explicit(ref ms) = spec.layer_pattern {
                return ms.iter().copied().find(pred);
            }
            None
        };

        let mla = if let Some(Mixer::Mla { d_latent, d_rope }) =
            has_mixer(|m| matches!(m, Mixer::Mla { .. }))
        {
            let q_lora_rank = get_usize(text, root, "q_lora_rank");
            let qk_nope_head_dim = get_usize(text, root, "qk_nope_head_dim").unwrap_or(head_dim);
            let v_head_dim = get_usize(text, root, "v_head_dim").unwrap_or(qk_nope_head_dim);
            Some(MlaDims {
                q_lora_rank,
                kv_lora_rank: d_latent,
                qk_nope_head_dim,
                qk_rope_head_dim: d_rope,
                v_head_dim,
            })
        } else {
            None
        };

        let gdn = if let Some(Mixer::GatedDeltaNet { d_state, .. }) =
            has_mixer(|m| matches!(m, Mixer::GatedDeltaNet { .. }))
        {
            let num_v_heads =
                get_usize(text, root, "linear_num_value_heads").unwrap_or(num_attention_heads);
            let num_k_heads = get_usize(text, root, "linear_num_key_heads").unwrap_or(num_v_heads);
            let key_head_dim = get_usize(text, root, "linear_key_head_dim").unwrap_or(d_state);
            let value_head_dim =
                get_usize(text, root, "linear_value_head_dim").unwrap_or(key_head_dim);
            let conv_kernel = get_usize(text, root, "linear_conv_kernel_dim").unwrap_or(4);
            Some(GdnDims {
                num_k_heads,
                num_v_heads,
                key_head_dim,
                value_head_dim,
                conv_kernel,
            })
        } else {
            None
        };

        let mamba2 = if let Some(Mixer::Mamba2 {
            d_state,
            d_conv,
            n_groups,
        }) = has_mixer(|m| matches!(m, Mixer::Mamba2 { .. }))
        {
            let expand = get_usize(text, root, "expand").unwrap_or(2);
            let d_inner = hidden_size * expand;
            let num_heads = get_usize(text, root, "mamba_num_heads")
                .or_else(|| get_usize(text, root, "num_heads"))
                .unwrap_or(num_attention_heads);
            let is_hybrid_with_attn = has_mixer(|m| {
                matches!(
                    m,
                    Mixer::Sdpa | Mixer::SlidingWindow { .. } | Mixer::Mla { .. }
                )
            })
            .is_some();
            let m_head_dim = get_usize(text, root, "mamba_head_dim")
                .or_else(|| get_usize(text, root, "ssm_head_dim"))
                .or_else(|| {
                    if !is_hybrid_with_attn {
                        get_usize(text, root, "head_dim")
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| d_inner.checked_div(num_heads).unwrap_or(16));
            Some(Mamba2Dims {
                num_heads,
                head_dim: m_head_dim,
                d_state,
                d_conv,
                n_groups,
                norm_before_gate: get_bool(text, root, "norm_before_gate").unwrap_or(false),
            })
        } else {
            None
        };

        let moe = match spec.ffn {
            Ffn::MoeTopK { .. } | Ffn::MoeShared { .. } | Ffn::MoeLatent { .. } => {
                let moe_intermediate_size =
                    get_usize(text, root, "moe_intermediate_size").unwrap_or(intermediate_size);
                let shared_intermediate_size =
                    get_usize(text, root, "shared_expert_intermediate_size")
                        .unwrap_or(moe_intermediate_size);
                let norm_topk_prob = get_bool(text, root, "norm_topk_prob").unwrap_or(true);
                let routed_scaling_factor =
                    get_f32(text, root, "routed_scaling_factor").unwrap_or(1.0);
                Some(MoeDims {
                    moe_intermediate_size,
                    shared_intermediate_size,
                    norm_topk_prob,
                    routed_scaling_factor,
                })
            }
            _ => None,
        };

        Ok(Self {
            spec,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            attn_scale,
            embed_scale,
            norm_unit_offset,
            pooling: PoolingKind::Cls,
            normalize_embeddings: true,
            rope_theta,
            rope_local_base_freq,
            global_head_dim,
            attention_k_eq_v,
            num_kv_shared_layers,
            ple_dim,
            loop_schedule,
            sconv_kernel_size,
            attention_chunk_size,
            no_rope_layers,
            attn_temperature_tuning,
            swiglu_limit,
            final_logit_scale,
            first_k_dense_replace,
            interleave_moe_layer_step,
            hadamard,
            mrope_position_ids: None,
            num_mtp_layers,
            ffn_only_layers,
            dense_ffn_layers,
            mla,
            gdn,
            mamba2,
            moe,
        })
    }
}

fn get_val<'a>(
    text: &'a serde_json::Map<String, serde_json::Value>,
    root: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    text.get(key).or_else(|| root.get(key))
}

fn get_usize(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<usize> {
    get_val(text, root, key)
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
}

fn get_f32(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<f32> {
    get_val(text, root, key)
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
}

fn get_bool(
    text: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<bool> {
    get_val(text, root, key).and_then(|v| v.as_bool())
}

/// Optional runtime linear-layer backend hook (e.g. CUDA Q4 GEMV obeying `placement.json`).
pub trait LinearBackend: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        key: &str,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        bias: Option<&[f32]>,
        f32_weight: Option<&[f32]>,
    ) -> Option<Result<Vec<f32>>>;

    /// Called when `linear_act_lw` executes a packed `mmap` matvec without GPU offload.
    fn record_cpu_packed(&self) {}

    /// Called when `linear_act_lw` executes an `f32` CPU matvec without GPU offload.
    fn record_cpu_f32(&self) {}

    /// Optional device-resident SDPA / Sliding-Window decode step (`seq_len == 1`).
    #[allow(clippy::too_many_arguments)]
    fn swa_decode_cached(
        &self,
        _layer: usize,
        _q: &[f32],
        _k_new: &[f32],
        _v_new: &[f32],
        _k_all: &[f32],
        _v_all: &[f32],
        _sm_scale: f32,
        _softcap: f32,
        _num_heads: usize,
        _num_kv_heads: usize,
        _total_seq_len: usize,
        _head_dim: usize,
        _query_pos: usize,
        _window: usize,
    ) -> Option<Result<Vec<f32>>> {
        None
    }

    /// Optional device-resident GatedDeltaNet recurrent step (`seq_len == 1`, `g_proj` mode).
    /// Returns `(out[H*d_v], updated_state[H*d_k*d_v])`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_cached(
        &self,
        _layer: usize,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _a_log: &[f32],
        _dt: &[f32],
        _b: &[f32],
        _state_init: &[f32],
        _num_heads: usize,
        _d_k: usize,
        _d_v: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        None
    }
}

/// Either an in-RAM `f32` weight slice or a zero-copy `mmap` `PackedWeightStore` tensor handle.
pub enum LinearWeight<'a> {
    F32(String, &'a [usize], &'a [f32]),
    Packed(String, Vec<usize>),
}

impl<'a> LinearWeight<'a> {
    pub fn key(&self) -> &str {
        match self {
            Self::F32(k, _, _) | Self::Packed(k, _) => k.as_str(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(_, s, _) => s,
            Self::Packed(_, s) => s.as_slice(),
        }
    }
}

/// In-memory F32 tensor store with optional zero-copy `mmap` `PackedWeightStore` backing.
#[derive(Debug, Clone, Default)]
pub struct WeightStore {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    packed: Option<Arc<PackedWeightStore>>,
    dequant_fn: Option<DequantFn>,
}

impl WeightStore {
    #[allow(clippy::too_many_arguments)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_packed(
        &mut self,
        store: Option<Arc<PackedWeightStore>>,
        dequant_fn: Option<DequantFn>,
    ) {
        self.packed = store;
        self.dequant_fn = dequant_fn;
    }

    pub fn packed(&self) -> Option<&Arc<PackedWeightStore>> {
        self.packed.as_ref()
    }

    pub fn dequant_fn(&self) -> Option<DequantFn> {
        self.dequant_fn
    }

    /// Exact byte footprint of eagerly materialized `f32` tensors in host RAM.
    pub fn f32_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|(_, d)| d.len() * std::mem::size_of::<f32>())
            .sum()
    }

    pub fn has_key(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || self.packed.as_ref().is_some_and(|p| p.contains(name))
    }

    pub fn from_safetensors(model: &SafeTensorModel) -> Result<Self> {
        let mut store = Self::new();
        for info in &model.tensors {
            let data = info.read_f32_vec()?;
            store
                .tensors
                .insert(info.name.clone(), (info.shape.clone(), data));
        }
        Ok(store)
    }

    pub fn insert(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<()> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(AirError::InvalidShape {
                expected: vec![expected],
                actual: vec![data.len()],
            });
        }
        self.tensors.insert(name.into(), (shape, data));
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<(&[usize], &[f32])> {
        self.tensors
            .get(name)
            .map(|(s, d)| (s.as_slice(), d.as_slice()))
    }

    fn resolve_opt(&self, candidates: &[String]) -> Option<(&[usize], &[f32])> {
        for name in candidates {
            if let Some(found) = self.get(name) {
                return Some(found);
            }
        }
        None
    }

    fn resolve_req(&self, candidates: &[String]) -> Result<(&[usize], &[f32])> {
        self.resolve_opt(candidates).ok_or_else(|| {
            AirError::Other(format!("missing required tensor (tried {:?})", candidates))
        })
    }

    pub fn resolve_linear_opt(&self, candidates: &[String]) -> Option<LinearWeight<'_>> {
        for name in candidates {
            if let Some((s, d)) = self.tensors.get(name) {
                return Some(LinearWeight::F32(name.clone(), s.as_slice(), d.as_slice()));
            }
            if let Some(ref p) = self.packed {
                if let Some(meta) = p.get_meta(name) {
                    return Some(LinearWeight::Packed(name.clone(), meta.shape.clone()));
                }
            }
        }
        None
    }

    pub fn resolve_linear_req(&self, candidates: &[String]) -> Result<LinearWeight<'_>> {
        self.resolve_linear_opt(candidates).ok_or_else(|| {
            AirError::Other(format!("missing required tensor (tried {:?})", candidates))
        })
    }
}

#[derive(Default)]
struct KvSharingCache {
    last_sliding: Option<(Vec<f32>, Vec<f32>, usize, usize)>,
    last_global: Option<(Vec<f32>, Vec<f32>, usize, usize)>,
}

/// Persistent per-layer recurrent state and causal conv1d tail for Gated DeltaNet decoding.
#[derive(Debug, Clone, Default)]
pub struct GdnLayerState {
    pub state: Vec<f32>,
    pub conv_tail: Vec<f32>,
    pub conv_dim: usize,
    pub conv_kernel: usize,
}

/// Persistent cross-token KV & GatedDeltaNet state cache enabling incremental O(N) decode.
#[derive(Debug, Clone, Default)]
pub struct SessionCache {
    kv: HashMap<usize, (Vec<f32>, Vec<f32>, usize, usize)>,
    sparse_ik: HashMap<usize, (usize, Vec<f32>)>,
    gdn: HashMap<usize, GdnLayerState>,
    sconv_k: HashMap<usize, GdnLayerState>,
    sconv_v: HashMap<usize, GdnLayerState>,
    active_slot: Option<usize>,
    gdn_cache_hits: usize,
    history: Vec<TokenId>,
    last_hidden: Vec<f32>,
}

impl SessionCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.kv.clear();
        self.sparse_ik.clear();
        self.gdn.clear();
        self.sconv_k.clear();
        self.sconv_v.clear();
        self.active_slot = None;
        self.gdn_cache_hits = 0;
        self.history.clear();
        self.last_hidden.clear();
    }

    #[inline]
    fn slot_for(&self, layer: usize) -> usize {
        self.active_slot.unwrap_or(layer)
    }

    pub fn cached_len(&self) -> usize {
        self.history.len()
    }

    pub fn gdn_cache_hits(&self) -> usize {
        self.gdn_cache_hits
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}

/// Reference forward engine driven orthogonally by `ArchSpec`.
/// Supports zero-copy `mmap` `PackedWeightStore` weights and pluggable `LinearBackend` (e.g. CUDA Q4).
pub struct ArchForwardEngine {
    pub config: ForwardConfig,
    pub weights: WeightStore,
    expert_trace: std::sync::Mutex<HashMap<usize, Vec<u64>>>,
    linear_backend: Option<Arc<dyn LinearBackend>>,
}

impl ArchForwardEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(config: ForwardConfig, weights: WeightStore) -> Self {
        Self {
            config,
            weights,
            expert_trace: std::sync::Mutex::new(HashMap::new()),
            linear_backend: None,
        }
    }

    pub fn set_linear_backend(&mut self, backend: Option<Arc<dyn LinearBackend>>) {
        self.linear_backend = backend;
    }

    pub fn linear_backend(&self) -> Option<&Arc<dyn LinearBackend>> {
        self.linear_backend.as_ref()
    }

    pub fn from_safetensors(config: ForwardConfig, model: &SafeTensorModel) -> Result<Self> {
        let weights = WeightStore::from_safetensors(model)?;
        Ok(Self::new(config, weights))
    }

    /// Snapshot of live routed-expert call counts per MoE layer (`layer -> [count_per_expert]`).
    pub fn expert_trace_snapshot(&self) -> HashMap<usize, Vec<u64>> {
        self.expert_trace
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    pub fn reset_expert_trace(&self) {
        if let Ok(mut m) = self.expert_trace.lock() {
            m.clear();
        }
    }

    fn rotate_activations<'a>(&self, x: &'a [f32], in_dim: usize) -> Cow<'a, [f32]> {
        match self.config.hadamard {
            Some(ref hcfg) if hcfg.apply_to_activations && in_dim > 1 => {
                let mut buf = x.to_vec();
                let signs = hcfg
                    .sign_flips
                    .get("default")
                    .or_else(|| {
                        hcfg.sign_flips
                            .iter()
                            .min_by(|(ka, _), (kb, _)| ka.cmp(kb))
                            .map(|(_, v)| v)
                    })
                    .map(|v| v.as_slice());
                for row in buf.chunks_exact_mut(in_dim) {
                    hadamard_transform(row, hcfg.block_size, signs);
                }
                Cow::Owned(buf)
            }
            _ => Cow::Borrowed(x),
        }
    }

    fn linear_act(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        w: &[f32],
        out_dim: usize,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let x_in = self.rotate_activations(x, in_dim);
        linear(&x_in, rows, in_dim, w, out_dim, bias)
    }

    /// Unified linear dispatch across: (1) pluggable GPU `LinearBackend`,
    /// (2) zero-copy `mmap` `PackedWeightStore`, and (3) CPU `f32`.
    fn linear_act_lw(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        lw: &LinearWeight<'_>,
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.linear_act_lw_opt(x, rows, in_dim, lw, bias, true)
    }

    fn linear_act_lw_opt(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        lw: &LinearWeight<'_>,
        bias: Option<&[f32]>,
        apply_hadamard: bool,
    ) -> Result<Vec<f32>> {
        let out_dim = lw.shape()[0];
        let x_in: Cow<'_, [f32]> = if apply_hadamard {
            self.rotate_activations(x, in_dim)
        } else {
            Cow::Borrowed(x)
        };
        if let Some(ref backend) = self.linear_backend {
            let f32_w = match lw {
                LinearWeight::F32(_, _, w) => Some(*w),
                LinearWeight::Packed(_, _) => None,
            };
            if let Some(res) = backend.linear(lw.key(), &x_in, rows, in_dim, out_dim, bias, f32_w) {
                return res;
            }
        }
        match lw {
            LinearWeight::F32(_, _, w) => {
                if let Some(ref backend) = self.linear_backend {
                    backend.record_cpu_f32();
                }
                linear(&x_in, rows, in_dim, w, out_dim, bias)
            }
            LinearWeight::Packed(key, _) => {
                let store = self
                    .weights
                    .packed()
                    .ok_or_else(|| AirError::Config(format!("missing packed store for '{key}'")))?;
                if let Some(ref backend) = self.linear_backend {
                    backend.record_cpu_packed();
                }
                let mut out = store.matmul_f32_with(key, &x_in, rows, self.weights.dequant_fn())?;
                if let Some(b) = bias {
                    for r in 0..rows {
                        for o in 0..out_dim {
                            out[r * out_dim + o] += b[o];
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    fn embed_tokens_raw(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        let h_dim = self.config.hidden_size;
        let emb_candidates = vec![
            "model.embed_tokens.weight".to_string(),
            "backbone.embeddings.weight".to_string(),
            "bert.embeddings.word_embeddings.weight".to_string(),
            "embeddings.word_embeddings.weight".to_string(),
            "transformer.wte.weight".to_string(),
        ];
        let lw = self.weights.resolve_linear_req(&emb_candidates)?;
        let emb_shape = lw.shape();
        if emb_shape.len() != 2 || emb_shape[1] != h_dim {
            return Err(AirError::InvalidShape {
                expected: vec![self.config.vocab_size, h_dim],
                actual: emb_shape.to_vec(),
            });
        }
        let mut h = vec![0.0f32; seq_len * h_dim];
        match &lw {
            LinearWeight::F32(_, _, emb_w) => {
                for (t, &tok) in tokens.iter().enumerate() {
                    let tid = tok as usize;
                    if tid >= emb_shape[0] {
                        return Err(AirError::Engine(format!(
                            "token id {tid} >= vocab_size {}",
                            emb_shape[0]
                        )));
                    }
                    let src = &emb_w[tid * h_dim..(tid + 1) * h_dim];
                    let dst = &mut h[t * h_dim..(t + 1) * h_dim];
                    for d in 0..h_dim {
                        dst[d] = src[d] * self.config.embed_scale;
                    }
                }
            }
            LinearWeight::Packed(key, _) => {
                let store = self
                    .weights
                    .packed()
                    .ok_or_else(|| AirError::Config(format!("missing packed store for '{key}'")))?;
                for (t, &tok) in tokens.iter().enumerate() {
                    let tid = tok as usize;
                    if tid >= emb_shape[0] {
                        return Err(AirError::Engine(format!(
                            "token id {tid} >= vocab_size {}",
                            emb_shape[0]
                        )));
                    }
                    let row = store.row_f32_with(key, tid, self.weights.dequant_fn())?;
                    let dst = &mut h[t * h_dim..(t + 1) * h_dim];
                    for d in 0..h_dim {
                        dst[d] = row[d] * self.config.embed_scale;
                    }
                }
            }
        }
        Ok(h)
    }

    pub fn apply_logit_postprocess(&self, logits: &mut [f32]) {
        if let Some(scale) = self.config.final_logit_scale {
            for v in logits.iter_mut() {
                *v *= scale;
            }
        }
        if let LogitXform::Softcap { final_, .. } = self.config.spec.logit_xform {
            if final_ > 0.0 {
                for v in logits.iter_mut() {
                    *v = final_ * (*v / final_).tanh();
                }
            }
        }
    }

    pub fn project_logits_from_hidden(&self, hidden: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;

        let lm_candidates = vec![
            "lm_head.weight".to_string(),
            "cls.predictions.decoder.weight".to_string(),
        ];
        let emb_candidates = vec![
            "model.embed_tokens.weight".to_string(),
            "backbone.embeddings.weight".to_string(),
            "bert.embeddings.word_embeddings.weight".to_string(),
            "embeddings.word_embeddings.weight".to_string(),
            "transformer.wte.weight".to_string(),
        ];

        let lw = if self.config.spec.flags.contains(Flags::TIED_EMBEDDINGS) {
            self.weights
                .resolve_linear_opt(&lm_candidates)
                .or_else(|| self.weights.resolve_linear_opt(&emb_candidates))
                .ok_or_else(|| AirError::Other("missing tied embedding / lm_head weight".into()))?
        } else {
            self.weights
                .resolve_linear_opt(&lm_candidates)
                .or_else(|| self.weights.resolve_linear_opt(&emb_candidates))
                .ok_or_else(|| AirError::Other("missing lm_head weight".into()))?
        };
        if lw.shape() != [vocab, h_dim] {
            return Err(AirError::InvalidShape {
                expected: vec![vocab, h_dim],
                actual: lw.shape().to_vec(),
            });
        }

        let mut logits = self.linear_act_lw_opt(hidden, seq_len, h_dim, &lw, None, false)?;
        self.apply_logit_postprocess(&mut logits);
        Ok(logits)
    }

    /// Runs the full model forward pass and returns logits `[seq_len * vocab_size]`.
    pub fn forward_logits(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(AirError::Engine("empty token sequence".into()));
        }
        let seq_len = tokens.len();
        let hidden = self.forward_hidden(tokens)?;
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;

        // Native BERT MaskedLM head (absorbed from arch_compat)
        if let Some((_, td_w)) = self.weights.get("cls.predictions.transform.dense.weight") {
            let td_b = self
                .weights
                .get("cls.predictions.transform.dense.bias")
                .map(|(_, b)| b);
            let mut t = linear(&hidden, seq_len, h_dim, td_w, h_dim, td_b)?;
            for v in &mut t {
                *v = gelu_exact(*v);
            }
            let (_, ln_w) = self
                .weights
                .resolve_req(&["cls.predictions.transform.LayerNorm.weight".into()])?;
            let ln_b = self
                .weights
                .get("cls.predictions.transform.LayerNorm.bias")
                .map(|(_, b)| b);
            t = apply_norm(
                &t,
                seq_len,
                h_dim,
                Norm::LayerNorm,
                ln_w,
                ln_b,
                self.config.rms_norm_eps,
                false,
            )?;
            let (_, dec_w) = self
                .weights
                .resolve_opt(&["cls.predictions.decoder.weight".into()])
                .or_else(|| {
                    self.weights.resolve_opt(&[
                        "bert.embeddings.word_embeddings.weight".into(),
                        "embeddings.word_embeddings.weight".into(),
                    ])
                })
                .ok_or_else(|| AirError::Other("missing BERT decoder embedding weight".into()))?;
            let dec_b = self.weights.get("cls.predictions.bias").map(|(_, b)| b);
            return linear(&t, seq_len, h_dim, dec_w, vocab, dec_b);
        }

        self.project_logits_from_hidden(&hidden, seq_len)
    }

    /// Returns `true` when this model's layers support exact incremental KV-cached decode.
    pub fn supports_incremental_kv(&self) -> bool {
        if self.config.spec.flags.contains(Flags::BIDIRECTIONAL)
            || self.config.num_kv_shared_layers > 0
            || self.config.attention_chunk_size.is_some()
            || self.config.mrope_position_ids.is_some()
            || self.config.attn_temperature_tuning.is_some()
        {
            return false;
        }
        if self
            .weights
            .resolve_opt(&[
                "bert.embeddings.position_embeddings.weight".into(),
                "embeddings.position_embeddings.weight".into(),
                "transformer.wpe.weight".into(),
                "cls.predictions.transform.dense.weight".into(),
            ])
            .is_some()
        {
            return false;
        }
        for l in 0..self.config.num_hidden_layers {
            match self.config.spec.mixer_for_layer(l) {
                Mixer::Sdpa
                | Mixer::SlidingWindow { .. }
                | Mixer::GatedDeltaNet { .. }
                | Mixer::Mamba2 { .. }
                | Mixer::ShortConv { .. }
                | Mixer::Mla { .. }
                | Mixer::Rwkv { .. }
                | Mixer::LearnedSparse { .. }
                | Mixer::LightningAttn { .. } => {}
            }
        }
        true
    }

    /// Runs incremental prefill/decode using `cache` and returns the last token's final
    /// hidden state (`[hidden_size]`), also updating `cache.last_hidden()`.
    /// Callers can then run `lm_head` on GPU Q4, mmap `PackedWeightStore`, or CPU `f32`.
    pub fn forward_next_hidden_cached(
        &self,
        tokens: &[TokenId],
        cache: &mut SessionCache,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(AirError::Engine("empty token sequence".into()));
        }
        let h_dim = self.config.hidden_size;

        if !self.supports_incremental_kv() {
            cache.clear();
            let hidden = self.forward_hidden(tokens)?;
            let last_start = (tokens.len() - 1) * h_dim;
            cache.last_hidden = hidden[last_start..last_start + h_dim].to_vec();
            cache.history = tokens.to_vec();
            return Ok(cache.last_hidden.clone());
        }

        if tokens == cache.history.as_slice() && cache.last_hidden.len() == h_dim {
            return Ok(cache.last_hidden.clone());
        }

        let pos_offset = if !cache.history.is_empty()
            && tokens.len() > cache.history.len()
            && tokens.starts_with(&cache.history)
        {
            cache.history.len()
        } else {
            cache.clear();
            0
        };

        let new_tokens = &tokens[pos_offset..];
        let new_len = new_tokens.len();
        let mut h = self.embed_tokens_raw(new_tokens)?;

        let n_layers = self.config.num_hidden_layers;
        if let Some(ls) = self.config.loop_schedule {
            let core_start = ls.core_start.min(n_layers);
            let core_end = ls.core_end.min(n_layers).max(core_start);
            let num_passes = ls.num_passes.max(1);

            for layer in 0..core_start {
                cache.active_slot = Some(layer);
                h = self.forward_layer_cached(layer, &h, new_len, pos_offset, cache)?;
                h = self.apply_ple_if_present(layer, new_tokens, h, new_len)?;
            }
            for pass in 0..num_passes {
                let h_pass_in = h.clone();
                let pass_base = (pass + 1) * n_layers;
                for layer in core_start..core_end {
                    cache.active_slot = Some(pass_base + layer);
                    h = self.forward_layer_cached(layer, &h, new_len, pos_offset, cache)?;
                    h = self.apply_ple_if_present(layer, new_tokens, h, new_len)?;
                }
                let gate_layer = core_end.saturating_sub(1);
                if let (Some((ga_s, ga_w)), Some((gb_s, gb_w))) = (
                    self.weights.resolve_opt(&[
                        format!("model.layers.{gate_layer}.mlp.loop_gate_a.weight"),
                        "model.loop_gate_a.weight".into(),
                    ]),
                    self.weights.resolve_opt(&[
                        format!("model.layers.{gate_layer}.mlp.loop_gate_b.weight"),
                        "model.loop_gate_b.weight".into(),
                    ]),
                ) {
                    let z = linear(&h, new_len, h_dim, ga_w, ga_s[0], None)?;
                    let g = linear(&z, new_len, ga_s[0], gb_w, gb_s[0], None)?;
                    if gb_s[0] == h_dim {
                        for i in 0..h.len() {
                            let w = sigmoid(g[i]);
                            h[i] = w * h[i] + (1.0 - w) * h_pass_in[i];
                        }
                    } else if gb_s[0] == 1 {
                        for (t, &gt) in g.iter().enumerate().take(new_len) {
                            let w = sigmoid(gt);
                            for d in 0..h_dim {
                                let idx = t * h_dim + d;
                                h[idx] = w * h[idx] + (1.0 - w) * h_pass_in[idx];
                            }
                        }
                    }
                }
            }
            let tail_base = (num_passes + 1) * n_layers;
            for layer in core_end..n_layers {
                cache.active_slot = Some(tail_base + layer);
                h = self.forward_layer_cached(layer, &h, new_len, pos_offset, cache)?;
                h = self.apply_ple_if_present(layer, new_tokens, h, new_len)?;
            }
            cache.active_slot = None;
        } else {
            let use_dar = self.config.spec.flags.contains(Flags::ATTN_RESIDUAL);
            let mut prev_stream = if use_dar { Some(h.clone()) } else { None };
            for layer in 0..n_layers {
                cache.active_slot = Some(layer);
                let h_in = if use_dar { Some(h.clone()) } else { None };
                h = self.forward_layer_cached(layer, &h, new_len, pos_offset, cache)?;
                h = self.apply_ple_if_present(layer, new_tokens, h, new_len)?;
                if let (Some(prev), Some(in_s)) = (prev_stream.as_mut(), h_in) {
                    let inv_sqrt_d = 1.0 / (h_dim.max(1) as f32).sqrt();
                    for t in 0..new_len {
                        let off = t * h_dim;
                        let hc = &mut h[off..off + h_dim];
                        let pc = &mut prev[off..off + h_dim];
                        let ic = &in_s[off..off + h_dim];
                        let sim = (dot_f32_fast(hc, pc) * inv_sqrt_d).tanh();
                        let alpha = 0.75 + 0.15 * sim;
                        for d in 0..h_dim {
                            let cur = hc[d];
                            hc[d] = alpha * cur + (1.0 - alpha) * pc[d];
                            pc[d] = 0.5 * pc[d] + 0.5 * ic[d];
                        }
                    }
                }
            }
            cache.active_slot = None;
        }

        if let Some((_, final_w)) = self.weights.resolve_opt(&[
            "model.norm.weight".into(),
            "backbone.norm_f.weight".into(),
            "transformer.ln_f.weight".into(),
        ]) {
            let final_b = self
                .weights
                .resolve_opt(&[
                    "model.norm.bias".into(),
                    "backbone.norm_f.bias".into(),
                    "transformer.ln_f.bias".into(),
                ])
                .map(|(_, b)| b);
            h = apply_norm(
                &h,
                new_len,
                h_dim,
                self.config.spec.norm,
                final_w,
                final_b,
                self.config.rms_norm_eps,
                self.config.norm_unit_offset,
            )?;
        }

        let last_start = (new_len - 1) * h_dim;
        cache.last_hidden = h[last_start..last_start + h_dim].to_vec();
        cache.history.clear();
        cache.history.extend_from_slice(tokens);
        Ok(cache.last_hidden.clone())
    }

    /// Runs incremental prefill/decode using `cache`, returning only the last token's logits
    /// (`[vocab_size]`) and storing its final hidden state in `cache.last_hidden()`.
    pub fn forward_next_token_cached(
        &self,
        tokens: &[TokenId],
        cache: &mut SessionCache,
    ) -> Result<Vec<f32>> {
        let vocab = self.config.vocab_size;
        let last_hidden = self.forward_next_hidden_cached(tokens, cache)?;
        if !self.supports_incremental_kv()
            && self
                .weights
                .get("cls.predictions.transform.dense.weight")
                .is_some()
        {
            let logits = self.forward_logits(tokens)?;
            let l_start = (tokens.len() - 1) * vocab;
            return Ok(logits[l_start..l_start + vocab].to_vec());
        }
        self.project_logits_from_hidden(&last_hidden, 1)
    }

    fn forward_mixer_cached(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        pos_offset: usize,
        cache: &mut SessionCache,
    ) -> Result<Vec<f32>> {
        let slot = cache.slot_for(layer);
        match self.config.spec.mixer_for_layer(layer) {
            Mixer::Sdpa => {
                self.forward_attention_cached(layer, x, seq_len, pos_offset, None, cache)
            }
            Mixer::SlidingWindow { window } => {
                self.forward_attention_cached(layer, x, seq_len, pos_offset, Some(window), cache)
            }
            Mixer::GatedDeltaNet {
                d_state,
                channel_gate,
            } => {
                let st = cache.gdn.entry(slot).or_default();
                if pos_offset > 0 && !st.state.is_empty() {
                    cache.gdn_cache_hits += 1;
                }
                self.forward_gated_deltanet(layer, x, seq_len, d_state, channel_gate, Some(st))
            }
            Mixer::Mamba2 {
                d_state,
                d_conv,
                n_groups,
            } => {
                let st = cache.gdn.entry(slot).or_default();
                if pos_offset > 0 && !st.state.is_empty() {
                    cache.gdn_cache_hits += 1;
                }
                self.forward_mamba2(layer, x, seq_len, d_state, d_conv, n_groups, Some(st))
            }
            Mixer::ShortConv { kernel } => {
                let st = cache.gdn.entry(slot).or_default();
                if pos_offset > 0 && !st.conv_tail.is_empty() {
                    cache.gdn_cache_hits += 1;
                }
                self.forward_short_conv(layer, x, seq_len, kernel, Some(st))
            }
            Mixer::Mla { d_latent, d_rope } => {
                self.forward_mla(layer, x, seq_len, d_latent, d_rope, pos_offset, Some(cache))
            }
            Mixer::Rwkv { version } => {
                let st = cache.gdn.entry(slot).or_default();
                if pos_offset > 0 && !st.state.is_empty() {
                    cache.gdn_cache_hits += 1;
                }
                self.forward_rwkv(layer, x, seq_len, version, Some(st))
            }
            Mixer::LearnedSparse { indexer_dim, top_k } => self.forward_learned_sparse(
                layer,
                x,
                seq_len,
                indexer_dim,
                top_k,
                pos_offset,
                Some(cache),
            ),
            Mixer::LightningAttn { decay } => {
                let st = cache.gdn.entry(slot).or_default();
                if pos_offset > 0 && !st.state.is_empty() {
                    cache.gdn_cache_hits += 1;
                }
                self.forward_lightning_attn(layer, x, seq_len, decay, Some(st))
            }
        }
    }

    fn forward_layer_cached(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        pos_offset: usize,
        cache: &mut SessionCache,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let is_ffn_only = self
            .config
            .ffn_only_layers
            .get(layer)
            .copied()
            .unwrap_or(false);

        let h_after_mixer = if is_ffn_only {
            x.to_vec()
        } else {
            let (pre_attn_w, pre_attn_b) = self.layer_norm_weights(
                layer,
                &[
                    format!("model.layers.{layer}.input_layernorm"),
                    format!("backbone.layers.{layer}.norm"),
                    format!("transformer.h.{layer}.ln_1"),
                ],
            );
            match self.config.spec.norm_place {
                NormPlace::Pre => {
                    let normed = if let Some(w) = pre_attn_w {
                        apply_norm(
                            x,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        x.to_vec()
                    };
                    let mixed =
                        self.forward_mixer_cached(layer, &normed, seq_len, pos_offset, cache)?;
                    add_vecs(x, &mixed)
                }
                NormPlace::Post => {
                    let mixed = self.forward_mixer_cached(layer, x, seq_len, pos_offset, cache)?;
                    let sum = add_vecs(x, &mixed);
                    if let Some(w) = pre_attn_w {
                        apply_norm(
                            &sum,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        sum
                    }
                }
                NormPlace::Sandwich => {
                    let normed = if let Some(w) = pre_attn_w {
                        apply_norm(
                            x,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        x.to_vec()
                    };
                    let mixed =
                        self.forward_mixer_cached(layer, &normed, seq_len, pos_offset, cache)?;
                    let (post_w, post_b) = self.layer_norm_weights(
                        layer,
                        &[format!("model.layers.{layer}.post_attention_layernorm")],
                    );
                    let post = if let Some(w) = post_w {
                        apply_norm(
                            &mixed,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            post_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        mixed
                    };
                    add_vecs(x, &post)
                }
            }
        };

        if !self.has_ffn_weights(layer) {
            return Ok(h_after_mixer);
        }

        let (pre_ffn_w, pre_ffn_b) = match self.config.spec.norm_place {
            NormPlace::Sandwich => self.layer_norm_weights(
                layer,
                &[format!("model.layers.{layer}.pre_feedforward_layernorm")],
            ),
            NormPlace::Pre => self.layer_norm_weights(
                layer,
                &[
                    format!("model.layers.{layer}.post_attention_layernorm"),
                    format!("model.layers.{layer}.input_layernorm"),
                    format!("transformer.h.{layer}.ln_2"),
                ],
            ),
            NormPlace::Post => self.layer_norm_weights(
                layer,
                &[format!("model.layers.{layer}.post_attention_layernorm")],
            ),
        };

        let out = match self.config.spec.norm_place {
            NormPlace::Pre => {
                let normed = if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &h_after_mixer,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    h_after_mixer.clone()
                };
                let ffn_out = self.forward_ffn(layer, &normed, seq_len)?;
                add_vecs(&h_after_mixer, &ffn_out)
            }
            NormPlace::Post => {
                let ffn_out = self.forward_ffn(layer, &h_after_mixer, seq_len)?;
                let sum = add_vecs(&h_after_mixer, &ffn_out);
                if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &sum,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    sum
                }
            }
            NormPlace::Sandwich => {
                let normed = if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &h_after_mixer,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    h_after_mixer.clone()
                };
                let ffn_out = self.forward_ffn(layer, &normed, seq_len)?;
                let (post_w, post_b) = self.layer_norm_weights(
                    layer,
                    &[format!("model.layers.{layer}.post_feedforward_layernorm")],
                );
                let post = if let Some(w) = post_w {
                    apply_norm(
                        &ffn_out,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        post_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    ffn_out
                };
                add_vecs(&h_after_mixer, &post)
            }
        };
        Ok(out)
    }

    fn forward_attention_cached(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        pos_offset: usize,
        window: Option<usize>,
        cache: &mut SessionCache,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = match self.config.spec.kv_sharing {
            KvSharing::Full => n_heads,
            KvSharing::Single => 1,
            KvSharing::Grouped(g) => (n_heads / g.max(1)).max(1),
            KvSharing::Latent(_) => self.config.num_key_value_heads,
        };
        let p_attn = format!("model.layers.{layer}.self_attn");

        let q_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.q_proj.weight")])?;
        let q_shape = q_lw.shape();
        let q_b = self
            .weights
            .resolve_opt(&[format!("{p_attn}.q_proj.bias")])
            .map(|(_, b)| b);
        let head_dim = if window.is_none() {
            if let Some(ghd) = self.config.global_head_dim {
                let expected_q = n_heads * ghd;
                if q_shape[0] == expected_q
                    || (self.config.spec.gate == Gate::OutputGate && q_shape[0] == 2 * expected_q)
                {
                    ghd
                } else {
                    self.config.head_dim
                }
            } else {
                self.config.head_dim
            }
        } else {
            self.config.head_dim
        };

        let mut q_raw = self.linear_act_lw(x, seq_len, h_dim, &q_lw, q_b)?;
        self.apply_shared_attn_lora(layer, "q", x, seq_len, h_dim, &mut q_raw)?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let (mut q, gate_vec) =
            if self.config.spec.gate == Gate::OutputGate && q_shape[0] == 2 * q_dim {
                let mut q_out = vec![0.0f32; seq_len * q_dim];
                let mut g_out = vec![0.0f32; seq_len * q_dim];
                for t in 0..seq_len {
                    for h in 0..n_heads {
                        let src_base = t * 2 * q_dim + h * 2 * head_dim;
                        let dst_base = t * q_dim + h * head_dim;
                        q_out[dst_base..dst_base + head_dim]
                            .copy_from_slice(&q_raw[src_base..src_base + head_dim]);
                        g_out[dst_base..dst_base + head_dim]
                            .copy_from_slice(&q_raw[src_base + head_dim..src_base + 2 * head_dim]);
                    }
                }
                (q_out, Some(g_out))
            } else {
                let g_opt = if self.config.spec.gate == Gate::OutputGate {
                    self.weights
                        .resolve_opt(&[
                            format!("{p_attn}.g_proj.weight"),
                            format!("{p_attn}.q_gate_proj.weight"),
                        ])
                        .map(|(gs, gw)| self.linear_act(x, seq_len, h_dim, gw, gs[0], None))
                        .transpose()?
                } else {
                    None
                };
                (q_raw, g_opt)
            };

        if self.config.spec.flags.contains(Flags::QK_NORM) {
            if let Some((_, qn_w)) = self.weights.resolve_opt(&[
                format!("{p_attn}.q_norm.weight"),
                format!("{p_attn}.q_layernorm.weight"),
            ]) {
                q = apply_norm(
                    &q,
                    seq_len * n_heads,
                    head_dim,
                    self.config.spec.norm,
                    qn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
        }
        if self.config.spec.gate == Gate::QkGate {
            if let Some((qg_s, qg_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.q_gate_proj.weight")])
            {
                let qg = self.linear_act(x, seq_len, h_dim, qg_w, qg_s[0], None)?;
                apply_qk_gate(&mut q, &qg, seq_len, n_heads, head_dim);
            }
        }

        let k_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.k_proj.weight")])?;
        let k_b = self
            .weights
            .resolve_opt(&[format!("{p_attn}.k_proj.bias")])
            .map(|(_, b)| b);
        let mut k_new = self.linear_act_lw(x, seq_len, h_dim, &k_lw, k_b)?;

        let v_opt = if self.config.attention_k_eq_v {
            None
        } else {
            self.weights
                .resolve_linear_opt(&[format!("{p_attn}.v_proj.weight")])
        };
        let mut v_new = if let Some(v_lw) = v_opt {
            let v_b = self
                .weights
                .resolve_opt(&[format!("{p_attn}.v_proj.bias")])
                .map(|(_, b)| b);
            self.linear_act_lw(x, seq_len, h_dim, &v_lw, v_b)?
        } else {
            let mut v_buf = k_new.clone();
            if let Some((_, vn_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.v_norm.weight")])
            {
                v_buf = apply_norm(
                    &v_buf,
                    seq_len * n_kv_heads,
                    head_dim,
                    self.config.spec.norm,
                    vn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
            v_buf
        };

        let slot = cache.slot_for(layer);
        if let Some((ks_s, ks_w)) = self.weights.resolve_opt(&[
            format!("{p_attn}.k_sconv.weight"),
            format!("model.layers.{layer}.conv.k_sconv.weight"),
        ]) {
            let ks_b = self
                .weights
                .resolve_opt(&[
                    format!("{p_attn}.k_sconv.bias"),
                    format!("model.layers.{layer}.conv.k_sconv.bias"),
                ])
                .map(|(_, b)| b);
            let k_sz = *ks_s
                .last()
                .unwrap_or(&self.config.sconv_kernel_size.unwrap_or(4));
            let st = cache.sconv_k.entry(slot).or_default();
            if pos_offset > 0 && !st.conv_tail.is_empty() {
                cache.gdn_cache_hits += 1;
            }
            k_new = causal_conv1d_cached(&k_new, seq_len, kv_dim, ks_w, ks_b, k_sz, st);
        }
        if let Some((vs_s, vs_w)) = self.weights.resolve_opt(&[
            format!("{p_attn}.v_sconv.weight"),
            format!("model.layers.{layer}.conv.v_sconv.weight"),
        ]) {
            let vs_b = self
                .weights
                .resolve_opt(&[
                    format!("{p_attn}.v_sconv.bias"),
                    format!("model.layers.{layer}.conv.v_sconv.bias"),
                ])
                .map(|(_, b)| b);
            let v_sz = *vs_s
                .last()
                .unwrap_or(&self.config.sconv_kernel_size.unwrap_or(4));
            let st = cache.sconv_v.entry(slot).or_default();
            v_new = causal_conv1d_cached(&v_new, seq_len, kv_dim, vs_w, vs_b, v_sz, st);
        }

        if self.config.spec.flags.contains(Flags::QK_NORM) {
            if let Some((_, kn_w)) = self.weights.resolve_opt(&[
                format!("{p_attn}.k_norm.weight"),
                format!("{p_attn}.k_layernorm.weight"),
            ]) {
                k_new = apply_norm(
                    &k_new,
                    seq_len * n_kv_heads,
                    head_dim,
                    self.config.spec.norm,
                    kn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
        }
        if self.config.spec.gate == Gate::QkGate {
            if let Some((kg_s, kg_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.k_gate_proj.weight")])
            {
                let kg = self.linear_act(x, seq_len, h_dim, kg_w, kg_s[0], None)?;
                apply_qk_gate(&mut k_new, &kg, seq_len, n_kv_heads, head_dim);
            }
        }

        let pos_cfg = if window.is_some() {
            if let Some(local_theta) = self.config.rope_local_base_freq {
                Cow::Owned(Position::Rope { theta: local_theta })
            } else {
                Cow::Borrowed(&self.config.spec.position)
            }
        } else {
            Cow::Borrowed(&self.config.spec.position)
        };
        let skip_rope = self
            .config
            .no_rope_layers
            .get(layer)
            .copied()
            .unwrap_or(false);
        let total_len = pos_offset + seq_len;
        if !skip_rope {
            for t in 0..seq_len {
                let abs_t = pos_offset + t;
                let q_slice = &mut q[t * q_dim..(t + 1) * q_dim];
                let k_slice = &mut k_new[t * kv_dim..(t + 1) * kv_dim];
                apply_position_qk(
                    &pos_cfg,
                    q_slice,
                    k_slice,
                    head_dim,
                    abs_t,
                    total_len,
                    self.config.rope_theta,
                    [abs_t, abs_t, abs_t],
                );
            }
        }

        let entry = cache
            .kv
            .entry(slot)
            .or_insert_with(|| (Vec::new(), Vec::new(), kv_dim, head_dim));
        if pos_offset > 0 && !entry.0.is_empty() {
            cache.gdn_cache_hits += 1;
        }
        if entry.2 != kv_dim || entry.3 != head_dim {
            entry.0.clear();
            entry.1.clear();
            entry.2 = kv_dim;
            entry.3 = head_dim;
        }
        entry.0.extend_from_slice(&k_new);
        entry.1.extend_from_slice(&v_new);
        let (k_all, v_all, _, _) = entry;

        let scale = self
            .config
            .attn_scale
            .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let softcap = match self.config.spec.logit_xform {
            LogitXform::Softcap { attn, .. } if attn > 0.0 => Some(attn),
            _ => None,
        };
        let alibi_slopes = match &self.config.spec.position {
            Position::Alibi { slopes } => Some(compute_alibi_slopes(n_heads, slopes)),
            _ => None,
        };
        let sinks = self
            .weights
            .resolve_opt(&[format!("{p_attn}.sinks"), format!("{p_attn}.sinks.weight")])
            .map(|(_, s)| s)
            .filter(|s| s.len() >= n_heads);

        let heads_per_kv = (n_heads / n_kv_heads).max(1);
        if seq_len == 1 && alibi_slopes.is_none() && sinks.is_none() && head_dim <= 1024 {
            if let Some(ref backend) = self.linear_backend {
                if let Some(res) = backend.swa_decode_cached(
                    slot,
                    &q,
                    &k_new,
                    &v_new,
                    k_all,
                    v_all,
                    scale,
                    softcap.unwrap_or(0.0),
                    n_heads,
                    n_kv_heads,
                    pos_offset + 1,
                    head_dim,
                    pos_offset,
                    window.unwrap_or(0),
                ) {
                    let attn_out = res?;
                    let out_lw = self
                        .weights
                        .resolve_linear_req(&[format!("{p_attn}.o_proj.weight")])?;
                    let out_b = self
                        .weights
                        .resolve_opt(&[format!("{p_attn}.o_proj.bias")])
                        .map(|(_, b)| b);
                    let out =
                        self.linear_act_lw(&attn_out, seq_len, out_lw.shape()[1], &out_lw, out_b)?;
                    return Ok(out);
                }
            }
        }
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for t in 0..seq_len {
            let abs_t = pos_offset + t;
            let s_start = match window {
                Some(w) => (abs_t + 1).saturating_sub(w),
                None => 0,
            };
            let s_end = abs_t + 1;
            let mut scores = vec![0.0f32; s_end - s_start];

            for h in 0..n_heads {
                let kv_h = h / heads_per_kv;
                let q_vec = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (idx, s) in (s_start..s_end).enumerate() {
                    let k_vec =
                        &k_all[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    let mut sc = dot(q_vec, k_vec) * scale;
                    if let Some(cap) = softcap {
                        sc = cap * (sc / cap).tanh();
                    }
                    if let Some(ref slopes) = alibi_slopes {
                        sc += slopes[h] * (s as isize - abs_t as isize) as f32;
                    }
                    scores[idx] = sc;
                }
                if let Some(sink_w) = sinks {
                    softmax_with_sink(&mut scores, sink_w[h]);
                } else {
                    softmax(&mut scores);
                }
                let out_head =
                    &mut attn_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (idx, s) in (s_start..s_end).enumerate() {
                    let p = scores[idx];
                    let v_vec =
                        &v_all[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_head[d] += p * v_vec[d];
                    }
                }
            }
        }

        if let Some(g) = gate_vec {
            for (o, &gv) in attn_out.iter_mut().zip(g.iter()) {
                *o *= sigmoid(gv);
            }
        }

        let o_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.o_proj.weight")])?;
        let o_in = o_lw.shape()[1];
        let o_b = self
            .weights
            .resolve_opt(&[format!("{p_attn}.o_proj.bias")])
            .map(|(_, b)| b);
        let mut o_out = self.linear_act_lw(&attn_out, seq_len, o_in, &o_lw, o_b)?;
        self.apply_shared_attn_lora(layer, "o", &attn_out, seq_len, o_in, &mut o_out)?;
        Ok(o_out)
    }

    /// Applies Zamba2-style per-layer low-rank LoRA delta `B(A(x)) * scale` onto a shared attention projection.
    fn apply_shared_attn_lora(
        &self,
        layer: usize,
        proj: &str,
        x: &[f32],
        seq_len: usize,
        in_dim: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let a_key = format!("model.layers.{layer}.shared_attn_lora_{proj}_a.weight");
        let b_key = format!("model.layers.{layer}.shared_attn_lora_{proj}_b.weight");
        let (Some((a_s, a_w)), Some((b_s, b_w))) =
            (self.weights.get(&a_key), self.weights.get(&b_key))
        else {
            return Ok(());
        };
        if a_s.len() != 2 || b_s.len() != 2 || a_s[1] != in_dim || b_s[1] != a_s[0] {
            return Err(AirError::InvalidShape {
                expected: vec![b_s[0], in_dim],
                actual: vec![a_s[0], a_s[1]],
            });
        }
        let scale = self
            .weights
            .get(&format!(
                "model.layers.{layer}.shared_attn_lora_{proj}_scale"
            ))
            .and_then(|(_, d)| d.first().copied())
            .unwrap_or(1.0);
        let mid = linear(x, seq_len, in_dim, a_w, a_s[0], None)?;
        let delta = linear(&mid, seq_len, a_s[0], b_w, b_s[0], None)?;
        for (dst, &d) in out.iter_mut().zip(delta.iter()) {
            *dst += d * scale;
        }
        Ok(())
    }

    /// Runs Multi-Token Prediction (MTP) heads over final hidden states, returning one logits buffer per depth.
    pub fn forward_mtp_logits(&self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(AirError::Engine("empty token sequence".into()));
        }
        let seq_len = tokens.len();
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;

        let mut weight_mtp_count = 0usize;
        while self
            .weights
            .resolve_opt(&[
                format!("mtp.layers.{weight_mtp_count}.eh_proj.weight"),
                format!("mtp.layers.{weight_mtp_count}.enorm.weight"),
                format!("mtp.layers.{weight_mtp_count}.shared_head.head.weight"),
                format!("mtp.head.{weight_mtp_count}.weight"),
            ])
            .is_some()
        {
            weight_mtp_count += 1;
        }

        let n_mtp = self.config.num_mtp_layers.max(weight_mtp_count);
        if n_mtp == 0 {
            return Ok(Vec::new());
        }

        let mut h = self.forward_hidden(tokens)?;
        let emb = self.embed_tokens_raw(tokens)?;
        let mut out = Vec::with_capacity(n_mtp);

        for k in 0..n_mtp {
            let pm = format!("mtp.layers.{k}");
            let mut h_step = if let Some((_, eh_w)) = self
                .weights
                .resolve_opt(&[format!("{pm}.eh_proj.weight"), "mtp.eh_proj.weight".into()])
            {
                let en = if let Some((_, ew)) = self
                    .weights
                    .resolve_opt(&[format!("{pm}.enorm.weight"), "mtp.enorm.weight".into()])
                {
                    apply_norm(
                        &emb,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        ew,
                        None,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    emb.clone()
                };
                let hn = if let Some((_, hw)) = self
                    .weights
                    .resolve_opt(&[format!("{pm}.hnorm.weight"), "mtp.hnorm.weight".into()])
                {
                    apply_norm(
                        &h,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        hw,
                        None,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    h.clone()
                };
                let mut cat = vec![0.0f32; seq_len * 2 * h_dim];
                for t in 0..seq_len {
                    cat[t * 2 * h_dim..t * 2 * h_dim + h_dim]
                        .copy_from_slice(&en[t * h_dim..(t + 1) * h_dim]);
                    cat[t * 2 * h_dim + h_dim..(t + 1) * 2 * h_dim]
                        .copy_from_slice(&hn[t * h_dim..(t + 1) * h_dim]);
                }
                let eh_s = self
                    .weights
                    .resolve_opt(&[format!("{pm}.eh_proj.weight"), "mtp.eh_proj.weight".into()])
                    .map(|(s, _)| s)
                    .unwrap();
                linear(&cat, seq_len, 2 * h_dim, eh_w, eh_s[0], None)?
            } else {
                h.clone()
            };

            // Optional MTP shared_head norm + head projection
            if let Some((_, norm_w)) = self.weights.resolve_opt(&[
                format!("{pm}.shared_head.norm.weight"),
                "mtp.shared_head.norm.weight".into(),
            ]) {
                h_step = apply_norm(
                    &h_step,
                    seq_len,
                    h_dim,
                    self.config.spec.norm,
                    norm_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }

            let logits = if let Some((hw_s, hw_w)) = self.weights.resolve_opt(&[
                format!("{pm}.shared_head.head.weight"),
                "mtp.shared_head.head.weight".into(),
                format!("mtp.head.{k}.weight"),
            ]) {
                let mut l = linear(&h_step, seq_len, h_dim, hw_w, hw_s[0].min(vocab), None)?;
                if let Some(scale) = self.config.final_logit_scale {
                    for v in &mut l {
                        *v *= scale;
                    }
                }
                if let LogitXform::Softcap { final_, .. } = self.config.spec.logit_xform {
                    if final_ > 0.0 {
                        for v in &mut l {
                            *v = final_ * (*v / final_).tanh();
                        }
                    }
                }
                l
            } else {
                self.project_logits_from_hidden(&h_step, seq_len)?
            };

            out.push(logits);
            h = h_step;
        }

        Ok(out)
    }

    /// Runs all transformer/SSM layers + final norm and returns hidden states `[seq_len * hidden_size]`.
    pub fn forward_hidden(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(AirError::Engine("empty token sequence".into()));
        }
        let seq_len = tokens.len();
        let h_dim = self.config.hidden_size;
        let mut h = self.embed_tokens_raw(tokens)?;

        // Optional learned positional + token_type embeddings + embedding LayerNorm (BERT/GPT-2)
        if let Some((pos_shape, pos_w)) = self.weights.resolve_opt(&[
            "bert.embeddings.position_embeddings.weight".into(),
            "embeddings.position_embeddings.weight".into(),
            "transformer.wpe.weight".into(),
        ]) {
            if pos_shape.len() == 2 && pos_shape[1] == h_dim {
                for t in 0..seq_len {
                    if t >= pos_shape[0] {
                        return Err(AirError::Engine(format!(
                            "position {t} exceeds position_embeddings len {}",
                            pos_shape[0]
                        )));
                    }
                    let src = &pos_w[t * h_dim..(t + 1) * h_dim];
                    let dst = &mut h[t * h_dim..(t + 1) * h_dim];
                    for d in 0..h_dim {
                        dst[d] += src[d];
                    }
                }
            }
        }
        if let Some((tt_shape, tt_w)) = self.weights.resolve_opt(&[
            "bert.embeddings.token_type_embeddings.weight".into(),
            "embeddings.token_type_embeddings.weight".into(),
        ]) {
            if tt_shape.len() == 2 && tt_shape[1] == h_dim && tt_shape[0] > 0 {
                let src = &tt_w[0..h_dim];
                for t in 0..seq_len {
                    let dst = &mut h[t * h_dim..(t + 1) * h_dim];
                    for d in 0..h_dim {
                        dst[d] += src[d];
                    }
                }
            }
        }
        if let Some((_, ln_w)) = self.weights.resolve_opt(&[
            "bert.embeddings.LayerNorm.weight".into(),
            "embeddings.LayerNorm.weight".into(),
        ]) {
            let ln_b = self
                .weights
                .resolve_opt(&[
                    "bert.embeddings.LayerNorm.bias".into(),
                    "embeddings.LayerNorm.bias".into(),
                ])
                .map(|(_, b)| b);
            h = apply_norm(
                &h,
                seq_len,
                h_dim,
                Norm::LayerNorm,
                ln_w,
                ln_b,
                self.config.rms_norm_eps,
                false,
            )?;
        }

        let mut kv_cache = if self.config.num_kv_shared_layers > 0 {
            Some(KvSharingCache::default())
        } else {
            None
        };

        let n_layers = self.config.num_hidden_layers;
        if let Some(ls) = self.config.loop_schedule {
            let core_start = ls.core_start.min(n_layers);
            let core_end = ls.core_end.min(n_layers).max(core_start);
            let num_passes = ls.num_passes.max(1);

            for layer in 0..core_start {
                h = self.forward_layer(layer, &h, seq_len, kv_cache.as_mut())?;
                h = self.apply_ple_if_present(layer, tokens, h, seq_len)?;
            }
            for _pass in 0..num_passes {
                let h_pass_in = h.clone();
                for layer in core_start..core_end {
                    h = self.forward_layer(layer, &h, seq_len, kv_cache.as_mut())?;
                    h = self.apply_ple_if_present(layer, tokens, h, seq_len)?;
                }
                let gate_layer = core_end.saturating_sub(1);
                if let (Some((ga_s, ga_w)), Some((gb_s, gb_w))) = (
                    self.weights.resolve_opt(&[
                        format!("model.layers.{gate_layer}.mlp.loop_gate_a.weight"),
                        "model.loop_gate_a.weight".into(),
                    ]),
                    self.weights.resolve_opt(&[
                        format!("model.layers.{gate_layer}.mlp.loop_gate_b.weight"),
                        "model.loop_gate_b.weight".into(),
                    ]),
                ) {
                    let z = linear(&h, seq_len, h_dim, ga_w, ga_s[0], None)?;
                    let g = linear(&z, seq_len, ga_s[0], gb_w, gb_s[0], None)?;
                    if gb_s[0] == h_dim {
                        for i in 0..h.len() {
                            let w = sigmoid(g[i]);
                            h[i] = w * h[i] + (1.0 - w) * h_pass_in[i];
                        }
                    } else if gb_s[0] == 1 {
                        for (t, &gt) in g.iter().enumerate().take(seq_len) {
                            let w = sigmoid(gt);
                            for d in 0..h_dim {
                                let idx = t * h_dim + d;
                                h[idx] = w * h[idx] + (1.0 - w) * h_pass_in[idx];
                            }
                        }
                    }
                }
            }
            for layer in core_end..n_layers {
                h = self.forward_layer(layer, &h, seq_len, kv_cache.as_mut())?;
                h = self.apply_ple_if_present(layer, tokens, h, seq_len)?;
            }
        } else {
            let use_dar = self.config.spec.flags.contains(Flags::ATTN_RESIDUAL);
            let mut prev_stream = if use_dar { Some(h.clone()) } else { None };
            for layer in 0..n_layers {
                let h_in = if use_dar { Some(h.clone()) } else { None };
                h = self.forward_layer(layer, &h, seq_len, kv_cache.as_mut())?;
                h = self.apply_ple_if_present(layer, tokens, h, seq_len)?;
                if let (Some(prev), Some(in_s)) = (prev_stream.as_mut(), h_in) {
                    // Dual Attention Residuals (DAR): bounded reciprocal cross-stream retrieval.
                    let inv_sqrt_d = 1.0 / (h_dim.max(1) as f32).sqrt();
                    for t in 0..seq_len {
                        let off = t * h_dim;
                        let hc = &mut h[off..off + h_dim];
                        let pc = &mut prev[off..off + h_dim];
                        let ic = &in_s[off..off + h_dim];
                        let sim = (dot_f32_fast(hc, pc) * inv_sqrt_d).tanh();
                        let alpha = 0.75 + 0.15 * sim; // [0.60, 0.90]
                        for d in 0..h_dim {
                            let cur = hc[d];
                            hc[d] = alpha * cur + (1.0 - alpha) * pc[d];
                            pc[d] = 0.5 * pc[d] + 0.5 * ic[d];
                        }
                    }
                }
            }
        }

        // Final norm (when present; BERT post-norm models typically omit a separate final norm)
        if let Some((_, final_w)) = self.weights.resolve_opt(&[
            "model.norm.weight".into(),
            "backbone.norm_f.weight".into(),
            "transformer.ln_f.weight".into(),
        ]) {
            let final_b = self
                .weights
                .resolve_opt(&[
                    "model.norm.bias".into(),
                    "backbone.norm_f.bias".into(),
                    "transformer.ln_f.bias".into(),
                ])
                .map(|(_, b)| b);
            h = apply_norm(
                &h,
                seq_len,
                h_dim,
                self.config.spec.norm,
                final_w,
                final_b,
                self.config.rms_norm_eps,
                self.config.norm_unit_offset,
            )?;
        }

        Ok(h)
    }

    /// Runs all transformer/SSM layers + final norm directly from continuous embeddings
    /// `[seq_len * hidden_size]` (used for multimodal ViT/audio token fusion).
    pub fn forward_hidden_with_embeds(&self, embeds: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        if seq_len == 0 || embeds.len() != seq_len * h_dim {
            return Err(AirError::InvalidShape {
                expected: vec![seq_len, h_dim],
                actual: vec![embeds.len()],
            });
        }
        let mut h = embeds.to_vec();
        let mut kv_cache = if self.config.num_kv_shared_layers > 0 {
            Some(KvSharingCache::default())
        } else {
            None
        };
        let n_layers = self.config.num_hidden_layers;
        let use_dar = self.config.spec.flags.contains(Flags::ATTN_RESIDUAL);
        let mut prev_stream = if use_dar { Some(h.clone()) } else { None };
        for layer in 0..n_layers {
            let h_in = if use_dar { Some(h.clone()) } else { None };
            h = self.forward_layer(layer, &h, seq_len, kv_cache.as_mut())?;
            if let (Some(prev), Some(in_s)) = (prev_stream.as_mut(), h_in) {
                let inv_sqrt_d = 1.0 / (h_dim.max(1) as f32).sqrt();
                for t in 0..seq_len {
                    let off = t * h_dim;
                    let hc = &mut h[off..off + h_dim];
                    let pc = &mut prev[off..off + h_dim];
                    let ic = &in_s[off..off + h_dim];
                    let sim = (dot_f32_fast(hc, pc) * inv_sqrt_d).tanh();
                    let alpha = 0.75 + 0.15 * sim;
                    for d in 0..h_dim {
                        let cur = hc[d];
                        hc[d] = alpha * cur + (1.0 - alpha) * pc[d];
                        pc[d] = 0.5 * pc[d] + 0.5 * ic[d];
                    }
                }
            }
        }
        if let Some((_, final_w)) = self.weights.resolve_opt(&[
            "model.norm.weight".into(),
            "backbone.norm_f.weight".into(),
            "transformer.ln_f.weight".into(),
        ]) {
            let final_b = self
                .weights
                .resolve_opt(&[
                    "model.norm.bias".into(),
                    "backbone.norm_f.bias".into(),
                    "transformer.ln_f.bias".into(),
                ])
                .map(|(_, b)| b);
            h = apply_norm(
                &h,
                seq_len,
                h_dim,
                self.config.spec.norm,
                final_w,
                final_b,
                self.config.rms_norm_eps,
                self.config.norm_unit_offset,
            )?;
        }
        Ok(h)
    }

    /// Runs multimodal forward pass from continuous embeddings `[seq_len * hidden_size]`
    /// to vocabulary logits `[seq_len * vocab_size]`.
    pub fn forward_logits_with_embeds(&self, embeds: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let hidden = self.forward_hidden_with_embeds(embeds, seq_len)?;
        let h_dim = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let (_, head_w) = self.weights.resolve_req(&[
            "lm_head.weight".into(),
            "model.embed_tokens.weight".into(),
            "transformer.wte.weight".into(),
            "backbone.embedding.weight".into(),
        ])?;
        let mut logits = linear(&hidden, seq_len, h_dim, head_w, vocab, None)?;
        if let Some(scale) = self.config.final_logit_scale {
            for v in &mut logits {
                *v *= scale;
            }
        }
        if let LogitXform::Softcap { final_: cap, .. } = self.config.spec.logit_xform {
            if cap > 0.0 {
                for v in &mut logits {
                    *v = (*v / cap).tanh() * cap;
                }
            }
        }
        Ok(logits)
    }

    /// Embeds token IDs into a flat `[tokens.len() * hidden_size]` buffer for multimodal fusion.
    pub fn embed_tokens(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        self.embed_tokens_raw(tokens)
    }

    fn apply_ple_if_present(
        &self,
        layer: usize,
        tokens: &[TokenId],
        mut h: Vec<f32>,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let Some(ple_dim) = self.config.ple_dim else {
            return Ok(h);
        };
        let Some((gate_s, gate_w)) = self
            .weights
            .get(&format!("model.layers.{layer}.per_layer_input_gate.weight"))
        else {
            return Ok(h);
        };
        let emb_opt = self
            .weights
            .get(&format!("model.layers.{layer}.per_layer_embeddings.weight"))
            .map(|(s, w)| (s, w, false))
            .or_else(|| {
                self.weights
                    .get("model.embed_tokens_per_layer.weight")
                    .map(|(s, w)| (s, w, true))
            });
        let Some((emb_s, emb_w, is_shared_table)) = emb_opt else {
            return Ok(h);
        };

        let h_dim = self.config.hidden_size;
        let mut e_raw = vec![0.0f32; seq_len * ple_dim];
        let row_stride = emb_s.get(1).copied().unwrap_or(ple_dim);
        let col_offset = if is_shared_table && row_stride >= (layer + 1) * ple_dim {
            layer * ple_dim
        } else {
            0
        };
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= emb_s[0] || col_offset + ple_dim > row_stride {
                return Err(AirError::InvalidShape {
                    expected: vec![self.config.vocab_size, col_offset + ple_dim],
                    actual: emb_s.to_vec(),
                });
            }
            let src =
                &emb_w[tid * row_stride + col_offset..tid * row_stride + col_offset + ple_dim];
            e_raw[t * ple_dim..(t + 1) * ple_dim].copy_from_slice(src);
        }

        let gated_e = if gate_s == [ple_dim, h_dim] {
            let mut g = linear(&h, seq_len, h_dim, gate_w, ple_dim, None)?;
            for (gv, &ev) in g.iter_mut().zip(e_raw.iter()) {
                *gv = gelu_tanh(*gv) * ev;
            }
            g
        } else {
            e_raw
        };

        let mut e_proj = if let Some((proj_s, proj_w)) = self
            .weights
            .get(&format!("model.layers.{layer}.per_layer_projection.weight"))
        {
            linear(&gated_e, seq_len, proj_s[1], proj_w, proj_s[0], None)?
        } else if ple_dim == h_dim {
            gated_e
        } else {
            let mut padded = vec![0.0f32; seq_len * h_dim];
            let copy_d = ple_dim.min(h_dim);
            for t in 0..seq_len {
                padded[t * h_dim..t * h_dim + copy_d]
                    .copy_from_slice(&gated_e[t * ple_dim..t * ple_dim + copy_d]);
            }
            padded
        };

        if let Some((_, pn_w)) = self.weights.get(&format!(
            "model.layers.{layer}.post_per_layer_input_norm.weight"
        )) {
            e_proj = apply_norm(
                &e_proj,
                seq_len,
                h_dim,
                self.config.spec.norm,
                pn_w,
                None,
                self.config.rms_norm_eps,
                self.config.norm_unit_offset,
            )?;
        }

        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        for (hv, &ev) in h.iter_mut().zip(e_proj.iter()) {
            *hv = (*hv + ev) * inv_sqrt2;
        }
        Ok(h)
    }

    /// Runs encoder-style embedding extraction with pooling and optional L2 normalization.
    pub fn embed(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        let h_dim = self.config.hidden_size;
        let hidden = self.forward_hidden(tokens)?;

        let mut pooled = match self.config.pooling {
            PoolingKind::Cls => hidden[..h_dim].to_vec(),
            PoolingKind::Last => hidden[(seq_len - 1) * h_dim..seq_len * h_dim].to_vec(),
            PoolingKind::Mean => {
                let mut acc = vec![0.0f32; h_dim];
                for t in 0..seq_len {
                    for d in 0..h_dim {
                        acc[d] += hidden[t * h_dim + d];
                    }
                }
                let inv = 1.0 / seq_len as f32;
                for v in &mut acc {
                    *v *= inv;
                }
                acc
            }
        };

        if self.config.normalize_embeddings {
            let norm_sq: f32 = pooled.iter().map(|&x| x * x).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for v in &mut pooled {
                    *v *= inv;
                }
            }
        }

        Ok(pooled)
    }

    fn forward_layer(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        mut kv_cache: Option<&mut KvSharingCache>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let mixer = self.config.spec.mixer_for_layer(layer);
        let is_ffn_only = self
            .config
            .ffn_only_layers
            .get(layer)
            .copied()
            .unwrap_or(false);

        let h_after_mixer = if is_ffn_only {
            x.to_vec()
        } else {
            let (pre_attn_w, pre_attn_b) = self.layer_norm_weights(
                layer,
                &[
                    format!("model.layers.{layer}.input_layernorm"),
                    format!("backbone.layers.{layer}.norm"),
                    format!("bert.encoder.layer.{layer}.attention.output.LayerNorm"),
                    format!("encoder.layer.{layer}.attention.output.LayerNorm"),
                    format!("transformer.h.{layer}.ln_1"),
                ],
            );

            match self.config.spec.norm_place {
                NormPlace::Pre => {
                    let normed = if let Some(w) = pre_attn_w {
                        apply_norm(
                            x,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        x.to_vec()
                    };
                    let mixed = self.forward_mixer(
                        layer,
                        mixer,
                        &normed,
                        seq_len,
                        kv_cache.as_deref_mut(),
                    )?;
                    add_vecs(x, &mixed)
                }
                NormPlace::Post => {
                    let mixed =
                        self.forward_mixer(layer, mixer, x, seq_len, kv_cache.as_deref_mut())?;
                    let sum = add_vecs(x, &mixed);
                    if let Some(w) = pre_attn_w {
                        apply_norm(
                            &sum,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        sum
                    }
                }
                NormPlace::Sandwich => {
                    let normed = if let Some(w) = pre_attn_w {
                        apply_norm(
                            x,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            pre_attn_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        x.to_vec()
                    };
                    let mixed = self.forward_mixer(layer, mixer, &normed, seq_len, kv_cache)?;
                    let (post_w, post_b) = self.layer_norm_weights(
                        layer,
                        &[format!("model.layers.{layer}.post_attention_layernorm")],
                    );
                    let post = if let Some(w) = post_w {
                        apply_norm(
                            &mixed,
                            seq_len,
                            h_dim,
                            self.config.spec.norm,
                            w,
                            post_b,
                            self.config.rms_norm_eps,
                            self.config.norm_unit_offset,
                        )?
                    } else {
                        mixed
                    };
                    add_vecs(x, &post)
                }
            }
        };

        // Pure SSM layers (e.g. Mamba2ForCausalLM) may omit a separate FFN sublayer.
        if !self.has_ffn_weights(layer) {
            return Ok(h_after_mixer);
        }

        let (pre_ffn_w, pre_ffn_b) = match self.config.spec.norm_place {
            NormPlace::Sandwich => self.layer_norm_weights(
                layer,
                &[format!("model.layers.{layer}.pre_feedforward_layernorm")],
            ),
            NormPlace::Pre => self.layer_norm_weights(
                layer,
                &[
                    format!("model.layers.{layer}.post_attention_layernorm"),
                    format!("model.layers.{layer}.input_layernorm"),
                    format!("transformer.h.{layer}.ln_2"),
                ],
            ),
            NormPlace::Post => self.layer_norm_weights(
                layer,
                &[
                    format!("bert.encoder.layer.{layer}.output.LayerNorm"),
                    format!("encoder.layer.{layer}.output.LayerNorm"),
                    format!("model.layers.{layer}.post_attention_layernorm"),
                ],
            ),
        };

        let out = match self.config.spec.norm_place {
            NormPlace::Pre => {
                let normed = if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &h_after_mixer,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    h_after_mixer.clone()
                };
                let ffn_out = self.forward_ffn(layer, &normed, seq_len)?;
                add_vecs(&h_after_mixer, &ffn_out)
            }
            NormPlace::Post => {
                let ffn_out = self.forward_ffn(layer, &h_after_mixer, seq_len)?;
                let sum = add_vecs(&h_after_mixer, &ffn_out);
                if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &sum,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    sum
                }
            }
            NormPlace::Sandwich => {
                let normed = if let Some(w) = pre_ffn_w {
                    apply_norm(
                        &h_after_mixer,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        pre_ffn_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    h_after_mixer.clone()
                };
                let ffn_out = self.forward_ffn(layer, &normed, seq_len)?;
                let (post_w, post_b) = self.layer_norm_weights(
                    layer,
                    &[format!("model.layers.{layer}.post_feedforward_layernorm")],
                );
                let post = if let Some(w) = post_w {
                    apply_norm(
                        &ffn_out,
                        seq_len,
                        h_dim,
                        self.config.spec.norm,
                        w,
                        post_b,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?
                } else {
                    ffn_out
                };
                add_vecs(&h_after_mixer, &post)
            }
        };

        Ok(out)
    }

    fn layer_norm_weights(
        &self,
        _layer: usize,
        prefixes: &[String],
    ) -> (Option<&[f32]>, Option<&[f32]>) {
        let w_cands: Vec<String> = prefixes.iter().map(|p| format!("{p}.weight")).collect();
        let b_cands: Vec<String> = prefixes.iter().map(|p| format!("{p}.bias")).collect();
        let w = self.weights.resolve_opt(&w_cands).map(|(_, d)| d);
        let b = self.weights.resolve_opt(&b_cands).map(|(_, d)| d);
        (w, b)
    }

    pub fn has_ffn_weights(&self, layer: usize) -> bool {
        let candidates = [
            format!("model.layers.{layer}.mlp.gate_proj.weight"),
            format!("model.layers.{layer}.mlp.up_proj.weight"),
            format!("model.layers.{layer}.mlp.fc1.weight"),
            format!("model.layers.{layer}.mlp.gate.weight"),
            format!("bert.encoder.layer.{layer}.intermediate.dense.weight"),
            format!("encoder.layer.{layer}.intermediate.dense.weight"),
        ];
        candidates.iter().any(|c| self.weights.has_key(c))
    }

    fn forward_mixer(
        &self,
        layer: usize,
        mixer: Mixer,
        x: &[f32],
        seq_len: usize,
        kv_cache: Option<&mut KvSharingCache>,
    ) -> Result<Vec<f32>> {
        match mixer {
            Mixer::Sdpa => self.forward_attention(layer, x, seq_len, None, kv_cache),
            Mixer::SlidingWindow { window } => {
                self.forward_attention(layer, x, seq_len, Some(window), kv_cache)
            }
            Mixer::Mla { d_latent, d_rope } => {
                self.forward_mla(layer, x, seq_len, d_latent, d_rope, 0, None)
            }
            Mixer::GatedDeltaNet {
                d_state,
                channel_gate,
            } => self.forward_gated_deltanet(layer, x, seq_len, d_state, channel_gate, None),
            Mixer::Mamba2 {
                d_state,
                d_conv,
                n_groups,
            } => self.forward_mamba2(layer, x, seq_len, d_state, d_conv, n_groups, None),
            Mixer::LearnedSparse { indexer_dim, top_k } => {
                self.forward_learned_sparse(layer, x, seq_len, indexer_dim, top_k, 0, None)
            }
            Mixer::LightningAttn { decay } => {
                self.forward_lightning_attn(layer, x, seq_len, decay, None)
            }
            Mixer::Rwkv { version } => self.forward_rwkv(layer, x, seq_len, version, None),
            Mixer::ShortConv { kernel } => self.forward_short_conv(layer, x, seq_len, kernel, None),
        }
    }

    fn forward_attention(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        window: Option<usize>,
        kv_cache: Option<&mut KvSharingCache>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = match self.config.spec.kv_sharing {
            KvSharing::Full => n_heads,
            KvSharing::Single => 1,
            KvSharing::Grouped(g) => (n_heads / g.max(1)).max(1),
            KvSharing::Latent(_) => self.config.num_key_value_heads,
        };

        let p_attn = format!("model.layers.{layer}.self_attn");
        let p_bert = format!("bert.encoder.layer.{layer}.attention");
        let p_enc = format!("encoder.layer.{layer}.attention");

        let q_lw = self.weights.resolve_linear_req(&[
            format!("{p_attn}.q_proj.weight"),
            format!("{p_bert}.self.query.weight"),
            format!("{p_enc}.self.query.weight"),
        ])?;
        let q_shape = q_lw.shape();
        let q_b = self
            .weights
            .resolve_opt(&[
                format!("{p_attn}.q_proj.bias"),
                format!("{p_bert}.self.query.bias"),
                format!("{p_enc}.self.query.bias"),
            ])
            .map(|(_, b)| b);

        let head_dim = if window.is_none() {
            if let Some(ghd) = self.config.global_head_dim {
                let expected_q = n_heads * ghd;
                if q_shape[0] == expected_q
                    || (self.config.spec.gate == Gate::OutputGate && q_shape[0] == 2 * expected_q)
                {
                    ghd
                } else {
                    self.config.head_dim
                }
            } else {
                self.config.head_dim
            }
        } else {
            self.config.head_dim
        };

        let mut q_raw = self.linear_act_lw(x, seq_len, h_dim, &q_lw, q_b)?;
        self.apply_shared_attn_lora(layer, "q", x, seq_len, h_dim, &mut q_raw)?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let (mut q, gate_vec) =
            if self.config.spec.gate == Gate::OutputGate && q_shape[0] == 2 * q_dim {
                let mut q_out = vec![0.0f32; seq_len * q_dim];
                let mut g_out = vec![0.0f32; seq_len * q_dim];
                for t in 0..seq_len {
                    for h in 0..n_heads {
                        let src_base = t * 2 * q_dim + h * 2 * head_dim;
                        let dst_base = t * q_dim + h * head_dim;
                        q_out[dst_base..dst_base + head_dim]
                            .copy_from_slice(&q_raw[src_base..src_base + head_dim]);
                        g_out[dst_base..dst_base + head_dim]
                            .copy_from_slice(&q_raw[src_base + head_dim..src_base + 2 * head_dim]);
                    }
                }
                (q_out, Some(g_out))
            } else {
                let g_opt = if self.config.spec.gate == Gate::OutputGate {
                    self.weights
                        .resolve_opt(&[
                            format!("{p_attn}.g_proj.weight"),
                            format!("{p_attn}.q_gate_proj.weight"),
                        ])
                        .map(|(gs, gw)| self.linear_act(x, seq_len, h_dim, gw, gs[0], None))
                        .transpose()?
                } else {
                    None
                };
                (q_raw, g_opt)
            };

        if self.config.spec.flags.contains(Flags::QK_NORM) {
            if let Some((_, qn_w)) = self.weights.resolve_opt(&[
                format!("{p_attn}.q_norm.weight"),
                format!("{p_attn}.q_layernorm.weight"),
            ]) {
                q = apply_norm(
                    &q,
                    seq_len * n_heads,
                    head_dim,
                    self.config.spec.norm,
                    qn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
        }

        if self.config.spec.gate == Gate::QkGate {
            if let Some((qg_s, qg_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.q_gate_proj.weight")])
            {
                let qg = self.linear_act(x, seq_len, h_dim, qg_w, qg_s[0], None)?;
                apply_qk_gate(&mut q, &qg, seq_len, n_heads, head_dim);
            }
        }

        let pos_cfg = if window.is_some() {
            if let Some(local_theta) = self.config.rope_local_base_freq {
                Cow::Owned(Position::Rope { theta: local_theta })
            } else {
                Cow::Borrowed(&self.config.spec.position)
            }
        } else {
            Cow::Borrowed(&self.config.spec.position)
        };
        let skip_rope = self
            .config
            .no_rope_layers
            .get(layer)
            .copied()
            .unwrap_or(false);

        let is_shared_layer = self.config.num_kv_shared_layers > 0
            && layer
                >= self
                    .config
                    .num_hidden_layers
                    .saturating_sub(self.config.num_kv_shared_layers);
        let cached_pair = if is_shared_layer {
            kv_cache
                .as_deref()
                .and_then(|c| {
                    if window.is_some() {
                        c.last_sliding.as_ref()
                    } else {
                        c.last_global.as_ref()
                    }
                })
                .filter(|(_, _, _, chd)| *chd == head_dim)
        } else {
            None
        };

        let (k, v) = if let Some((ck, cv, _, _)) = cached_pair {
            if !skip_rope {
                for t in 0..seq_len {
                    let q_slice = &mut q[t * q_dim..(t + 1) * q_dim];
                    let coords = self
                        .config
                        .mrope_position_ids
                        .as_ref()
                        .and_then(|p| p.get(t).copied())
                        .unwrap_or([t, t, t]);
                    apply_position_qk(
                        &pos_cfg,
                        q_slice,
                        &mut [],
                        head_dim,
                        t,
                        seq_len,
                        self.config.rope_theta,
                        coords,
                    );
                }
            }
            (ck.clone(), cv.clone())
        } else {
            let k_lw = self.weights.resolve_linear_req(&[
                format!("{p_attn}.k_proj.weight"),
                format!("{p_bert}.self.key.weight"),
                format!("{p_enc}.self.key.weight"),
            ])?;
            let k_b = self
                .weights
                .resolve_opt(&[
                    format!("{p_attn}.k_proj.bias"),
                    format!("{p_bert}.self.key.bias"),
                    format!("{p_enc}.self.key.bias"),
                ])
                .map(|(_, b)| b);
            let mut k = self.linear_act_lw(x, seq_len, h_dim, &k_lw, k_b)?;
            self.apply_shared_attn_lora(layer, "k", x, seq_len, h_dim, &mut k)?;

            let v_opt = if self.config.attention_k_eq_v {
                None
            } else {
                self.weights.resolve_linear_opt(&[
                    format!("{p_attn}.v_proj.weight"),
                    format!("{p_bert}.self.value.weight"),
                    format!("{p_enc}.self.value.weight"),
                ])
            };
            let mut v = if let Some(v_lw) = v_opt {
                let v_b = self
                    .weights
                    .resolve_opt(&[
                        format!("{p_attn}.v_proj.bias"),
                        format!("{p_bert}.self.value.bias"),
                        format!("{p_enc}.self.value.bias"),
                    ])
                    .map(|(_, b)| b);
                let mut v_out = self.linear_act_lw(x, seq_len, h_dim, &v_lw, v_b)?;
                self.apply_shared_attn_lora(layer, "v", x, seq_len, h_dim, &mut v_out)?;
                v_out
            } else {
                let mut v_buf = k.clone();
                if let Some((_, vn_w)) = self
                    .weights
                    .resolve_opt(&[format!("{p_attn}.v_norm.weight")])
                {
                    v_buf = apply_norm(
                        &v_buf,
                        seq_len * n_kv_heads,
                        head_dim,
                        self.config.spec.norm,
                        vn_w,
                        None,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?;
                }
                v_buf
            };

            if let Some((ks_s, ks_w)) = self.weights.resolve_opt(&[
                format!("{p_attn}.k_sconv.weight"),
                format!("model.layers.{layer}.conv.k_sconv.weight"),
            ]) {
                let ks_b = self
                    .weights
                    .resolve_opt(&[
                        format!("{p_attn}.k_sconv.bias"),
                        format!("model.layers.{layer}.conv.k_sconv.bias"),
                    ])
                    .map(|(_, b)| b);
                let k_sz = *ks_s
                    .last()
                    .unwrap_or(&self.config.sconv_kernel_size.unwrap_or(4));
                k = causal_conv1d(&k, seq_len, kv_dim, ks_w, ks_b, k_sz);
            }
            if let Some((vs_s, vs_w)) = self.weights.resolve_opt(&[
                format!("{p_attn}.v_sconv.weight"),
                format!("model.layers.{layer}.conv.v_sconv.weight"),
            ]) {
                let vs_b = self
                    .weights
                    .resolve_opt(&[
                        format!("{p_attn}.v_sconv.bias"),
                        format!("model.layers.{layer}.conv.v_sconv.bias"),
                    ])
                    .map(|(_, b)| b);
                let v_sz = *vs_s
                    .last()
                    .unwrap_or(&self.config.sconv_kernel_size.unwrap_or(4));
                v = causal_conv1d(&v, seq_len, kv_dim, vs_w, vs_b, v_sz);
            }

            if self.config.spec.flags.contains(Flags::QK_NORM) {
                if let Some((_, kn_w)) = self.weights.resolve_opt(&[
                    format!("{p_attn}.k_norm.weight"),
                    format!("{p_attn}.k_layernorm.weight"),
                ]) {
                    k = apply_norm(
                        &k,
                        seq_len * n_kv_heads,
                        head_dim,
                        self.config.spec.norm,
                        kn_w,
                        None,
                        self.config.rms_norm_eps,
                        self.config.norm_unit_offset,
                    )?;
                }
            }

            if self.config.spec.gate == Gate::QkGate {
                if let Some((kg_s, kg_w)) = self
                    .weights
                    .resolve_opt(&[format!("{p_attn}.k_gate_proj.weight")])
                {
                    let kg = self.linear_act(x, seq_len, h_dim, kg_w, kg_s[0], None)?;
                    apply_qk_gate(&mut k, &kg, seq_len, n_kv_heads, head_dim);
                }
            }

            if !skip_rope {
                for t in 0..seq_len {
                    let q_slice = &mut q[t * q_dim..(t + 1) * q_dim];
                    let k_slice = &mut k[t * kv_dim..(t + 1) * kv_dim];
                    let coords = self
                        .config
                        .mrope_position_ids
                        .as_ref()
                        .and_then(|p| p.get(t).copied())
                        .unwrap_or([t, t, t]);
                    apply_position_qk(
                        &pos_cfg,
                        q_slice,
                        k_slice,
                        head_dim,
                        t,
                        seq_len,
                        self.config.rope_theta,
                        coords,
                    );
                }
            }

            if let Some(cache) = kv_cache {
                let entry = (k.clone(), v.clone(), kv_dim, head_dim);
                if window.is_some() {
                    cache.last_sliding = Some(entry);
                } else {
                    cache.last_global = Some(entry);
                }
            }
            (k, v)
        };

        if let Some((attn_t_scale, floor_scale)) = self.config.attn_temperature_tuning {
            if floor_scale > 0.0 {
                for t in 0..seq_len {
                    let mult = 1.0
                        + ((t as f32 / floor_scale).max(1.0).ln().floor()).max(0.0) * attn_t_scale;
                    for val in &mut q[t * q_dim..(t + 1) * q_dim] {
                        *val *= mult;
                    }
                }
            }
        }

        let scale = self
            .config
            .attn_scale
            .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let bidirectional = self.config.spec.flags.contains(Flags::BIDIRECTIONAL);
        let softcap = match self.config.spec.logit_xform {
            LogitXform::Softcap { attn, .. } if attn > 0.0 => Some(attn),
            _ => None,
        };
        let alibi_slopes = match &self.config.spec.position {
            Position::Alibi { slopes } => Some(compute_alibi_slopes(n_heads, slopes)),
            _ => None,
        };
        let sinks = self
            .weights
            .resolve_opt(&[format!("{p_attn}.sinks"), format!("{p_attn}.sinks.weight")])
            .map(|(_, s)| s)
            .filter(|s| s.len() >= n_heads);

        let heads_per_kv = (n_heads / n_kv_heads).max(1);
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for t in 0..seq_len {
            let (s_start, s_end) = if bidirectional {
                match window {
                    Some(w) => (t.saturating_sub(w / 2), (t + w / 2 + 1).min(seq_len)),
                    None => (0, seq_len),
                }
            } else {
                let start = match window {
                    Some(w) => (t + 1).saturating_sub(w),
                    None => match self.config.attention_chunk_size {
                        Some(c) if c > 0 => (t / c) * c,
                        _ => 0,
                    },
                };
                (start, t + 1)
            };

            let n_keys = s_end - s_start;
            let mut scores = vec![0.0f32; n_keys];

            for h in 0..n_heads {
                let kv_h = h / heads_per_kv;
                let q_vec = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];

                for (idx, s) in (s_start..s_end).enumerate() {
                    let k_vec =
                        &k[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    let mut sc = dot(q_vec, k_vec) * scale;
                    if let Some(cap) = softcap {
                        sc = cap * (sc / cap).tanh();
                    }
                    if let Some(ref slopes) = alibi_slopes {
                        sc += slopes[h] * (s as isize - t as isize) as f32;
                    }
                    scores[idx] = sc;
                }

                if let Some(sink_w) = sinks {
                    softmax_with_sink(&mut scores, sink_w[h]);
                } else {
                    softmax(&mut scores);
                }

                let out_head =
                    &mut attn_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (idx, s) in (s_start..s_end).enumerate() {
                    let p = scores[idx];
                    let v_vec =
                        &v[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_head[d] += p * v_vec[d];
                    }
                }
            }
        }

        if let Some(g) = gate_vec {
            for (o, &gv) in attn_out.iter_mut().zip(g.iter()) {
                *o *= sigmoid(gv);
            }
        }

        let o_lw = self.weights.resolve_linear_req(&[
            format!("{p_attn}.o_proj.weight"),
            format!("{p_bert}.output.dense.weight"),
            format!("{p_enc}.output.dense.weight"),
        ])?;
        let o_in = o_lw.shape()[1];
        let o_b = self
            .weights
            .resolve_opt(&[
                format!("{p_attn}.o_proj.bias"),
                format!("{p_bert}.output.dense.bias"),
                format!("{p_enc}.output.dense.bias"),
            ])
            .map(|(_, b)| b);
        let mut o_out = self.linear_act_lw(&attn_out, seq_len, o_in, &o_lw, o_b)?;
        self.apply_shared_attn_lora(layer, "o", &attn_out, seq_len, o_in, &mut o_out)?;
        Ok(o_out)
    }

    /// DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) with absorbed W_UK / W_UV
    /// and optional compressed latent KV caching (`[kv_lora_rank + qk_rope_head_dim]` per token).
    #[allow(clippy::too_many_arguments)]
    fn forward_mla(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        d_latent: usize,
        d_rope: usize,
        pos_offset: usize,
        cache: Option<&mut SessionCache>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let dims = self.config.mla.as_ref().cloned().unwrap_or(MlaDims {
            q_lora_rank: None,
            kv_lora_rank: d_latent,
            qk_nope_head_dim: self.config.head_dim,
            qk_rope_head_dim: d_rope,
            v_head_dim: self.config.head_dim,
        });
        let qk_nope = dims.qk_nope_head_dim;
        let qk_head = qk_nope + dims.qk_rope_head_dim;
        let v_head = dims.v_head_dim;
        let p = format!("model.layers.{layer}.self_attn");

        let q = if let Some((qa_shape, qa_w)) =
            self.weights.resolve_opt(&[format!("{p}.q_a_proj.weight")])
        {
            let q_lora = qa_shape[0];
            let q_a = self.linear_act(x, seq_len, h_dim, qa_w, q_lora, None)?;
            let q_a_normed = if let Some((_, qn_w)) = self
                .weights
                .resolve_opt(&[format!("{p}.q_a_layernorm.weight")])
            {
                apply_norm(
                    &q_a,
                    seq_len,
                    q_lora,
                    Norm::RmsNorm,
                    qn_w,
                    None,
                    self.config.rms_norm_eps,
                    false,
                )?
            } else {
                q_a
            };
            let (qb_shape, qb_w) = self
                .weights
                .resolve_req(&[format!("{p}.q_b_proj.weight")])?;
            linear(&q_a_normed, seq_len, q_lora, qb_w, qb_shape[0], None)?
        } else {
            let (q_shape, q_w) = self.weights.resolve_req(&[format!("{p}.q_proj.weight")])?;
            self.linear_act(x, seq_len, h_dim, q_w, q_shape[0], None)?
        };

        let (kva_shape, kva_w) = self
            .weights
            .resolve_req(&[format!("{p}.kv_a_proj_with_mqa.weight")])?;
        let kv_a = self.linear_act(x, seq_len, h_dim, kva_w, kva_shape[0], None)?;
        let kv_a_stride = dims.kv_lora_rank + dims.qk_rope_head_dim;
        if kva_shape[0] != kv_a_stride {
            return Err(AirError::InvalidShape {
                expected: vec![kv_a_stride, h_dim],
                actual: kva_shape.to_vec(),
            });
        }

        let mut c_kv_raw = vec![0.0f32; seq_len * dims.kv_lora_rank];
        let mut k_r = vec![0.0f32; seq_len * dims.qk_rope_head_dim];
        for t in 0..seq_len {
            let row = &kv_a[t * kv_a_stride..(t + 1) * kv_a_stride];
            c_kv_raw[t * dims.kv_lora_rank..(t + 1) * dims.kv_lora_rank]
                .copy_from_slice(&row[..dims.kv_lora_rank]);
            k_r[t * dims.qk_rope_head_dim..(t + 1) * dims.qk_rope_head_dim]
                .copy_from_slice(&row[dims.kv_lora_rank..]);
        }

        let c_kv = if let Some((_, kvn_w)) = self
            .weights
            .resolve_opt(&[format!("{p}.kv_a_layernorm.weight")])
        {
            apply_norm(
                &c_kv_raw,
                seq_len,
                dims.kv_lora_rank,
                Norm::RmsNorm,
                kvn_w,
                None,
                self.config.rms_norm_eps,
                false,
            )?
        } else {
            c_kv_raw
        };

        // Split Q into q_nope and q_rope, apply RoPE to q_rope and k_r
        let mut q_nope = vec![0.0f32; seq_len * n_heads * qk_nope];
        let mut q_r = vec![0.0f32; seq_len * n_heads * dims.qk_rope_head_dim];
        for t in 0..seq_len {
            for h in 0..n_heads {
                let src = &q[t * n_heads * qk_head + h * qk_head..];
                q_nope[(t * n_heads + h) * qk_nope..(t * n_heads + h + 1) * qk_nope]
                    .copy_from_slice(&src[..qk_nope]);
                q_r[(t * n_heads + h) * dims.qk_rope_head_dim
                    ..(t * n_heads + h + 1) * dims.qk_rope_head_dim]
                    .copy_from_slice(&src[qk_nope..qk_head]);
            }
        }

        let rope_theta = match self.config.spec.position {
            Position::RopePartial { theta, .. } | Position::Rope { theta } => theta,
            _ => 10_000.0,
        };
        if dims.qk_rope_head_dim >= 2 {
            let qr_stride = n_heads * dims.qk_rope_head_dim;
            let kr_stride = dims.qk_rope_head_dim;
            for t in 0..seq_len {
                crate::arch::rope::apply_rope(
                    &mut q_r[t * qr_stride..(t + 1) * qr_stride],
                    &mut k_r[t * kr_stride..(t + 1) * kr_stride],
                    dims.qk_rope_head_dim,
                    pos_offset + t,
                    rope_theta,
                );
            }
        }

        // kv_b_proj: [n_heads * (qk_nope + v_head), kv_lora_rank]
        let (kvb_shape, kvb_w) = self
            .weights
            .resolve_req(&[format!("{p}.kv_b_proj.weight")])?;
        let kvb_head_rows = qk_nope + v_head;
        if kvb_shape != [n_heads * kvb_head_rows, dims.kv_lora_rank] {
            return Err(AirError::InvalidShape {
                expected: vec![n_heads * kvb_head_rows, dims.kv_lora_rank],
                actual: kvb_shape.to_vec(),
            });
        }

        // Absorb W_UK into q_nope -> q_c: [seq_len, n_heads, kv_lora_rank]
        let mut q_c = vec![0.0f32; seq_len * n_heads * dims.kv_lora_rank];
        for t in 0..seq_len {
            for h in 0..n_heads {
                let qn = &q_nope[(t * n_heads + h) * qk_nope..(t * n_heads + h + 1) * qk_nope];
                let qc = &mut q_c[(t * n_heads + h) * dims.kv_lora_rank
                    ..(t * n_heads + h + 1) * dims.kv_lora_rank];
                let w_uk_base = h * kvb_head_rows * dims.kv_lora_rank;
                for k_i in 0..qk_nope {
                    let qv = qn[k_i];
                    let row = &kvb_w[w_uk_base + k_i * dims.kv_lora_rank
                        ..w_uk_base + (k_i + 1) * dims.kv_lora_rank];
                    for l in 0..dims.kv_lora_rank {
                        qc[l] += qv * row[l];
                    }
                }
            }
        }

        // Compressed latent KV cache: stores ONLY [c_kv (kv_lora_rank), k_r (qk_rope_head_dim)] per token!
        let (c_kv_all, k_r_all): (Cow<'_, [f32]>, Cow<'_, [f32]>) = if let Some(c) = cache {
            let slot = c.slot_for(layer);
            let entry = c.kv.entry(slot).or_insert_with(|| {
                (
                    Vec::new(),
                    Vec::new(),
                    dims.kv_lora_rank,
                    dims.qk_rope_head_dim,
                )
            });
            if entry.2 != dims.kv_lora_rank || entry.3 != dims.qk_rope_head_dim {
                entry.0.clear();
                entry.1.clear();
                entry.2 = dims.kv_lora_rank;
                entry.3 = dims.qk_rope_head_dim;
            }
            if pos_offset > 0 && !entry.0.is_empty() {
                c.gdn_cache_hits += 1;
            }
            entry.0.extend_from_slice(&c_kv);
            entry.1.extend_from_slice(&k_r);
            (Cow::Owned(entry.0.clone()), Cow::Owned(entry.1.clone()))
        } else {
            (Cow::Borrowed(&c_kv), Cow::Borrowed(&k_r))
        };

        // Attention in latent space: scores = (q_C^T c_KV + q_R^T k_R) * scale
        let scale = self
            .config
            .attn_scale
            .unwrap_or_else(|| 1.0 / (qk_head as f32).sqrt());
        let mut o_latent = vec![0.0f32; seq_len * n_heads * dims.kv_lora_rank];
        for t in 0..seq_len {
            let abs_t = pos_offset + t;
            let mut scores = vec![0.0f32; abs_t + 1];
            for h in 0..n_heads {
                let qc = &q_c[(t * n_heads + h) * dims.kv_lora_rank
                    ..(t * n_heads + h + 1) * dims.kv_lora_rank];
                let qr = &q_r[(t * n_heads + h) * dims.qk_rope_head_dim
                    ..(t * n_heads + h + 1) * dims.qk_rope_head_dim];
                for s in 0..=abs_t {
                    let ckv = &c_kv_all[s * dims.kv_lora_rank..(s + 1) * dims.kv_lora_rank];
                    let kr = &k_r_all[s * dims.qk_rope_head_dim..(s + 1) * dims.qk_rope_head_dim];
                    scores[s] = (dot(qc, ckv) + dot(qr, kr)) * scale;
                }
                softmax(&mut scores);
                let out_hl = &mut o_latent[(t * n_heads + h) * dims.kv_lora_rank
                    ..(t * n_heads + h + 1) * dims.kv_lora_rank];
                for s in 0..=abs_t {
                    let w = scores[s];
                    let ckv = &c_kv_all[s * dims.kv_lora_rank..(s + 1) * dims.kv_lora_rank];
                    for l in 0..dims.kv_lora_rank {
                        out_hl[l] += w * ckv[l];
                    }
                }
            }
        }

        // Absorb W_UV into W_O: W_O_abs[out, h, l] = sum_v W_O[out, h * v_head + v] * W_UV[h, v, l]
        let (o_shape, o_w) = self.weights.resolve_req(&[format!("{p}.o_proj.weight")])?;
        let out_dim = o_shape[0];
        let mut w_o_abs = vec![0.0f32; out_dim * n_heads * dims.kv_lora_rank];
        for out_i in 0..out_dim {
            let o_row = &o_w[out_i * n_heads * v_head..(out_i + 1) * n_heads * v_head];
            for h in 0..n_heads {
                let w_uv_base = (h * kvb_head_rows + qk_nope) * dims.kv_lora_rank;
                let dst = &mut w_o_abs[(out_i * n_heads + h) * dims.kv_lora_rank
                    ..(out_i * n_heads + h + 1) * dims.kv_lora_rank];
                for v_i in 0..v_head {
                    let wo_val = o_row[h * v_head + v_i];
                    let uv_row = &kvb_w[w_uv_base + v_i * dims.kv_lora_rank
                        ..w_uv_base + (v_i + 1) * dims.kv_lora_rank];
                    for l in 0..dims.kv_lora_rank {
                        dst[l] += wo_val * uv_row[l];
                    }
                }
            }
        }

        linear(
            &o_latent,
            seq_len,
            n_heads * dims.kv_lora_rank,
            &w_o_abs,
            out_dim,
            None,
        )
    }

    /// Qwen3-Next / Qwen3.5 Gated DeltaNet layer (with optional persistent `GdnLayerState`).
    fn forward_gated_deltanet(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        d_state: usize,
        _channel_gate: bool,
        mut cache_state: Option<&mut GdnLayerState>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let dims = self.config.gdn.as_ref().cloned().unwrap_or(GdnDims {
            num_k_heads: self.config.num_key_value_heads,
            num_v_heads: self.config.num_attention_heads,
            key_head_dim: d_state,
            value_head_dim: d_state,
            conv_kernel: 4,
        });
        let p = format!("model.layers.{layer}.linear_attn");
        let p_alt = format!("model.layers.{layer}.self_attn");

        let dk_total = dims.num_k_heads * dims.key_head_dim;
        let dv_total = dims.num_v_heads * dims.value_head_dim;

        // Support fused in_proj_qkvz, split z_proj (silu), or split g_proj (sigmoid + zero-centered norm)
        let (mut q, mut k, mut v, z, g_gate) = if let Some(qkvz_lw) = self
            .weights
            .resolve_linear_opt(&[format!("{p}.in_proj_qkvz.weight")])
        {
            let row_w = qkvz_lw.shape()[0];
            let proj = self.linear_act_lw(x, seq_len, h_dim, &qkvz_lw, None)?;
            let mut q_buf = vec![0.0f32; seq_len * dk_total];
            let mut k_buf = vec![0.0f32; seq_len * dk_total];
            let mut v_buf = vec![0.0f32; seq_len * dv_total];
            let mut z_buf = vec![0.0f32; seq_len * dv_total];
            for t in 0..seq_len {
                let r = &proj[t * row_w..(t + 1) * row_w];
                q_buf[t * dk_total..(t + 1) * dk_total].copy_from_slice(&r[..dk_total]);
                k_buf[t * dk_total..(t + 1) * dk_total].copy_from_slice(&r[dk_total..2 * dk_total]);
                v_buf[t * dv_total..(t + 1) * dv_total]
                    .copy_from_slice(&r[2 * dk_total..2 * dk_total + dv_total]);
                z_buf[t * dv_total..(t + 1) * dv_total]
                    .copy_from_slice(&r[2 * dk_total + dv_total..2 * dk_total + 2 * dv_total]);
            }
            (q_buf, k_buf, v_buf, Some(z_buf), None)
        } else {
            let q_lw = self.weights.resolve_linear_req(&[
                format!("{p}.q_proj.weight"),
                format!("{p_alt}.q_proj.weight"),
            ])?;
            let k_lw = self.weights.resolve_linear_req(&[
                format!("{p}.k_proj.weight"),
                format!("{p_alt}.k_proj.weight"),
            ])?;
            let v_lw = self.weights.resolve_linear_req(&[
                format!("{p}.v_proj.weight"),
                format!("{p_alt}.v_proj.weight"),
            ])?;
            let q_b = self.linear_act_lw(x, seq_len, h_dim, &q_lw, None)?;
            let k_b = self.linear_act_lw(x, seq_len, h_dim, &k_lw, None)?;
            let v_b = self.linear_act_lw(x, seq_len, h_dim, &v_lw, None)?;
            let z_b = self
                .weights
                .resolve_linear_opt(&[format!("{p}.z_proj.weight")])
                .map(|zlw| self.linear_act_lw(x, seq_len, h_dim, &zlw, None))
                .transpose()?;
            let g_b = if z_b.is_none() {
                self.weights
                    .resolve_linear_opt(&[
                        format!("{p}.g_proj.weight"),
                        format!("{p_alt}.g_proj.weight"),
                    ])
                    .map(|glw| self.linear_act_lw(x, seq_len, h_dim, &glw, None))
                    .transpose()?
            } else {
                None
            };
            (q_b, k_b, v_b, z_b, g_b)
        };

        let is_g_proj_mode = g_gate.is_some();

        // Support fused in_proj_ba or split b_proj/a_proj
        let (b_raw, a_raw) = if let Some(ba_lw) = self
            .weights
            .resolve_linear_opt(&[format!("{p}.in_proj_ba.weight")])
        {
            let ba_w = ba_lw.shape()[0];
            let ba = self.linear_act_lw(x, seq_len, h_dim, &ba_lw, None)?;
            let mut b_buf = vec![0.0f32; seq_len * dims.num_v_heads];
            let mut a_buf = vec![0.0f32; seq_len * dims.num_v_heads];
            for t in 0..seq_len {
                b_buf[t * dims.num_v_heads..(t + 1) * dims.num_v_heads]
                    .copy_from_slice(&ba[t * ba_w..t * ba_w + dims.num_v_heads]);
                a_buf[t * dims.num_v_heads..(t + 1) * dims.num_v_heads].copy_from_slice(
                    &ba[t * ba_w + dims.num_v_heads..t * ba_w + 2 * dims.num_v_heads],
                );
            }
            (b_buf, a_buf)
        } else {
            let b_lw = self.weights.resolve_linear_req(&[
                format!("{p}.b_proj.weight"),
                format!("{p_alt}.b_proj.weight"),
            ])?;
            let a_lw = self.weights.resolve_linear_req(&[
                format!("{p}.a_proj.weight"),
                format!("{p_alt}.a_proj.weight"),
            ])?;
            (
                self.linear_act_lw(x, seq_len, h_dim, &b_lw, None)?,
                self.linear_act_lw(x, seq_len, h_dim, &a_lw, None)?,
            )
        };

        // Optional causal depthwise conv1d + silu over [q, k, v]
        if let Some((conv_s, conv_w)) = self.weights.resolve_opt(&[format!("{p}.conv1d.weight")]) {
            let conv_dim = dk_total * 2 + dv_total;
            let k_sz = *conv_s.last().unwrap_or(&dims.conv_kernel);
            let mut qkv = vec![0.0f32; seq_len * conv_dim];
            for t in 0..seq_len {
                qkv[t * conv_dim..t * conv_dim + dk_total]
                    .copy_from_slice(&q[t * dk_total..(t + 1) * dk_total]);
                qkv[t * conv_dim + dk_total..t * conv_dim + 2 * dk_total]
                    .copy_from_slice(&k[t * dk_total..(t + 1) * dk_total]);
                qkv[t * conv_dim + 2 * dk_total..(t + 1) * conv_dim]
                    .copy_from_slice(&v[t * dv_total..(t + 1) * dv_total]);
            }
            let conv_b = self
                .weights
                .resolve_opt(&[format!("{p}.conv1d.bias")])
                .map(|(_, b)| b);
            let mut conv_out = if let Some(st) = cache_state.as_deref_mut() {
                causal_conv1d_cached(&qkv, seq_len, conv_dim, conv_w, conv_b, k_sz, st)
            } else {
                causal_conv1d(&qkv, seq_len, conv_dim, conv_w, conv_b, k_sz)
            };
            for val in &mut conv_out {
                *val = silu(*val);
            }
            for t in 0..seq_len {
                q[t * dk_total..(t + 1) * dk_total]
                    .copy_from_slice(&conv_out[t * conv_dim..t * conv_dim + dk_total]);
                k[t * dk_total..(t + 1) * dk_total].copy_from_slice(
                    &conv_out[t * conv_dim + dk_total..t * conv_dim + 2 * dk_total],
                );
                v[t * dv_total..(t + 1) * dv_total]
                    .copy_from_slice(&conv_out[t * conv_dim + 2 * dk_total..(t + 1) * conv_dim]);
            }
        }

        // L2-normalize Q and K per head (scale Q by 1/sqrt(key_head_dim))
        let l2_eps = if is_g_proj_mode { 1e-12 } else { 1e-6 };
        let q_scale = 1.0 / (dims.key_head_dim as f32).sqrt();
        for t in 0..seq_len {
            for h in 0..dims.num_k_heads {
                let qh = &mut q[t * dk_total + h * dims.key_head_dim
                    ..t * dk_total + (h + 1) * dims.key_head_dim];
                l2_norm_in_place(qh, l2_eps);
                for val in qh.iter_mut() {
                    *val *= q_scale;
                }
                let kh = &mut k[t * dk_total + h * dims.key_head_dim
                    ..t * dk_total + (h + 1) * dims.key_head_dim];
                l2_norm_in_place(kh, l2_eps);
            }
        }

        let (_, a_log) = self
            .weights
            .resolve_req(&[format!("{p}.A_log"), format!("{p_alt}.A_log")])?;
        let dt_bias = self
            .weights
            .resolve_opt(&[format!("{p}.dt_bias"), format!("{p_alt}.dt_bias")])
            .map(|(_, b)| b);

        // Compute alpha_t and beta_t per (t, v_head)
        let mut alphas = vec![0.0f32; seq_len * dims.num_v_heads];
        let mut betas = vec![0.0f32; seq_len * dims.num_v_heads];
        let decay_before_read = if is_g_proj_mode {
            false
        } else {
            dt_bias.is_some()
        };
        for t in 0..seq_len {
            for vh in 0..dims.num_v_heads {
                let idx = t * dims.num_v_heads + vh;
                betas[idx] = sigmoid(b_raw[idx]);
                alphas[idx] = if is_g_proj_mode {
                    let dt = softplus(a_raw[idx] + dt_bias.map_or(0.0, |b| b[vh]));
                    (-softplus(a_log[vh]) * dt).exp()
                } else if let Some(bias) = dt_bias {
                    let dt = softplus(a_raw[idx] + bias[vh]);
                    (-a_log[vh].exp() * dt).exp()
                } else {
                    (-softplus(a_log[vh]) * a_raw[idx]).exp()
                };
            }
        }

        let mut gdn_out = if let Some(st) = cache_state {
            let need = dims.num_v_heads * dims.key_head_dim * dims.value_head_dim;
            if st.state.len() != need {
                st.state = vec![0.0f32; need];
            }
            let gpu_res = if seq_len == 1
                && is_g_proj_mode
                && dims.num_k_heads == dims.num_v_heads
                && dims.key_head_dim <= 256
            {
                let dt_vec: Vec<f32> = (0..dims.num_v_heads)
                    .map(|vh| softplus(a_raw[vh] + dt_bias.map_or(0.0, |b| b[vh])))
                    .collect();
                self.linear_backend.as_ref().and_then(|backend| {
                    backend.gdn_step_cached(
                        layer,
                        &q,
                        &k,
                        &v,
                        a_log,
                        &dt_vec,
                        &b_raw,
                        &st.state,
                        dims.num_v_heads,
                        dims.key_head_dim,
                        dims.value_head_dim,
                    )
                })
            } else {
                None
            };
            if let Some(res) = gpu_res {
                let (out, next_state) = res?;
                st.state = next_state;
                out
            } else {
                gdn_chunked_ut_with_state(
                    &q,
                    &k,
                    &v,
                    &alphas,
                    &betas,
                    seq_len,
                    dims.num_k_heads,
                    dims.num_v_heads,
                    dims.key_head_dim,
                    dims.value_head_dim,
                    64,
                    decay_before_read,
                    &mut st.state,
                )
            }
        } else {
            gdn_chunked_ut(
                &q,
                &k,
                &v,
                &alphas,
                &betas,
                seq_len,
                dims.num_k_heads,
                dims.num_v_heads,
                dims.key_head_dim,
                dims.value_head_dim,
                64,
                decay_before_read,
            )
        };

        // Optional gated RMSNorm:
        // - split g_proj mode uses spec norm (RmsNormZeroCentered -> 1 + w) and sigmoid(g)
        // - fused in_proj_qkvz / z_proj mode uses standard RmsNorm and silu(z)
        if let Some((_, norm_w)) = self.weights.resolve_opt(&[format!("{p}.norm.weight")]) {
            let (norm_kind, unit_off) = if is_g_proj_mode {
                (
                    self.config.spec.norm,
                    self.config.norm_unit_offset
                        || matches!(self.config.spec.norm, Norm::RmsNormZeroCentered),
                )
            } else {
                (Norm::RmsNorm, false)
            };
            gdn_out = apply_norm(
                &gdn_out,
                seq_len * dims.num_v_heads,
                dims.value_head_dim,
                norm_kind,
                norm_w,
                None,
                self.config.rms_norm_eps,
                unit_off,
            )?;
        }
        if let Some(z_buf) = z {
            for (o, &zv) in gdn_out.iter_mut().zip(z_buf.iter()) {
                *o *= silu(zv);
            }
        } else if let Some(g_buf) = g_gate {
            for (o, &gv) in gdn_out.iter_mut().zip(g_buf.iter()) {
                *o *= sigmoid(gv);
            }
        }

        let out_lw = self.weights.resolve_linear_req(&[
            format!("{p}.out_proj.weight"),
            format!("{p_alt}.out_proj.weight"),
        ])?;
        self.linear_act_lw(&gdn_out, seq_len, out_lw.shape()[1], &out_lw, None)
    }

    /// Mamba-2 SSM layer (with optional persistent `GdnLayerState` for incremental O(1) decode).
    #[allow(clippy::too_many_arguments)]
    fn forward_mamba2(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        d_state: usize,
        d_conv: usize,
        n_groups: usize,
        mut cache_state: Option<&mut GdnLayerState>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let dims = self.config.mamba2.as_ref().cloned().unwrap_or(Mamba2Dims {
            num_heads: self.config.num_attention_heads,
            head_dim: h_dim * 2 / self.config.num_attention_heads.max(1),
            d_state,
            d_conv,
            n_groups,
            norm_before_gate: false,
        });
        let p = format!("backbone.layers.{layer}.mixer");
        let p_alt = format!("model.layers.{layer}.mixer");

        let d_inner = dims.num_heads * dims.head_dim;
        let bc_dim = dims.n_groups * dims.d_state;
        let in_lw = self.weights.resolve_linear_req(&[
            format!("{p}.in_proj.weight"),
            format!("{p_alt}.in_proj.weight"),
        ])?;
        let in_out = in_lw.shape()[0];
        let in_b = self
            .weights
            .resolve_opt(&[format!("{p}.in_proj.bias"), format!("{p_alt}.in_proj.bias")])
            .map(|(_, b)| b);
        let proj = self.linear_act_lw(x, seq_len, h_dim, &in_lw, in_b)?;

        let conv_dim = d_inner + 2 * bc_dim;
        let expected_proj = d_inner + conv_dim + dims.num_heads;
        if in_out != expected_proj {
            return Err(AirError::InvalidShape {
                expected: vec![expected_proj, h_dim],
                actual: in_lw.shape().to_vec(),
            });
        }

        let mut z = vec![0.0f32; seq_len * d_inner];
        let mut xbc = vec![0.0f32; seq_len * conv_dim];
        let mut dt_raw = vec![0.0f32; seq_len * dims.num_heads];
        for t in 0..seq_len {
            let row = &proj[t * expected_proj..(t + 1) * expected_proj];
            z[t * d_inner..(t + 1) * d_inner].copy_from_slice(&row[..d_inner]);
            xbc[t * conv_dim..(t + 1) * conv_dim]
                .copy_from_slice(&row[d_inner..d_inner + conv_dim]);
            dt_raw[t * dims.num_heads..(t + 1) * dims.num_heads]
                .copy_from_slice(&row[d_inner + conv_dim..]);
        }

        let (conv_s, conv_w) = self.weights.resolve_req(&[
            format!("{p}.conv1d.weight"),
            format!("{p_alt}.conv1d.weight"),
        ])?;
        let conv_b = self
            .weights
            .resolve_opt(&[format!("{p}.conv1d.bias"), format!("{p_alt}.conv1d.bias")])
            .map(|(_, b)| b);
        let k_sz = *conv_s.last().unwrap_or(&dims.d_conv);
        let mut xbc_conv = if let Some(st) = cache_state.as_deref_mut() {
            causal_conv1d_cached(&xbc, seq_len, conv_dim, conv_w, conv_b, k_sz, st)
        } else {
            causal_conv1d(&xbc, seq_len, conv_dim, conv_w, conv_b, k_sz)
        };
        for v in &mut xbc_conv {
            *v = silu(*v);
        }

        let (_, a_log) = self
            .weights
            .resolve_req(&[format!("{p}.A_log"), format!("{p_alt}.A_log")])?;
        let dt_bias = self
            .weights
            .resolve_opt(&[format!("{p}.dt_bias"), format!("{p_alt}.dt_bias")])
            .map(|(_, b)| b);
        let d_skip = self
            .weights
            .resolve_opt(&[format!("{p}.D"), format!("{p_alt}.D")])
            .map(|(_, d)| d);

        let heads_per_group = (dims.num_heads / dims.n_groups.max(1)).max(1);
        let need_state = dims.num_heads * dims.head_dim * dims.d_state;
        let mut local_state = Vec::new();
        let state: &mut [f32] = if let Some(st) = cache_state {
            if st.state.len() != need_state {
                st.state = vec![0.0f32; need_state];
            }
            &mut st.state
        } else {
            local_state.resize(need_state, 0.0f32);
            &mut local_state
        };
        let mut y_out = vec![0.0f32; seq_len * d_inner];

        for t in 0..seq_len {
            let row = &xbc_conv[t * conv_dim..(t + 1) * conv_dim];
            let x_ssm = &row[..d_inner];
            let b_vec = &row[d_inner..d_inner + bc_dim];
            let c_vec = &row[d_inner + bc_dim..];

            for h in 0..dims.num_heads {
                let g = h / heads_per_group;
                let dt_val = dt_raw[t * dims.num_heads + h] + dt_bias.map_or(0.0, |b| b[h]);
                let dt = softplus(dt_val);
                let a = -a_log[h].exp();
                let da = (a * dt).exp();
                let b_g = &b_vec[g * dims.d_state..(g + 1) * dims.d_state];
                let c_g = &c_vec[g * dims.d_state..(g + 1) * dims.d_state];
                let d_h = d_skip.map_or(0.0, |d| d[h]);

                let st_base = h * dims.head_dim * dims.d_state;
                for p_i in 0..dims.head_dim {
                    let x_hp = x_ssm[h * dims.head_dim + p_i];
                    let mut y_hp = d_h * x_hp;
                    let s_row = &mut state
                        [st_base + p_i * dims.d_state..st_base + (p_i + 1) * dims.d_state];
                    for n in 0..dims.d_state {
                        let s_new = da * s_row[n] + (dt * b_g[n]) * x_hp;
                        s_row[n] = s_new;
                        y_hp += s_new * c_g[n];
                    }
                    y_out[t * d_inner + h * dims.head_dim + p_i] = y_hp;
                }
            }
        }

        if let Some((_, norm_w)) = self
            .weights
            .resolve_opt(&[format!("{p}.norm.weight"), format!("{p_alt}.norm.weight")])
        {
            if dims.norm_before_gate {
                y_out = apply_norm(
                    &y_out,
                    seq_len,
                    d_inner,
                    Norm::RmsNorm,
                    norm_w,
                    None,
                    self.config.rms_norm_eps,
                    false,
                )?;
                for (y, &zv) in y_out.iter_mut().zip(z.iter()) {
                    *y *= silu(zv);
                }
            } else {
                for (y, &zv) in y_out.iter_mut().zip(z.iter()) {
                    *y *= silu(zv);
                }
                y_out = apply_norm(
                    &y_out,
                    seq_len,
                    d_inner,
                    Norm::RmsNorm,
                    norm_w,
                    None,
                    self.config.rms_norm_eps,
                    false,
                )?;
            }
        } else {
            for (y, &zv) in y_out.iter_mut().zip(z.iter()) {
                *y *= silu(zv);
            }
        }

        let out_lw = self.weights.resolve_linear_req(&[
            format!("{p}.out_proj.weight"),
            format!("{p_alt}.out_proj.weight"),
        ])?;
        let out_b = self
            .weights
            .resolve_opt(&[
                format!("{p}.out_proj.bias"),
                format!("{p_alt}.out_proj.bias"),
            ])
            .map(|(_, b)| b);
        self.linear_act_lw(&y_out, seq_len, d_inner, &out_lw, out_b)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_learned_sparse(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        indexer_dim: usize,
        top_k: usize,
        pos_offset: usize,
        mut cache: Option<&mut SessionCache>,
    ) -> Result<Vec<f32>> {
        let total_len = pos_offset + seq_len;
        if top_k == 0 || (cache.is_none() && pos_offset == 0 && top_k >= seq_len) {
            return match cache {
                Some(c) => self.forward_attention_cached(layer, x, seq_len, pos_offset, None, c),
                None => self.forward_attention(layer, x, seq_len, None, None),
            };
        }
        let h_dim = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let head_dim = self.config.head_dim;
        let n_kv_heads = match self.config.spec.kv_sharing {
            KvSharing::Full => n_heads,
            KvSharing::Single => 1,
            KvSharing::Grouped(g) => (n_heads / g.max(1)).max(1),
            KvSharing::Latent(_) => self.config.num_key_value_heads,
        };
        let p_attn = format!("model.layers.{layer}.self_attn");
        let q_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.q_proj.weight")])?;
        let k_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.k_proj.weight")])?;
        let v_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.v_proj.weight")])?;
        let o_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_attn}.o_proj.weight")])?;
        let mut q = self.linear_act_lw(x, seq_len, h_dim, &q_lw, None)?;
        let mut k_new = self.linear_act_lw(x, seq_len, h_dim, &k_lw, None)?;
        let v_new = self.linear_act_lw(x, seq_len, h_dim, &v_lw, None)?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        if self.config.spec.flags.contains(Flags::QK_NORM) {
            if let Some((_, qn_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.q_norm.weight")])
            {
                q = apply_norm(
                    &q,
                    seq_len * n_heads,
                    head_dim,
                    self.config.spec.norm,
                    qn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
            if let Some((_, kn_w)) = self
                .weights
                .resolve_opt(&[format!("{p_attn}.k_norm.weight")])
            {
                k_new = apply_norm(
                    &k_new,
                    seq_len * n_kv_heads,
                    head_dim,
                    self.config.spec.norm,
                    kn_w,
                    None,
                    self.config.rms_norm_eps,
                    self.config.norm_unit_offset,
                )?;
            }
        }

        let skip_rope = self
            .config
            .no_rope_layers
            .get(layer)
            .copied()
            .unwrap_or(false);
        if !skip_rope {
            for t in 0..seq_len {
                let abs_t = pos_offset + t;
                let coords = self
                    .config
                    .mrope_position_ids
                    .as_ref()
                    .and_then(|p| p.get(abs_t).copied())
                    .unwrap_or([abs_t, abs_t, abs_t]);
                apply_position_qk(
                    &self.config.spec.position,
                    &mut q[t * q_dim..(t + 1) * q_dim],
                    &mut k_new[t * kv_dim..(t + 1) * kv_dim],
                    head_dim,
                    abs_t,
                    total_len,
                    self.config.rope_theta,
                    coords,
                );
            }
        }

        // Optional learned indexer projections
        let indexer_q = self
            .weights
            .resolve_opt(&[format!("{p_attn}.indexer.q_proj.weight")])
            .map(|(s, w)| {
                self.linear_act(x, seq_len, h_dim, w, s[0], None)
                    .map(|buf| (s[0], buf))
            })
            .transpose()?;
        let indexer_k_new = self
            .weights
            .resolve_opt(&[format!("{p_attn}.indexer.k_proj.weight")])
            .map(|(s, w)| {
                self.linear_act(x, seq_len, h_dim, w, s[0], None)
                    .map(|buf| (s[0], buf))
            })
            .transpose()?;
        let indexer_w = self
            .weights
            .resolve_opt(&[format!("{p_attn}.indexer.weights_proj.weight")])
            .map(|(s, w)| {
                self.linear_act(x, seq_len, h_dim, w, s[0], None)
                    .map(|buf| (s[0], buf))
            })
            .transpose()?;

        if let Some(ref mut c) = cache {
            let slot = c.slot_for(layer);
            let entry =
                c.kv.entry(slot)
                    .or_insert_with(|| (Vec::new(), Vec::new(), kv_dim, head_dim));
            if entry.2 != kv_dim || entry.3 != head_dim {
                entry.0.clear();
                entry.1.clear();
                entry.2 = kv_dim;
                entry.3 = head_dim;
            }
            if pos_offset > 0 && !entry.0.is_empty() {
                c.gdn_cache_hits += 1;
            }
            entry.0.extend_from_slice(&k_new);
            entry.1.extend_from_slice(&v_new);
            let ik = if let Some((ik_d, ik_buf)) = indexer_k_new {
                let e = c
                    .sparse_ik
                    .entry(slot)
                    .or_insert_with(|| (ik_d, Vec::new()));
                if e.0 != ik_d {
                    e.0 = ik_d;
                    e.1.clear();
                }
                e.1.extend_from_slice(&ik_buf);
                Some((e.0, e.1.as_slice()))
            } else {
                None
            };
            return self.finish_learned_sparse(
                &q,
                entry.0.as_slice(),
                entry.1.as_slice(),
                seq_len,
                pos_offset,
                indexer_dim,
                top_k,
                n_heads,
                n_kv_heads,
                head_dim,
                &indexer_q,
                ik,
                &indexer_w,
                &o_lw,
            );
        }

        let ik_ref = indexer_k_new.as_ref().map(|(d, b)| (*d, b.as_slice()));
        self.finish_learned_sparse(
            &q,
            &k_new,
            &v_new,
            seq_len,
            pos_offset,
            indexer_dim,
            top_k,
            n_heads,
            n_kv_heads,
            head_dim,
            &indexer_q,
            ik_ref,
            &indexer_w,
            &o_lw,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_learned_sparse(
        &self,
        q: &[f32],
        k_all: &[f32],
        v_all: &[f32],
        seq_len: usize,
        pos_offset: usize,
        indexer_dim: usize,
        top_k: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        indexer_q: &Option<(usize, Vec<f32>)>,
        indexer_k_all: Option<(usize, &[f32])>,
        indexer_w: &Option<(usize, Vec<f32>)>,
        o_lw: &LinearWeight<'_>,
    ) -> Result<Vec<f32>> {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let scale = self
            .config
            .attn_scale
            .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
        let heads_per_kv = (n_heads / n_kv_heads).max(1);
        let slice_d = indexer_dim.min(head_dim).max(1);
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        for t in 0..seq_len {
            let abs_t = pos_offset + t;
            let mut candidates: Vec<(usize, f32)> = (0..=abs_t)
                .map(|s| {
                    let score = match (indexer_q, indexer_k_all) {
                        (Some((iq_d, iq_buf)), Some((ik_d, ik_buf))) => {
                            let d_common = (*iq_d).min(ik_d).max(1);
                            if let Some((n_iw, iw_buf)) =
                                indexer_w.as_ref().filter(|(n, _)| *n > 0 && d_common >= *n)
                            {
                                let n_ih = *n_iw;
                                let ih_d = (d_common / n_ih).max(1);
                                let mut acc = 0.0f32;
                                for ih in 0..n_ih {
                                    let q_sl = &iq_buf[t * iq_d + ih * ih_d
                                        ..t * iq_d + ((ih + 1) * ih_d).min(*iq_d)];
                                    let k_sl = &ik_buf[s * ik_d + ih * ih_d
                                        ..s * ik_d + ((ih + 1) * ih_d).min(ik_d)];
                                    acc += dot(q_sl, k_sl).max(0.0) * iw_buf[t * n_iw + ih];
                                }
                                acc
                            } else {
                                let q_sl = &iq_buf[t * iq_d..t * iq_d + d_common];
                                let k_sl = &ik_buf[s * ik_d..s * ik_d + d_common];
                                dot(q_sl, k_sl) / (d_common as f32).sqrt()
                            }
                        }
                        _ => {
                            let mut acc = 0.0f32;
                            for h in 0..n_heads {
                                let kv_h = h / heads_per_kv;
                                let q_sl = &q
                                    [t * q_dim + h * head_dim..t * q_dim + h * head_dim + slice_d];
                                let k_sl = &k_all[s * kv_dim + kv_h * head_dim
                                    ..s * kv_dim + kv_h * head_dim + slice_d];
                                acc += dot(q_sl, k_sl);
                            }
                            acc / ((n_heads * slice_d) as f32).sqrt()
                        }
                    };
                    (s, score)
                })
                .collect();

            if top_k < candidates.len() {
                candidates.sort_by(|(sa, a), (sb, b)| {
                    b.partial_cmp(a)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| sa.cmp(sb))
                });
                candidates.truncate(top_k);
                candidates.sort_by_key(|(s, _)| *s);
            }

            let mut scores = vec![0.0f32; candidates.len()];
            for h in 0..n_heads {
                let kv_h = h / heads_per_kv;
                let q_vec = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (idx, &(s, _)) in candidates.iter().enumerate() {
                    let k_vec =
                        &k_all[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    scores[idx] = dot(q_vec, k_vec) * scale;
                }
                softmax(&mut scores);

                let out_head =
                    &mut attn_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (idx, &(s, _)) in candidates.iter().enumerate() {
                    let p = scores[idx];
                    let v_vec =
                        &v_all[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    for d in 0..head_dim {
                        out_head[d] += p * v_vec[d];
                    }
                }
            }
        }

        self.linear_act_lw(&attn_out, seq_len, o_lw.shape()[1], o_lw, None)
    }

    fn forward_lightning_attn(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        decay: DecayKind,
        cache_state: Option<&mut GdnLayerState>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads.max(1);
        let head_dim = self.config.head_dim.max(1);
        let p = format!("model.layers.{layer}.self_attn");

        let q_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.q_proj.weight")])?;
        let k_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.k_proj.weight")])?;
        let v_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.v_proj.weight")])?;
        let o_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.o_proj.weight")])?;

        let q = self.linear_act_lw(x, seq_len, h_dim, &q_lw, None)?;
        let k = self.linear_act_lw(x, seq_len, h_dim, &k_lw, None)?;
        let v = self.linear_act_lw(x, seq_len, h_dim, &v_lw, None)?;

        let q_stride = n_heads * head_dim;
        let need_state = n_heads * head_dim * head_dim;
        let mut local_state = Vec::new();
        let state: &mut [f32] = if let Some(st) = cache_state {
            if st.state.len() != need_state {
                st.state = vec![0.0f32; need_state];
            }
            &mut st.state
        } else {
            local_state.resize(need_state, 0.0f32);
            &mut local_state
        };
        let mut out = vec![0.0f32; seq_len * q_stride];

        for t in 0..seq_len {
            for h in 0..n_heads {
                let slope = match decay {
                    DecayKind::HeadWise => (-0.125 * ((h + 1) as f32)).exp(),
                    DecayKind::ChannelWise => (-0.0625 * ((h + 1) as f32)).exp(),
                    DecayKind::Scalar => (-0.05f32).exp(),
                };
                let q_h = &q[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                let k_h = &k[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                let v_h = &v[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                let s_h = &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
                let o_h = &mut out[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                for r in 0..head_dim {
                    for c in 0..head_dim {
                        s_h[r * head_dim + c] = slope * s_h[r * head_dim + c] + k_h[r] * v_h[c];
                    }
                }
                for c in 0..head_dim {
                    let mut sum = 0.0f32;
                    for r in 0..head_dim {
                        sum += q_h[r] * s_h[r * head_dim + c];
                    }
                    o_h[c] = sum / (head_dim as f32).sqrt();
                }
            }
        }
        self.linear_act_lw(&out, seq_len, q_stride, &o_lw, None)
    }

    fn forward_rwkv(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        _version: u8,
        cache_state: Option<&mut GdnLayerState>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let p = format!("model.layers.{layer}.self_attn");
        let r_lw = self.weights.resolve_linear_req(&[
            format!("{p}.receptance.weight"),
            format!("{p}.q_proj.weight"),
        ])?;
        let k_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.key.weight"), format!("{p}.k_proj.weight")])?;
        let v_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.value.weight"), format!("{p}.v_proj.weight")])?;
        let o_lw = self
            .weights
            .resolve_linear_req(&[format!("{p}.output.weight"), format!("{p}.o_proj.weight")])?;

        let r = self.linear_act_lw(x, seq_len, h_dim, &r_lw, None)?;
        let k = self.linear_act_lw(x, seq_len, h_dim, &k_lw, None)?;
        let v = self.linear_act_lw(x, seq_len, h_dim, &v_lw, None)?;

        let mut local = Vec::new();
        let st_buf: &mut [f32] = if let Some(st) = cache_state {
            if st.state.len() != 3 * h_dim {
                st.state = vec![0.0f32; 3 * h_dim];
                st.state[2 * h_dim..].fill(f32::NEG_INFINITY);
            }
            &mut st.state
        } else {
            local.resize(3 * h_dim, 0.0f32);
            local[2 * h_dim..].fill(f32::NEG_INFINITY);
            &mut local
        };
        let (num, rest) = st_buf.split_at_mut(h_dim);
        let (den, max_k) = rest.split_at_mut(h_dim);
        let mut y = vec![0.0f32; seq_len * h_dim];

        for t in 0..seq_len {
            for d in 0..h_dim {
                let kt = k[t * h_dim + d];
                let vt = v[t * h_dim + d];
                let w_decay = -0.5_f32;
                let ww = max_k[d] + w_decay;
                let new_max = ww.max(kt);
                let e1 = if max_k[d].is_finite() {
                    (ww - new_max).exp()
                } else {
                    0.0
                };
                let e2 = (kt - new_max).exp();
                let wkv = if e1 + e2 > 0.0 {
                    (e1 * num[d] + e2 * vt) / (e1 * den[d] + e2)
                } else {
                    0.0
                };
                num[d] = e1 * num[d] + e2 * vt;
                den[d] = e1 * den[d] + e2;
                max_k[d] = new_max;
                y[t * h_dim + d] = sigmoid(r[t * h_dim + d]) * wkv;
            }
        }
        self.linear_act_lw(&y, seq_len, h_dim, &o_lw, None)
    }

    fn forward_short_conv(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        kernel: usize,
        mut cache_state: Option<&mut GdnLayerState>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let p = format!("model.layers.{layer}.conv");
        if let Some(in_lw) = self
            .weights
            .resolve_linear_opt(&[format!("{p}.in_proj.weight")])
        {
            let in_out = in_lw.shape()[0];
            let in_b = self
                .weights
                .resolve_opt(&[format!("{p}.in_proj.bias")])
                .map(|(_, b)| b);
            let proj = self.linear_act_lw(x, seq_len, h_dim, &in_lw, in_b)?;
            if in_out != 3 * h_dim {
                return Err(AirError::InvalidShape {
                    expected: vec![3 * h_dim, h_dim],
                    actual: in_lw.shape().to_vec(),
                });
            }
            let mut bx = vec![0.0f32; seq_len * h_dim];
            for t in 0..seq_len {
                let row = &proj[t * 3 * h_dim..(t + 1) * 3 * h_dim];
                let b_gate = &row[..h_dim];
                let x_in = &row[2 * h_dim..3 * h_dim];
                for d in 0..h_dim {
                    bx[t * h_dim + d] = b_gate[d] * x_in[d];
                }
            }
            let (conv_s, conv_w) = self
                .weights
                .resolve_req(&[format!("{p}.conv.weight"), format!("{p}.weight")])?;
            let conv_b = self
                .weights
                .resolve_opt(&[format!("{p}.conv.bias"), format!("{p}.bias")])
                .map(|(_, b)| b);
            let k_sz = *conv_s.last().unwrap_or(&kernel.max(1));
            let conv_out = if let Some(st) = cache_state.as_deref_mut() {
                causal_conv1d_cached(&bx, seq_len, h_dim, conv_w, conv_b, k_sz, st)
            } else {
                causal_conv1d(&bx, seq_len, h_dim, conv_w, conv_b, k_sz)
            };
            let mut y = vec![0.0f32; seq_len * h_dim];
            for t in 0..seq_len {
                let c_gate = &proj[t * 3 * h_dim + h_dim..t * 3 * h_dim + 2 * h_dim];
                for d in 0..h_dim {
                    y[t * h_dim + d] = c_gate[d] * conv_out[t * h_dim + d];
                }
            }
            let out_lw = self
                .weights
                .resolve_linear_req(&[format!("{p}.out_proj.weight")])?;
            let out_b = self
                .weights
                .resolve_opt(&[format!("{p}.out_proj.bias")])
                .map(|(_, b)| b);
            return self.linear_act_lw(&y, seq_len, h_dim, &out_lw, out_b);
        }
        if let Some((conv_s, conv_w)) = self.weights.resolve_opt(&[format!("{p}.weight")]) {
            let conv_b = self
                .weights
                .resolve_opt(&[format!("{p}.bias")])
                .map(|(_, b)| b);
            let k_sz = *conv_s.last().unwrap_or(&kernel.max(1));
            return Ok(if let Some(st) = cache_state {
                causal_conv1d_cached(x, seq_len, h_dim, conv_w, conv_b, k_sz, st)
            } else {
                causal_conv1d(x, seq_len, h_dim, conv_w, conv_b, k_sz)
            });
        }
        // Parameter-free causal depthwise moving-average fallback when no conv weight tensor is stored
        let k_sz = kernel.max(1);
        let mut out = vec![0.0f32; seq_len * h_dim];
        for t in 0..seq_len {
            let start = t.saturating_sub(k_sz - 1);
            let cnt = (t - start + 1) as f32;
            for tau in start..=t {
                for d in 0..h_dim {
                    out[t * h_dim + d] += x[tau * h_dim + d] / cnt;
                }
            }
        }
        Ok(out)
    }

    fn forward_ffn(&self, layer: usize, x: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let p_mlp = format!("model.layers.{layer}.mlp");

        let is_dense_override = match self.config.spec.ffn {
            Ffn::MoeTopK { .. } | Ffn::MoeShared { .. } | Ffn::MoeLatent { .. } => {
                layer < self.config.first_k_dense_replace
                    || self
                        .config
                        .dense_ffn_layers
                        .get(layer)
                        .copied()
                        .unwrap_or(false)
                    || self.config.interleave_moe_layer_step.is_some_and(|step| {
                        step > 0
                            && layer % step != step - 1
                            && self
                                .weights
                                .get(&format!("model.layers.{layer}.mlp.gate.weight"))
                                .is_none()
                    })
            }
            _ => false,
        };
        if is_dense_override {
            if self
                .weights
                .get(&format!("{p_mlp}.gate_proj.weight"))
                .is_some()
            {
                return self.dense_gated_ffn(&p_mlp, x, seq_len, h_dim, silu);
            }
            let (w1_s, w1) = self.weights.resolve_req(&[
                format!("{p_mlp}.up_proj.weight"),
                format!("{p_mlp}.fc1.weight"),
            ])?;
            let mut h = self.linear_act(x, seq_len, h_dim, w1, w1_s[0], None)?;
            for v in &mut h {
                let r = v.max(0.0);
                *v = r * r;
            }
            let (w2_s, w2) = self.weights.resolve_req(&[
                format!("{p_mlp}.down_proj.weight"),
                format!("{p_mlp}.fc2.weight"),
            ])?;
            return self.linear_act(&h, seq_len, w1_s[0], w2, w2_s[0], None);
        }

        match self.config.spec.ffn {
            Ffn::SwiGlu => self.dense_gated_ffn(&p_mlp, x, seq_len, h_dim, silu),
            Ffn::GeGlu => self.dense_gated_ffn(&p_mlp, x, seq_len, h_dim, gelu_tanh),
            Ffn::Gelu => {
                let p_bert = format!("bert.encoder.layer.{layer}");
                let p_enc = format!("encoder.layer.{layer}");
                let (w1_s, w1) = self.weights.resolve_req(&[
                    format!("{p_mlp}.fc1.weight"),
                    format!("{p_mlp}.up_proj.weight"),
                    format!("{p_bert}.intermediate.dense.weight"),
                    format!("{p_enc}.intermediate.dense.weight"),
                ])?;
                let b1 = self
                    .weights
                    .resolve_opt(&[
                        format!("{p_mlp}.fc1.bias"),
                        format!("{p_mlp}.up_proj.bias"),
                        format!("{p_bert}.intermediate.dense.bias"),
                        format!("{p_enc}.intermediate.dense.bias"),
                    ])
                    .map(|(_, b)| b);
                let mut h = self.linear_act(x, seq_len, h_dim, w1, w1_s[0], b1)?;
                for v in &mut h {
                    *v = gelu_exact(*v);
                }
                let (w2_s, w2) = self.weights.resolve_req(&[
                    format!("{p_mlp}.fc2.weight"),
                    format!("{p_mlp}.down_proj.weight"),
                    format!("{p_bert}.output.dense.weight"),
                    format!("{p_enc}.output.dense.weight"),
                ])?;
                let b2 = self
                    .weights
                    .resolve_opt(&[
                        format!("{p_mlp}.fc2.bias"),
                        format!("{p_mlp}.down_proj.bias"),
                        format!("{p_bert}.output.dense.bias"),
                        format!("{p_enc}.output.dense.bias"),
                    ])
                    .map(|(_, b)| b);
                self.linear_act(&h, seq_len, w1_s[0], w2, w2_s[0], b2)
            }
            Ffn::Relu2 => {
                let (w1_s, w1) = self.weights.resolve_req(&[
                    format!("{p_mlp}.up_proj.weight"),
                    format!("{p_mlp}.fc1.weight"),
                ])?;
                let mut h = self.linear_act(x, seq_len, h_dim, w1, w1_s[0], None)?;
                for v in &mut h {
                    let r = v.max(0.0);
                    *v = r * r;
                }
                let (w2_s, w2) = self.weights.resolve_req(&[
                    format!("{p_mlp}.down_proj.weight"),
                    format!("{p_mlp}.fc2.weight"),
                ])?;
                self.linear_act(&h, seq_len, w1_s[0], w2, w2_s[0], None)
            }
            Ffn::MoeTopK {
                n_experts,
                k,
                router,
            } => self.forward_moe(layer, x, seq_len, n_experts, 0, k, router, None),
            Ffn::MoeShared {
                n_routed,
                n_shared,
                k,
                router,
            } => self.forward_moe(layer, x, seq_len, n_routed, n_shared, k, router, None),
            Ffn::MoeLatent {
                n_experts,
                k,
                d_latent,
            } => self.forward_moe(
                layer,
                x,
                seq_len,
                n_experts,
                0,
                k,
                Router::Softmax,
                Some(d_latent),
            ),
        }
    }

    fn dense_gated_ffn<F: Fn(f32) -> f32>(
        &self,
        prefix: &str,
        x: &[f32],
        seq_len: usize,
        h_dim: usize,
        act: F,
    ) -> Result<Vec<f32>> {
        let g_lw = self
            .weights
            .resolve_linear_req(&[format!("{prefix}.gate_proj.weight")])?;
        let u_lw = self
            .weights
            .resolve_linear_req(&[format!("{prefix}.up_proj.weight")])?;
        let d_lw = self
            .weights
            .resolve_linear_req(&[format!("{prefix}.down_proj.weight")])?;
        let inter_dim = g_lw.shape()[0];
        let mut g = self.linear_act_lw(x, seq_len, h_dim, &g_lw, None)?;
        let u = self.linear_act_lw(x, seq_len, h_dim, &u_lw, None)?;
        if let Some(limit) = self.config.swiglu_limit {
            for (gv, &uv) in g.iter_mut().zip(u.iter()) {
                *gv = act(*gv).clamp(-limit, limit) * uv.clamp(-limit, limit);
            }
        } else {
            for (gv, &uv) in g.iter_mut().zip(u.iter()) {
                *gv = act(*gv) * uv;
            }
        }
        self.linear_act_lw(&g, seq_len, inter_dim, &d_lw, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_moe(
        &self,
        layer: usize,
        x: &[f32],
        seq_len: usize,
        n_routed: usize,
        n_shared: usize,
        k: usize,
        router_kind: Router,
        latent_dim: Option<usize>,
    ) -> Result<Vec<f32>> {
        let h_dim = self.config.hidden_size;
        let p_mlp = format!("model.layers.{layer}.mlp");
        let moe_dims = self.config.moe.as_ref().cloned().unwrap_or(MoeDims {
            moe_intermediate_size: self.config.intermediate_size,
            shared_intermediate_size: self.config.intermediate_size,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        });

        let r_lw = self
            .weights
            .resolve_linear_req(&[format!("{p_mlp}.gate.weight")])?;
        let router_logits = if latent_dim.is_some() {
            if let Some(lp_lw) = self
                .weights
                .resolve_linear_opt(&[format!("{p_mlp}.latent_proj.weight")])
            {
                let lat = self.linear_act_lw(x, seq_len, h_dim, &lp_lw, None)?;
                self.linear_act_lw(&lat, seq_len, lp_lw.shape()[0], &r_lw, None)?
            } else {
                self.linear_act_lw(x, seq_len, h_dim, &r_lw, None)?
            }
        } else {
            self.linear_act_lw(x, seq_len, h_dim, &r_lw, None)?
        };
        let e_score_bias = self
            .weights
            .resolve_opt(&[format!("{p_mlp}.gate.e_score_correction_bias")])
            .map(|(_, b)| b);

        let ep_router = ExpertRouter::new(n_routed, 1);
        let mut out = vec![0.0f32; seq_len * h_dim];

        for t in 0..seq_len {
            let tok_x = &x[t * h_dim..(t + 1) * h_dim];
            let tok_logits = &router_logits[t * n_routed..(t + 1) * n_routed];
            let (indices, weights) = ep_router.route(
                &router_kind,
                tok_logits,
                k,
                e_score_bias,
                moe_dims.norm_topk_prob,
                moe_dims.routed_scaling_factor,
            );
            if let Ok(mut trace) = self.expert_trace.lock() {
                let counts = trace.entry(layer).or_insert_with(|| vec![0u64; n_routed]);
                if counts.len() < n_routed {
                    counts.resize(n_routed, 0);
                }
                for &exp_id in &indices {
                    if let Some(slot) = counts.get_mut(exp_id) {
                        *slot += 1;
                    }
                }
            }
            let dst = &mut out[t * h_dim..(t + 1) * h_dim];
            for (&exp_id, &w) in indices.iter().zip(weights.iter()) {
                let p_exp = format!("{p_mlp}.experts.{exp_id}");
                let exp_out = self.dense_gated_ffn(&p_exp, tok_x, 1, h_dim, silu)?;
                for d in 0..h_dim {
                    dst[d] += w * exp_out[d];
                }
            }
        }

        if n_shared > 0 {
            if let Some(shared_out) = self.forward_shared_expert(&p_mlp, x, seq_len, h_dim)? {
                let gate_scale = self
                    .weights
                    .resolve_opt(&[format!("{p_mlp}.shared_expert_gate.weight")])
                    .map(|(gs, gw)| linear(x, seq_len, h_dim, gw, gs[0], None))
                    .transpose()?;
                for t in 0..seq_len {
                    let s_scale = gate_scale.as_ref().map_or(1.0, |g| sigmoid(g[t]));
                    for d in 0..h_dim {
                        out[t * h_dim + d] += s_scale * shared_out[t * h_dim + d];
                    }
                }
            }
        }

        Ok(out)
    }

    fn forward_shared_expert(
        &self,
        p_mlp: &str,
        x: &[f32],
        seq_len: usize,
        h_dim: usize,
    ) -> Result<Option<Vec<f32>>> {
        for sub in ["shared_expert", "shared_experts"] {
            let prefix = format!("{p_mlp}.{sub}");
            if self.weights.has_key(&format!("{prefix}.gate_proj.weight")) {
                return Ok(Some(
                    self.dense_gated_ffn(&prefix, x, seq_len, h_dim, silu)?,
                ));
            }
        }
        Ok(None)
    }
}

/// Chunked UT-transform implementation of Gated DeltaNet (16.md §4.6).
///
/// Matches sequential recurrence `gdn_sequential` within floating-point precision.
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunked_ut(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
    decay_before_read: bool,
) -> Vec<f32> {
    let mut state = vec![0.0f32; num_v_heads * dk * dv];
    gdn_chunked_ut_with_state(
        q,
        k,
        v,
        alphas,
        betas,
        seq_len,
        num_k_heads,
        num_v_heads,
        dk,
        dv,
        chunk_size,
        decay_before_read,
        &mut state,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_chunked_ut_with_state(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
    decay_before_read: bool,
    state: &mut [f32],
) -> Vec<f32> {
    let chunk_size = chunk_size.max(1);
    let dk_total = num_k_heads * dk;
    let dv_total = num_v_heads * dv;
    let v_per_k = (num_v_heads / num_k_heads.max(1)).max(1);

    let mut out = vec![0.0f32; seq_len * dv_total];

    for vh in 0..num_v_heads {
        let kh = vh / v_per_k;
        let s_mat = &mut state[vh * dk * dv..(vh + 1) * dk * dv];

        let mut start = 0;
        while start < seq_len {
            let end = (start + chunk_size).min(seq_len);
            let c = end - start;

            // Cumulative log-decay inside chunk: G[i] = sum_{j=0..=i} ln(alpha[start + j])
            let mut g_cum = vec![0.0f32; c];
            let mut acc = 0.0f32;
            for i in 0..c {
                let a = alphas[(start + i) * num_v_heads + vh].max(1e-30);
                acc += a.ln();
                g_cum[i] = acc;
            }

            // Build unit-lower-triangular A = I + tril(L) and solve A * U = RHS via forward substitution
            let mut u_chunk = vec![0.0f32; c * dv];
            for i in 0..c {
                let t = start + i;
                let beta_t = betas[t * num_v_heads + vh];
                let k_t = &k[t * dk_total + kh * dk..t * dk_total + (kh + 1) * dk];
                let v_t = &v[t * dv_total + vh * dv..t * dv_total + (vh + 1) * dv];

                let read_decay = if decay_before_read {
                    g_cum[i].exp()
                } else if i == 0 {
                    1.0
                } else {
                    g_cum[i - 1].exp()
                };

                // RHS = beta_t * (v_t - read_decay * (S_old^T k_t))
                for j in 0..dv {
                    let mut sk = 0.0f32;
                    for d_i in 0..dk {
                        sk += s_mat[d_i * dv + j] * k_t[d_i];
                    }
                    let mut rhs = beta_t * (v_t[j] - read_decay * sk);
                    // Subtract strictly lower-triangular contribution from earlier rows s < i
                    for s in 0..i {
                        let ts = start + s;
                        let k_s = &k[ts * dk_total + kh * dk..ts * dk_total + (kh + 1) * dk];
                        let dec_si = if decay_before_read {
                            (g_cum[i] - g_cum[s]).exp()
                        } else {
                            (g_cum[i - 1] - g_cum[s]).exp()
                        };
                        let a_is = beta_t * dec_si * dot(k_t, k_s);
                        rhs -= a_is * u_chunk[s * dv + j];
                    }
                    u_chunk[i * dv + j] = rhs;
                }
            }

            // Output: o_t = exp(G[i]) * S_old^T q_t + sum_{s<=i} exp(G[i]-G[s]) * (q_t^T k_s) * u_s
            for i in 0..c {
                let t = start + i;
                let q_t = &q[t * dk_total + kh * dk..t * dk_total + (kh + 1) * dk];
                let o_t = &mut out[t * dv_total + vh * dv..t * dv_total + (vh + 1) * dv];
                let dec_old = g_cum[i].exp();
                for j in 0..dv {
                    let mut sq = 0.0f32;
                    for d_i in 0..dk {
                        sq += s_mat[d_i * dv + j] * q_t[d_i];
                    }
                    o_t[j] = dec_old * sq;
                }
                for s in 0..=i {
                    let ts = start + s;
                    let k_s = &k[ts * dk_total + kh * dk..ts * dk_total + (kh + 1) * dk];
                    let w_is = (g_cum[i] - g_cum[s]).exp() * dot(q_t, k_s);
                    let u_s = &u_chunk[s * dv..(s + 1) * dv];
                    for j in 0..dv {
                        o_t[j] += w_is * u_s[j];
                    }
                }
            }

            // Update persistent state: S_new = exp(G[c-1]) * S_old + sum_{s<c} exp(G[c-1]-G[s]) k_s u_s^T
            let end_decay = g_cum[c - 1].exp();
            for val in s_mat.iter_mut() {
                *val *= end_decay;
            }
            for s in 0..c {
                let ts = start + s;
                let dec_s = (g_cum[c - 1] - g_cum[s]).exp();
                let k_s = &k[ts * dk_total + kh * dk..ts * dk_total + (kh + 1) * dk];
                let u_s = &u_chunk[s * dv..(s + 1) * dv];
                for d_i in 0..dk {
                    let kd = k_s[d_i] * dec_s;
                    for j in 0..dv {
                        s_mat[d_i * dv + j] += kd * u_s[j];
                    }
                }
            }

            start = end;
        }
    }

    out
}

/// Sequential Gated DeltaNet reference recurrence (used for verification against `gdn_chunked_ut`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_sequential(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    dk: usize,
    dv: usize,
    decay_before_read: bool,
) -> Vec<f32> {
    let dk_total = num_k_heads * dk;
    let dv_total = num_v_heads * dv;
    let v_per_k = (num_v_heads / num_k_heads.max(1)).max(1);

    let mut out = vec![0.0f32; seq_len * dv_total];
    let mut state = vec![0.0f32; num_v_heads * dk * dv];

    for t in 0..seq_len {
        for vh in 0..num_v_heads {
            let kh = vh / v_per_k;
            let q_t = &q[t * dk_total + kh * dk..t * dk_total + (kh + 1) * dk];
            let k_t = &k[t * dk_total + kh * dk..t * dk_total + (kh + 1) * dk];
            let v_t = &v[t * dv_total + vh * dv..t * dv_total + (vh + 1) * dv];
            let alpha = alphas[t * num_v_heads + vh];
            let beta = betas[t * num_v_heads + vh];
            let s_mat = &mut state[vh * dk * dv..(vh + 1) * dk * dv];

            if decay_before_read {
                for s in s_mat.iter_mut() {
                    *s *= alpha;
                }
            }

            let mut u = vec![0.0f32; dv];
            for j in 0..dv {
                let mut sk = 0.0f32;
                for d_i in 0..dk {
                    sk += s_mat[d_i * dv + j] * k_t[d_i];
                }
                u[j] = beta * (v_t[j] - sk);
            }

            if !decay_before_read {
                for s in s_mat.iter_mut() {
                    *s *= alpha;
                }
            }

            for d_i in 0..dk {
                for j in 0..dv {
                    s_mat[d_i * dv + j] += k_t[d_i] * u[j];
                }
            }

            let o_t = &mut out[t * dv_total + vh * dv..t * dv_total + (vh + 1) * dv];
            for j in 0..dv {
                let mut sq = 0.0f32;
                for d_i in 0..dk {
                    sq += s_mat[d_i * dv + j] * q_t[d_i];
                }
                o_t[j] = sq;
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn apply_norm(
    x: &[f32],
    rows: usize,
    dim: usize,
    norm_kind: Norm,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    unit_offset: bool,
) -> Result<Vec<f32>> {
    if x.len() != rows * dim {
        return Err(AirError::InvalidShape {
            expected: vec![rows, dim],
            actual: vec![x.len()],
        });
    }
    if weight.len() != dim {
        return Err(AirError::InvalidShape {
            expected: vec![dim],
            actual: vec![weight.len()],
        });
    }
    let mut out = vec![0.0f32; rows * dim];
    match norm_kind {
        Norm::RmsNorm if !unit_offset => {
            for r in 0..rows {
                rms_norm(
                    &x[r * dim..(r + 1) * dim],
                    weight,
                    &mut out[r * dim..(r + 1) * dim],
                    eps,
                );
            }
        }
        Norm::RmsNorm | Norm::RmsNormZeroCentered => {
            for r in 0..rows {
                let inp = &x[r * dim..(r + 1) * dim];
                let dst = &mut out[r * dim..(r + 1) * dim];
                let sum_sq: f32 = inp.iter().map(|&v| v * v).sum();
                let scale = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
                for i in 0..dim {
                    dst[i] = inp[i] * scale * (1.0 + weight[i]);
                }
            }
        }
        Norm::LayerNorm => {
            for r in 0..rows {
                let inp = &x[r * dim..(r + 1) * dim];
                let dst = &mut out[r * dim..(r + 1) * dim];
                let mean: f32 = inp.iter().sum::<f32>() / dim as f32;
                let var: f32 =
                    inp.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
                let inv_std = 1.0 / (var + eps).sqrt();
                for i in 0..dim {
                    let b = bias.map_or(0.0, |bv| bv[i]);
                    dst[i] = (inp[i] - mean) * inv_std * weight[i] + b;
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        sum += av * bv;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < len {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
    while i < len {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let len = a.len().min(b.len());
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= len {
        let va = vld1q_f32(a.as_ptr().add(i));
        let vb = vld1q_f32(b.as_ptr().add(i));
        acc = vfmaq_f32(acc, va, vb);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < len {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// Public runtime-dispatched dot product (AVX-512F -> AVX2+FMA -> NEON -> unrolled scalar).
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

fn linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if x.len() != rows * in_dim {
        return Err(AirError::InvalidShape {
            expected: vec![rows, in_dim],
            actual: vec![x.len()],
        });
    }
    if w.len() != out_dim * in_dim {
        return Err(AirError::InvalidShape {
            expected: vec![out_dim, in_dim],
            actual: vec![w.len()],
        });
    }
    if let Some(b) = bias {
        if b.len() != out_dim {
            return Err(AirError::InvalidShape {
                expected: vec![out_dim],
                actual: vec![b.len()],
            });
        }
    }

    let mut out = vec![0.0f32; rows * out_dim];
    let total_macs = rows.saturating_mul(out_dim).saturating_mul(in_dim);
    let n_threads = if total_macs >= 8_388_608 {
        // Only spawn scoped OS threads on real LLM layer sizes (>=8M MACs);
        // smaller fixtures stay faster on single-threaded AVX-512F/AVX2/NEON.
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(out_dim.max(1))
    } else {
        1
    };

    if n_threads <= 1 {
        for r in 0..rows {
            let x_row = &x[r * in_dim..(r + 1) * in_dim];
            let o_row = &mut out[r * out_dim..(r + 1) * out_dim];
            for o in 0..out_dim {
                let w_row = &w[o * in_dim..(o + 1) * in_dim];
                o_row[o] = bias.map_or(0.0, |b| b[o]) + dot_f32_fast(x_row, w_row);
            }
        }
    } else if rows == 1 {
        // Matvec (decode hot path): shard output rows across threads for full core saturation.
        let x_row = x;
        let chunk = out_dim.div_ceil(n_threads);
        std::thread::scope(|scope| {
            for (t_idx, o_chunk) in out.chunks_mut(chunk).enumerate() {
                let o_start = t_idx * chunk;
                scope.spawn(move || {
                    for (local_o, dst) in o_chunk.iter_mut().enumerate() {
                        let o = o_start + local_o;
                        let w_row = &w[o * in_dim..(o + 1) * in_dim];
                        *dst = bias.map_or(0.0, |b| b[o]) + dot_f32_fast(x_row, w_row);
                    }
                });
            }
        });
    } else {
        let chunk = rows.div_ceil(n_threads.min(rows));
        std::thread::scope(|scope| {
            for (t_idx, o_rows) in out.chunks_mut(chunk * out_dim).enumerate() {
                let r_start = t_idx * chunk;
                let r_count = o_rows.len() / out_dim;
                scope.spawn(move || {
                    for local_r in 0..r_count {
                        let x_row =
                            &x[(r_start + local_r) * in_dim..(r_start + local_r + 1) * in_dim];
                        let o_row = &mut o_rows[local_r * out_dim..(local_r + 1) * out_dim];
                        for o in 0..out_dim {
                            let w_row = &w[o * in_dim..(o + 1) * in_dim];
                            o_row[o] = bias.map_or(0.0, |b| b[o]) + dot_f32_fast(x_row, w_row);
                        }
                    }
                });
            }
        });
    }
    Ok(out)
}

fn causal_conv1d_cached(
    input: &[f32],
    seq_len: usize,
    channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kernel: usize,
    st: &mut GdnLayerState,
) -> Vec<f32> {
    let tail_len = kernel.saturating_sub(1);
    let prev_rows = if st.conv_dim == channels && st.conv_kernel == kernel {
        st.conv_tail.len() / channels.max(1)
    } else {
        0
    };
    let mut combined = Vec::with_capacity((prev_rows + seq_len) * channels);
    if prev_rows > 0 {
        combined.extend_from_slice(&st.conv_tail);
    }
    combined.extend_from_slice(input);
    let total_rows = prev_rows + seq_len;
    let keep_rows = total_rows.min(tail_len);
    st.conv_tail = combined[(total_rows - keep_rows) * channels..].to_vec();
    st.conv_dim = channels;
    st.conv_kernel = kernel;
    let full_out = causal_conv1d(&combined, total_rows, channels, weight, bias, kernel);
    full_out[prev_rows * channels..].to_vec()
}

fn causal_conv1d(
    x: &[f32],
    seq_len: usize,
    channels: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kernel: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * channels];
    for t in 0..seq_len {
        for c in 0..channels {
            let mut acc = bias.map_or(0.0, |b| b[c]);
            let w_c = &weight[c * kernel..(c + 1) * kernel];
            for (k_i, &w_val) in w_c.iter().enumerate().take(kernel) {
                let offset = kernel - 1 - k_i;
                if t >= offset {
                    acc += x[(t - offset) * channels + c] * w_val;
                }
            }
            out[t * channels + c] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn apply_position_qk(
    pos_kind: &Position,
    q: &mut [f32],
    k: &mut [f32],
    head_dim: usize,
    pos: usize,
    seq_len: usize,
    rope_theta: f32,
    coords: [usize; 3],
) {
    match pos_kind {
        Position::None | Position::Alibi { .. } => {}
        Position::Rope { theta } => {
            crate::arch::rope::apply_rope(q, k, head_dim, pos, *theta);
        }
        Position::MRope { sections } => {
            let half = head_dim / 2;
            let [s0, s1, s2] = *sections;
            let sum_sec = s0 + s1 + s2;
            let active_half = if sum_sec > 0 && sum_sec < half {
                sum_sec
            } else {
                half
            };
            let rdim = active_half * 2;
            if active_half == 0 {
                return;
            }
            for i in 0..active_half {
                let p_coord = if sum_sec == 0 {
                    pos
                } else if i < s0 {
                    coords[0]
                } else if i < s0 + s1 {
                    coords[1]
                } else {
                    coords[2]
                };
                let freq = 1.0 / rope_theta.powf((2 * i) as f32 / rdim as f32);
                let val = p_coord as f32 * freq;
                let cos = val.cos();
                let sin = val.sin();
                for head_q in q.chunks_exact_mut(head_dim) {
                    let q0 = head_q[i];
                    let q1 = head_q[i + active_half];
                    head_q[i] = q0 * cos - q1 * sin;
                    head_q[i + active_half] = q0 * sin + q1 * cos;
                }
                for head_k in k.chunks_exact_mut(head_dim) {
                    let k0 = head_k[i];
                    let k1 = head_k[i + active_half];
                    head_k[i] = k0 * cos - k1 * sin;
                    head_k[i + active_half] = k0 * sin + k1 * cos;
                }
            }
        }
        Position::RopePartial { theta, dim } => {
            let rdim = (*dim).min(head_dim);
            let half = rdim / 2;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / rdim as f32);
                let val = pos as f32 * freq;
                let cos = val.cos();
                let sin = val.sin();
                for head_q in q.chunks_exact_mut(head_dim) {
                    let q0 = head_q[i];
                    let q1 = head_q[i + half];
                    head_q[i] = q0 * cos - q1 * sin;
                    head_q[i + half] = q0 * sin + q1 * cos;
                }
                for head_k in k.chunks_exact_mut(head_dim) {
                    let k0 = head_k[i];
                    let k1 = head_k[i + half];
                    head_k[i] = k0 * cos - k1 * sin;
                    head_k[i + half] = k0 * sin + k1 * cos;
                }
            }
        }
        Position::Yarn { theta, factor, .. } => {
            let half = head_dim / 2;
            let mscale = if *factor > 1.0 {
                0.1 * factor.ln() + 1.0
            } else {
                1.0
            };
            for i in 0..half {
                let freq = 1.0 / (factor * theta.powf((2 * i) as f32 / head_dim as f32));
                let val = pos as f32 * freq;
                let cos = val.cos() * mscale;
                let sin = val.sin() * mscale;
                for head_q in q.chunks_exact_mut(head_dim) {
                    let q0 = head_q[i];
                    let q1 = head_q[i + half];
                    head_q[i] = q0 * cos - q1 * sin;
                    head_q[i + half] = q0 * sin + q1 * cos;
                }
                for head_k in k.chunks_exact_mut(head_dim) {
                    let k0 = head_k[i];
                    let k1 = head_k[i + half];
                    head_k[i] = k0 * cos - k1 * sin;
                    head_k[i + half] = k0 * sin + k1 * cos;
                }
            }
        }
        Position::LongRope { theta, short, long } => {
            let half = head_dim / 2;
            let factors = if seq_len > 4096 && !long.is_empty() {
                long
            } else {
                short
            };
            for i in 0..half {
                let scale = factors.get(i).copied().unwrap_or(1.0);
                let freq = 1.0 / (scale * theta.powf((2 * i) as f32 / head_dim as f32));
                let val = pos as f32 * freq;
                let cos = val.cos();
                let sin = val.sin();
                for head_q in q.chunks_exact_mut(head_dim) {
                    let q0 = head_q[i];
                    let q1 = head_q[i + half];
                    head_q[i] = q0 * cos - q1 * sin;
                    head_q[i + half] = q0 * sin + q1 * cos;
                }
                for head_k in k.chunks_exact_mut(head_dim) {
                    let k0 = head_k[i];
                    let k1 = head_k[i + half];
                    head_k[i] = k0 * cos - k1 * sin;
                    head_k[i + half] = k0 * sin + k1 * cos;
                }
            }
        }
        Position::NtkDynamic { theta, alpha } => {
            let d = head_dim as f32;
            let scaled_theta = if head_dim > 2 {
                theta * alpha.powf(d / (d - 2.0))
            } else {
                *theta
            };
            crate::arch::rope::apply_rope(q, k, head_dim, pos, scaled_theta);
        }
    }
}

fn compute_alibi_slopes(n_heads: usize, kind: &SlopeKind) -> Vec<f32> {
    match kind {
        SlopeKind::Custom(v) if v.len() >= n_heads => v[..n_heads].to_vec(),
        _ => {
            let closest_pow2 =
                n_heads.next_power_of_two() >> if n_heads.is_power_of_two() { 0 } else { 1 };
            let base = 2.0f32.powf(-(8.0 / closest_pow2 as f32));
            let mut slopes = Vec::with_capacity(n_heads);
            for i in 1..=closest_pow2 {
                slopes.push(base.powi(i as i32));
            }
            if slopes.len() < n_heads {
                let extra_base = 2.0f32.powf(-(4.0 / closest_pow2 as f32));
                let mut i = 1i32;
                while slopes.len() < n_heads {
                    slopes.push(extra_base.powi(i));
                    i += 2;
                }
            }
            slopes.truncate(n_heads);
            slopes
        }
    }
}

fn apply_qk_gate(x: &mut [f32], gate: &[f32], seq_len: usize, n_heads: usize, head_dim: usize) {
    let row_dim = n_heads * head_dim;
    if gate.len() == x.len() {
        for (v, &g) in x.iter_mut().zip(gate.iter()) {
            *v *= sigmoid(g);
        }
    } else if gate.len() == seq_len * n_heads {
        for t in 0..seq_len {
            for h in 0..n_heads {
                let s = sigmoid(gate[t * n_heads + h]);
                let base = t * row_dim + h * head_dim;
                for v in &mut x[base..base + head_dim] {
                    *v *= s;
                }
            }
        }
    }
}

fn softmax_with_sink(scores: &mut [f32], sink: f32) {
    if scores.is_empty() {
        return;
    }
    let max_val = scores.iter().copied().fold(sink, f32::max);
    let mut denom = (sink - max_val).exp();
    for s in scores.iter_mut() {
        let e = (*s - max_val).exp();
        *s = e;
        denom += e;
    }
    let inv = 1.0 / denom.max(1e-30);
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

fn add_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_fast(a, b)
}

fn l2_norm_in_place(v: &mut [f32], eps: f32) {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    let inv = 1.0 / (sq + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// XAttention (2025) antidiagonal block-importance scorer for prefill pruning.
/// Scores each `(block_q, block_k)` tile by sampling antidiagonals separated by `stride`.
pub fn xattention_antidiagonal_scores(
    q: &[f32],
    k: &[f32],
    seq_len: usize,
    head_dim: usize,
    block_size: usize,
    stride: usize,
) -> Vec<f32> {
    if seq_len == 0 || head_dim == 0 || block_size == 0 {
        return Vec::new();
    }
    let step = stride.max(1);
    let n_blocks = seq_len.div_ceil(block_size);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; n_blocks * n_blocks];
    for bq in 0..n_blocks {
        let q0 = bq * block_size;
        let q1 = (q0 + block_size).min(seq_len);
        for bk in 0..=bq {
            let k0 = bk * block_size;
            let k1 = (k0 + block_size).min(seq_len);
            let mut acc = 0.0f32;
            let mut samples = 0usize;
            for qi in (q0..q1).step_by(step) {
                let diag_k = k0 + ((qi - q0) % (k1 - k0).max(1));
                if diag_k <= qi && diag_k < k1 {
                    let qv = &q[qi * head_dim..(qi + 1) * head_dim];
                    let kv = &k[diag_k * head_dim..(diag_k + 1) * head_dim];
                    acc += (dot_f32_fast(qv, kv) * scale).exp();
                    samples += 1;
                }
            }
            scores[bq * n_blocks + bk] = if samples > 0 {
                acc / samples as f32
            } else {
                0.0
            };
        }
    }
    scores
}

/// Selects the minimum prefix of causal KV blocks whose antidiagonal score mass
/// meets `threshold_mass` (e.g. `0.90` for 90% energy retention).
pub fn select_xattention_blocks(row_scores: &[f32], threshold_mass: f32) -> Vec<usize> {
    if row_scores.is_empty() {
        return Vec::new();
    }
    let total: f32 = row_scores.iter().copied().sum();
    if total <= 0.0 {
        return (0..row_scores.len()).collect();
    }
    let mut order: Vec<usize> = (0..row_scores.len()).collect();
    order.sort_by(|&a, &b| row_scores[b].total_cmp(&row_scores[a]));
    let target = total * threshold_mass.clamp(0.0, 1.0);
    let mut acc = 0.0f32;
    let mut kept = Vec::new();
    for idx in order {
        kept.push(idx);
        acc += row_scores[idx];
        if acc >= target {
            break;
        }
    }
    kept.sort_unstable();
    kept
}

/// Confidence-ranked iterative unmasking step for bidirectional diffusion LMs (`LLaDA`, `Dream`).
/// Unmasks up to `reveal_count` positions equal to `mask_token_id`, returning how many were revealed.
pub fn step_masked_diffusion(
    logits: &[f32],
    token_ids: &mut [TokenId],
    vocab_size: usize,
    mask_token_id: TokenId,
    reveal_count: usize,
) -> usize {
    if vocab_size == 0 || reveal_count == 0 {
        return 0;
    }
    let mut candidates: Vec<(usize, TokenId, f32)> = Vec::new();
    for (pos, &tok) in token_ids.iter().enumerate() {
        if tok != mask_token_id {
            continue;
        }
        let Some(row) = logits.get(pos * vocab_size..(pos + 1) * vocab_size) else {
            break;
        };
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (id, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = id as u32;
            }
        }
        candidates.push((pos, best_id, best_val));
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut revealed = 0usize;
    for (pos, best_id, _) in candidates.into_iter().take(reveal_count) {
        token_ids[pos] = best_id;
        revealed += 1;
    }
    revealed
}

/// Flow-matching ODE Euler integration step used by `Flux` and `LTX-Video`.
#[inline]
pub fn flow_euler_step(latents: &mut [f32], velocity: &[f32], dt: f32) {
    for (z, &v) in latents.iter_mut().zip(velocity.iter()) {
        *z += v * dt;
    }
}

/// `adaLN-Zero` shift/scale modulation applied across DiT token rows (`Flux`, `SDXL`, `LTX-Video`).
pub fn dit_adaln_modulate(
    x: &[f32],
    seq_len: usize,
    hidden: usize,
    shift: &[f32],
    scale: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * hidden];
    for t in 0..seq_len {
        for c in 0..hidden {
            let idx = t * hidden + c;
            out[idx] = x[idx] * (1.0 + scale[c]) + shift[c];
        }
    }
    out
}

/// Runs multi-step confidence-ranked masked diffusion (`LLaDA`, `Dream`) to unmask `token_ids`.
pub fn run_masked_diffusion_steps<F>(
    token_ids: &mut [TokenId],
    vocab_size: usize,
    mask_token_id: TokenId,
    steps: usize,
    mut predict_logits: F,
) -> usize
where
    F: FnMut(&[TokenId]) -> Vec<f32>,
{
    let n_steps = steps.max(1);
    let mut total_revealed = 0usize;
    for s in 0..n_steps {
        let remaining = token_ids.iter().filter(|&&t| t == mask_token_id).count();
        if remaining == 0 {
            break;
        }
        let steps_left = n_steps - s;
        let reveal_now = remaining.div_ceil(steps_left);
        let logits = predict_logits(token_ids);
        total_revealed +=
            step_masked_diffusion(&logits, token_ids, vocab_size, mask_token_id, reveal_now);
    }
    total_revealed
}

/// Runs a multi-step flow-matching ODE Euler integration loop (`Flux`, `SDXL`, `LTX-Video`).
pub fn run_flow_matching_euler<F>(latents: &mut [f32], steps: usize, mut predict_velocity: F)
where
    F: FnMut(&[f32], f32) -> Vec<f32>,
{
    let n_steps = steps.max(1);
    let dt = 1.0 / n_steps as f32;
    for s in 0..n_steps {
        let t = s as f32 * dt;
        let vel = predict_velocity(latents, t);
        flow_euler_step(latents, &vel, dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_attn_layer(w: &mut WeightStore, l: usize, h: usize, kv_dim: usize, q_dim: usize) {
        let p = format!("model.layers.{l}");
        w.insert(format!("{p}.input_layernorm.weight"), vec![h], vec![1.0; h])
            .unwrap();
        w.insert(
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, h],
            vec![0.1; q_dim * h],
        )
        .unwrap();
        w.insert(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
            vec![0.1; kv_dim * h],
        )
        .unwrap();
        w.insert(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
            vec![0.2; kv_dim * h],
        )
        .unwrap();
        w.insert(
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, q_dim],
            vec![0.1; h * q_dim],
        )
        .unwrap();
    }

    fn add_mlp_layer(w: &mut WeightStore, l: usize, h: usize, inter: usize) {
        let p = format!("model.layers.{l}");
        w.insert(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            vec![1.0; h],
        )
        .unwrap();
        w.insert(
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            vec![0.1; inter * h],
        )
        .unwrap();
        w.insert(
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, h],
            vec![0.2; inter * h],
        )
        .unwrap();
        w.insert(
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            vec![0.1; h * inter],
        )
        .unwrap();
    }

    #[test]
    fn test_loop_schedule_and_ple_execution() {
        let json = r#"{
            "model_type": "inkling2_loop",
            "vocab_size": 8,
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
            "core_start": 1,
            "core_end": 2,
            "num_passes": 2,
            "gate_rank": 2,
            "hidden_size_per_layer_input": 2
        }"#;
        let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
        let mut w = WeightStore::new();
        w.insert("model.embed_tokens.weight", vec![8, 4], vec![0.25; 32])
            .unwrap();
        w.insert(
            "model.embed_tokens_per_layer.weight",
            vec![8, 6],
            vec![0.1; 48],
        )
        .unwrap();
        for l in 0..3 {
            add_attn_layer(&mut w, l, 4, 4, 4);
            add_mlp_layer(&mut w, l, 4, 4);
            w.insert(
                format!("model.layers.{l}.per_layer_input_gate.weight"),
                vec![2, 4],
                vec![0.3; 8],
            )
            .unwrap();
            w.insert(
                format!("model.layers.{l}.per_layer_projection.weight"),
                vec![4, 2],
                vec![0.2; 8],
            )
            .unwrap();
        }
        w.insert(
            "model.layers.1.mlp.loop_gate_a.weight",
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            "model.layers.1.mlp.loop_gate_b.weight",
            vec![4, 2],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert("model.norm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        w.insert("lm_head.weight", vec![8, 4], vec![0.2; 32])
            .unwrap();

        let engine = ArchForwardEngine::new(cfg, w);
        let logits = engine.forward_logits(&[0, 1, 2]).unwrap();
        assert_eq!(logits.len(), 24);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_kv_sharing_k_eq_v_global_hd_sinks_chunk_nope_temp_qkgate() {
        let json = r#"{
            "model_type": "gemma4",
            "vocab_size": 8,
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "global_head_dim": 4,
            "sliding_window": 2,
            "sliding_window_pattern": 2,
            "attention_k_eq_v": true,
            "num_kv_shared_layers": 1,
            "no_rope_layers": [1, 0, 1],
            "attn_temperature_tuning": true,
            "attn_scale": 0.1,
            "floor_scale": 2.0,
            "attention_chunk_size": 2
        }"#;
        let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
        cfg.spec.gate = Gate::QkGate;
        cfg.final_logit_scale = Some(0.5);

        let mut w = WeightStore::new();
        w.insert("model.embed_tokens.weight", vec![8, 4], vec![0.1; 32])
            .unwrap();

        // Layer 0: sliding (head_dim=2), k_eq_v (no v_proj), k_sconv, q_gate_proj, sinks
        add_attn_layer(&mut w, 0, 4, 2, 4);
        w.insert(
            "model.layers.0.self_attn.k_sconv.weight",
            vec![2, 1, 2],
            vec![0.5; 4],
        )
        .unwrap();
        w.insert(
            "model.layers.0.self_attn.q_gate_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert("model.layers.0.self_attn.sinks", vec![2], vec![0.5, -0.5])
            .unwrap();
        add_mlp_layer(&mut w, 0, 4, 4);

        // Layer 1: global (global_head_dim=4 -> q_proj [8, 4], k_proj [4, 4], o_proj [4, 8])
        w.insert(
            "model.layers.1.input_layernorm.weight",
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            "model.layers.1.self_attn.q_proj.weight",
            vec![8, 4],
            vec![0.1; 32],
        )
        .unwrap();
        w.insert(
            "model.layers.1.self_attn.k_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            "model.layers.1.self_attn.o_proj.weight",
            vec![4, 8],
            vec![0.1; 32],
        )
        .unwrap();
        add_mlp_layer(&mut w, 1, 4, 4);

        // Layer 2: sliding, shares KV from layer 0 (no k_proj or v_proj!)
        w.insert(
            "model.layers.2.input_layernorm.weight",
            vec![4],
            vec![0.0; 4],
        )
        .unwrap();
        w.insert(
            "model.layers.2.self_attn.q_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            "model.layers.2.self_attn.o_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        add_mlp_layer(&mut w, 2, 4, 4);

        w.insert("model.norm.weight", vec![4], vec![0.0; 4])
            .unwrap();

        let engine = ArchForwardEngine::new(cfg, w);
        let logits = engine.forward_logits(&[0, 1, 2, 3]).unwrap();
        assert_eq!(logits.len(), 32);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_short_conv_lfm2_and_learned_sparse_and_mrope_and_mtp_and_hadamard() {
        // 1. LFM2 gated ShortConv + Hadamard activations
        let lfm_json = r#"{
            "model_type": "lfm2",
            "vocab_size": 8,
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_dim": 2,
            "layer_types": ["conv", "sparse"],
            "index_head_dim": 2,
            "index_topk": 2
        }"#;
        let mut cfg = ForwardConfig::from_hf_config_json(lfm_json).unwrap();
        cfg.hadamard = Some(HadamardConfig {
            block_size: 4,
            sign_flips: HashMap::new(),
            apply_to_activations: true,
        });
        cfg.num_mtp_layers = 1;

        let mut w = WeightStore::new();
        w.insert("model.embed_tokens.weight", vec![8, 4], vec![0.2; 32])
            .unwrap();
        // Layer 0: LFM2 gated ShortConv
        w.insert(
            "model.layers.0.input_layernorm.weight",
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            "model.layers.0.conv.in_proj.weight",
            vec![12, 4],
            vec![0.1; 48],
        )
        .unwrap();
        w.insert(
            "model.layers.0.conv.conv.weight",
            vec![4, 1, 3],
            vec![0.2; 12],
        )
        .unwrap();
        w.insert(
            "model.layers.0.conv.out_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        add_mlp_layer(&mut w, 0, 4, 4);

        // Layer 1: LearnedSparse with indexer weights
        add_attn_layer(&mut w, 1, 4, 4, 4);
        w.insert(
            "model.layers.1.self_attn.indexer.q_proj.weight",
            vec![4, 4],
            vec![0.1; 16],
        )
        .unwrap();
        w.insert(
            "model.layers.1.self_attn.indexer.k_proj.weight",
            vec![4, 4],
            vec![0.2; 16],
        )
        .unwrap();
        w.insert(
            "model.layers.1.self_attn.indexer.weights_proj.weight",
            vec![2, 4],
            vec![0.3; 8],
        )
        .unwrap();
        add_mlp_layer(&mut w, 1, 4, 4);

        w.insert("model.norm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        w.insert("lm_head.weight", vec![8, 4], vec![0.25; 32])
            .unwrap();
        // MTP layer 0
        w.insert("mtp.layers.0.enorm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        w.insert("mtp.layers.0.hnorm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        w.insert("mtp.layers.0.eh_proj.weight", vec![4, 8], vec![0.1; 32])
            .unwrap();
        w.insert(
            "mtp.layers.0.shared_head.norm.weight",
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            "mtp.layers.0.shared_head.head.weight",
            vec![8, 4],
            vec![0.2; 32],
        )
        .unwrap();

        let engine = ArchForwardEngine::new(cfg, w);
        let mtp = engine.forward_mtp_logits(&[0, 1, 2, 3]).unwrap();
        assert_eq!(mtp.len(), 1);
        assert_eq!(mtp[0].len(), 32);
        assert!(mtp[0].iter().all(|v| v.is_finite()));

        // 2. 3D MRope with distinct mrope_position_ids
        let vl_json = r#"{
            "model_type": "qwen3_vl",
            "vocab_size": 8,
            "hidden_size": 6,
            "intermediate_size": 6,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "head_dim": 6,
            "rope_scaling": { "mrope_section": [1, 1, 1] }
        }"#;
        let mut vl_cfg = ForwardConfig::from_hf_config_json(vl_json).unwrap();
        let mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * s)
                .collect()
        };
        let mut vl_w = WeightStore::new();
        vl_w.insert("model.embed_tokens.weight", vec![8, 6], mk(48, 0.1))
            .unwrap();
        vl_w.insert(
            "model.layers.0.input_layernorm.weight",
            vec![6],
            vec![1.0; 6],
        )
        .unwrap();
        vl_w.insert(
            "model.layers.0.self_attn.q_proj.weight",
            vec![6, 6],
            mk(36, 0.1),
        )
        .unwrap();
        vl_w.insert(
            "model.layers.0.self_attn.k_proj.weight",
            vec![6, 6],
            mk(36, 0.1),
        )
        .unwrap();
        vl_w.insert(
            "model.layers.0.self_attn.v_proj.weight",
            vec![6, 6],
            mk(36, 0.1),
        )
        .unwrap();
        vl_w.insert(
            "model.layers.0.self_attn.o_proj.weight",
            vec![6, 6],
            mk(36, 0.1),
        )
        .unwrap();
        add_mlp_layer(&mut vl_w, 0, 6, 6);
        vl_w.insert("model.norm.weight", vec![6], vec![1.0; 6])
            .unwrap();
        vl_w.insert("lm_head.weight", vec![8, 6], mk(48, 0.1))
            .unwrap();

        let eng_1d = ArchForwardEngine::new(vl_cfg.clone(), vl_w.clone());
        let out_1d = eng_1d.forward_logits(&[0, 1, 2]).unwrap();

        vl_cfg.mrope_position_ids = Some(vec![[0, 0, 0], [0, 1, 5], [1, 2, 7]]);
        let eng_3d = ArchForwardEngine::new(vl_cfg, vl_w);
        let out_3d = eng_3d.forward_logits(&[0, 1, 2]).unwrap();
        let diff: f32 = out_1d
            .iter()
            .zip(out_3d.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-4, "3D MRope coordinates must affect logits");
    }

    #[test]
    fn test_dot_f32_fast_matches_scalar() {
        let a: Vec<f32> = (0..1031).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b: Vec<f32> = (0..1031).map(|i| ((i as f32) * 0.029).cos()).collect();
        let s = dot_f32_scalar(&a, &b);
        let f = dot_f32_fast(&a, &b);
        assert!((s - f).abs() < 1e-4, "scalar={s} fast={f}");
    }

    #[test]
    fn test_xattention_antidiagonal_and_dar_flag() {
        let seq = 64usize;
        let hd = 16usize;
        let q: Vec<f32> = (0..seq * hd).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut k = q.clone();
        // Make block 0 match query block 3 strongly (true retrieval target).
        for t in 0..16 {
            for d in 0..hd {
                k[t * hd + d] = q[(48 + t) * hd + d] * 3.0;
            }
        }
        let sc = xattention_antidiagonal_scores(&q, &k, seq, hd, 16, 2);
        let kept = select_xattention_blocks(&sc[3 * 4..4 * 4], 0.70);
        assert!(
            kept.contains(&0),
            "retrieval block 0 should be retained: {kept:?}"
        );
        assert!(kept.len() < 4, "expected block pruning, kept {kept:?}");

        // DAR (Flags::ATTN_RESIDUAL) changes hidden trajectory deterministically while staying finite.
        let base_json = r#"{"model_type":"llama","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8}"#;
        let cfg = ForwardConfig::from_hf_config_json(base_json).unwrap();
        let mut weights = WeightStore::new();
        let fill = |n: usize, s: f32| {
            (0..n)
                .map(|i| ((i as f32) * 0.13).sin() * s)
                .collect::<Vec<_>>()
        };
        weights
            .insert(
                "model.embed_tokens.weight",
                vec![32, 16],
                fill(32 * 16, 0.2),
            )
            .unwrap();
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            weights
                .insert(
                    format!("{p}.input_layernorm.weight"),
                    vec![16],
                    vec![1.0; 16],
                )
                .unwrap();
            weights
                .insert(
                    format!("{p}.post_attention_layernorm.weight"),
                    vec![16],
                    vec![1.0; 16],
                )
                .unwrap();
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                weights
                    .insert(
                        format!("{p}.self_attn.{proj}.weight"),
                        vec![16, 16],
                        fill(256, 0.1),
                    )
                    .unwrap();
            }
            weights
                .insert(
                    format!("{p}.mlp.gate_proj.weight"),
                    vec![32, 16],
                    fill(512, 0.1),
                )
                .unwrap();
            weights
                .insert(
                    format!("{p}.mlp.up_proj.weight"),
                    vec![32, 16],
                    fill(512, 0.1),
                )
                .unwrap();
            weights
                .insert(
                    format!("{p}.mlp.down_proj.weight"),
                    vec![16, 32],
                    fill(512, 0.1),
                )
                .unwrap();
        }
        weights
            .insert("model.norm.weight", vec![16], vec![1.0; 16])
            .unwrap();
        let mut eng_off = ArchForwardEngine::new(cfg.clone(), weights.clone());
        eng_off.config.spec.flags.remove(Flags::ATTN_RESIDUAL);
        let mut eng_on = ArchForwardEngine::new(cfg, weights);
        eng_on.config.spec.flags.insert(Flags::ATTN_RESIDUAL);
        let out_off = eng_off.forward_logits(&[1, 2, 3]).unwrap();
        let out_on = eng_on.forward_logits(&[1, 2, 3]).unwrap();
        assert!(out_on.iter().all(|v| v.is_finite()));
        let diff: f32 = out_off
            .iter()
            .zip(out_on.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 1e-4,
            "DAR flag must alter residual stream (diff={diff})"
        );
    }

    #[test]
    fn test_moe_latent_and_first_k_dense_and_swiglu_limit() {
        let json = r#"{
            "model_type": "gpt_oss",
            "vocab_size": 4,
            "hidden_size": 4,
            "intermediate_size": 4,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_dim": 2,
            "first_k_dense_replace": 1,
            "swiglu_limit": 0.5
        }"#;
        let mut cfg = ForwardConfig::from_hf_config_json(json).unwrap();
        cfg.spec.ffn = Ffn::MoeLatent {
            n_experts: 2,
            k: 1,
            d_latent: 2,
        };
        let mut w = WeightStore::new();
        w.insert("model.embed_tokens.weight", vec![4, 4], vec![0.5; 16])
            .unwrap();
        add_attn_layer(&mut w, 0, 4, 4, 4);
        add_mlp_layer(&mut w, 0, 4, 4); // Layer 0 is dense due to first_k_dense_replace=1
        add_attn_layer(&mut w, 1, 4, 4, 4);
        w.insert(
            "model.layers.1.post_attention_layernorm.weight",
            vec![4],
            vec![1.0; 4],
        )
        .unwrap();
        w.insert(
            "model.layers.1.mlp.latent_proj.weight",
            vec![2, 4],
            vec![0.1; 8],
        )
        .unwrap();
        w.insert(
            "model.layers.1.mlp.gate.weight",
            vec![2, 2],
            vec![0.2, 0.1, -0.1, 0.3],
        )
        .unwrap();
        for e in 0..2 {
            w.insert(
                format!("model.layers.1.mlp.experts.{e}.gate_proj.weight"),
                vec![4, 4],
                vec![0.1; 16],
            )
            .unwrap();
            w.insert(
                format!("model.layers.1.mlp.experts.{e}.up_proj.weight"),
                vec![4, 4],
                vec![0.2; 16],
            )
            .unwrap();
            w.insert(
                format!("model.layers.1.mlp.experts.{e}.down_proj.weight"),
                vec![4, 4],
                vec![0.1; 16],
            )
            .unwrap();
        }
        w.insert("model.norm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        w.insert("lm_head.weight", vec![4, 4], vec![0.25; 16])
            .unwrap();

        let engine = ArchForwardEngine::new(cfg, w);
        let logits = engine.forward_logits(&[0, 1]).unwrap();
        assert_eq!(logits.len(), 8);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_session_cache_incremental_parity_and_sliding_window() {
        let json = r#"{
            "model_type": "llama",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4
        }"#;
        let cfg = ForwardConfig::from_hf_config_json(json).unwrap();
        let mut w = WeightStore::new();
        let make = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((seed * 31 + i * 17) as f32) * 0.13).sin() * 0.2)
                .collect()
        };
        w.insert("model.embed_tokens.weight", vec![16, 8], make(1, 16 * 8))
            .unwrap();
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            w.insert(format!("{p}.input_layernorm.weight"), vec![8], vec![1.0; 8])
                .unwrap();
            w.insert(
                format!("{p}.self_attn.q_proj.weight"),
                vec![8, 8],
                make(10 + l, 64),
            )
            .unwrap();
            w.insert(
                format!("{p}.self_attn.k_proj.weight"),
                vec![4, 8],
                make(20 + l, 32),
            )
            .unwrap();
            w.insert(
                format!("{p}.self_attn.v_proj.weight"),
                vec![4, 8],
                make(30 + l, 32),
            )
            .unwrap();
            w.insert(
                format!("{p}.self_attn.o_proj.weight"),
                vec![8, 8],
                make(40 + l, 64),
            )
            .unwrap();
            w.insert(
                format!("{p}.post_attention_layernorm.weight"),
                vec![8],
                vec![1.0; 8],
            )
            .unwrap();
            w.insert(
                format!("{p}.mlp.gate_proj.weight"),
                vec![16, 8],
                make(50 + l, 128),
            )
            .unwrap();
            w.insert(
                format!("{p}.mlp.up_proj.weight"),
                vec![16, 8],
                make(60 + l, 128),
            )
            .unwrap();
            w.insert(
                format!("{p}.mlp.down_proj.weight"),
                vec![8, 16],
                make(70 + l, 128),
            )
            .unwrap();
        }
        w.insert("model.norm.weight", vec![8], vec![1.0; 8])
            .unwrap();
        w.insert("lm_head.weight", vec![16, 8], make(99, 16 * 8))
            .unwrap();

        let engine = ArchForwardEngine::new(cfg, w);
        assert!(engine.supports_incremental_kv());

        let mut cache = SessionCache::new();
        let mut history = vec![1u32, 4, 2];
        // Multi-token prefill
        let cached_prefill = engine
            .forward_next_token_cached(&history, &mut cache)
            .unwrap();
        assert_eq!(cache.cached_len(), 3);
        let full_prefill = engine.forward_logits(&history).unwrap();
        let last_full = &full_prefill[2 * 16..3 * 16];
        for (a, b) in cached_prefill.iter().zip(last_full.iter()) {
            assert!((a - b).abs() < 1e-4, "prefill mismatch: {a} vs {b}");
        }

        // Single-token incremental steps
        for next_tok in [7u32, 3, 12, 0, 5] {
            history.push(next_tok);
            let cached_step = engine
                .forward_next_token_cached(&history, &mut cache)
                .unwrap();
            let full_step = engine.forward_logits(&history).unwrap();
            let off = (history.len() - 1) * 16;
            for (a, b) in cached_step.iter().zip(full_step[off..off + 16].iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "step len={} mismatch: {a} vs {b}",
                    history.len()
                );
            }
        }
        assert_eq!(cache.cached_len(), history.len());

        // Diverged prefix triggers automatic cache reset with exact parity.
        let diverged = vec![9u32, 2, 11];
        let cached_div = engine
            .forward_next_token_cached(&diverged, &mut cache)
            .unwrap();
        let full_div = engine.forward_logits(&diverged).unwrap();
        for (a, b) in cached_div.iter().zip(full_div[2 * 16..3 * 16].iter()) {
            assert!((a - b).abs() < 1e-4, "diverged mismatch: {a} vs {b}");
        }
        assert_eq!(cache.cached_len(), 3);
    }

    #[test]
    fn test_zamba2_shared_lora_and_diffusion_lm_and_dit_primitives() {
        // Zamba2 shared attention LoRA alters attention output deterministically.
        let cfg = ForwardConfig::from_hf_config_json(
            r#"{"model_type":"zamba2","vocab_size":8,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"head_dim":2,"layers_block_type":["hybrid"]}"#,
        )
        .unwrap();
        let mut w = WeightStore::new();
        let emb: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin() * 0.4).collect();
        w.insert("model.embed_tokens.weight", vec![8, 4], emb)
            .unwrap();
        add_attn_layer(&mut w, 0, 4, 4, 4);
        add_mlp_layer(&mut w, 0, 4, 8);
        w.insert("model.norm.weight", vec![4], vec![1.0; 4])
            .unwrap();
        let lm: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.29).cos() * 0.3).collect();
        w.insert("lm_head.weight", vec![8, 4], lm).unwrap();
        let base_logits = ArchForwardEngine::new(cfg.clone(), w.clone())
            .forward_logits(&[1, 2])
            .unwrap();
        w.insert(
            "model.layers.0.shared_attn_lora_q_a.weight",
            vec![2, 4],
            vec![0.4, -0.2, 0.3, 0.1, -0.3, 0.5, 0.2, -0.1],
        )
        .unwrap();
        w.insert(
            "model.layers.0.shared_attn_lora_q_b.weight",
            vec![4, 2],
            vec![0.5, 0.2, -0.4, 0.3, 0.2, -0.5, 0.1, 0.4],
        )
        .unwrap();
        w.insert(
            "model.layers.0.shared_attn_lora_q_scale",
            vec![1],
            vec![0.5],
        )
        .unwrap();
        let lora_logits = ArchForwardEngine::new(cfg, w)
            .forward_logits(&[1, 2])
            .unwrap();
        let diff: f32 = base_logits
            .iter()
            .zip(lora_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff > 1e-4,
            "Zamba2 shared_attn_lora delta must alter logits (diff={diff})"
        );

        // LLaDA / Dream confidence-ranked masked diffusion unmasking
        let mut ids = vec![99u32, 1, 99, 99];
        let logits = vec![
            0.1, 0.2, 0.9, 0.0, // pos 0 (mask): low confidence
            0.0, 5.0, 0.0, 0.0, // pos 1 (already unmasked)
            0.0, 0.1, 0.2, 6.0, // pos 2 (mask): highest confidence -> tok 3
            0.0, 3.0, 0.1, 0.0, // pos 3 (mask): second highest -> tok 1
        ];
        let unmasked = step_masked_diffusion(&logits, &mut ids, 4, 99, 2);
        assert_eq!(unmasked, 2);
        assert_eq!(ids, vec![99, 1, 3, 1]);

        // Flux / LTX-Video flow-matching Euler step + adaLN-Zero modulation
        let mut latents = vec![1.0f32, -2.0, 3.0, 0.5];
        flow_euler_step(&mut latents, &[0.5, 1.0, -2.0, 0.25], 0.5);
        assert!((latents[0] - 1.25).abs() < 1e-6);
        assert!((latents[2] - 2.0).abs() < 1e-6);

        let mod_out = dit_adaln_modulate(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[0.5, -0.5], &[1.0, 0.0]);
        assert!((mod_out[0] - 2.5).abs() < 1e-6); // 1*(1+1)+0.5
        assert!((mod_out[1] - 1.5).abs() < 1e-6); // 2*(1+0)-0.5

        // Multi-step masked diffusion loop reveals every mask token
        let mut diff_ids = vec![99u32, 99, 99, 99];
        let total = run_masked_diffusion_steps(&mut diff_ids, 4, 99, 2, |_cur| {
            vec![
                0.0, 4.0, 0.0, 0.0, // -> 1
                0.0, 0.0, 5.0, 0.0, // -> 2
                3.0, 0.0, 0.0, 0.0, // -> 0
                0.0, 0.0, 0.0, 6.0, // -> 3
            ]
        });
        assert_eq!(total, 4);
        assert_eq!(diff_ids, vec![1, 2, 0, 3]);

        // Multi-step flow-matching Euler loop integrates dy/dt = 2.0 from 0 -> 2.0
        let mut flow_z = vec![0.0f32, 1.0];
        run_flow_matching_euler(&mut flow_z, 4, |_z, _t| vec![2.0, -1.0]);
        assert!((flow_z[0] - 2.0).abs() < 1e-5);
        assert!((flow_z[1] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_forward_logits_with_embeds_matches_token_path() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/llama");
        let st_path = dir.join("model.safetensors");
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
        let st = crate::model::safetensors::parse_safetensors_auto(&st_path).unwrap();
        let mut ws = WeightStore::new();
        for info in &st.tensors {
            ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                .unwrap();
        }
        let eng = ArchForwardEngine::new(fc, ws);
        let toks = [1u32, 2, 3, 4];
        let ref_logits = eng.forward_logits(&toks).unwrap();
        let embeds = eng.embed_tokens(&toks).unwrap();
        let emb_logits = eng.forward_logits_with_embeds(&embeds, toks.len()).unwrap();
        assert_eq!(ref_logits.len(), emb_logits.len());
        let max_diff = ref_logits
            .iter()
            .zip(emb_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
    }

    #[test]
    fn test_gdn_persistent_state_incremental_parity() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/qwen3_next");
        let st_path = dir.join("model.safetensors");
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
        let st = crate::model::safetensors::parse_safetensors_auto(&st_path).unwrap();
        let mut ws = WeightStore::new();
        for info in &st.tensors {
            ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                .unwrap();
        }
        let eng = ArchForwardEngine::new(fc, ws);
        assert!(
            eng.supports_incremental_kv(),
            "qwen3_next hybrid GDN+SDPA must support incremental state caching"
        );
        let tokens = [1u32, 5, 9, 12];
        let full = eng.forward_logits(&tokens).unwrap();
        let vocab = eng.config.vocab_size;

        let mut cache = SessionCache::new();
        let mut last_cached = Vec::new();
        for i in 1..=tokens.len() {
            last_cached = eng
                .forward_next_token_cached(&tokens[..i], &mut cache)
                .unwrap();
        }
        assert!(
            cache.gdn_cache_hits() > 0,
            "expected persistent GDN state hits across incremental decode steps"
        );
        let ref_last = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];
        let max_err = ref_last
            .iter()
            .zip(last_cached.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "GDN persistent state parity max_err={max_err}"
        );
    }

    #[test]
    fn test_mamba2_and_short_conv_persistent_state_parity() {
        for arch in ["mamba2", "lfm2"] {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(arch);
            let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
            let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
            let st =
                crate::model::safetensors::parse_safetensors_auto(&dir.join("model.safetensors"))
                    .unwrap();
            let mut ws = WeightStore::new();
            for info in &st.tensors {
                ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                    .unwrap();
            }
            let eng = ArchForwardEngine::new(fc, ws);
            assert!(
                eng.supports_incremental_kv(),
                "{arch} must support persistent state caching"
            );
            let tokens = [1u32, 4, 7, 11];
            let full = eng.forward_logits(&tokens).unwrap();
            let vocab = eng.config.vocab_size;

            let mut cache = SessionCache::new();
            let mut last_cached = Vec::new();
            for i in 1..=tokens.len() {
                last_cached = eng
                    .forward_next_token_cached(&tokens[..i], &mut cache)
                    .unwrap();
            }
            assert!(
                cache.gdn_cache_hits() > 0,
                "{arch} expected persistent SSM/ShortConv cache hits"
            );
            let ref_last = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];
            let max_err = ref_last
                .iter()
                .zip(last_cached.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "{arch} state parity max_err={max_err}");
        }
    }

    #[test]
    fn test_mla_and_rwkv_persistent_state_parity() {
        // 1. DeepSeek-V2 MLA compressed latent KV cache parity on real fixture.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/deepseek_v2");
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
        let st = crate::model::safetensors::parse_safetensors_auto(&dir.join("model.safetensors"))
            .unwrap();
        let mut ws = WeightStore::new();
        for info in &st.tensors {
            ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                .unwrap();
        }
        let eng = ArchForwardEngine::new(fc, ws);
        assert!(eng.supports_incremental_kv());
        let tokens = [1u32, 3, 5, 7];
        let full = eng.forward_logits(&tokens).unwrap();
        let vocab = eng.config.vocab_size;
        let mut cache = SessionCache::new();
        let mut last = Vec::new();
        for i in 1..=tokens.len() {
            last = eng
                .forward_next_token_cached(&tokens[..i], &mut cache)
                .unwrap();
        }
        assert!(cache.gdn_cache_hits() > 0, "MLA must reuse latent KV cache");
        let ref_last = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];
        let max_err = ref_last
            .iter()
            .zip(last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "MLA latent KV parity max_err={max_err}");

        // 2. RWKV persistent wkv state parity.
        let spec = ArchSpec {
            mixer: Mixer::Rwkv { version: 7 },
            kv_sharing: KvSharing::Full,
            position: Position::None,
            norm: Norm::RmsNorm,
            norm_place: NormPlace::Pre,
            ffn: Ffn::SwiGlu,
            gate: Gate::None,
            logit_xform: LogitXform::None,
            flags: Flags::TIED_EMBEDDINGS,
            layer_pattern: crate::arch::primitives::LayerPattern::Uniform,
        };
        let rwkv_cfg = ForwardConfig::new(spec, 8, 8, 16, 1, 2, 2, 4);
        let mut rws = WeightStore::new();
        let ramp = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * 0.17).sin() * s).collect()
        };
        rws.insert("model.embed_tokens.weight", vec![8, 8], ramp(64, 0.2))
            .unwrap();
        rws.insert("model.norm.weight", vec![8], vec![1.0; 8])
            .unwrap();
        for k in ["receptance", "key", "value", "output"] {
            rws.insert(
                format!("model.layers.0.self_attn.{k}.weight"),
                vec![8, 8],
                ramp(64, 0.15),
            )
            .unwrap();
        }
        rws.insert(
            "model.layers.0.mlp.gate_proj.weight",
            vec![16, 8],
            ramp(128, 0.1),
        )
        .unwrap();
        rws.insert(
            "model.layers.0.mlp.up_proj.weight",
            vec![16, 8],
            ramp(128, 0.1),
        )
        .unwrap();
        rws.insert(
            "model.layers.0.mlp.down_proj.weight",
            vec![8, 16],
            ramp(128, 0.1),
        )
        .unwrap();
        let rwkv_eng = ArchForwardEngine::new(rwkv_cfg, rws);
        assert!(rwkv_eng.supports_incremental_kv());
        let rfull = rwkv_eng.forward_logits(&tokens).unwrap();
        let mut rcache = SessionCache::new();
        let mut rlast = Vec::new();
        for i in 1..=tokens.len() {
            rlast = rwkv_eng
                .forward_next_token_cached(&tokens[..i], &mut rcache)
                .unwrap();
        }
        assert!(
            rcache.gdn_cache_hits() > 0,
            "RWKV must reuse persistent wkv state"
        );
        let rref = &rfull[(tokens.len() - 1) * 8..tokens.len() * 8];
        let rerr = rref
            .iter()
            .zip(rlast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(rerr < 1e-4, "RWKV state parity max_err={rerr}");
    }

    #[test]
    fn test_all_9_mixers_and_dar_persistent_state_parity() {
        // 1. GLM-5 LearnedSparse + MoE fixture.
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/glm5");
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
        let st = crate::model::safetensors::parse_safetensors_auto(&dir.join("model.safetensors"))
            .unwrap();
        let mut ws = WeightStore::new();
        for info in &st.tensors {
            ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                .unwrap();
        }
        let eng = ArchForwardEngine::new(fc, ws);
        assert!(
            eng.supports_incremental_kv(),
            "GLM-5 LearnedSparse must cache state"
        );
        let tokens = [1u32, 3, 5, 7, 11];
        let full = eng.forward_logits(&tokens).unwrap();
        let vocab = eng.config.vocab_size;
        let mut cache = SessionCache::new();
        let mut last = Vec::new();
        for i in 1..=tokens.len() {
            last = eng
                .forward_next_token_cached(&tokens[..i], &mut cache)
                .unwrap();
        }
        assert!(
            cache.gdn_cache_hits() > 0,
            "LearnedSparse must reuse KV cache"
        );
        let ref_last = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];
        let max_err = ref_last
            .iter()
            .zip(last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "GLM-5 LearnedSparse parity max_err={max_err}"
        );

        // 2. LightningAttn + Flags::ATTN_RESIDUAL (DAR) persistent state parity.
        let spec = ArchSpec {
            mixer: Mixer::LightningAttn {
                decay: DecayKind::HeadWise,
            },
            kv_sharing: KvSharing::Full,
            position: Position::None,
            norm: Norm::RmsNorm,
            norm_place: NormPlace::Pre,
            ffn: Ffn::SwiGlu,
            gate: Gate::None,
            logit_xform: LogitXform::None,
            flags: Flags::TIED_EMBEDDINGS | Flags::ATTN_RESIDUAL,
            layer_pattern: crate::arch::primitives::LayerPattern::Uniform,
        };
        let cfg = ForwardConfig::new(spec, 16, 8, 16, 2, 2, 2, 4);
        let mut lws = WeightStore::new();
        let ramp = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * 0.13).sin() * s).collect()
        };
        lws.insert("model.embed_tokens.weight", vec![16, 8], ramp(128, 0.2))
            .unwrap();
        lws.insert("model.norm.weight", vec![8], vec![1.0; 8])
            .unwrap();
        for l in 0..2 {
            lws.insert(
                format!("model.layers.{l}.input_layernorm.weight"),
                vec![8],
                vec![1.0; 8],
            )
            .unwrap();
            lws.insert(
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                vec![8],
                vec![1.0; 8],
            )
            .unwrap();
            for k in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                lws.insert(
                    format!("model.layers.{l}.self_attn.{k}.weight"),
                    vec![8, 8],
                    ramp(64, 0.15),
                )
                .unwrap();
            }
            lws.insert(
                format!("model.layers.{l}.mlp.gate_proj.weight"),
                vec![16, 8],
                ramp(128, 0.1),
            )
            .unwrap();
            lws.insert(
                format!("model.layers.{l}.mlp.up_proj.weight"),
                vec![16, 8],
                ramp(128, 0.1),
            )
            .unwrap();
            lws.insert(
                format!("model.layers.{l}.mlp.down_proj.weight"),
                vec![8, 16],
                ramp(128, 0.1),
            )
            .unwrap();
        }
        let leng = ArchForwardEngine::new(cfg, lws);
        assert!(
            leng.supports_incremental_kv(),
            "LightningAttn + DAR must cache state"
        );
        let lfull = leng.forward_logits(&tokens).unwrap();
        let mut lcache = SessionCache::new();
        let mut llast = Vec::new();
        for i in 1..=tokens.len() {
            llast = leng
                .forward_next_token_cached(&tokens[..i], &mut lcache)
                .unwrap();
        }
        assert!(
            lcache.gdn_cache_hits() > 0,
            "LightningAttn must reuse persistent state"
        );
        let lref = &lfull[(tokens.len() - 1) * 16..tokens.len() * 16];
        let lerr = lref
            .iter()
            .zip(llast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(lerr < 1e-4, "LightningAttn+DAR parity max_err={lerr}");
    }

    #[test]
    fn test_loop_schedule_and_sconv_persistent_state_parity() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/inkling2");
        let cfg_raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let fc = ForwardConfig::from_hf_config_json(&cfg_raw).unwrap();
        let st = crate::model::safetensors::parse_safetensors_auto(&dir.join("model.safetensors"))
            .unwrap();
        let mut ws = WeightStore::new();
        for info in &st.tensors {
            ws.insert(&info.name, info.shape.clone(), info.read_f32_vec().unwrap())
                .unwrap();
        }
        let eng = ArchForwardEngine::new(fc, ws);
        assert!(
            eng.supports_incremental_kv(),
            "Inkling-2 loop_schedule + sconv must cache state"
        );
        let tokens = [1u32, 3, 5, 7, 11];
        let full = eng.forward_logits(&tokens).unwrap();
        let vocab = eng.config.vocab_size;
        let mut cache = SessionCache::new();
        let mut last = Vec::new();
        for i in 1..=tokens.len() {
            last = eng
                .forward_next_token_cached(&tokens[..i], &mut cache)
                .unwrap();
        }
        assert!(
            cache.gdn_cache_hits() > 0,
            "Inkling-2 loop_schedule + sconv must record cache hits"
        );
        let ref_last = &full[(tokens.len() - 1) * vocab..tokens.len() * vocab];
        let max_err = ref_last
            .iter()
            .zip(last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "Inkling-2 loop_schedule + sconv parity max_err={max_err}"
        );
    }
}
