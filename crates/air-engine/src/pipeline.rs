use crate::executor::decode_loop::{
    pack_q4_for_gpu, run_gpu_ptq1_0_gemv_cached, run_gpu_q4_gemm_prefill, run_gpu_q4_gemv,
    CachedGpuPtq10, GpuGdnState, GpuKvBuffer, GpuQ4Matrix, LayerQ4Weights, MultiLayerMatmulGraph,
};
use crate::lora::{AdapterId, LoraAdapter, MultiLoraPool};
use crate::moe_offload::{ExpertTier, HybridMoePlacement};
use crate::placement::{HardwareTier, ModelPlacementPlan};
use crate::sampler::{Sampler, SamplingParams};
use crate::speculative::{MtpStrategy, NgramStrategy, SpeculativeStrategy};
use air_core::arch::primitives::{ArchSpec, Ffn, Flags, Gate, LogitXform, Mixer, Norm, NormPlace, Position};
use air_core::error::{AirError, Result};
use air_core::model::gguf_parser::{GgufFile, GgufValue};
use air_core::model::safetensors::{parse_safetensors_auto, SafeTensorInfo, SafeTensorModel};
use air_core::ops::forward::{
    ArchForwardEngine, ForwardConfig, LinearBackend, PoolingKind, SessionCache, WeightStore,
};
use air_core::ops::hadamard::HadamardConfig;
use air_core::ops::packed_store::{DequantFn, MappedFile, PackedWeightStore};
use air_core::types::{DType, TokenId};
use air_hal::attention::tree_attn::TreeAttention;
use air_hal::cuda::kernel_loader::CudaKernelLoader;
use air_ice::kivi_compression::{KiviCompressor, TurboQuantCompressor};
use air_ice::paged_cache::{HeadCacheRole, PagedKvCache};
use air_ice::radix_tree::RadixCacheTree;
use air_ice::spill_dma::NvmeSpillManager;
use air_uqe::{
    dequantize_gguf_tensor, dequantize_q4_0, dequantize_q8_0, FpMicroscaleQuantizer,
    MXFP4_BLOCK_SIZE, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE,
};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileConfig {
    pub tile_n: usize,
    pub tile_k: usize,
    pub split_k: usize,
    pub skip_zeros: bool,
}

pub fn compute_attention_entropy(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let max_logit = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return 0.0;
    }
    let exps: Vec<f32> = logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                (x - max_logit).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum_exp: f32 = exps.iter().sum();
    if sum_exp <= 0.0 {
        return 0.0;
    }

    let mut entropy = 0.0_f32;
    for &e in &exps {
        let p = e / sum_exp;
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
    }
    entropy
}

pub fn select_entropy_guided_tile_config(entropy: f32) -> TileConfig {
    if entropy > 4.0 {
        TileConfig {
            tile_n: 256,
            tile_k: 64,
            split_k: 4,
            skip_zeros: false,
        }
    } else if entropy > 2.0 {
        TileConfig {
            tile_n: 128,
            tile_k: 64,
            split_k: 8,
            skip_zeros: false,
        }
    } else {
        TileConfig {
            tile_n: 64,
            tile_k: 128,
            split_k: 16,
            skip_zeros: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KvCompressionMode {
    #[default]
    None,
    Kivi4Bit,
    TurboQuant,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RuntimeTierStats {
    pub gpu_q4_matvecs: u64,
    pub gpu_ptq1_0_matvecs: u64,
    pub gpu_q4_prefill_batches: u64,
    pub gpu_swa_decodes: u64,
    pub gpu_gdn_steps: u64,
    pub gpu_graph_replays: u64,
    pub cpu_packed_matvecs: u64,
    pub cpu_f32_matvecs: u64,
    pub live_expert_hits_vram: u64,
    pub live_expert_calls_cpu: u64,
    pub live_expert_total_calls: u64,
    pub expert_split_is_live: bool,
    pub gdn_cache_hits: u64,
    pub duo_retrieval_heads: usize,
    pub duo_streaming_heads: usize,
    pub radix_hits: u64,
    pub radix_misses: u64,
    pub radix_cached_tokens: usize,
    pub kv_compressed_bytes: u64,
    pub kv_uncompressed_bytes: u64,
    pub nvme_spill_bytes: u64,
    pub nvme_direct_io: bool,
    pub active_placement_model: Option<String>,
    pub lm_head_tier: Option<HardwareTier>,
}

struct CachedGpuQ4 {
    loader: CudaKernelLoader,
    packed: Vec<u8>,
    scales: Vec<half::f16>,
    mins: Vec<half::f16>,
    n: usize,
    k: usize,
}

#[derive(Debug, Clone, Copy)]
struct ComponentTiers {
    attn: HardwareTier,
    ffn: HardwareTier,
    moe: HardwareTier,
    lm_head: HardwareTier,
    hot_experts_per_layer: usize,
}

impl Default for ComponentTiers {
    fn default() -> Self {
        Self {
            attn: HardwareTier::CpuSimd,
            ffn: HardwareTier::CpuSimd,
            moe: HardwareTier::CpuSimd,
            lm_head: HardwareTier::CpuSimd,
            hot_experts_per_layer: 0,
        }
    }
}

fn parse_expert_id(key: &str) -> Option<usize> {
    let (_, after) = key.split_once(".mlp.experts.")?;
    let id_str = after.split('.').next()?;
    id_str.parse::<usize>().ok()
}

impl ComponentTiers {
    fn from_plan(plan: Option<&ModelPlacementPlan>) -> Self {
        let Some(p) = plan else {
            return Self::default();
        };
        let mut t = Self {
            attn: HardwareTier::GpuVram,
            ffn: HardwareTier::GpuVram,
            moe: HardwareTier::CpuSimd,
            lm_head: HardwareTier::GpuVram,
            hot_experts_per_layer: if p.total_routed_experts > 0 && p.hot_vram_experts > 0 {
                // Convert total hot-expert budget into a per-layer cutoff without exceeding budget.
                p.hot_vram_experts
                    / p.kv_layers
                        .saturating_add(p.recurrent_or_shared_layers)
                        .max(1)
            } else {
                0
            },
        };
        for c in &p.components {
            let low = c.component.to_ascii_lowercase();
            if low.contains("lm head") || low.contains("token embedding") {
                t.lm_head = c.tier;
            } else if low.contains("attention") || low.contains("mixer") {
                t.attn = c.tier;
            } else if low.contains("dense ffn") || low.contains("shared expert") {
                t.ffn = c.tier;
            } else if low.contains("hot routed expert") {
                t.moe = c.tier;
            }
        }
        t
    }

    fn tier_for_key(self, key: &str) -> HardwareTier {
        if key.contains("lm_head")
            || key.contains("embed_tokens")
            || key.contains("output.weight")
            || key.contains("token_embd")
        {
            self.lm_head
        } else if let Some(exp_id) = parse_expert_id(key) {
            if self.moe == HardwareTier::GpuVram
                && (self.hot_experts_per_layer == 0 || exp_id < self.hot_experts_per_layer)
            {
                HardwareTier::GpuVram
            } else {
                HardwareTier::CpuSimd
            }
        } else if key.contains(".mlp.gate.") {
            self.moe
        } else if key.contains(".mlp.") {
            self.ffn
        } else {
            self.attn
        }
    }
}

/// Real all-layer linear backend obeying `placement.json` tiers across:
/// - `GpuVram` + `PTQ1_0` -> zero-repack CUDA `launch_gemm_f5_ptq1_0`
/// - `GpuVram` -> lazy-packed CUDA `launch_gemm_f1_q4` / `prefill_v3`
/// - `CpuSimd`/`SystemRam` -> zero-copy `mmap` `PackedWeightStore` or CPU `f32`
struct TieredLinearBackend {
    loader: Option<CudaKernelLoader>,
    packed: Option<Arc<PackedWeightStore>>,
    dequant_fn: Option<DequantFn>,
    q4_cache: Mutex<HashMap<String, Option<CachedGpuQ4>>>,
    ptq1_0_cache: Mutex<HashMap<String, Option<CachedGpuPtq10>>>,
    gpu_kv_buffers: Mutex<HashMap<usize, Option<GpuKvBuffer>>>,
    gpu_gdn_states: Mutex<HashMap<usize, Option<GpuGdnState>>>,
    tiers: RwLock<ComponentTiers>,
    gpu_q4_matvecs: AtomicU64,
    gpu_ptq1_0_matvecs: AtomicU64,
    gpu_q4_prefill_batches: AtomicU64,
    gpu_swa_decodes: AtomicU64,
    gpu_gdn_steps: AtomicU64,
    cpu_packed_matvecs: AtomicU64,
    cpu_f32_matvecs: AtomicU64,
    live_expert_gpu_calls: AtomicU64,
    live_expert_cpu_calls: AtomicU64,
}

impl TieredLinearBackend {
    fn new(
        packed: Option<Arc<PackedWeightStore>>,
        dequant_fn: Option<DequantFn>,
        tiers: ComponentTiers,
    ) -> Self {
        let loader = CudaKernelLoader::load_default().ok();
        Self {
            loader,
            packed,
            dequant_fn,
            q4_cache: Mutex::new(HashMap::new()),
            ptq1_0_cache: Mutex::new(HashMap::new()),
            gpu_kv_buffers: Mutex::new(HashMap::new()),
            gpu_gdn_states: Mutex::new(HashMap::new()),
            tiers: RwLock::new(tiers),
            gpu_q4_matvecs: AtomicU64::new(0),
            gpu_ptq1_0_matvecs: AtomicU64::new(0),
            gpu_q4_prefill_batches: AtomicU64::new(0),
            gpu_swa_decodes: AtomicU64::new(0),
            gpu_gdn_steps: AtomicU64::new(0),
            cpu_packed_matvecs: AtomicU64::new(0),
            cpu_f32_matvecs: AtomicU64::new(0),
            live_expert_gpu_calls: AtomicU64::new(0),
            live_expert_cpu_calls: AtomicU64::new(0),
        }
    }

    fn set_tiers(&self, tiers: ComponentTiers) {
        if let Ok(mut g) = self.tiers.write() {
            *g = tiers;
        }
    }

    fn tier_for_key(&self, key: &str) -> HardwareTier {
        self.tiers
            .read()
            .map(|g| g.tier_for_key(key))
            .unwrap_or(HardwareTier::CpuSimd)
    }
}

impl LinearBackend for TieredLinearBackend {
    fn linear(
        &self,
        key: &str,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        bias: Option<&[f32]>,
        f32_weight: Option<&[f32]>,
    ) -> Option<Result<Vec<f32>>> {
        if rows == 0 || bias.is_some() || in_dim == 0 || !in_dim.is_multiple_of(32) || out_dim == 0
        {
            return None;
        }
        let is_expert = parse_expert_id(key).is_some();
        if self.tier_for_key(key) != HardwareTier::GpuVram {
            if is_expert {
                self.live_expert_cpu_calls.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        let loader = self.loader.as_ref()?;
        // Native zero-repack 1.75 bpw PTQ1_0 GEMV cached on GPU across decode tokens.
        if rows == 1 && in_dim.is_multiple_of(128) && loader.gemm_f5_ptq1_0.is_some() {
            if let Some(ref store) = self.packed {
                if let Some((meta, raw)) = store.raw_bytes(key) {
                    if meta.dtype == DType::PTQ1_0 && meta.shape == [out_dim, in_dim] {
                        if let Ok(mut pcache) = self.ptq1_0_cache.lock() {
                            if !pcache.contains_key(key) {
                                pcache.insert(
                                    key.to_string(),
                                    CachedGpuPtq10::upload(raw, out_dim, in_dim).ok(),
                                );
                            }
                            if let Some(Some(cached)) = pcache.get(key) {
                                if let Ok(out) = unsafe {
                                    run_gpu_ptq1_0_gemv_cached(
                                        loader,
                                        x,
                                        cached,
                                        std::ptr::null_mut(),
                                    )
                                } {
                                    self.gpu_ptq1_0_matvecs.fetch_add(1, Ordering::Relaxed);
                                    if is_expert {
                                        self.live_expert_gpu_calls.fetch_add(1, Ordering::Relaxed);
                                    }
                                    return Some(Ok(out));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut cache = self.q4_cache.lock().ok()?;
        if !cache.contains_key(key) {
            let entry = (|| -> Option<CachedGpuQ4> {
                let w_buf: std::borrow::Cow<'_, [f32]> = if let Some(w) = f32_weight {
                    std::borrow::Cow::Borrowed(w)
                } else {
                    let store = self.packed.as_ref()?;
                    std::borrow::Cow::Owned(
                        store.dequantize_tensor_f32(key, self.dequant_fn).ok()?,
                    )
                };
                if w_buf.len() != out_dim * in_dim {
                    return None;
                }
                let (packed, scales, mins) = pack_q4_for_gpu(&w_buf, out_dim, in_dim).ok()?;
                let loader = CudaKernelLoader::load_default().ok()?;
                Some(CachedGpuQ4 {
                    loader,
                    packed,
                    scales,
                    mins,
                    n: out_dim,
                    k: in_dim,
                })
            })();
            cache.insert(key.to_string(), entry);
        }
        let gpu = cache.get(key)?.as_ref()?;
        let mat = GpuQ4Matrix {
            packed: &gpu.packed,
            scales: &gpu.scales,
            mins: Some(&gpu.mins),
            n: gpu.n,
            k: gpu.k,
        };
        if rows == 1 {
            match unsafe { run_gpu_q4_gemv(&gpu.loader, x, &mat, std::ptr::null_mut()) } {
                Ok(out) => {
                    self.gpu_q4_matvecs.fetch_add(1, Ordering::Relaxed);
                    if is_expert {
                        self.live_expert_gpu_calls.fetch_add(1, Ordering::Relaxed);
                    }
                    Some(Ok(out))
                }
                Err(_) => {
                    if is_expert {
                        self.live_expert_cpu_calls.fetch_add(1, Ordering::Relaxed);
                    }
                    None
                }
            }
        } else if gpu.loader.gemm_f1_q4_prefill_v3.is_some() {
            // Batched Tensor Core MMA prefill kernel (`launch_gemm_f1_q4_prefill_v3`).
            match unsafe { run_gpu_q4_gemm_prefill(&gpu.loader, x, rows, &mat, std::ptr::null_mut()) }
            {
                Ok(out) => {
                    self.gpu_q4_prefill_batches.fetch_add(1, Ordering::Relaxed);
                    self.gpu_q4_matvecs.fetch_add(rows as u64, Ordering::Relaxed);
                    if is_expert {
                        self.live_expert_gpu_calls.fetch_add(1, Ordering::Relaxed);
                    }
                    Some(Ok(out))
                }
                Err(_) => {
                    if is_expert {
                        self.live_expert_cpu_calls.fetch_add(1, Ordering::Relaxed);
                    }
                    None
                }
            }
        } else {
            let mut full = Vec::with_capacity(rows * out_dim);
            for r in 0..rows {
                let row_x = &x[r * in_dim..(r + 1) * in_dim];
                match unsafe { run_gpu_q4_gemv(&gpu.loader, row_x, &mat, std::ptr::null_mut()) } {
                    Ok(out) => {
                        self.gpu_q4_matvecs.fetch_add(1, Ordering::Relaxed);
                        full.extend_from_slice(&out);
                    }
                    Err(_) => return None,
                }
            }
            Some(Ok(full))
        }
    }

    fn record_cpu_packed(&self) {
        self.cpu_packed_matvecs.fetch_add(1, Ordering::Relaxed);
    }

    fn record_cpu_f32(&self) {
        self.cpu_f32_matvecs.fetch_add(1, Ordering::Relaxed);
    }

    fn swa_decode_cached(
        &self,
        layer: usize,
        q: &[f32],
        k_new: &[f32],
        v_new: &[f32],
        k_all: &[f32],
        v_all: &[f32],
        sm_scale: f32,
        softcap: f32,
        num_heads: usize,
        num_kv_heads: usize,
        total_seq_len: usize,
        head_dim: usize,
        query_pos: usize,
        window: usize,
    ) -> Option<Result<Vec<f32>>> {
        if self.tier_for_key("model.layers.0.self_attn.q_proj.weight") != HardwareTier::GpuVram {
            return None;
        }
        let loader = self.loader.as_ref()?;
        loader.swa_flash_decode?;
        let mut map = self.gpu_kv_buffers.lock().ok()?;
        let entry = map.entry(layer).or_insert(None);
        if GpuKvBuffer::ensure_and_append(
            entry,
            k_new,
            v_new,
            k_all,
            v_all,
            num_kv_heads,
            total_seq_len,
            head_dim,
        )
        .is_err()
        {
            return None;
        }
        let buf = entry.as_ref()?;
        match unsafe {
            buf.decode(
                loader,
                q,
                sm_scale,
                softcap,
                num_heads,
                query_pos,
                window,
                std::ptr::null_mut(),
            )
        } {
            Ok(out) => {
                self.gpu_swa_decodes.fetch_add(1, Ordering::Relaxed);
                Some(Ok(out))
            }
            Err(_) => None,
        }
    }

    fn gdn_step_cached(
        &self,
        layer: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a_log: &[f32],
        dt: &[f32],
        b: &[f32],
        state_init: &[f32],
        num_heads: usize,
        d_k: usize,
        d_v: usize,
    ) -> Option<Result<(Vec<f32>, Vec<f32>)>> {
        if self.tier_for_key("model.layers.0.self_attn.q_proj.weight") != HardwareTier::GpuVram {
            return None;
        }
        let loader = self.loader.as_ref()?;
        loader.gated_deltanet_step?;
        let mut map = self.gpu_gdn_states.lock().ok()?;
        let entry = map.entry(layer).or_insert(None);
        match unsafe {
            GpuGdnState::step(
                entry,
                loader,
                q,
                k,
                v,
                a_log,
                dt,
                b,
                None,
                state_init,
                num_heads,
                d_k,
                d_v,
                std::ptr::null_mut(),
            )
        } {
            Ok(res) => {
                self.gpu_gdn_steps.fetch_add(1, Ordering::Relaxed);
                Some(Ok(res))
            }
            Err(_) => None,
        }
    }
}

pub struct ExecutionEngine {
    vocab_size: usize,
    kv_cache: PagedKvCache,
    forward_engine: ArchForwardEngine,
    session_cache: SessionCache,
    speculative_strategy: Box<dyn SpeculativeStrategy>,
    speculative_gamma: usize,
    sampler: Sampler,
    lora_pool: MultiLoraPool,
    current_tile_config: TileConfig,
    last_hidden: Option<Vec<f32>>,
    pending_tokens: VecDeque<TokenId>,
    pending_expected_history: Option<Vec<TokenId>>,
    packed_store: Option<Arc<PackedWeightStore>>,
    linear_backend: Option<Arc<TieredLinearBackend>>,
    placement_plan: Option<ModelPlacementPlan>,
    runtime_stats: RuntimeTierStats,
    gpu_lm_head: Option<CachedGpuQ4>,
    gpu_lm_head_tried: bool,
    radix_cache: RadixCacheTree,
    kv_compression: KvCompressionMode,
    spill_manager: Option<NvmeSpillManager>,
    matmul_graph: Option<Mutex<MultiLayerMatmulGraph>>,
    matmul_graph_tried: bool,
    matmul_graph_history: Vec<TokenId>,
}

impl ExecutionEngine {
    pub fn new(vocab_size: usize, num_kv_blocks: usize) -> Self {
        let forward_engine = build_default_forward_engine(vocab_size.max(1));
        Self::from_forward_engine(forward_engine, num_kv_blocks)
    }

    pub fn from_forward_engine(forward_engine: ArchForwardEngine, num_kv_blocks: usize) -> Self {
        let vocab_size = forward_engine.config.vocab_size;
        let num_layers = forward_engine.config.num_hidden_layers;
        let layer_kinds: Vec<Mixer> = (0..num_layers)
            .map(|l| forward_engine.config.spec.mixer_for_layer(l))
            .collect();
        let mut kv_cache = if layer_kinds.is_empty() {
            PagedKvCache::new(num_kv_blocks)
        } else {
            PagedKvCache::with_loop_schedule(
                num_kv_blocks,
                &layer_kinds,
                forward_engine.config.loop_schedule,
                forward_engine.config.num_kv_shared_layers,
            )
        };
        // DuoAttention head-role budget: 25% retrieval (full KV), 75% streaming (sink+512 window).
        let n_heads = forward_engine.config.num_attention_heads;
        if n_heads > 0 {
            let n_retrieval = n_heads.div_ceil(4);
            let mut roles = Vec::with_capacity(n_heads);
            for h in 0..n_heads {
                if h < n_retrieval {
                    roles.push(HeadCacheRole::Retrieval);
                } else {
                    roles.push(HeadCacheRole::Streaming {
                        sink_tokens: 4,
                        local_window: 512,
                    });
                }
            }
            kv_cache.set_head_roles(roles);
        }
        let speculative_strategy: Box<dyn SpeculativeStrategy> =
            if forward_engine.config.spec.flags.contains(Flags::MTP_HEADS) {
                Box::new(MtpStrategy::with_dims(
                    forward_engine.config.num_mtp_layers.max(1),
                    forward_engine.config.hidden_size,
                    vocab_size,
                ))
            } else {
                Box::new(NgramStrategy::new(3))
            };
        Self {
            vocab_size,
            kv_cache,
            forward_engine,
            session_cache: SessionCache::new(),
            speculative_strategy,
            speculative_gamma: 4,
            sampler: Sampler::default(),
            lora_pool: MultiLoraPool::default(),
            current_tile_config: TileConfig {
                tile_n: 128,
                tile_k: 64,
                split_k: 8,
                skip_zeros: false,
            },
            last_hidden: None,
            pending_tokens: VecDeque::new(),
            pending_expected_history: None,
            packed_store: None,
            linear_backend: None,
            placement_plan: None,
            runtime_stats: RuntimeTierStats::default(),
            gpu_lm_head: None,
            gpu_lm_head_tried: false,
            radix_cache: RadixCacheTree::new(),
            kv_compression: KvCompressionMode::None,
            spill_manager: None,
            matmul_graph: None,
            matmul_graph_tried: false,
            matmul_graph_history: Vec::new(),
        }
    }

    pub fn from_safetensors(config: ForwardConfig, model: &SafeTensorModel) -> Result<Self> {
        let weights = load_safetensors_weights(model, None)?;
        let engine = ArchForwardEngine::new(config, weights);
        Ok(Self::from_forward_engine(engine, 1024))
    }

    /// Loads a single- or multi-shard SafeTensors checkpoint via zero-copy `mmap` for 2D
    /// `F32`/`F16`/`BF16` weights while keeping 1D norms/biases in `WeightStore`.
    pub fn from_safetensors_packed(config: ForwardConfig, model: &SafeTensorModel) -> Result<Self> {
        Self::from_safetensors_packed_with_weights(config, model, WeightStore::new(), None)
    }

    fn from_safetensors_packed_with_weights(
        config: ForwardConfig,
        model: &SafeTensorModel,
        mut weights: WeightStore,
        quant_hint: Option<&str>,
    ) -> Result<Self> {
        let mut packed = PackedWeightStore::new();
        let mut shard_ids: HashMap<PathBuf, usize> = HashMap::new();
        for info in &model.tensors {
            let can_pack = info.shape.len() == 2
                && matches!(info.dtype, DType::F32 | DType::F16 | DType::BF16)
                && model.paired_scale_tensor(&info.name).is_none();
            if can_pack {
                let sid = match shard_ids.get(&info.shard_path) {
                    Some(&id) => id,
                    None => {
                        let mapped = MappedFile::open(&info.shard_path)?;
                        let id = packed.add_mapped_shard(mapped);
                        shard_ids.insert(info.shard_path.clone(), id);
                        id
                    }
                };
                let off = usize::try_from(info.data_offset).map_err(|_| AirError::InvalidShape {
                    expected: vec![usize::MAX],
                    actual: vec![0],
                })?;
                packed.register_shard_tensor(
                    info.name.clone(),
                    sid,
                    info.dtype,
                    info.shape.clone(),
                    off,
                    info.size_bytes,
                )?;
            } else {
                let data = model.read_dequantized_f32_with(&info.name, |m, w_info, raw| {
                    dequantize_safetensors_tensor(m, w_info, raw, quant_hint)
                })?;
                weights.insert(info.name.clone(), info.shape.clone(), data)?;
            }
        }
        let mut engine = Self::from_forward_engine(ArchForwardEngine::new(config, weights), 1024);
        engine.set_packed_store(Some(Arc::new(packed)));
        Ok(engine)
    }

    pub fn from_model_dir_packed(path: impl AsRef<Path>) -> Result<Self> {
        let dir = path.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))?;
        let mut config = ForwardConfig::from_hf_config_json(&cfg_str)?;
        let hadamard_path = dir.join("hadamard.json");
        if hadamard_path.exists() {
            let h_str = std::fs::read_to_string(&hadamard_path)?;
            config.hadamard = Some(HadamardConfig::from_json_str(&h_str)?);
        }
        let mut sidecar_weights = WeightStore::new();
        let (has_uqe_tensors, quant_hint) = load_uqe_sidecars(dir, &mut sidecar_weights)?;
        match parse_safetensors_auto(dir) {
            Ok(st) => Self::from_safetensors_packed_with_weights(
                config,
                &st,
                sidecar_weights,
                quant_hint.as_deref(),
            ),
            Err(e) => {
                if !has_uqe_tensors {
                    return Err(AirError::Config(format!("SafeTensors load failed: {e}")));
                }
                Ok(Self::from_forward_engine(
                    ArchForwardEngine::new(config, sidecar_weights),
                    1024,
                ))
            }
        }
    }

    pub fn from_model_dir(path: impl AsRef<Path>) -> Result<Self> {
        let dir = path.as_ref();
        let cfg_path = dir.join("config.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)?;
        let mut config = ForwardConfig::from_hf_config_json(&cfg_str)?;

        let hadamard_path = dir.join("hadamard.json");
        if hadamard_path.exists() {
            let h_str = std::fs::read_to_string(&hadamard_path)?;
            config.hadamard = Some(HadamardConfig::from_json_str(&h_str)?);
        }

        let mut weights = WeightStore::new();
        let (has_uqe_tensors, quant_hint) = load_uqe_sidecars(dir, &mut weights)?;

        match parse_safetensors_auto(dir) {
            Ok(model) => {
                populate_safetensors_weights(&model, &mut weights, quant_hint.as_deref())?;
            }
            Err(e) => {
                if !has_uqe_tensors {
                    return Err(AirError::Other(format!("safetensors load failed: {e}")));
                }
            }
        }

        Ok(Self::from_forward_engine(
            ArchForwardEngine::new(config, weights),
            1024,
        ))
    }

    /// Parses ONLY GGUF header metadata into a `ForwardConfig` (never reads tensor weights).
    pub fn config_from_gguf_header(gguf: &GgufFile) -> Result<ForwardConfig> {
        let arch = gguf_str(gguf, "general.architecture").unwrap_or("llama");
        let general_name = gguf_str(gguf, "general.name").unwrap_or("");
        let general_basename = gguf_str(gguf, "general.basename").unwrap_or("");
        let is_bonsai = arch.eq_ignore_ascii_case("bonsai")
            || general_name.to_ascii_lowercase().contains("bonsai")
            || general_basename.to_ascii_lowercase().contains("bonsai");
        let model_type = if is_bonsai {
            "bonsai"
        } else {
            match arch {
                "qwen35" => "qwen3_5",
                "qwen35moe" => "qwen3_5_moe",
                "qwen36" | "qwen3_6" => "qwen3_6",
                "qwen36moe" | "qwen3_6_moe" => "qwen3_6_moe",
                "qwen4" => "qwen4",
                "qwen4moe" | "qwen4_moe" => "qwen4_moe",
                "qwen4exp" | "qwen4_exp" => "qwen4_exp",
                "qwen3next" => "qwen3_next",
                "qwen3moe" => "qwen3_moe",
                "qwen2moe" => "qwen2_moe",
                "qwen2vl" => "qwen2_5_vl",
                "qwen3vl" => "qwen3_vl",
                "deepseek2" => "deepseek_v2",
                "deepseek3" => "deepseek_v3",
                "deepseek4" => "deepseek_v4",
                "glm4" | "glm4moe" => "glm4_moe",
                "glm5" => "glm5",
                "kimi-k2" | "kimi_k2" => "kimi_k2",
                "kimi-k25" | "kimi_k25" => "kimi_k25",
                "gpt-oss" | "gpt_oss" => "gpt_oss",
                "falcon-h1" | "falcon_h1" => "falcon_h1",
                "nemotron3" | "nemotron_3" => "nemotron_3",
                "granite4" | "granite_4" => "granite4",
                "granitehybrid" | "granitemoehybrid" => "granite_moe_hybrid",
                "jamba" => "jamba",
                "zamba2" => "zamba2",
                "bamba" => "bamba",
                "mimo" | "mimo2" | "mimo-v2" => "mimo_v2",
                "step3" | "step3vl" => "step3",
                "afmoe" => "afmoe",
                "minimax-m1" | "minimax_m1" => "minimax_m1",
                "minimax-m2" | "minimax_m2" => "minimax_m2",
                "gemma3n" => "gemma3n",
                "gemma4" => "gemma4",
                "rwkv6" => "rwkv6",
                "rwkv7" => "rwkv7",
                "lfm2moe" => "lfm2_moe",
                "command-r" | "cohere2" => "cohere2",
                "phi3" => "phi3",
                "phi4" => "phi4",
                "olmo2" => "olmo2",
                "olmo3" => "olmo3",
                "mistral3" | "devstral" | "magistral" => "mistral3",
                "mixtral" => "mixtral",
                "internlm3" => "internlm3",
                "baichuan" => "baichuan",
                "solar" => "solar",
                "nomic-bert" | "modern-bert" => "modernbert",
                "mamba" | "mamba2" => "mamba2",
                other => other,
            }
        };

        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| AirError::GgufParse("missing token_embd.weight".into()))?;
        let emb_dims = &emb_info.dimensions;
        let hidden_size = gguf_usize(gguf, &format!("{arch}.embedding_length"))
            .unwrap_or_else(|| emb_dims.first().copied().unwrap_or(64) as usize);
        let vocab_size = gguf_usize(gguf, &format!("{arch}.vocab_size"))
            .unwrap_or_else(|| emb_dims.get(1).copied().unwrap_or(256) as usize);
        let num_layers = gguf_usize(gguf, &format!("{arch}.block_count")).unwrap_or(1);
        let num_heads = gguf_usize(gguf, &format!("{arch}.attention.head_count")).unwrap_or(4);
        let num_kv_heads =
            gguf_usize(gguf, &format!("{arch}.attention.head_count_kv")).unwrap_or(num_heads);
        let intermediate_size =
            gguf_usize(gguf, &format!("{arch}.feed_forward_length")).unwrap_or(hidden_size * 4);
        let head_dim = gguf_usize(gguf, &format!("{arch}.attention.key_length"))
            .unwrap_or_else(|| hidden_size / num_heads.max(1));
        let rms_eps = gguf_f32(gguf, &format!("{arch}.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf_f32(gguf, &format!("{arch}.attention.layer_norm_epsilon")))
            .unwrap_or(1e-5);
        let rope_theta = gguf_f32(gguf, &format!("{arch}.rope.freq_base")).unwrap_or(10_000.0);
        let max_ctx = gguf_usize(gguf, &format!("{arch}.context_length")).unwrap_or(2048);
        let tie_emb = !gguf.tensors.contains_key("output.weight");

        let mut cfg_obj = serde_json::Map::new();
        cfg_obj.insert("model_type".into(), serde_json::json!(model_type));
        cfg_obj.insert("vocab_size".into(), serde_json::json!(vocab_size));
        cfg_obj.insert("hidden_size".into(), serde_json::json!(hidden_size));
        cfg_obj.insert(
            "intermediate_size".into(),
            serde_json::json!(intermediate_size),
        );
        cfg_obj.insert("num_hidden_layers".into(), serde_json::json!(num_layers));
        cfg_obj.insert("num_attention_heads".into(), serde_json::json!(num_heads));
        cfg_obj.insert(
            "num_key_value_heads".into(),
            serde_json::json!(num_kv_heads),
        );
        cfg_obj.insert("head_dim".into(), serde_json::json!(head_dim));
        cfg_obj.insert("rms_norm_eps".into(), serde_json::json!(rms_eps));
        cfg_obj.insert("rope_theta".into(), serde_json::json!(rope_theta));
        cfg_obj.insert("max_position_embeddings".into(), serde_json::json!(max_ctx));
        cfg_obj.insert("tie_word_embeddings".into(), serde_json::json!(tie_emb));

        if let Some(sw) = gguf_usize(gguf, &format!("{arch}.sliding_window"))
            .or_else(|| gguf_usize(gguf, &format!("{arch}.attention.sliding_window")))
        {
            cfg_obj.insert("sliding_window".into(), serde_json::json!(sw));
        }
        if let Some(v_len) = gguf_usize(gguf, &format!("{arch}.attention.value_length")) {
            cfg_obj.insert("v_head_dim".into(), serde_json::json!(v_len));
            cfg_obj.insert("linear_value_head_dim".into(), serde_json::json!(v_len));
        }
        if let Some(rope_dim) = gguf_usize(gguf, &format!("{arch}.rope.dimension_count")) {
            if rope_dim > 0 && head_dim > 0 && rope_dim < head_dim {
                cfg_obj.insert(
                    "partial_rotary_factor".into(),
                    serde_json::json!(rope_dim as f32 / head_dim as f32),
                );
            }
        }
        if let Some(n_exp) = gguf_usize(gguf, &format!("{arch}.expert_count")) {
            cfg_obj.insert("num_local_experts".into(), serde_json::json!(n_exp));
        }
        if let Some(k_exp) = gguf_usize(gguf, &format!("{arch}.expert_used_count")) {
            cfg_obj.insert("num_experts_per_tok".into(), serde_json::json!(k_exp));
        }
        if let Some(moe_inter) = gguf_usize(gguf, &format!("{arch}.expert_feed_forward_length")) {
            cfg_obj.insert("moe_intermediate_size".into(), serde_json::json!(moe_inter));
        }
        if let Some(n_shared) = gguf_usize(gguf, &format!("{arch}.expert_shared_count")) {
            cfg_obj.insert("n_shared_experts".into(), serde_json::json!(n_shared));
        }
        if let Some(sh_inter) =
            gguf_usize(gguf, &format!("{arch}.expert_shared_feed_forward_length"))
        {
            cfg_obj.insert(
                "shared_expert_intermediate_size".into(),
                serde_json::json!(sh_inter),
            );
        }
        if let Some(ssm_state) = gguf_usize(gguf, &format!("{arch}.ssm.state_size")) {
            cfg_obj.insert("ssm_state_size".into(), serde_json::json!(ssm_state));
            cfg_obj.insert("linear_key_head_dim".into(), serde_json::json!(ssm_state));
        }
        if let Some(ssm_conv) = gguf_usize(gguf, &format!("{arch}.ssm.conv_kernel")) {
            cfg_obj.insert("conv_kernel".into(), serde_json::json!(ssm_conv));
            cfg_obj.insert("linear_conv_kernel_dim".into(), serde_json::json!(ssm_conv));
        }
        if let Some(ssm_groups) = gguf_usize(gguf, &format!("{arch}.ssm.group_count")) {
            cfg_obj.insert("n_groups".into(), serde_json::json!(ssm_groups));
            cfg_obj.insert("linear_num_key_heads".into(), serde_json::json!(ssm_groups));
        }
        if let Some(ts_rank) = gguf_usize(gguf, &format!("{arch}.ssm.time_step_rank")) {
            cfg_obj.insert("linear_num_value_heads".into(), serde_json::json!(ts_rank));
        }
        if let Some(mtp_layers) = gguf_usize(gguf, &format!("{arch}.nextn_predict_layers")) {
            cfg_obj.insert(
                "num_nextn_predict_layers".into(),
                serde_json::json!(mtp_layers),
            );
        }
        if let Some(full_iv) = gguf_usize(gguf, &format!("{arch}.full_attention_interval")) {
            cfg_obj.insert("full_attention_interval".into(), serde_json::json!(full_iv));
        }
        if let Some(kv_lora) = gguf_usize(gguf, &format!("{arch}.attention.kv_lora_rank")) {
            cfg_obj.insert("kv_lora_rank".into(), serde_json::json!(kv_lora));
        }
        if let Some(q_lora) = gguf_usize(gguf, &format!("{arch}.attention.q_lora_rank")) {
            cfg_obj.insert("q_lora_rank".into(), serde_json::json!(q_lora));
        }
        if let Some(local_theta) = gguf_f32(gguf, &format!("{arch}.rope.freq_base_local")) {
            cfg_obj.insert(
                "rope_local_base_freq".into(),
                serde_json::json!(local_theta),
            );
        }
        if let Some(qver) = gguf_usize(gguf, "general.quantization_version") {
            cfg_obj.insert("quantization_version".into(), serde_json::json!(qver));
        }
        if is_bonsai {
            cfg_obj.insert("bonsai".into(), serde_json::json!(true));
        }
        if let Some(hbs) = gguf_usize(gguf, &format!("{arch}.hadamard.block_size"))
            .or_else(|| gguf_usize(gguf, "hadamard.block_size"))
        {
            cfg_obj.insert(
                "hadamard".into(),
                serde_json::json!({
                    "block_size": hbs,
                    "apply_to_activations": true
                }),
            );
        }

        let cfg_val = serde_json::Value::Object(cfg_obj);
        ForwardConfig::from_hf_config_json(&cfg_val.to_string())
    }

    /// Reads ONLY config metadata (no weights) from a `.gguf` file or SafeTensors directory.
    /// Returns `(display_name, config, estimated_bpw, sibling_vision_bytes, sibling_mtp_bytes)`.
    pub fn inspect_model_placement_inputs(
        path: impl AsRef<Path>,
    ) -> Result<(String, ForwardConfig, f64, u64, u64)> {
        let p = path.as_ref();
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let (cfg, bpw, scan_dir) = if p.is_file() {
            let gguf = GgufFile::open(p)?;
            let cfg = Self::config_from_gguf_header(&gguf)?;
            let file_bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let total_elems: u128 = gguf
                .tensors
                .values()
                .map(|t| t.dimensions.iter().map(|&d| d as u128).product::<u128>())
                .sum();
            let est_bpw = if total_elems > 0 && file_bytes > 0 {
                ((file_bytes as f64 * 8.0) / total_elems as f64).clamp(1.0, 16.0)
            } else {
                4.5
            };
            (cfg, est_bpw, p.parent())
        } else {
            let cfg_path = p.join("config.json");
            let txt = std::fs::read_to_string(&cfg_path).map_err(|e| {
                AirError::Config(format!("cannot read {}: {e}", cfg_path.display()))
            })?;
            let cfg = ForwardConfig::from_hf_config_json(&txt)?;
            (cfg, 16.0, Some(p))
        };

        let mut vision_bytes = 0u64;
        let mut mtp_bytes = 0u64;
        if let Some(dir) = scan_dir {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let ep = ent.path();
                    if ep == p || !ep.is_file() {
                        continue;
                    }
                    let fl = ep
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    if fl.starts_with("mmproj") && fl.ends_with(".gguf") {
                        vision_bytes = vision_bytes.max(sz);
                    } else if (fl.contains("mtp-") || fl.contains("dflash-"))
                        && fl.ends_with(".gguf")
                    {
                        mtp_bytes = mtp_bytes.max(sz);
                    }
                }
            }
        }
        Ok((name, cfg, bpw, vision_bytes, mtp_bytes))
    }

    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let config = Self::config_from_gguf_header(&gguf)?;

        let mut weights = WeightStore::new();
        for (gguf_name, info) in &gguf.tensors {
            if let Some(hf_name) = map_gguf_tensor_name(gguf_name) {
                let data = gguf.read_tensor_f32_with(gguf_name, dequantize_gguf_tensor)?;
                let shape: Vec<usize> = info.dimensions.iter().rev().map(|&d| d as usize).collect();
                let mut was_split = false;
                if shape.len() == 3 {
                    if let Some(prefix) = hf_name.strip_suffix(".weight") {
                        for proj in ["gate_proj", "up_proj", "down_proj"] {
                            if let Some(mlp_experts_prefix) =
                                prefix.strip_suffix(&format!(".{proj}"))
                            {
                                if mlp_experts_prefix.ends_with(".mlp.experts") {
                                    let n_exp = shape[0];
                                    let rows = shape[1];
                                    let cols = shape[2];
                                    let exp_len = rows * cols;
                                    for (e, chunk) in
                                        data.chunks_exact(exp_len).enumerate().take(n_exp)
                                    {
                                        weights.insert(
                                            format!("{mlp_experts_prefix}.{e}.{proj}.weight"),
                                            vec![rows, cols],
                                            chunk.to_vec(),
                                        )?;
                                    }
                                    was_split = true;
                                }
                            }
                        }
                    }
                }
                if !was_split {
                    weights.insert(hf_name, shape, data)?;
                }
            }
        }

        let engine = ArchForwardEngine::new(config, weights);
        Ok(Self::from_forward_engine(engine, 1024))
    }

    pub fn set_speculative_strategy(&mut self, strategy: Box<dyn SpeculativeStrategy>) {
        self.speculative_strategy = strategy;
        self.pending_tokens.clear();
        self.pending_expected_history = None;
    }

    pub fn set_speculative_gamma(&mut self, gamma: usize) {
        self.speculative_gamma = gamma;
    }

    pub fn speculative_strategy(&self) -> &dyn SpeculativeStrategy {
        &*self.speculative_strategy
    }

    pub fn speculative_strategy_mut(&mut self) -> &mut dyn SpeculativeStrategy {
        &mut *self.speculative_strategy
    }

    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    pub fn set_sampler(&mut self, sampler: Sampler) {
        self.sampler = sampler;
    }

    pub fn lora_pool(&self) -> &MultiLoraPool {
        &self.lora_pool
    }

    pub fn lora_pool_mut(&mut self) -> &mut MultiLoraPool {
        &mut self.lora_pool
    }

    pub fn load_lora_adapter(&mut self, adapter: LoraAdapter) {
        self.lora_pool.load_adapter(adapter);
    }

    pub fn set_active_lora(&mut self, id: Option<AdapterId>) -> Result<()> {
        self.lora_pool.set_active(id)
    }

    pub fn kv_cache(&self) -> &PagedKvCache {
        &self.kv_cache
    }

    pub fn kv_cache_mut(&mut self) -> &mut PagedKvCache {
        &mut self.kv_cache
    }

    pub fn reset_cache(&mut self) {
        self.session_cache.clear();
        self.last_hidden = None;
        self.pending_tokens.clear();
        self.pending_expected_history = None;
        self.matmul_graph_history.clear();
    }

    pub fn cached_len(&self) -> usize {
        self.session_cache.cached_len()
    }

    pub fn gdn_cache_hits(&self) -> usize {
        self.session_cache.gdn_cache_hits()
    }

    /// Exact byte footprint of eagerly materialized `f32` tensors in `WeightStore`.
    pub fn weight_store_f32_bytes(&self) -> usize {
        self.forward_engine.weights.f32_bytes()
    }

    /// Total packed byte footprint in the attached zero-copy `mmap` `PackedWeightStore`.
    pub fn packed_store_bytes(&self) -> usize {
        self.packed_store
            .as_ref()
            .map_or(0, |s| s.packed_bytes())
    }

    /// Attaches a zero-copy `mmap` `PackedWeightStore` for all transformer-layer & `lm_head` ops.
    pub fn set_packed_store(&mut self, store: Option<Arc<PackedWeightStore>>) {
        self.packed_store = store.clone();
        self.forward_engine
            .weights
            .set_packed(store.clone(), Some(dequantize_gguf_tensor));
        self.gpu_lm_head = None;
        self.gpu_lm_head_tried = false;
        self.matmul_graph = None;
        self.matmul_graph_tried = false;
        self.matmul_graph_history.clear();
        if let Some(ref old) = self.linear_backend {
            self.runtime_stats.gpu_q4_matvecs += old.gpu_q4_matvecs.load(Ordering::Relaxed);
            self.runtime_stats.gpu_ptq1_0_matvecs +=
                old.gpu_ptq1_0_matvecs.load(Ordering::Relaxed);
            self.runtime_stats.gpu_q4_prefill_batches +=
                old.gpu_q4_prefill_batches.load(Ordering::Relaxed);
            self.runtime_stats.gpu_swa_decodes += old.gpu_swa_decodes.load(Ordering::Relaxed);
            self.runtime_stats.gpu_gdn_steps += old.gpu_gdn_steps.load(Ordering::Relaxed);
            self.runtime_stats.cpu_packed_matvecs +=
                old.cpu_packed_matvecs.load(Ordering::Relaxed);
            self.runtime_stats.cpu_f32_matvecs += old.cpu_f32_matvecs.load(Ordering::Relaxed);
            self.runtime_stats.live_expert_hits_vram +=
                old.live_expert_gpu_calls.load(Ordering::Relaxed);
            self.runtime_stats.live_expert_calls_cpu +=
                old.live_expert_cpu_calls.load(Ordering::Relaxed);
            let new_backend = Arc::new(TieredLinearBackend::new(
                store,
                Some(dequantize_gguf_tensor),
                ComponentTiers::from_plan(self.placement_plan.as_ref()),
            ));
            self.forward_engine
                .set_linear_backend(Some(Arc::clone(&new_backend) as Arc<dyn LinearBackend>));
            self.linear_backend = Some(new_backend);
        }
    }

    pub fn packed_store(&self) -> Option<&Arc<PackedWeightStore>> {
        self.packed_store.as_ref()
    }

    /// Loads a `.uqe.json` quantized manifest + companion `.bin` weights directly into `ExecutionEngine`.
    /// Shared by `air-cli` and `air-server` (zero duplicated loader logic).
    pub fn from_uqe_manifest(uqe_path: impl AsRef<Path>) -> Result<(Self, String)> {
        let uqe_path = uqe_path.as_ref();
        let raw = std::fs::read_to_string(uqe_path)?;
        let manifest: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| AirError::Config(format!("invalid .uqe.json manifest: {e}")))?;

        let parent = uqe_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));

        let cfg_val = if let Some(c) = manifest.get("config").filter(|v| v.is_object()) {
            c.clone()
        } else {
            let cfg_raw = std::fs::read_to_string(parent.join("config.json")).map_err(|e| {
                AirError::Config(format!(
                    "missing 'config' in {} and sibling config.json: {e}",
                    uqe_path.display()
                ))
            })?;
            serde_json::from_str(&cfg_raw)
                .map_err(|e| AirError::Config(format!("invalid sibling config.json: {e}")))?
        };
        let chat_model_type = cfg_val
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| {
                cfg_val
                    .get("text_config")
                    .and_then(|t| t.get("model_type"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("auto")
            .to_string();
        let cfg_str = serde_json::to_string(&cfg_val).map_err(|e| AirError::Other(e.to_string()))?;
        let config = ForwardConfig::from_hf_config_json(&cfg_str)?;

        let bin_path = if let Some(wf) = manifest.get("weights_file").and_then(|v| v.as_str()) {
            parent.join(wf)
        } else {
            let name = uqe_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.uqe.json");
            let stem = name.strip_suffix(".uqe.json").unwrap_or(name);
            parent.join(format!("{stem}.bin"))
        };
        let bin_bytes = std::fs::read(&bin_path)?;

        let tensors = manifest
            .get("tensors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| AirError::Config("missing 'tensors' array in .uqe.json".into()))?;
        let mut weights = WeightStore::new();
        for entry in tensors {
            let name = entry
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AirError::Config("missing tensor name in .uqe.json".into()))?;
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| AirError::Config(format!("missing shape for {name}")))?
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            let orig_len = entry
                .get("orig_len")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("missing orig_len for {name}")))?
                as usize;
            let padded_len = entry
                .get("padded_len")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("missing padded_len for {name}")))?
                as usize;
            let fmt = entry
                .get("format")
                .and_then(|v| v.as_str())
                .unwrap_or("Q4_0");
            let offset = entry
                .get("offset")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("missing offset for {name}")))?
                as usize;
            let byte_len = entry
                .get("bytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("missing bytes for {name}")))?
                as usize;

            let end = offset
                .checked_add(byte_len)
                .filter(|&e| e <= bin_bytes.len())
                .ok_or_else(|| {
                    AirError::Config(format!("out-of-bounds tensor slice for {name}"))
                })?;
            let payload = &bin_bytes[offset..end];
            let mut dequant = if fmt.eq_ignore_ascii_case("Q4_0") {
                let num_blocks = padded_len / 32;
                let scale_bytes = num_blocks * 4;
                if payload.len() < scale_bytes {
                    return Err(AirError::Config(format!("truncated scales for {name}")));
                }
                let scales: Vec<f32> = payload[..scale_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let mut buf = vec![0.0f32; padded_len];
                dequantize_q4_0(&payload[scale_bytes..], &scales, &mut buf);
                buf
            } else if fmt.eq_ignore_ascii_case("Q8_0") {
                let num_blocks = padded_len / 32;
                let scale_bytes = num_blocks * 4;
                if payload.len() < scale_bytes {
                    return Err(AirError::Config(format!("truncated scales for {name}")));
                }
                let scales: Vec<f32> = payload[..scale_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let packed_i8: Vec<i8> = payload[scale_bytes..].iter().map(|&b| b as i8).collect();
                let mut buf = vec![0.0f32; padded_len];
                dequantize_q8_0(&packed_i8, &scales, &mut buf);
                buf
            } else if fmt.eq_ignore_ascii_case("PTQ1_0") {
                dequantize_gguf_tensor(DType::PTQ1_0, payload, padded_len)?
            } else if fmt.eq_ignore_ascii_case("Q1_0_G128") || fmt.eq_ignore_ascii_case("Q1_0") {
                dequantize_gguf_tensor(DType::Q1_0_g128, payload, padded_len)?
            } else if fmt.eq_ignore_ascii_case("PQ2_0") {
                dequantize_gguf_tensor(DType::PQ2_0, payload, padded_len)?
            } else if fmt.eq_ignore_ascii_case("TQ1_0") {
                dequantize_gguf_tensor(DType::TQ1_0, payload, padded_len)?
            } else if fmt.eq_ignore_ascii_case("TQ2_0") {
                dequantize_gguf_tensor(DType::TQ2_0, payload, padded_len)?
            } else {
                return Err(AirError::Config(format!(
                    "unsupported UQE format '{fmt}' for {name}"
                )));
            };
            dequant.truncate(orig_len);
            weights.insert(name, shape, dequant)?;
        }

        let mut engine = Self::from_forward_engine(ArchForwardEngine::new(config, weights), 1024);
        engine.load_placement_overrides_default();
        Ok((engine, chat_model_type))
    }

    /// Opens a GGUF model in true zero-copy `mmap` mode: keeps ALL 2D linear matrices,
    /// embeddings, and `lm_head` packed in `mmap` (zero eager `Vec<f32>` expansion!),
    /// loading only tiny 1D norms/biases/scalars/conv kernels into `f32` `WeightStore`.
    pub fn from_gguf_packed(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let gguf = GgufFile::open(p)?;
        let config = Self::config_from_gguf_header(&gguf)?;
        let store = Arc::new(Self::open_gguf_packed(p)?);

        let mut weights = WeightStore::new();
        for (gguf_name, info) in &gguf.tensors {
            let Some(hf_name) = map_gguf_tensor_name(gguf_name) else {
                continue;
            };
            let shape: Vec<usize> = info.dimensions.iter().rev().map(|&d| d as usize).collect();
            let is_fused_3d_expert = shape.len() == 3
                && hf_name.strip_suffix(".weight").is_some_and(|prefix| {
                    ["gate_proj", "up_proj", "down_proj"].iter().any(|proj| {
                        prefix
                            .strip_suffix(&format!(".{proj}"))
                            .is_some_and(|p| p.ends_with(".mlp.experts"))
                    })
                });
            if is_fused_3d_expert {
                continue; // Already sliced zero-copy into `PackedWeightStore` by `open_gguf_packed`!
            }
            let keep_f32 = shape.len() != 2
                || hf_name.contains("norm")
                || hf_name.contains("bias")
                || hf_name.contains("conv")
                || hf_name.contains("A_log")
                || hf_name.contains("sinks")
                || hf_name.contains("scale");
            if !keep_f32 {
                continue;
            }
            let data = gguf.read_tensor_f32_with(gguf_name, dequantize_gguf_tensor)?;
            weights.insert(hf_name, shape, data)?;
        }

        weights.set_packed(Some(Arc::clone(&store)), Some(dequantize_gguf_tensor));
        let mut forward_engine = ArchForwardEngine::new(config, weights);
        let backend = Arc::new(TieredLinearBackend::new(
            Some(Arc::clone(&store)),
            Some(dequantize_gguf_tensor),
            ComponentTiers::default(),
        ));
        forward_engine.set_linear_backend(Some(Arc::clone(&backend) as Arc<dyn LinearBackend>));
        let mut engine = Self::from_forward_engine(forward_engine, 1024);
        engine.packed_store = Some(store);
        engine.linear_backend = Some(backend);
        Ok(engine)
    }

    /// Returns the tier assigned to `Token Embeddings / LM Head` by the active placement plan.
    fn lm_head_tier_from_plan(&self) -> HardwareTier {
        let Some(ref plan) = self.placement_plan else {
            return HardwareTier::CpuSimd;
        };
        plan.components
            .iter()
            .find(|c| {
                let low = c.component.to_ascii_lowercase();
                low.contains("lm head") || low.contains("token embedding")
            })
            .map(|c| c.tier)
            .unwrap_or(HardwareTier::GpuVram)
    }

    /// Applies a `ModelPlacementPlan` at runtime across ALL transformer layers + `lm_head`.
    pub fn set_placement_plan(&mut self, plan: Option<ModelPlacementPlan>) {
        self.placement_plan = plan;
        self.gpu_lm_head = None;
        self.gpu_lm_head_tried = false;
        self.matmul_graph = None;
        self.matmul_graph_tried = false;
        self.matmul_graph_history.clear();
        let tiers = ComponentTiers::from_plan(self.placement_plan.as_ref());
        if let Some(ref backend) = self.linear_backend {
            backend.set_tiers(tiers);
        } else {
            let backend = Arc::new(TieredLinearBackend::new(
                self.packed_store.clone(),
                Some(dequantize_gguf_tensor),
                tiers,
            ));
            self.forward_engine
                .set_linear_backend(Some(Arc::clone(&backend) as Arc<dyn LinearBackend>));
            self.linear_backend = Some(backend);
        }
        self.runtime_stats.active_placement_model =
            self.placement_plan.as_ref().map(|p| p.model_name.clone());
        self.runtime_stats.lm_head_tier = Some(self.lm_head_tier_from_plan());
    }

    pub fn placement_plan(&self) -> Option<&ModelPlacementPlan> {
        self.placement_plan.as_ref()
    }

    /// Loads `~/.air-rs/placement.json` if present and applies it to this engine at runtime.
    pub fn load_placement_overrides_default(&mut self) -> bool {
        let path = air_core::home_dir()
            .map(|h| h.join(".air-rs").join("placement.json"))
            .unwrap_or_else(|| PathBuf::from(".air-rs/placement.json"));
        let Ok(txt) = std::fs::read_to_string(path) else {
            return false;
        };
        let Ok(plan) = serde_json::from_str::<ModelPlacementPlan>(&txt) else {
            return false;
        };
        self.set_placement_plan(Some(plan));
        true
    }

    fn ensure_matmul_graph(&mut self) {
        if self.matmul_graph_tried {
            return;
        }
        self.matmul_graph_tried = true;
        let tiers = ComponentTiers::from_plan(self.placement_plan.as_ref());
        if tiers.attn != HardwareTier::GpuVram || tiers.ffn != HardwareTier::GpuVram {
            return;
        }
        let cfg = &self.forward_engine.config;
        let rope_theta = match cfg.spec.position {
            Position::Rope { theta } => theta,
            Position::None => 0.0,
            _ => return,
        };
        if cfg.spec.norm != Norm::RmsNorm
            || cfg.spec.norm_place != NormPlace::Pre
            || cfg.spec.ffn != Ffn::SwiGlu
            || cfg.spec.gate != Gate::None
            || !matches!(cfg.spec.logit_xform, LogitXform::None)
            || cfg.spec.flags.contains(Flags::QK_NORM)
            || cfg.spec.flags.contains(Flags::BIDIRECTIONAL)
            || cfg.spec.flags.contains(Flags::ATTN_RESIDUAL)
            || cfg.norm_unit_offset
            || cfg.hadamard.is_some()
            || cfg.attention_k_eq_v
            || cfg.num_hidden_layers == 0
            || cfg.head_dim == 0
            || cfg.head_dim > 256
            || !cfg.hidden_size.is_multiple_of(32)
            || !cfg.intermediate_size.is_multiple_of(32)
            || cfg.no_rope_layers.iter().any(|&x| x)
            || (0..cfg.num_hidden_layers).any(|l| cfg.spec.mixer_for_layer(l) != Mixer::Sdpa)
        {
            return;
        }
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        if loader.capture_multilayer_matmul_graph.is_none() {
            return;
        }
        let read_vec = |name: &str, expect_len: usize| -> Option<Vec<f32>> {
            if let Some((_, data)) = self.forward_engine.weights.get(name) {
                return (data.len() == expect_len).then(|| data.to_vec());
            }
            let store = self.packed_store.as_ref()?;
            let data = store
                .dequantize_tensor_f32(name, Some(dequantize_gguf_tensor))
                .ok()?;
            (data.len() == expect_len).then_some(data)
        };
        let (h, inter, nh, nkv, hd) = (
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            // Skip layers with explicit attention biases or sinks (unsupported in fast graph).
            if self
                .forward_engine
                .weights
                .get(&format!("{p}.self_attn.q_proj.bias"))
                .is_some()
                || self
                    .forward_engine
                    .weights
                    .get(&format!("{p}.self_attn.sinks"))
                    .is_some()
            {
                return;
            }
            let Some(rms_attn) = read_vec(&format!("{p}.input_layernorm.weight"), h) else {
                return;
            };
            let Some(rms_ffn) = read_vec(&format!("{p}.post_attention_layernorm.weight"), h)
            else {
                return;
            };
            let Some(wq) = read_vec(&format!("{p}.self_attn.q_proj.weight"), q_dim * h)
                .and_then(|v| pack_q4_for_gpu(&v, q_dim, h).ok())
            else {
                return;
            };
            let Some(wk) = read_vec(&format!("{p}.self_attn.k_proj.weight"), kv_dim * h)
                .and_then(|v| pack_q4_for_gpu(&v, kv_dim, h).ok())
            else {
                return;
            };
            let Some(wv) = read_vec(&format!("{p}.self_attn.v_proj.weight"), kv_dim * h)
                .and_then(|v| pack_q4_for_gpu(&v, kv_dim, h).ok())
            else {
                return;
            };
            let Some(wo) = read_vec(&format!("{p}.self_attn.o_proj.weight"), h * q_dim)
                .and_then(|v| pack_q4_for_gpu(&v, h, q_dim).ok())
            else {
                return;
            };
            let Some(wgate) = read_vec(&format!("{p}.mlp.gate_proj.weight"), inter * h)
                .and_then(|v| pack_q4_for_gpu(&v, inter, h).ok())
            else {
                return;
            };
            let Some(wup) = read_vec(&format!("{p}.mlp.up_proj.weight"), inter * h)
                .and_then(|v| pack_q4_for_gpu(&v, inter, h).ok())
            else {
                return;
            };
            let Some(wdown) = read_vec(&format!("{p}.mlp.down_proj.weight"), h * inter)
                .and_then(|v| pack_q4_for_gpu(&v, h, inter).ok())
            else {
                return;
            };
            layers.push(LayerQ4Weights {
                rms_attn,
                rms_ffn,
                wq,
                wk,
                wv,
                wo,
                wgate,
                wup,
                wdown,
            });
        }
        let final_norm = read_vec("model.norm.weight", h);
        let max_seq = cfg.max_position_embeddings.clamp(64, 1024);
        if let Ok(graph) = MultiLayerMatmulGraph::capture(
            loader,
            &layers,
            final_norm.as_deref(),
            h,
            inter,
            nh,
            nkv,
            hd,
            max_seq,
            rope_theta,
            cfg.rms_norm_eps,
        ) {
            self.matmul_graph = Some(Mutex::new(graph));
        }
    }

    fn embed_single_token(&self, token: TokenId) -> Option<Vec<f32>> {
        let h = self.forward_engine.config.hidden_size;
        let tok = token as usize;
        for name in [
            "model.embed_tokens.weight",
            "token_embd.weight",
            "transformer.wte.weight",
        ] {
            if let Some((shape, data)) = self.forward_engine.weights.get(name) {
                if shape.len() == 2 && shape[1] == h && tok < shape[0] {
                    return Some(data[tok * h..(tok + 1) * h].to_vec());
                }
            }
            if let Some(ref store) = self.packed_store {
                if let Some(meta) = store.get_meta(name) {
                    if meta.shape.len() == 2 && meta.shape[1] == h && tok < meta.shape[0] {
                        if let Ok(row) =
                            store.row_f32_with(name, tok, Some(dequantize_gguf_tensor))
                        {
                            return Some(row);
                        }
                    }
                }
            }
        }
        None
    }

    /// Runs the non-speculative step through the captured multi-layer CUDA Graph when eligible.
    fn try_matmul_graph_hidden(&mut self, history: &[TokenId]) -> Option<Vec<f32>> {
        if self.lora_pool.active_adapter().is_some() {
            return None;
        }
        self.ensure_matmul_graph();
        let graph_mutex = self.matmul_graph.as_ref()?;
        let graph = graph_mutex.lock().ok()?;
        if history.is_empty() || history.len() > graph.max_seq() {
            return None;
        }
        let matched = self
            .matmul_graph_history
            .iter()
            .zip(history.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let start = if matched == self.matmul_graph_history.len() && matched < history.len() {
            matched
        } else {
            0
        };
        let mut last_h = None;
        let mut failed = false;
        for (pos, &tok) in history.iter().enumerate().skip(start) {
            let emb = self.embed_single_token(tok)?;
            match graph.step_token(&emb, pos) {
                Ok(h_out) => {
                    self.runtime_stats.gpu_graph_replays += 1;
                    last_h = Some(h_out);
                }
                Err(_) => {
                    failed = true;
                    break;
                }
            }
        }
        drop(graph);
        if failed {
            self.matmul_graph = None;
            self.matmul_graph_history.clear();
            return None;
        }
        self.matmul_graph_history.clear();
        self.matmul_graph_history.extend_from_slice(history);
        last_h
    }

    fn ensure_gpu_lm_head(&mut self) {
        if self.gpu_lm_head_tried {
            return;
        }
        self.gpu_lm_head_tried = true;
        let h_dim = self.forward_engine.config.hidden_size;
        let vocab = self.forward_engine.config.vocab_size;
        if h_dim == 0 || !h_dim.is_multiple_of(32) || vocab == 0 {
            return;
        }
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        let w_cow: Option<std::borrow::Cow<'_, [f32]>> = self
            .forward_engine
            .weights
            .get("lm_head.weight")
            .or_else(|| self.forward_engine.weights.get("model.embed_tokens.weight"))
            .or_else(|| self.forward_engine.weights.get("transformer.wte.weight"))
            .filter(|(shape, _)| *shape == [vocab, h_dim])
            .map(|(_, data)| std::borrow::Cow::Borrowed(data))
            .or_else(|| {
                let store = self.packed_store.as_ref()?;
                for cand in [
                    "lm_head.weight",
                    "output.weight",
                    "model.embed_tokens.weight",
                    "token_embd.weight",
                ] {
                    if let Some(meta) = store.get_meta(cand) {
                        if meta.shape == [vocab, h_dim] {
                            if let Ok(buf) =
                                store.dequantize_tensor_f32(cand, Some(dequantize_gguf_tensor))
                            {
                                return Some(std::borrow::Cow::Owned(buf));
                            }
                        }
                    }
                }
                None
            });
        let Some(data) = w_cow else {
            return;
        };
        let Ok((packed, scales, mins)) = pack_q4_for_gpu(&data, vocab, h_dim) else {
            return;
        };
        self.gpu_lm_head = Some(CachedGpuQ4 {
            loader,
            packed,
            scales,
            mins,
            n: vocab,
            k: h_dim,
        });
    }

    /// Projects `hidden` (`[hidden_size]`) to logits (`[vocab_size]`) obeying the active
    /// `placement.json` tier:
    /// 1. `GpuVram` + CUDA kernel available (`h_dim % 32 == 0`) -> real `launch_gemm_f1_q4` on GPU
    /// 2. `PackedWeightStore` (`mmap`) present for `lm_head` -> zero-copy packed matvec
    /// 3. Fallback -> CPU `f32` `project_logits_from_hidden`
    pub fn project_logits_with_policy(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let tier = self.lm_head_tier_from_plan();
        self.runtime_stats.lm_head_tier = Some(tier);

        if tier == HardwareTier::GpuVram {
            self.ensure_gpu_lm_head();
            if let Some(ref gpu) = self.gpu_lm_head {
                let mat = GpuQ4Matrix {
                    packed: &gpu.packed,
                    scales: &gpu.scales,
                    mins: Some(&gpu.mins),
                    n: gpu.n,
                    k: gpu.k,
                };
                if let Ok(mut logits) =
                    unsafe { run_gpu_q4_gemv(&gpu.loader, hidden, &mat, std::ptr::null_mut()) }
                {
                    self.forward_engine.apply_logit_postprocess(&mut logits);
                    self.runtime_stats.gpu_q4_matvecs += 1;
                    return Ok(logits);
                }
            }
        }

        if let Some(ref store) = self.packed_store {
            for cand in [
                "lm_head.weight",
                "output.weight",
                "model.embed_tokens.weight",
                "token_embd.weight",
            ] {
                if store.get_meta(cand).is_some() {
                    let mut logits =
                        store.matvec_f32_with(cand, hidden, Some(dequantize_gguf_tensor))?;
                    self.forward_engine.apply_logit_postprocess(&mut logits);
                    self.runtime_stats.cpu_packed_matvecs += 1;
                    return Ok(logits);
                }
            }
        }

        let logits = self.forward_engine.project_logits_from_hidden(hidden, 1)?;
        self.runtime_stats.cpu_f32_matvecs += 1;
        Ok(logits)
    }

    /// Enables online KV compression (`Kivi4Bit` or `TurboQuant`) using `air-ice`.
    pub fn set_kv_compression(&mut self, mode: KvCompressionMode) {
        self.kv_compression = mode;
    }

    /// Compresses a KV slice via the active `air-ice` compressor and records real byte counts.
    pub fn compress_kv_slice(&mut self, data: &[f32], head_dim: usize) -> Vec<u8> {
        let raw_bytes = std::mem::size_of_val(data) as u64;
        match self.kv_compression {
            KvCompressionMode::None => {
                self.runtime_stats.kv_uncompressed_bytes += raw_bytes;
                self.runtime_stats.kv_compressed_bytes += raw_bytes;
                Vec::new()
            }
            KvCompressionMode::Kivi4Bit => {
                let seq_len = data.len().checked_div(head_dim).unwrap_or(0);
                let packed_len = seq_len.div_ceil(2) * head_dim;
                let mut packed = vec![0u8; packed_len];
                let mut scales = vec![0.0f32; head_dim];
                KiviCompressor::compress_k_per_channel(data, head_dim, &mut packed, &mut scales);
                // Self-contained format: [scales LE f32 * head_dim][packed 4-bit nibbles]
                let mut out = Vec::with_capacity(scales.len() * 4 + packed.len());
                for s in &scales {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                out.extend_from_slice(&packed);
                self.runtime_stats.kv_uncompressed_bytes += raw_bytes;
                self.runtime_stats.kv_compressed_bytes += out.len() as u64;
                out
            }
            KvCompressionMode::TurboQuant => {
                let q = TurboQuantCompressor::compress(data);
                // Self-contained format: [dim: u32][scale: f32][residual_scale: f32][packed_4b]
                let mut out = Vec::with_capacity(12 + q.packed_4b.len());
                out.extend_from_slice(&(q.dim as u32).to_le_bytes());
                out.extend_from_slice(&q.scale.to_le_bytes());
                out.extend_from_slice(&q.residual_scale.to_le_bytes());
                out.extend_from_slice(&q.packed_4b);
                self.runtime_stats.kv_uncompressed_bytes += raw_bytes;
                self.runtime_stats.kv_compressed_bytes += out.len() as u64;
                out
            }
        }
    }

    /// Enables `air-ice` NVMe spill backing (opt-in `O_DIRECT` + background prefetch worker).
    pub fn enable_nvme_spill(&mut self, spill_dir: PathBuf, direct_io: bool) -> Result<()> {
        let mut mgr = NvmeSpillManager::new_with_direct_io(spill_dir, direct_io)?;
        mgr.enable_prefetch();
        self.runtime_stats.nvme_direct_io = mgr.is_direct_io();
        self.spill_manager = Some(mgr);
        Ok(())
    }

    /// Spills a cold byte payload to NVMe (does not re-buffer it into RAM; call `prefetch_cold_bytes` when needed).
    pub fn spill_cold_bytes(&mut self, offset: u64, data: &[u8]) -> Result<()> {
        let mgr = self
            .spill_manager
            .as_ref()
            .ok_or_else(|| AirError::Ice("NVMe spill manager not enabled".into()))?;
        mgr.write_block_dma(offset, data)?;
        self.runtime_stats.nvme_spill_bytes += data.len() as u64;
        Ok(())
    }

    /// Restores a previously spilled block via completed async prefetch or direct NVMe read.
    pub fn restore_cold_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mgr = self
            .spill_manager
            .as_ref()
            .ok_or_else(|| AirError::Ice("NVMe spill manager not enabled".into()))?;
        let mut buf = vec![0u8; len];
        let _ = mgr.take_prefetched_or_read(offset, &mut buf)?;
        Ok(buf)
    }

    /// Returns real measured runtime counters, including live per-expert VRAM vs CPU dispatch
    /// (falling back to post-hoc trace split only when no live backend expert counters fired).
    pub fn runtime_stats(&self) -> RuntimeTierStats {
        let mut s = self.runtime_stats.clone();
        if let Some(ref b) = self.linear_backend {
            s.gpu_q4_matvecs += b.gpu_q4_matvecs.load(Ordering::Relaxed);
            s.gpu_ptq1_0_matvecs += b.gpu_ptq1_0_matvecs.load(Ordering::Relaxed);
            s.gpu_q4_prefill_batches += b.gpu_q4_prefill_batches.load(Ordering::Relaxed);
            s.gpu_swa_decodes += b.gpu_swa_decodes.load(Ordering::Relaxed);
            s.gpu_gdn_steps += b.gpu_gdn_steps.load(Ordering::Relaxed);
            s.cpu_packed_matvecs += b.cpu_packed_matvecs.load(Ordering::Relaxed);
            s.cpu_f32_matvecs += b.cpu_f32_matvecs.load(Ordering::Relaxed);
            s.live_expert_hits_vram += b.live_expert_gpu_calls.load(Ordering::Relaxed);
            s.live_expert_calls_cpu += b.live_expert_cpu_calls.load(Ordering::Relaxed);
        }
        s.gdn_cache_hits = self.session_cache.gdn_cache_hits() as u64;
        let roles = self.kv_cache.head_roles();
        s.duo_retrieval_heads = roles
            .iter()
            .filter(|r| matches!(r, HeadCacheRole::Retrieval))
            .count();
        s.duo_streaming_heads = roles.len().saturating_sub(s.duo_retrieval_heads);
        let rstats = self.radix_cache.stats();
        s.radix_hits = rstats.hits;
        s.radix_misses = rstats.misses;
        s.radix_cached_tokens = rstats.total_cached_tokens;

        if s.live_expert_hits_vram + s.live_expert_calls_cpu > 0 {
            s.expert_split_is_live = true;
            s.live_expert_total_calls = s.live_expert_hits_vram + s.live_expert_calls_cpu;
        } else {
            let trace = self.forward_engine.expert_trace_snapshot();
            let (mut vram_hits, mut cpu_calls, mut total_calls) = (0u64, 0u64, 0u64);
            let hot_frac = self
                .placement_plan
                .as_ref()
                .filter(|p| p.total_routed_experts > 0)
                .map(|p| p.hot_vram_experts as f64 / p.total_routed_experts as f64)
                .unwrap_or(0.5);
            for counts in trace.values() {
                let n_exp = counts.len();
                if n_exp == 0 {
                    continue;
                }
                let hot_budget = ((n_exp as f64 * hot_frac).round() as usize).clamp(1, n_exp);
                let placement = HybridMoePlacement::from_routing_counts(counts, 1, hot_budget);
                for (eid, &cnt) in counts.iter().enumerate() {
                    total_calls += cnt;
                    match placement.tier(eid) {
                        ExpertTier::GpuVram => vram_hits += cnt,
                        ExpertTier::CpuRamCoCompute => cpu_calls += cnt,
                    }
                }
            }
            s.live_expert_hits_vram = vram_hits;
            s.live_expert_calls_cpu = cpu_calls;
            s.live_expert_total_calls = total_calls;
            s.expert_split_is_live = false;
        }
        s
    }

    /// Opens a GGUF file via zero-copy `mmap` without eagerly expanding quantized weights to `f32`.
    pub fn open_gguf_packed(path: impl AsRef<Path>) -> Result<PackedWeightStore> {
        let gguf = GgufFile::open(&path)?;
        let mapped = MappedFile::open(&path)?;
        let mut store = PackedWeightStore::from_mapped(mapped);
        for (gguf_name, info) in &gguf.tensors {
            let hf_name = map_gguf_tensor_name(gguf_name).unwrap_or_else(|| gguf_name.clone());
            let shape: Vec<usize> = info.dimensions.iter().rev().map(|&d| d as usize).collect();
            let offset =
                usize::try_from(gguf.data_offset.checked_add(info.offset).ok_or_else(|| {
                    AirError::GgufParse(format!("offset overflow for '{gguf_name}'"))
                })?)
                .map_err(|_| AirError::GgufParse(format!("offset overflow for '{gguf_name}'")))?;
            let byte_len = info.byte_size()?;
            let mut split_3d = false;
            if shape.len() == 3 {
                if let Some(prefix) = hf_name.strip_suffix(".weight") {
                    for proj in ["gate_proj", "up_proj", "down_proj"] {
                        if let Some(mlp_experts_prefix) = prefix.strip_suffix(&format!(".{proj}")) {
                            if mlp_experts_prefix.ends_with(".mlp.experts")
                                && shape[0] > 0
                                && byte_len.is_multiple_of(shape[0])
                            {
                                let n_exp = shape[0];
                                let exp_bytes = byte_len / n_exp;
                                for e in 0..n_exp {
                                    store.register_mapped_tensor(
                                        format!("{mlp_experts_prefix}.{e}.{proj}.weight"),
                                        info.tensor_type,
                                        vec![shape[1], shape[2]],
                                        offset + e * exp_bytes,
                                        exp_bytes,
                                    )?;
                                }
                                split_3d = true;
                            }
                        }
                    }
                }
            }
            if !split_3d {
                store.register_mapped_tensor(hf_name, info.tensor_type, shape, offset, byte_len)?;
            }
        }
        Ok(store)
    }

    pub fn forward_engine(&self) -> &ArchForwardEngine {
        &self.forward_engine
    }

    pub fn forward_logits(&self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let mut logits = self.forward_engine.forward_logits(tokens)?;
        if let Some(adapter) = self.lora_pool.active_adapter() {
            if let Some(lm_lora) = adapter.get_module("lm_head") {
                let hidden = self.forward_engine.forward_hidden(tokens)?;
                lm_lora.apply_in_place(&hidden, &mut logits, tokens.len())?;
            }
        }
        Ok(logits)
    }

    pub fn embed(
        &mut self,
        tokens: &[TokenId],
        pooling: PoolingKind,
        normalize: bool,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(AirError::Engine("cannot embed empty token sequence".into()));
        }
        let prev_pool = self.forward_engine.config.pooling;
        let prev_norm = self.forward_engine.config.normalize_embeddings;
        self.forward_engine.config.pooling = pooling;
        self.forward_engine.config.normalize_embeddings = normalize;
        let res = self.forward_engine.embed(tokens);
        self.forward_engine.config.pooling = prev_pool;
        self.forward_engine.config.normalize_embeddings = prev_norm;
        res
    }

    /// Evaluates cross-entropy perplexity `exp(-1/N * sum log P(x_t | x_<t))`.
    pub fn eval_perplexity(&mut self, token_chunks: &[Vec<TokenId>]) -> Result<f64> {
        let mut total_nll = 0.0_f64;
        let mut total_tokens = 0usize;
        let vocab = self.vocab_size;

        for chunk in token_chunks {
            if chunk.len() < 2 {
                continue;
            }
            let logits = self.forward_logits(chunk)?;
            for t in 0..(chunk.len() - 1) {
                let target = chunk[t + 1] as usize;
                if target >= vocab {
                    return Err(AirError::Engine(format!(
                        "perplexity target token {target} >= vocab_size {vocab}"
                    )));
                }
                let row = &logits[t * vocab..(t + 1) * vocab];
                let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = row.iter().map(|&v| ((v as f64) - max_val).exp()).sum();
                let log_z = max_val + sum_exp.ln();
                let log_prob = (row[target] as f64) - log_z;
                total_nll -= log_prob;
                total_tokens += 1;
            }
        }

        if total_tokens == 0 {
            return Err(AirError::Engine(
                "eval_perplexity requires at least one chunk with >= 2 tokens".into(),
            ));
        }

        Ok((total_nll / total_tokens as f64).exp())
    }

    pub fn speculative_kv_pre_write(&mut self, drafts: &[TokenId]) {
        let num_layers = self.kv_cache.num_layers();
        for _ in drafts {
            if num_layers > 0 {
                for layer in 0..num_layers {
                    let _ = self.kv_cache.allocate_layer_block(0, layer);
                }
            } else {
                let _ = self.kv_cache.allocate_block(0);
            }
        }
    }

    pub fn update_tile_config_from_logits(&mut self, logits: &[f32]) {
        let entropy = compute_attention_entropy(logits);
        self.current_tile_config = select_entropy_guided_tile_config(entropy);
    }

    pub fn tile_config(&self) -> TileConfig {
        self.current_tile_config
    }

    /// Loads trained SafeTensors draft weights into the active speculative strategy.
    /// Returns `Ok(true)` if matching checkpoint weights were loaded.
    pub fn load_draft_checkpoint(&mut self, path: &Path) -> Result<bool> {
        self.speculative_strategy.load_checkpoint(path)
    }

    /// Returns `true` when the active speculative strategy is training-free or has real weights.
    pub fn speculative_has_real_weights(&self) -> bool {
        self.speculative_strategy.has_real_weights()
    }

    /// Runs a full speculative draft + `TreeAttention` + target `ArchForwardEngine`
    /// verification round, pushing all accepted tokens (+ correction/bonus token) to `history`.
    pub fn step_speculative(
        &mut self,
        history: &mut Vec<TokenId>,
        params: &SamplingParams,
    ) -> Result<Vec<TokenId>> {
        if history.is_empty() {
            history.push(0);
        }
        self.pending_tokens.clear();
        self.pending_expected_history = None;

        let vocab = self.vocab_size;
        let h_dim = self.forward_engine.config.hidden_size;
        let drafts = if self.speculative_strategy.is_enabled() && self.speculative_gamma > 0 {
            let mtp_drafts = if self.speculative_strategy.name().eq_ignore_ascii_case("mtp")
                && self
                    .forward_engine
                    .config
                    .spec
                    .flags
                    .contains(Flags::MTP_HEADS)
            {
                self.forward_engine
                    .forward_mtp_logits(history)
                    .ok()
                    .filter(|depths| !depths.is_empty())
                    .map(|depths| {
                        let last_pos = history.len() - 1;
                        depths
                            .into_iter()
                            .take(self.speculative_gamma)
                            .filter_map(|logits| {
                                let start = last_pos * vocab;
                                let end = start + vocab;
                                logits.get(start..end).map(argmax_token)
                            })
                            .collect::<Vec<TokenId>>()
                    })
                    .filter(|d| !d.is_empty())
            } else {
                None
            };
            mtp_drafts.unwrap_or_else(|| {
                self.speculative_strategy.generate_draft_with_hidden(
                    history,
                    self.last_hidden.as_deref(),
                    self.speculative_gamma,
                )
            })
        } else {
            Vec::new()
        };

        if !drafts.is_empty() {
            self.speculative_kv_pre_write(&drafts);

            let mut probe_seq = Vec::with_capacity(history.len() + drafts.len());
            probe_seq.extend_from_slice(history);
            probe_seq.extend_from_slice(&drafts);

            let all_hidden = self.forward_engine.forward_hidden(&probe_seq)?;
            let mut all_logits = self.forward_logits(&probe_seq)?;

            // Run TreeAttention verification over candidate projections
            let tree_mask = self.speculative_strategy.build_tree_mask(drafts.len());
            let head_dim = self.forward_engine.config.head_dim.min(h_dim).max(1);
            let num_heads = (h_dim / head_dim).max(1);
            let past_len = history.len();
            let q_cand = &all_hidden[past_len * h_dim..(past_len + drafts.len()) * h_dim];
            let mut tree_out = vec![0.0_f32; drafts.len() * h_dim];
            TreeAttention::verify_draft(
                q_cand,
                &all_hidden,
                &all_hidden,
                &tree_mask,
                &mut tree_out,
                past_len,
                num_heads,
                head_dim,
            );

            self.sampler.params = params.clone();
            let mut emitted = Vec::new();
            let mut accepted_count = 0usize;
            let base_pos = past_len - 1;
            let mut sim_history = history.clone();

            for (i, &draft) in drafts.iter().enumerate() {
                let row_idx = base_pos + i;
                let row = &mut all_logits[row_idx * vocab..(row_idx + 1) * vocab];
                self.update_tile_config_from_logits(row);
                let target_tok = self.sampler.sample_next(row, &sim_history);
                if target_tok == draft {
                    emitted.push(draft);
                    sim_history.push(draft);
                    accepted_count += 1;
                } else {
                    emitted.push(target_tok);
                    sim_history.push(target_tok);
                    break;
                }
            }

            if accepted_count == drafts.len() {
                let bonus_pos = base_pos + drafts.len();
                let bonus_row = &mut all_logits[bonus_pos * vocab..(bonus_pos + 1) * vocab];
                self.update_tile_config_from_logits(bonus_row);
                let bonus_tok = self.sampler.sample_next(bonus_row, &sim_history);
                emitted.push(bonus_tok);
            }

            self.speculative_strategy
                .observe_accepted(drafts.len(), accepted_count);

            let last_h_idx = (base_pos + accepted_count).min(probe_seq.len() - 1);
            self.last_hidden =
                Some(all_hidden[last_h_idx * h_dim..(last_h_idx + 1) * h_dim].to_vec());

            history.extend_from_slice(&emitted);
            return Ok(emitted);
        }

        // Track prefix reuse in `air-ice` RadixCacheTree (hit/miss + cached token stats).
        if !history.is_empty() {
            let (matched, _) = self.radix_cache.match_prefix(history);
            if matched < history.len() {
                self.radix_cache.insert(history, &[]);
            }
        }

        // Non-speculative single incremental target forward pass:
        // 1. Captured multi-layer Q4 CUDA Graph (all layers + dynamic `d_pos` in 1 launch/token)
        // 2. Fallback: persistent KV/GDN cache + tiered GPU/mmap/CPU linear backend.
        let last_hidden = match self.try_matmul_graph_hidden(history) {
            Some(h) => h,
            None => self
                .forward_engine
                .forward_next_hidden_cached(history, &mut self.session_cache)?,
        };
        let mut last_logits = self.project_logits_with_policy(&last_hidden)?;
        if let Some(adapter) = self.lora_pool.active_adapter() {
            if let Some(lm_lora) = adapter.get_module("lm_head") {
                lm_lora.apply_in_place(&last_hidden, &mut last_logits, 1)?;
            }
        }
        self.update_tile_config_from_logits(&last_logits);
        self.sampler.params = params.clone();
        let sampled_token = self.sampler.sample_next(&mut last_logits, history);
        self.last_hidden = Some(last_hidden);
        history.push(sampled_token);
        Ok(vec![sampled_token])
    }

    pub fn step(&mut self, history: &mut Vec<TokenId>, params: &SamplingParams) -> Result<TokenId> {
        if let (Some(expected), Some(next_tok)) = (
            self.pending_expected_history.as_ref(),
            self.pending_tokens.front().copied(),
        ) {
            if expected == history {
                self.pending_tokens.pop_front();
                history.push(next_tok);
                self.pending_expected_history = if self.pending_tokens.is_empty() {
                    None
                } else {
                    Some(history.clone())
                };
                return Ok(next_tok);
            }
        }
        self.pending_tokens.clear();
        self.pending_expected_history = None;

        let emitted = self.step_speculative(history, params)?;
        let first = emitted[0];
        if emitted.len() > 1 {
            // Keep only the first token in `history` for single-token `step()` contract,
            // buffering already-verified subsequent tokens for zero-cost follow-up steps.
            let extra = emitted.len() - 1;
            history.truncate(history.len() - extra);
            self.pending_tokens.extend(emitted[1..].iter().copied());
            self.pending_expected_history = Some(history.clone());
        }
        Ok(first)
    }
}

pub(crate) fn build_default_forward_engine(vocab_size: usize) -> ArchForwardEngine {
    let h_dim = 16usize;
    let inter = 32usize;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 8usize;
    let kv_dim = n_kv_heads * head_dim;

    let mut config = ForwardConfig::new(
        ArchSpec {
            mixer: Mixer::Sdpa,
            kv_sharing: air_core::arch::primitives::KvSharing::Grouped(2),
            position: air_core::arch::primitives::Position::Rope { theta: 10_000.0 },
            norm: air_core::arch::primitives::Norm::RmsNorm,
            norm_place: air_core::arch::primitives::NormPlace::Pre,
            ffn: air_core::arch::primitives::Ffn::SwiGlu,
            gate: air_core::arch::primitives::Gate::None,
            logit_xform: air_core::arch::primitives::LogitXform::None,
            flags: air_core::arch::primitives::Flags::empty(),
            layer_pattern: air_core::arch::primitives::LayerPattern::Uniform,
        },
        vocab_size,
        h_dim,
        inter,
        1,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    config.rms_norm_eps = 1e-5;
    config.max_position_embeddings = 4096;

    let mut w = WeightStore::new();
    let scale = 1.0 / (h_dim as f32).sqrt();
    let det = |seed: u64, len: usize, s: f32| -> Vec<f32> {
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * s
            })
            .collect()
    };

    let _ = w.insert(
        "model.embed_tokens.weight",
        vec![vocab_size, h_dim],
        det(1, vocab_size * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.input_layernorm.weight",
        vec![h_dim],
        vec![1.0; h_dim],
    );
    let _ = w.insert(
        "model.layers.0.self_attn.q_proj.weight",
        vec![h_dim, h_dim],
        det(2, h_dim * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv_dim, h_dim],
        det(3, kv_dim * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv_dim, h_dim],
        det(4, kv_dim * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.self_attn.o_proj.weight",
        vec![h_dim, h_dim],
        det(5, h_dim * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.post_attention_layernorm.weight",
        vec![h_dim],
        vec![1.0; h_dim],
    );
    let _ = w.insert(
        "model.layers.0.mlp.gate_proj.weight",
        vec![inter, h_dim],
        det(6, inter * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.mlp.up_proj.weight",
        vec![inter, h_dim],
        det(7, inter * h_dim, scale),
    );
    let _ = w.insert(
        "model.layers.0.mlp.down_proj.weight",
        vec![h_dim, inter],
        det(8, h_dim * inter, scale),
    );
    let _ = w.insert("model.norm.weight", vec![h_dim], vec![1.0; h_dim]);
    let _ = w.insert(
        "lm_head.weight",
        vec![vocab_size, h_dim],
        det(9, vocab_size * h_dim, scale),
    );

    ArchForwardEngine::new(config, w)
}

fn argmax_token(logits: &[f32]) -> TokenId {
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

/// Decodes all tensors in a `SafeTensorModel` to dense `Vec<f32>` inside a `WeightStore`,
/// handling FP8/NVFP4/MXFP4/MXFP8 paired scale tensors automatically.
pub fn load_safetensors_weights(
    model: &SafeTensorModel,
    quant_hint: Option<&str>,
) -> Result<WeightStore> {
    let mut weights = WeightStore::new();
    populate_safetensors_weights(model, &mut weights, quant_hint)?;
    Ok(weights)
}

fn populate_safetensors_weights(
    model: &SafeTensorModel,
    weights: &mut WeightStore,
    quant_hint: Option<&str>,
) -> Result<()> {
    for info in &model.tensors {
        let data = model.read_dequantized_f32_with(&info.name, |m, w_info, raw| {
            dequantize_safetensors_tensor(m, w_info, raw, quant_hint)
        })?;
        let mut shape = info.shape.clone();
        let orig_elems: usize = shape.iter().product();
        if data.len() != orig_elems && orig_elems > 0 && data.len() == orig_elems * 2 {
            if let Some(last) = shape.last_mut() {
                *last *= 2;
            }
        }
        weights.insert(info.name.clone(), shape, data)?;
    }
    Ok(())
}

fn find_global_scale(model: &SafeTensorModel, weight_name: &str) -> Option<f32> {
    let mut candidates = vec![
        format!("{weight_name}_scale_2"),
        format!("{weight_name}.global_scale"),
    ];
    if let Some(prefix) = weight_name.strip_suffix(".weight") {
        candidates.push(format!("{prefix}.weight_scale_2"));
        candidates.push(format!("{prefix}.scale_2"));
        candidates.push(format!("{prefix}.global_scale"));
    }
    for cand in candidates {
        if let Some(info) = model.get(&cand) {
            if let Ok(vals) = info.read_f32_vec() {
                if let Some(&s) = vals.first() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn apply_paired_scales(
    out: &mut [f32],
    weight_shape: &[usize],
    scale_info: &SafeTensorInfo,
) -> Result<()> {
    let scales = scale_info.read_f32_vec()?;
    if scales.is_empty() {
        return Ok(());
    }
    if scales.len() == 1 {
        let s = scales[0];
        for v in out.iter_mut() {
            *v *= s;
        }
    } else if scales.len() == out.len() {
        for (v, &s) in out.iter_mut().zip(scales.iter()) {
            *v *= s;
        }
    } else if weight_shape.len() == 2 && scales.len() == weight_shape[0] {
        let cols = weight_shape[1];
        for (r, row) in out.chunks_exact_mut(cols).enumerate() {
            let s = scales[r];
            for v in row {
                *v *= s;
            }
        }
    } else if weight_shape.len() == 2 && scale_info.shape.len() == 2 {
        let rows = weight_shape[0];
        let cols = weight_shape[1];
        let s_rows = scale_info.shape[0].max(1);
        let s_cols = scale_info.shape[1].max(1);
        let br = rows.div_ceil(s_rows).max(1);
        let bc = cols.div_ceil(s_cols).max(1);
        for r in 0..rows {
            let sr = (r / br).min(s_rows - 1);
            for c in 0..cols {
                let sc = (c / bc).min(s_cols - 1);
                out[r * cols + c] *= scales[sr * s_cols + sc];
            }
        }
    } else if out.len().is_multiple_of(scales.len()) {
        let blk = (out.len() / scales.len()).max(1);
        for (chunk, &s) in out.chunks_exact_mut(blk).zip(scales.iter()) {
            for v in chunk {
                *v *= s;
            }
        }
    }
    Ok(())
}

fn dequantize_safetensors_tensor(
    model: &SafeTensorModel,
    info: &SafeTensorInfo,
    raw: &[u8],
    quant_hint: Option<&str>,
) -> Result<Vec<f32>> {
    let scale_opt = model.paired_scale_tensor(&info.name);
    let hint = quant_hint.unwrap_or("").to_ascii_lowercase();

    match info.dtype {
        DType::NVFP4 => {
            if let Some(scale_info) = scale_opt {
                let local_scales = scale_info.read_raw_bytes()?;
                let global_scale = find_global_scale(model, &info.name).unwrap_or(1.0);
                let n_elems = info.num_elements().max(raw.len() * 2);
                let mut out = vec![0.0_f32; n_elems];
                FpMicroscaleQuantizer::dequantize_nvfp4(raw, &local_scales, global_scale, &mut out);
                Ok(out)
            } else {
                dequantize_gguf_tensor(info.dtype, raw, info.num_elements())
            }
        }
        DType::MXFP4 => {
            if let Some(scale_info) = scale_opt {
                let scales = scale_info.read_raw_bytes()?;
                let n_elems = info.num_elements().max(raw.len() * 2);
                let mut out = vec![0.0_f32; n_elems];
                FpMicroscaleQuantizer::dequantize_mxfp4(raw, &scales, &mut out);
                Ok(out)
            } else {
                dequantize_gguf_tensor(info.dtype, raw, info.num_elements())
            }
        }
        DType::MXFP8 => {
            if let Some(scale_info) = scale_opt {
                let scales = scale_info.read_raw_bytes()?;
                let mut out = vec![0.0_f32; info.num_elements()];
                FpMicroscaleQuantizer::dequantize_mxfp8_e4m3(raw, &scales, &mut out);
                Ok(out)
            } else {
                dequantize_gguf_tensor(info.dtype, raw, info.num_elements())
            }
        }
        DType::U8 => {
            if let Some(scale_info) = scale_opt {
                let n_packed_elems = raw.len() * 2;
                let is_nvfp4 = (scale_info.dtype == DType::FP8_E4M3 || hint.contains("nvfp4"))
                    && scale_info.num_elements() == n_packed_elems.div_ceil(NVFP4_BLOCK_SIZE);
                if is_nvfp4 {
                    let local_scales = scale_info.read_raw_bytes()?;
                    let global_scale = find_global_scale(model, &info.name).unwrap_or(1.0);
                    let mut out = vec![0.0_f32; n_packed_elems];
                    FpMicroscaleQuantizer::dequantize_nvfp4(
                        raw,
                        &local_scales,
                        global_scale,
                        &mut out,
                    );
                    return Ok(out);
                }
                let is_mxfp4 = (scale_info.dtype == DType::U8 || hint.contains("mxfp4"))
                    && scale_info.num_elements() == n_packed_elems.div_ceil(MXFP4_BLOCK_SIZE);
                if is_mxfp4 {
                    let scales = scale_info.read_raw_bytes()?;
                    let mut out = vec![0.0_f32; n_packed_elems];
                    FpMicroscaleQuantizer::dequantize_mxfp4(raw, &scales, &mut out);
                    return Ok(out);
                }
                let mut out = dequantize_gguf_tensor(DType::U8, raw, info.num_elements())?;
                apply_paired_scales(&mut out, &info.shape, scale_info)?;
                Ok(out)
            } else {
                dequantize_gguf_tensor(DType::U8, raw, info.num_elements())
            }
        }
        DType::FP8_E4M3 | DType::FP8_E5M2 => {
            let n_elems = info.num_elements();
            if let Some(scale_info) = scale_opt {
                if scale_info.dtype == DType::U8
                    && scale_info.num_elements() == n_elems.div_ceil(MXFP8_BLOCK_SIZE)
                {
                    let scales = scale_info.read_raw_bytes()?;
                    let mut out = vec![0.0_f32; n_elems];
                    if info.dtype == DType::FP8_E4M3 {
                        FpMicroscaleQuantizer::dequantize_mxfp8_e4m3(raw, &scales, &mut out);
                    } else {
                        FpMicroscaleQuantizer::dequantize_mxfp8_e5m2(raw, &scales, &mut out);
                    }
                    return Ok(out);
                }
                let mut out = dequantize_gguf_tensor(info.dtype, raw, n_elems)?;
                apply_paired_scales(&mut out, &info.shape, scale_info)?;
                Ok(out)
            } else {
                dequantize_gguf_tensor(info.dtype, raw, n_elems)
            }
        }
        other => {
            let mut out = dequantize_gguf_tensor(other, raw, info.num_elements())?;
            if let Some(scale_info) = scale_opt {
                apply_paired_scales(&mut out, &info.shape, scale_info)?;
            }
            Ok(out)
        }
    }
}

fn find_uqe_payload_file(dir: &Path, stem: &str, expected_bytes: Option<usize>) -> Option<PathBuf> {
    for ext in ["uqe", "bin", "q4", "q8", "weights", "safetensors"] {
        let p = dir.join(format!("{stem}.{ext}"));
        if p.is_file() {
            return Some(p);
        }
    }
    let exact = dir.join(stem);
    if exact.is_file() {
        return Some(exact);
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        let prefix = format!("{stem}.");
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.starts_with(&prefix) && !fname.ends_with(".json") {
                if let Some(exp) = expected_bytes {
                    if std::fs::metadata(&p).map(|m| m.len() as usize).ok() == Some(exp) {
                        return Some(p);
                    }
                } else {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn map_uqe_format_to_dtype(fmt: &str) -> Option<DType> {
    match fmt.to_ascii_uppercase().as_str() {
        "F32" => Some(DType::F32),
        "F16" | "FP16" => Some(DType::F16),
        "BF16" => Some(DType::BF16),
        "FP8" | "FP8_E4M3" | "F8_E4M3" => Some(DType::FP8_E4M3),
        "FP8_E5M2" | "F8_E5M2" => Some(DType::FP8_E5M2),
        "MXFP4" => Some(DType::MXFP4),
        "MXFP6" => Some(DType::MXFP6),
        "MXFP8" => Some(DType::MXFP8),
        "Q1_0" => Some(DType::Q1_0),
        "Q1_0_G128" => Some(DType::Q1_0_g128),
        "PTQ1_0" => Some(DType::PTQ1_0),
        "PQ2_0" => Some(DType::PQ2_0),
        "TQ1_0" => Some(DType::TQ1_0),
        "TQ2_0" => Some(DType::TQ2_0),
        "Q4_1" => Some(DType::Q4_1),
        "Q5_0" => Some(DType::Q5_0),
        "Q5_1" => Some(DType::Q5_1),
        "Q2_K" => Some(DType::Q2_K),
        "Q3_K_S" => Some(DType::Q3_K_S),
        "Q3_K_M" => Some(DType::Q3_K_M),
        "Q3_K_L" => Some(DType::Q3_K_L),
        "Q4_K_S" => Some(DType::Q4_K_S),
        "Q4_K_M" => Some(DType::Q4_K_M),
        "Q4_K_L" => Some(DType::Q4_K_L),
        "Q5_K_S" => Some(DType::Q5_K_S),
        "Q5_K_M" => Some(DType::Q5_K_M),
        "Q5_K_L" => Some(DType::Q5_K_L),
        "Q6_K" => Some(DType::Q6_K),
        "Q8_K" => Some(DType::Q8_K),
        "IQ1_S" => Some(DType::IQ1_S),
        "IQ1_M" => Some(DType::IQ1_M),
        "IQ2_XXS" => Some(DType::IQ2_XXS),
        "IQ3_XXS" => Some(DType::IQ3_XXS),
        "IQ4_XS" => Some(DType::IQ4_XS),
        "IQ4_NL" => Some(DType::IQ4_NL),
        _ => None,
    }
}

fn load_uqe_sidecars(dir: &Path, weights: &mut WeightStore) -> Result<(bool, Option<String>)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok((false, None));
    };
    let mut sidecars: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".uqe.json"))
        })
        .collect();
    sidecars.sort();

    let mut loaded_tensors = false;
    let mut quant_hint = None;

    for meta_path in sidecars {
        let raw_json = std::fs::read_to_string(&meta_path)?;
        let val: serde_json::Value = serde_json::from_str(&raw_json).map_err(|e| {
            AirError::Config(format!("invalid .uqe.json {}: {e}", meta_path.display()))
        })?;
        let top_fmt = val
            .get("format")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if quant_hint.is_none() {
            quant_hint = top_fmt.clone();
        }

        let Some(tensors) = val.get("tensors").and_then(|v| v.as_array()) else {
            continue;
        };
        let fname = meta_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let stem = fname.strip_suffix(".uqe.json").unwrap_or("");
        let total_bytes = val
            .get("total_bytes")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let Some(blob_path) = find_uqe_payload_file(dir, stem, total_bytes) else {
            continue;
        };
        let payload = std::fs::read(&blob_path)?;

        for entry in tensors {
            let name = entry
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AirError::Config("uqe.json tensor missing name".into()))?;
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| AirError::Config(format!("uqe.json '{name}' missing shape")))?
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            let orig_len = entry
                .get("orig_len")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or_else(|| shape.iter().product());
            let padded_len = entry
                .get("padded_len")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
                .unwrap_or(orig_len);
            let offset = entry
                .get("offset")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("uqe.json '{name}' missing offset")))?
                as usize;
            let bytes = entry
                .get("bytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| AirError::Config(format!("uqe.json '{name}' missing bytes")))?
                as usize;
            let end = offset
                .checked_add(bytes)
                .filter(|&e| e <= payload.len())
                .ok_or_else(|| {
                    AirError::Quantization(format!(
                        "uqe.json '{name}' range [{offset}, +{bytes}) exceeds {}",
                        payload.len()
                    ))
                })?;
            let slice = &payload[offset..end];
            let fmt = entry
                .get("format")
                .and_then(|v| v.as_str())
                .or(top_fmt.as_deref())
                .unwrap_or("Q4_0");

            let mut out = if fmt.eq_ignore_ascii_case("Q4_0") {
                let n_blocks = padded_len / 32;
                let scale_bytes = n_blocks * 4;
                if slice.len() < scale_bytes {
                    return Err(AirError::Quantization(format!(
                        "uqe.json Q4_0 tensor '{name}' truncated"
                    )));
                }
                let scales = read_f32_le_slice(&slice[..scale_bytes]);
                let mut buf = vec![0.0_f32; padded_len];
                dequantize_q4_0(&slice[scale_bytes..], &scales, &mut buf);
                buf
            } else if fmt.eq_ignore_ascii_case("Q8_0") {
                let n_blocks = padded_len / 32;
                let scale_bytes = n_blocks * 4;
                if slice.len() < scale_bytes {
                    return Err(AirError::Quantization(format!(
                        "uqe.json Q8_0 tensor '{name}' truncated"
                    )));
                }
                let scales = read_f32_le_slice(&slice[..scale_bytes]);
                let packed_i8: Vec<i8> = slice[scale_bytes..].iter().map(|&b| b as i8).collect();
                let mut buf = vec![0.0_f32; padded_len];
                dequantize_q8_0(&packed_i8, &scales, &mut buf);
                buf
            } else if let Some(dtype) = map_uqe_format_to_dtype(fmt) {
                dequantize_gguf_tensor(dtype, slice, padded_len)?
            } else if air_uqe::find_format_spec(fmt).is_some() {
                air_uqe::dequantize_by_format(fmt, slice, padded_len)?
            } else {
                return Err(AirError::Quantization(format!(
                    "unsupported uqe.json format '{fmt}' for '{name}'"
                )));
            };
            out.truncate(orig_len);
            weights.insert(name.to_string(), shape, out)?;
            loaded_tensors = true;
        }
    }

    Ok((loaded_tensors, quant_hint))
}

fn read_f32_le_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn gguf_str<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a str> {
    match gguf.metadata.get(key) {
        Some(GgufValue::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn gguf_usize(gguf: &GgufFile, key: &str) -> Option<usize> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Uint32(v)) => Some(*v as usize),
        Some(GgufValue::Uint64(v)) => Some(*v as usize),
        Some(GgufValue::Int32(v)) if *v >= 0 => Some(*v as usize),
        Some(GgufValue::Int64(v)) if *v >= 0 => Some(*v as usize),
        _ => None,
    }
}

fn gguf_f32(gguf: &GgufFile, key: &str) -> Option<f32> {
    match gguf.metadata.get(key) {
        Some(GgufValue::Float32(v)) => Some(*v),
        Some(GgufValue::Float64(v)) => Some(*v as f32),
        _ => None,
    }
}

fn map_gguf_tensor_name(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output_norm.bias" => return Some("model.norm.bias".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        "per_layer_token_embd.weight" => return Some("model.embed_tokens_per_layer.weight".into()),
        _ => {}
    }

    if name.starts_with("mtp.") {
        return Some(name.to_string());
    }
    if let Some(rest) = name.strip_prefix("nextn.") {
        let mapped = match rest {
            "shared_head_norm.weight" => "shared_head.norm.weight".to_string(),
            "shared_head.weight" => "shared_head.head.weight".to_string(),
            _ if rest.starts_with("layers.") => rest.to_string(),
            _ => {
                if let Some((idx, tail)) = rest.split_once('.') {
                    if !idx.is_empty() && idx.chars().all(|c| c.is_ascii_digit()) {
                        let tail_mapped = match tail {
                            "shared_head_norm.weight" => "shared_head.norm.weight",
                            "shared_head.weight" => "shared_head.head.weight",
                            other => other,
                        };
                        format!("layers.{idx}.{tail_mapped}")
                    } else {
                        rest.to_string()
                    }
                } else {
                    rest.to_string()
                }
            }
        };
        return Some(format!("mtp.{mapped}"));
    }

    let rest = name.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;

    if suffix.starts_with("linear_attn.") {
        return Some(format!("model.layers.{layer}.{suffix}"));
    }

    if let Some(e) = suffix
        .strip_prefix("ffn_gate.")
        .and_then(|s| s.strip_suffix(".weight"))
    {
        return Some(format!(
            "model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"
        ));
    }
    if let Some(e) = suffix
        .strip_prefix("ffn_up.")
        .and_then(|s| s.strip_suffix(".weight"))
    {
        return Some(format!(
            "model.layers.{layer}.mlp.experts.{e}.up_proj.weight"
        ));
    }
    if let Some(e) = suffix
        .strip_prefix("ffn_down.")
        .and_then(|s| s.strip_suffix(".weight"))
    {
        return Some(format!(
            "model.layers.{layer}.mlp.experts.{e}.down_proj.weight"
        ));
    }

    let mapped = match suffix {
        // Attention
        "attn_norm.weight" => "input_layernorm.weight",
        "attn_norm.bias" => "input_layernorm.bias",
        "attn_post_norm.weight" | "post_attention_norm.weight" => "post_attention_layernorm.weight",
        "attn_post_norm.bias" | "post_attention_norm.bias" => "post_attention_layernorm.bias",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_output.bias" => "self_attn.o_proj.bias",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
        "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
        "attn_q_a.weight" => "self_attn.q_a_proj.weight",
        "attn_q_b.weight" => "self_attn.q_b_proj.weight",
        "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
        "attn_kv_b.weight" => "self_attn.kv_b_proj.weight",
        "attn_sinks.weight" | "attn_sinks" => "self_attn.sinks",
        "attn_k_sconv.weight" => "self_attn.k_sconv.weight",
        "attn_v_sconv.weight" => "self_attn.v_sconv.weight",
        "attn_gate.weight" => "self_attn.g_proj.weight",

        // GDN / Mamba2 / ShortConv
        "ssm_in.weight" => "mixer.in_proj.weight",
        "ssm_in.bias" => "mixer.in_proj.bias",
        "ssm_conv1d.weight" => "mixer.conv1d.weight",
        "ssm_conv1d.bias" => "mixer.conv1d.bias",
        "ssm_a" | "ssm_a.weight" => "mixer.A_log",
        "ssm_d" | "ssm_d.weight" => "mixer.D",
        "ssm_dt.bias" => "mixer.dt_bias",
        "ssm_norm.weight" => "mixer.norm.weight",
        "ssm_out.weight" => "mixer.out_proj.weight",
        "ssm_out.bias" => "mixer.out_proj.bias",
        "shortconv_in.weight" => "conv.in_proj.weight",
        "shortconv_in.bias" => "conv.in_proj.bias",
        "shortconv.weight" => "conv.conv.weight",
        "shortconv.bias" => "conv.conv.bias",
        "shortconv_out.weight" => "conv.out_proj.weight",
        "shortconv_out.bias" => "conv.out_proj.bias",
        "linear_attn_q.weight" | "linear_attn_q_proj.weight" => "linear_attn.q_proj.weight",
        "linear_attn_k.weight" | "linear_attn_k_proj.weight" => "linear_attn.k_proj.weight",
        "linear_attn_v.weight" | "linear_attn_v_proj.weight" => "linear_attn.v_proj.weight",
        "linear_attn_z.weight" | "linear_attn_z_proj.weight" => "linear_attn.z_proj.weight",
        "linear_attn_g.weight" | "linear_attn_g_proj.weight" => "linear_attn.g_proj.weight",
        "linear_attn_a.weight" | "linear_attn_a_proj.weight" => "linear_attn.a_proj.weight",
        "linear_attn_b.weight" | "linear_attn_b_proj.weight" => "linear_attn.b_proj.weight",
        "linear_attn_in_proj_qkvz.weight" => "linear_attn.in_proj_qkvz.weight",
        "linear_attn_in_proj_ba.weight" => "linear_attn.in_proj_ba.weight",
        "linear_attn_conv1d.weight" => "linear_attn.conv1d.weight",
        "linear_attn_conv1d.bias" => "linear_attn.conv1d.bias",
        "linear_attn_a_log" | "linear_attn_A_log" => "linear_attn.A_log",
        "linear_attn_dt_bias" => "linear_attn.dt_bias",
        "linear_attn_norm.weight" => "linear_attn.norm.weight",
        "linear_attn_out.weight" | "linear_attn_out_proj.weight" => "linear_attn.out_proj.weight",

        // FFN / MoE
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "ffn_norm.bias" => "post_attention_layernorm.bias",
        "post_ffw_norm.weight" | "ffn_post_norm.weight" => "post_feedforward_layernorm.weight",
        "ffn_pre_norm.weight" => "pre_feedforward_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_gate.bias" => "mlp.gate_proj.bias",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_up.bias" => "mlp.up_proj.bias",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "ffn_down.bias" => "mlp.down_proj.bias",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "ffn_gate_inp.bias" | "exp_probs_b.bias" => "mlp.gate.e_score_correction_bias",
        "ffn_gate_exps.weight" => "mlp.experts.gate_proj.weight",
        "ffn_up_exps.weight" => "mlp.experts.up_proj.weight",
        "ffn_down_exps.weight" => "mlp.experts.down_proj.weight",
        "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",

        _ => return None,
    };
    Some(format!("model.layers.{layer}.{mapped}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::{auto_select_strategy_for_spec, DSparkStrategy};
    use air_uqe::quantize_q4_0;
    use std::fs;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "air_engine_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn test_from_model_dir_loads_hadamard_and_block_scaled_safetensors() {
        let dir = temp_dir("hadamard_nvfp4");
        let cfg = serde_json::json!({
            "model_type": "llama",
            "vocab_size": 16,
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "tie_word_embeddings": true
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            dir.join("hadamard.json"),
            r#"{"block_size": 16, "apply_to_activations": true, "sign_flips": {"default": [1.0, -1.0]}}"#,
        )
        .unwrap();

        let emb: Vec<u8> = vec![1.0_f32; 16 * 32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let norm: Vec<u8> = vec![1.0_f32; 32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        // NVFP4 packed U8: shape [32, 16] => 512 bytes = 1024 elements, 64 blocks of 16
        let nvfp4_packed = vec![0xD7u8; 32 * 16];
        let nvfp4_scales = vec![0x40u8; 64]; // E4M3 2.0
        let nvfp4_global = 0.25_f32.to_le_bytes().to_vec();
        // MXFP8 E4M3: shape [32, 32] => 1024 bytes, 32 blocks of 32
        let mxfp8_packed = vec![0x38u8; 32 * 32]; // +1.0
        let mxfp8_scales = vec![128u8; 32]; // UE8M0 2.0

        write_safetensors_file(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", "F32", vec![16, 32], emb),
                (
                    "model.layers.0.input_layernorm.weight",
                    "F32",
                    vec![32],
                    norm.clone(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "U8",
                    vec![32, 16],
                    nvfp4_packed,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale",
                    "F8_E4M3",
                    vec![32, 2],
                    nvfp4_scales,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale_2",
                    "F32",
                    vec![1],
                    nvfp4_global,
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    mxfp8_packed,
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight_scale",
                    "U8",
                    vec![32, 1],
                    mxfp8_scales,
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    vec![0x38u8; 32 * 32],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    vec![0x38u8; 32 * 32],
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight",
                    "F32",
                    vec![32],
                    norm.clone(),
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    vec![0x38u8; 32 * 32],
                ),
                (
                    "model.layers.0.mlp.up_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    vec![0x38u8; 32 * 32],
                ),
                (
                    "model.layers.0.mlp.down_proj.weight",
                    "F8_E4M3",
                    vec![32, 32],
                    vec![0x38u8; 32 * 32],
                ),
                ("model.norm.weight", "F32", vec![32], norm),
            ],
        );

        let engine = ExecutionEngine::from_model_dir(&dir).unwrap();
        let hcfg = engine.forward_engine().config.hadamard.as_ref().unwrap();
        assert_eq!(hcfg.block_size, 16);
        assert!(hcfg.apply_to_activations);

        let (qs, qw) = engine
            .forward_engine()
            .weights
            .get("model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(qs, &[32, 32]);
        assert!((qw[0] - 3.0).abs() < 1e-5);
        assert!((qw[1] - (-1.5)).abs() < 1e-5);

        let (ks, kw) = engine
            .forward_engine()
            .weights
            .get("model.layers.0.self_attn.k_proj.weight")
            .unwrap();
        assert_eq!(ks, &[32, 32]);
        assert!(kw.iter().all(|&v| (v - 2.0).abs() < 1e-5));

        let logits = engine.forward_logits(&[1, 2]).unwrap();
        assert_eq!(logits.len(), 32);
        assert!(logits.iter().all(|v| v.is_finite()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_from_model_dir_loads_uqe_json_sidecar() {
        let dir = temp_dir("uqe_sidecar");
        let cfg = serde_json::json!({
            "model_type": "llama",
            "vocab_size": 8,
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "tie_word_embeddings": true
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let ones = vec![1.0_f32; 32];
        let ones_mat = vec![0.5_f32; 32 * 32];
        let emb_mat = vec![0.25_f32; 8 * 32];
        let specs: Vec<(&str, Vec<usize>, &[f32])> = vec![
            ("model.embed_tokens.weight", vec![8, 32], &emb_mat),
            ("model.layers.0.input_layernorm.weight", vec![32], &ones),
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![32],
                &ones,
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            ("model.layers.0.mlp.up_proj.weight", vec![32, 32], &ones_mat),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![32, 32],
                &ones_mat,
            ),
            ("model.norm.weight", vec![32], &ones),
        ];

        let mut blob = Vec::new();
        let mut manifest = Vec::new();
        for (name, shape, data) in specs {
            let (packed, scales) = quantize_q4_0(data);
            let offset = blob.len();
            for s in scales {
                blob.extend_from_slice(&s.to_le_bytes());
            }
            blob.extend_from_slice(&packed);
            let bytes = blob.len() - offset;
            manifest.push(serde_json::json!({
                "name": name,
                "shape": shape,
                "orig_len": data.len(),
                "padded_len": data.len(),
                "format": "Q4_0",
                "offset": offset,
                "bytes": bytes,
            }));
        }
        fs::write(dir.join("model.uqe"), &blob).unwrap();
        fs::write(
            dir.join("model.uqe.json"),
            serde_json::json!({
                "format": "Q4_0",
                "tensor_count": manifest.len(),
                "total_bytes": blob.len(),
                "tensors": manifest,
            })
            .to_string(),
        )
        .unwrap();

        let engine = ExecutionEngine::from_model_dir(&dir).unwrap();
        let logits = engine.forward_logits(&[0, 1]).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|v| v.is_finite()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_map_gguf_tensor_name_comprehensive() {
        assert_eq!(
            map_gguf_tensor_name("per_layer_token_embd.weight").as_deref(),
            Some("model.embed_tokens_per_layer.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("output_norm.bias").as_deref(),
            Some("model.norm.bias")
        );
        assert_eq!(
            map_gguf_tensor_name("nextn.0.eh_proj.weight").as_deref(),
            Some("mtp.layers.0.eh_proj.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("nextn.shared_head_norm.weight").as_deref(),
            Some("mtp.shared_head.norm.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.2.attn_q_a_norm.weight").as_deref(),
            Some("model.layers.2.self_attn.q_a_layernorm.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.2.attn_kv_a_mqa.weight").as_deref(),
            Some("model.layers.2.self_attn.kv_a_proj_with_mqa.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.2.attn_sinks").as_deref(),
            Some("model.layers.2.self_attn.sinks")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.2.attn_k_sconv.weight").as_deref(),
            Some("model.layers.2.self_attn.k_sconv.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.2.attn_gate.weight").as_deref(),
            Some("model.layers.2.self_attn.g_proj.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.1.ssm_a").as_deref(),
            Some("model.layers.1.mixer.A_log")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.1.ssm_d").as_deref(),
            Some("model.layers.1.mixer.D")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.1.shortconv_in.weight").as_deref(),
            Some("model.layers.1.conv.in_proj.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.1.linear_attn_g.weight").as_deref(),
            Some("model.layers.1.linear_attn.g_proj.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.3.ffn_gate_inp.bias").as_deref(),
            Some("model.layers.3.mlp.gate.e_score_correction_bias")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.3.ffn_gate.5.weight").as_deref(),
            Some("model.layers.3.mlp.experts.5.gate_proj.weight")
        );
        assert_eq!(
            map_gguf_tensor_name("blk.3.ffn_up_shexp.weight").as_deref(),
            Some("model.layers.3.mlp.shared_expert.up_proj.weight")
        );
    }

    #[test]
    fn test_step_speculative_mtp_heads_and_fallback() {
        let mut engine = ExecutionEngine::new(16, 16);
        engine.forward_engine.config.spec.flags |= Flags::MTP_HEADS;
        engine.forward_engine.config.num_mtp_layers = 2;
        engine.set_speculative_strategy(Box::new(MtpStrategy::with_dims(2, 16, 16)));
        engine.set_speculative_gamma(2);

        // Without MTP weights, gracefully falls back to MtpStrategy draft head
        let mut hist = vec![1, 2];
        let greedy = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let emitted_fallback = engine.step_speculative(&mut hist, &greedy).unwrap();
        assert!(!emitted_fallback.is_empty());

        // With real MTP weights, uses forward_mtp_logits directly
        let h_dim = engine.forward_engine.config.hidden_size;
        let vocab = engine.forward_engine.config.vocab_size;
        for k in 0..2 {
            engine
                .forward_engine
                .weights
                .insert(
                    format!("mtp.layers.{k}.enorm.weight"),
                    vec![h_dim],
                    vec![1.0; h_dim],
                )
                .unwrap();
            engine
                .forward_engine
                .weights
                .insert(
                    format!("mtp.layers.{k}.hnorm.weight"),
                    vec![h_dim],
                    vec![1.0; h_dim],
                )
                .unwrap();
            engine
                .forward_engine
                .weights
                .insert(
                    format!("mtp.layers.{k}.eh_proj.weight"),
                    vec![h_dim, 2 * h_dim],
                    vec![0.05; h_dim * 2 * h_dim],
                )
                .unwrap();
            engine
                .forward_engine
                .weights
                .insert(
                    format!("mtp.layers.{k}.shared_head.head.weight"),
                    vec![vocab, h_dim],
                    vec![0.1; vocab * h_dim],
                )
                .unwrap();
        }
        let mut hist2 = vec![1, 2];
        let emitted_mtp = engine.step_speculative(&mut hist2, &greedy).unwrap();
        assert!(!emitted_mtp.is_empty());

        let strat = auto_select_strategy_for_spec(
            8 * 1024 * 1024 * 1024,
            &engine.forward_engine.config.spec,
            h_dim,
            vocab,
        );
        assert_eq!(strat.name(), "MTP");

        let mut dspark = DSparkStrategy::with_dims(2, 16, 16);
        let r = dspark.bottleneck_dim();
        dspark.set_weights(
            16,
            16,
            vec![0.1; r * 16],
            vec![0.1; 16 * r],
            vec![0.1; 16 * 16],
            vec![0.1; 16 * 16],
        );
        assert_eq!(dspark.generate_draft(&[1, 2], 2).len(), 2);
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_from_gguf_rich_metadata_and_uqe_dequant() {
        let dir = temp_dir("gguf_rich");
        let gguf_path = dir.join("tiny_mxfp4.gguf");

        // Build a valid GGUF v3 file with rich metadata + F32 + MXFP4 tensors
        // hidden_size=32, vocab_size=8, layers=1, heads=2, kv_heads=2, head_dim=16, inter=32
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        fn push_str(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str) {
            write_gguf_str(kv, k);
            kv.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
            write_gguf_str(kv, v);
            *cnt += 1;
        }
        fn push_u32(kv: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32) {
            write_gguf_str(kv, k);
            kv.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
            kv.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        }

        push_str(&mut kv, &mut kv_count, "general.architecture", "llama");
        push_u32(&mut kv, &mut kv_count, "general.quantization_version", 2);
        push_u32(&mut kv, &mut kv_count, "llama.vocab_size", 8);
        push_u32(&mut kv, &mut kv_count, "llama.embedding_length", 32);
        push_u32(&mut kv, &mut kv_count, "llama.block_count", 1);
        push_u32(&mut kv, &mut kv_count, "llama.attention.head_count", 2);
        push_u32(&mut kv, &mut kv_count, "llama.attention.head_count_kv", 2);
        push_u32(&mut kv, &mut kv_count, "llama.attention.key_length", 16);
        push_u32(&mut kv, &mut kv_count, "llama.feed_forward_length", 32);
        push_u32(&mut kv, &mut kv_count, "llama.sliding_window", 512);
        push_u32(&mut kv, &mut kv_count, "llama.rope.dimension_count", 8);
        push_u32(&mut kv, &mut kv_count, "llama.nextn_predict_layers", 1);

        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // MXFP4 block: [e=128 (2.0), 16B 0x11 -> +0.5*2=1.0] per 32 elements -> 17 bytes
        let mxfp4_block = {
            let mut b = [0x11u8; 17];
            b[0] = 128;
            b
        };
        let mxfp4_mat = |rows: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(rows * 17);
            for _ in 0..rows {
                v.extend_from_slice(&mxfp4_block);
            }
            v
        };

        let ones32 = f32_bytes(&[1.0; 32]);
        let emb_bytes = f32_bytes(&vec![0.1; 8 * 32]);
        let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![32, 8], 0, emb_bytes), // F32
            ("blk.0.attn_norm.weight", vec![32], 0, ones32.clone()),
            ("blk.0.attn_q.weight", vec![32, 32], 39, mxfp4_mat(32)), // MXFP4
            ("blk.0.attn_k.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("blk.0.attn_v.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("blk.0.attn_output.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("blk.0.ffn_norm.weight", vec![32], 0, ones32.clone()),
            ("blk.0.ffn_gate.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("blk.0.ffn_up.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("blk.0.ffn_down.weight", vec![32, 32], 39, mxfp4_mat(32)),
            ("output_norm.weight", vec![32], 0, ones32),
        ];

        let mut tensor_infos = Vec::new();
        let mut payload = Vec::new();
        for (name, dims, dtype_id, data) in &tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            let offset = payload.len() as u64;
            payload.extend_from_slice(data);
            write_gguf_str(&mut tensor_infos, name);
            tensor_infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                tensor_infos.extend_from_slice(&d.to_le_bytes());
            }
            tensor_infos.extend_from_slice(&dtype_id.to_le_bytes());
            tensor_infos.extend_from_slice(&offset.to_le_bytes());
        }

        let mut gguf = Vec::new();
        gguf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF_MAGIC
        gguf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&kv_count.to_le_bytes());
        gguf.extend_from_slice(&kv);
        gguf.extend_from_slice(&tensor_infos);
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&payload);
        fs::write(&gguf_path, gguf).unwrap();

        let engine = ExecutionEngine::from_gguf(&gguf_path).unwrap();
        let cfg = &engine.forward_engine().config;
        assert!(cfg.spec.flags.contains(Flags::MTP_HEADS));
        assert_eq!(cfg.num_mtp_layers, 1);
        assert!(matches!(
            cfg.spec.mixer,
            Mixer::SlidingWindow { window: 512 }
        ));
        assert!(matches!(
            cfg.spec.position,
            air_core::arch::primitives::Position::RopePartial { dim: 8, .. }
        ));
        let logits = engine.forward_logits(&[1, 2]).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Verify zero-copy mmap packed store opens the same GGUF without f32 expansion.
        let packed = ExecutionEngine::open_gguf_packed(&gguf_path).unwrap();
        assert!(packed.packed_bytes() > 0);
        assert!(
            packed.packed_bytes() <= packed.equivalent_f32_bytes(),
            "packed bytes ({}) should not exceed f32 bytes ({})",
            packed.packed_bytes(),
            packed.equivalent_f32_bytes()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_execution_engine_session_cache_matches_full_forward() {
        let mut engine = ExecutionEngine::new(32, 64);
        engine.set_speculative_gamma(0); // Force non-speculative SessionCache path.
        let params = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let mut history = vec![1u32, 3, 5];
        for _ in 0..5 {
            let full = engine.forward_logits(&history).unwrap();
            let off = (history.len() - 1) * 32;
            let expected = argmax_token(&full[off..off + 32]);
            let emitted = engine.step_speculative(&mut history, &params).unwrap();
            assert_eq!(emitted, vec![expected]);
            assert_eq!(engine.cached_len(), history.len() - 1);
        }
        engine.reset_cache();
        assert_eq!(engine.cached_len(), 0);
    }
}
