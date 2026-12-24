use crate::cuda::ffi;
use air_core::error::{AirError, Result};
use libloading::Library;
use std::collections::HashMap;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const PTX_COMPUTE_80: &[u8] = include_bytes!("../../../../kernels/ptx/compute_80.ptx");

pub struct PtxKernelBundle {
    module: ffi::CuModule,
    ptx_text: &'static str,
    cache: Mutex<HashMap<String, ffi::CuFunction>>,
}

unsafe impl Send for PtxKernelBundle {}
unsafe impl Sync for PtxKernelBundle {}

impl PtxKernelBundle {
    /// Load and JIT-compile the embedded `compute_80.ptx` module via `cuModuleLoadDataEx`.
    pub fn load() -> Result<Self> {
        let ptx_text = std::str::from_utf8(PTX_COMPUTE_80)
            .map_err(|e| AirError::Hal(format!("Embedded compute_80.ptx is not UTF-8: {e}")))?;
        let module = ffi::cu_module_load_ptx(PTX_COMPUTE_80)?;
        Ok(Self {
            module,
            ptx_text,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Resolve a kernel entry point by exact PTX symbol or unmangled C++ kernel name.
    pub fn get_function(&self, name: &str) -> Result<ffi::CuFunction> {
        {
            let guard = self
                .cache
                .lock()
                .map_err(|_| AirError::Hal("PTX function cache lock poisoned".into()))?;
            if let Some(&func) = guard.get(name) {
                return Ok(func);
            }
        }

        let func = ffi::cu_module_get_function(self.module, name).or_else(|orig_err| {
            if let Some(mangled) = self.find_mangled_entry(name) {
                return ffi::cu_module_get_function(self.module, mangled);
            }
            let with_suffix = format!("{name}_kernel");
            if let Some(mangled) = self.find_mangled_entry(&with_suffix) {
                return ffi::cu_module_get_function(self.module, mangled);
            }
            ffi::cu_module_get_function(self.module, &with_suffix).map_err(|_| orig_err)
        })?;

        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(name.to_string(), func);
        }
        Ok(func)
    }

    fn find_mangled_entry(&self, base_name: &str) -> Option<&'static str> {
        let needle = format!(".entry _Z{}{}", base_name.len(), base_name);
        let idx = self.ptx_text.find(&needle)?;
        let sym_start = idx + ".entry ".len();
        let rest = &self.ptx_text[sym_start..];
        let sym_end = rest.find('(')?;
        Some(&rest[..sym_end])
    }

    /// Launch a resolved `CUfunction` on the given stream via `cuLaunchKernel`.
    ///
    /// # Safety
    /// Caller must ensure `params` pointers match the kernel's parameter signature and device memory is valid.
    pub unsafe fn launch_kernel(
        &self,
        func: ffi::CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: ffi::CuStream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        ffi::cu_launch_kernel(func, grid, block, shared_mem_bytes, stream, params)
    }
}

impl Drop for PtxKernelBundle {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = ffi::cu_module_unload(self.module);
            self.module = std::ptr::null_mut();
        }
    }
}

pub type FnGemmF1Q4 = unsafe extern "C" fn(
    a: *const c_void,
    b_packed: *const c_void,
    b_scales: *const c_void,
    b_mins: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF1Q4Prefill = unsafe extern "C" fn(
    a: *const c_void,
    b_packed: *const c_void,
    b_scales: *const c_void,
    b_mins: *const c_void,
    c: *mut c_void,
    m: i32,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF1Q8 = unsafe extern "C" fn(
    a: *const c_void,
    b_quant: *const c_void,
    b_scales: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF2Iq = unsafe extern "C" fn(
    a: *const c_void,
    b_indices: *const c_void,
    b_codebook: *const c_void,
    b_scales: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF3Fp8 = unsafe extern "C" fn(
    a: *const c_void,
    b_fp8: *const c_void,
    b_scales: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF5Subbit = unsafe extern "C" fn(
    a: *const c_void,
    b_packed: *const c_void,
    b_scales: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnGemmF5Ptq10 = unsafe extern "C" fn(
    a: *const c_void,
    b_blocks: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

pub type FnFlashAttnDecode = unsafe extern "C" fn(
    q: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    o: *mut c_void,
    sm_scale: f32,
    batch_size: i32,
    num_heads: i32,
    seq_len: i32,
    stream: *mut c_void,
);

pub type FnSwaFlashDecode = unsafe extern "C" fn(
    q: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    o: *mut c_void,
    sm_scale: f32,
    softcap: f32,
    batch_size: i32,
    num_heads: i32,
    num_kv_heads: i32,
    seq_len: i32,
    head_dim: i32,
    query_pos: i32,
    window: i32,
    stream: *mut c_void,
);

pub type FnGatedDeltanetStep = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a_log: *const f32,
    dt: *const f32,
    b: *const f32,
    gate: *const c_void,
    state: *mut c_void,
    out: *mut c_void,
    num_heads: i32,
    d_k: i32,
    d_v: i32,
    stream: *mut c_void,
);

pub type FnGatedDeltanetChunk = unsafe extern "C" fn(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a_log: *const f32,
    dt: *const f32,
    b: *const f32,
    gate: *const c_void,
    state: *mut c_void,
    out: *mut c_void,
    seq_len: i32,
    num_heads: i32,
    d_k: i32,
    d_v: i32,
    stream: *mut c_void,
);

pub type FnGatedDeltanetQkNormRope = unsafe extern "C" fn(
    qk: *mut c_void,
    norm_w: *const c_void,
    cos_tab: *const f32,
    sin_tab: *const f32,
    batch_heads: i32,
    head_dim: i32,
    rope_dim: i32,
    eps: f32,
    stream: *mut c_void,
);

pub type FnGemmF1Q4WarpSpec = unsafe extern "C" fn(
    a: *const c_void,
    b_packed: *const c_void,
    b_scales: *const c_void,
    b_mins: *const c_void,
    c: *mut c_void,
    n: i32,
    k: i32,
    stream: *mut c_void,
);

/// True 12-argument ABI for `launch_fused_attn_kivi_write` in `kernels/src/fused_attn_kivi_write.cu`.
pub type FnFusedAttnKiviWrite = unsafe extern "C" fn(
    q: *const c_void,
    k_fp16: *const c_void,
    v_fp16: *const c_void,
    k_q4_out: *mut c_void,
    v_q4_out: *mut c_void,
    k_scales_out: *mut c_void,
    v_scales_out: *mut c_void,
    o: *mut c_void,
    seq_len: i32,
    head_dim: i32,
    sm_scale: f32,
    stream: *mut c_void,
);

pub type FnRegisterKvAttention = unsafe extern "C" fn(
    k: *const c_void,
    v: *const c_void,
    q: *const c_void,
    o: *mut c_void,
    seq_len: i32,
    sm_scale: f32,
    stream: *mut c_void,
);

pub type FnEagle2Draft = unsafe extern "C" fn(
    target_hidden: *const c_void,
    eagle_proj_w: *const c_void,
    eagle_lm_head: *const c_void,
    draft_tokens: *mut i32,
    draft_probs: *mut f32,
    hidden_dim: i32,
    vocab_size: i32,
    stream: *mut c_void,
);

pub type FnTreeAttentionVerify = unsafe extern "C" fn(
    q_draft: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    k_draft: *const c_void,
    v_draft: *const c_void,
    o_verify: *mut c_void,
    seq_len: i32,
    head_dim: i32,
    stream: *mut c_void,
);

pub type FnCaptureDecodeGraph = unsafe extern "C" fn(
    hidden: *mut c_void,
    rms_w: *const c_void,
    qkv_w: *const c_void,
    qkv_s: *const c_void,
    qkv_m: *const c_void,
    q_buf: *mut c_void,
    k_buf: *mut c_void,
    v_buf: *mut c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    k_scales: *mut c_void,
    v_scales: *mut c_void,
    o_buf: *mut c_void,
    o_w: *const c_void,
    mlp_gate_w: *const c_void,
    mlp_up_w: *const c_void,
    mlp_down_w: *const c_void,
    kv_q4_out: *mut c_void,
    kv_scales_out: *mut c_void,
    hidden_dim: i32,
    num_heads: i32,
    head_dim: i32,
    seq_len: i32,
    num_layers: i32,
    stream: *mut c_void,
);

pub type FnReplayDecodeGraph = unsafe extern "C" fn(stream: *mut c_void);

pub type FnUpdateGraphKvPointers =
    unsafe extern "C" fn(new_k_cache: *mut c_void, new_v_cache: *mut c_void, stream: *mut c_void);

pub type FnDestroyDecodeGraph = unsafe extern "C" fn();

#[allow(clippy::too_many_arguments)]
pub type FnCaptureMultiLayerMatmulGraph = unsafe extern "C" fn(
    hidden: *mut c_void,
    rms_attn_w: *const *const c_void,
    rms_ffn_w: *const *const c_void,
    final_norm_w: *const c_void,
    norm_buf: *mut c_void,
    wq_p: *const *const c_void,
    wq_s: *const *const c_void,
    wq_m: *const *const c_void,
    wk_p: *const *const c_void,
    wk_s: *const *const c_void,
    wk_m: *const *const c_void,
    wv_p: *const *const c_void,
    wv_s: *const *const c_void,
    wv_m: *const *const c_void,
    wo_p: *const *const c_void,
    wo_s: *const *const c_void,
    wo_m: *const *const c_void,
    wgate_p: *const *const c_void,
    wgate_s: *const *const c_void,
    wgate_m: *const *const c_void,
    wup_p: *const *const c_void,
    wup_s: *const *const c_void,
    wup_m: *const *const c_void,
    wdown_p: *const *const c_void,
    wdown_s: *const *const c_void,
    wdown_m: *const *const c_void,
    q_buf: *mut c_void,
    k_buf: *mut c_void,
    v_buf: *mut c_void,
    o_buf: *mut c_void,
    delta_buf: *mut c_void,
    gate_buf: *mut c_void,
    up_buf: *mut c_void,
    mlp_buf: *mut c_void,
    k_caches: *const *mut c_void,
    v_caches: *const *mut c_void,
    d_pos: *const i32,
    num_layers: i32,
    hidden_dim: i32,
    inter_dim: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    max_seq: i32,
    rope_theta: f32,
    rms_eps: f32,
    stream: *mut c_void,
) -> i32;

pub type FnReplayMultiLayerMatmulGraph =
    unsafe extern "C" fn(d_pos: *mut c_void, pos: i32, stream: *mut c_void) -> i32;
pub type FnDestroyMultiLayerMatmulGraph = unsafe extern "C" fn();

pub struct CudaKernelLoader {
    _lib: Library,
    pub gemm_f1_q4: FnGemmF1Q4,
    pub gemm_f1_q8: FnGemmF1Q8,
    pub gemm_f2_iq: FnGemmF2Iq,
    pub gemm_f3_fp8: FnGemmF3Fp8,
    pub gemm_f5_subbit: FnGemmF5Subbit,
    pub gemm_f5_ptq1_0: Option<FnGemmF5Ptq10>,
    pub flash_attn_decode: FnFlashAttnDecode,
    pub gemm_f1_q4_prefill_v2: Option<FnGemmF1Q4Prefill>,
    pub gemm_f1_q4_prefill_v3: Option<FnGemmF1Q4Prefill>,
    pub gated_deltanet_step: Option<FnGatedDeltanetStep>,
    pub gated_deltanet_chunk: Option<FnGatedDeltanetChunk>,
    pub gated_deltanet_qk_norm_rope: Option<FnGatedDeltanetQkNormRope>,
    pub swa_flash_decode: Option<FnSwaFlashDecode>,
    pub gemm_f1_q4_warp_spec: Option<FnGemmF1Q4WarpSpec>,
    pub fused_attn_kivi_write: Option<FnFusedAttnKiviWrite>,
    pub register_kv_attention: Option<FnRegisterKvAttention>,
    pub eagle2_draft: Option<FnEagle2Draft>,
    pub tree_attention_verify: Option<FnTreeAttentionVerify>,
    pub capture_decode_graph: Option<FnCaptureDecodeGraph>,
    pub replay_decode_graph: Option<FnReplayDecodeGraph>,
    pub update_graph_kv_pointers: Option<FnUpdateGraphKvPointers>,
    pub destroy_decode_graph: Option<FnDestroyDecodeGraph>,
    pub capture_multilayer_matmul_graph: Option<FnCaptureMultiLayerMatmulGraph>,
    pub replay_multilayer_matmul_graph: Option<FnReplayMultiLayerMatmulGraph>,
    pub destroy_multilayer_matmul_graph: Option<FnDestroyMultiLayerMatmulGraph>,
}

fn find_kernels_so() -> Option<PathBuf> {
    let rel = Path::new("kernels/precompiled/libair_kernels.so");
    if rel.exists() {
        return Some(rel.to_path_buf());
    }
    let from_manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/precompiled/libair_kernels.so");
    if from_manifest.exists() {
        return Some(from_manifest);
    }
    None
}

impl CudaKernelLoader {
    pub fn load_default() -> Result<Self> {
        let so_path = find_kernels_so().ok_or_else(|| {
            AirError::Hal(
                "kernels/precompiled/libair_kernels.so not found. Run 'python3 scripts/build_kernels.py' first."
                    .to_string(),
            )
        })?;

        unsafe {
            let lib = Library::new(&so_path)
                .map_err(|e| AirError::Hal(format!("Failed to load libair_kernels.so: {e}")))?;

            let gemm_f1_q4 = *lib
                .get(b"launch_gemm_f1_q4\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let gemm_f1_q8 = *lib
                .get(b"launch_gemm_f1_q8\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let gemm_f2_iq = *lib
                .get(b"launch_gemm_f2_iq\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let gemm_f3_fp8 = *lib
                .get(b"launch_gemm_f3_fp8\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let gemm_f5_subbit = *lib
                .get(b"launch_gemm_f5_subbit\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let gemm_f5_ptq1_0 = lib.get(b"launch_gemm_f5_ptq1_0\0").ok().map(|sym| *sym);
            let flash_attn_decode = *lib
                .get(b"launch_flash_attn_decode\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;

            let gemm_f1_q4_prefill_v2 = lib
                .get(b"launch_gemm_f1_q4_prefill_v2\0")
                .ok()
                .map(|sym| *sym);
            let gemm_f1_q4_prefill_v3 = lib
                .get(b"launch_gemm_f1_q4_prefill_v3\0")
                .ok()
                .map(|sym| *sym);
            let gated_deltanet_step = lib
                .get(b"launch_gated_deltanet_step\0")
                .ok()
                .map(|sym| *sym);
            let gated_deltanet_chunk = lib
                .get(b"launch_gated_deltanet_chunk\0")
                .ok()
                .map(|sym| *sym);
            let gated_deltanet_qk_norm_rope = lib
                .get(b"launch_gated_deltanet_qk_norm_rope\0")
                .ok()
                .map(|sym| *sym);
            let swa_flash_decode = lib.get(b"launch_swa_flash_decode\0").ok().map(|sym| *sym);

            let gemm_f1_q4_warp_spec = lib
                .get(b"launch_warp_specialized_gemm_q4\0")
                .ok()
                .map(|sym| *sym);
            let fused_attn_kivi_write = lib
                .get(b"launch_fused_attn_kivi_write\0")
                .ok()
                .map(|sym| *sym);
            let register_kv_attention = lib
                .get(b"launch_register_kv_attention\0")
                .ok()
                .map(|sym| *sym);
            let eagle2_draft = lib.get(b"launch_eagle2_draft\0").ok().map(|sym| *sym);
            let tree_attention_verify = lib
                .get(b"launch_tree_attention_verify\0")
                .ok()
                .map(|sym| *sym);

            let capture_decode_graph = lib.get(b"capture_decode_graph\0").ok().map(|sym| *sym);
            let replay_decode_graph = lib.get(b"replay_decode_graph\0").ok().map(|sym| *sym);
            let update_graph_kv_pointers =
                lib.get(b"update_graph_kv_pointers\0").ok().map(|sym| *sym);
            let destroy_decode_graph = lib.get(b"destroy_decode_graph\0").ok().map(|sym| *sym);
            let capture_multilayer_matmul_graph = lib
                .get(b"capture_multilayer_matmul_graph\0")
                .ok()
                .map(|sym| *sym);
            let replay_multilayer_matmul_graph = lib
                .get(b"replay_multilayer_matmul_graph\0")
                .ok()
                .map(|sym| *sym);
            let destroy_multilayer_matmul_graph = lib
                .get(b"destroy_multilayer_matmul_graph\0")
                .ok()
                .map(|sym| *sym);

            Ok(Self {
                _lib: lib,
                gemm_f1_q4,
                gemm_f1_q8,
                gemm_f2_iq,
                gemm_f3_fp8,
                gemm_f5_subbit,
                gemm_f5_ptq1_0,
                flash_attn_decode,
                gemm_f1_q4_prefill_v2,
                gemm_f1_q4_prefill_v3,
                gated_deltanet_step,
                gated_deltanet_chunk,
                gated_deltanet_qk_norm_rope,
                swa_flash_decode,
                gemm_f1_q4_warp_spec,
                fused_attn_kivi_write,
                register_kv_attention,
                eagle2_draft,
                tree_attention_verify,
                capture_decode_graph,
                replay_decode_graph,
                update_graph_kv_pointers,
                destroy_decode_graph,
                capture_multilayer_matmul_graph,
                replay_multilayer_matmul_graph,
                destroy_multilayer_matmul_graph,
            })
        }
    }
}
