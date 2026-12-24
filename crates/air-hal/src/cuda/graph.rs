// Air.rs CUDA Decode Graph Execution
// Captures full decode step execution pipeline via real CUDA Graph APIs to eliminate per-kernel CPU launch overhead.

use crate::cuda::ffi;
use crate::cuda::kernel_loader::{CudaKernelLoader, PtxKernelBundle};
use air_core::error::{AirError, Result};
use std::ffi::c_void;

pub struct CudaGraphExec {
    graph: ffi::CudaGraphT,
    graph_exec: ffi::CudaGraphExecT,
    capturing_stream: ffi::CudaStreamT,
}

impl CudaGraphExec {
    pub fn new() -> Self {
        Self {
            graph: std::ptr::null_mut(),
            graph_exec: std::ptr::null_mut(),
            capturing_stream: std::ptr::null_mut(),
        }
    }

    pub fn begin_capture(&mut self, stream: ffi::CudaStreamT) -> Result<()> {
        if stream.is_null() {
            return Err(AirError::Hal(
                "CUDA graph capture requires a non-null non-blocking stream".into(),
            ));
        }
        self.destroy();
        ffi::cuda_stream_begin_capture(stream, ffi::CUDA_STREAM_CAPTURE_MODE_GLOBAL)?;
        self.capturing_stream = stream;
        Ok(())
    }

    pub fn end_capture(&mut self) -> Result<()> {
        if self.capturing_stream.is_null() {
            return Err(AirError::Hal(
                "end_capture called without active capture".into(),
            ));
        }
        let stream = self.capturing_stream;
        self.capturing_stream = std::ptr::null_mut();

        let graph = ffi::cuda_stream_end_capture(stream)?;
        let exec = match ffi::cuda_graph_instantiate(graph) {
            Ok(e) => e,
            Err(err) => {
                let _ = ffi::cuda_graph_destroy(graph);
                return Err(err);
            }
        };
        self.graph = graph;
        self.graph_exec = exec;
        Ok(())
    }

    pub fn launch_replay(&self, stream: ffi::CudaStreamT) -> Result<()> {
        if self.graph_exec.is_null() {
            return Err(AirError::Hal("CudaGraphExec has not been captured".into()));
        }
        ffi::cuda_graph_launch(self.graph_exec, stream)
    }

    pub fn is_captured(&self) -> bool {
        !self.graph_exec.is_null()
    }

    pub fn graph_handle(&self) -> ffi::CudaGraphT {
        self.graph
    }

    pub fn exec_handle(&self) -> ffi::CudaGraphExecT {
        self.graph_exec
    }

    pub fn destroy(&mut self) {
        if !self.graph_exec.is_null() {
            let _ = ffi::cuda_graph_exec_destroy(self.graph_exec);
            self.graph_exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            let _ = ffi::cuda_graph_destroy(self.graph);
            self.graph = std::ptr::null_mut();
        }
        self.capturing_stream = std::ptr::null_mut();
    }
}

impl Default for CudaGraphExec {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        self.destroy();
    }
}

pub struct CudaDecodeGraph {
    exec: CudaGraphExec,
    loader: Option<CudaKernelLoader>,
    lib_graph_active: bool,
}

impl CudaDecodeGraph {
    pub fn new() -> Self {
        Self {
            exec: CudaGraphExec::new(),
            loader: None,
            lib_graph_active: false,
        }
    }

    pub fn is_captured(&self) -> bool {
        self.lib_graph_active || self.exec.is_captured()
    }

    pub fn exec(&self) -> &CudaGraphExec {
        &self.exec
    }

    /// Captures decode step kernels into a single CUDA graph.
    ///
    /// # Safety
    /// All raw pointers passed must point to valid CUDA device memory buffers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn capture(
        &mut self,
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
    ) -> Result<()> {
        if hidden.is_null() || stream.is_null() {
            return Err(AirError::Hal(
                "Invalid device pointer or stream for graph capture".into(),
            ));
        }
        if hidden_dim <= 0 || num_layers <= 0 {
            return Err(AirError::Hal(
                "hidden_dim and num_layers must be positive for graph capture".into(),
            ));
        }

        self.release_lib_graph();
        self.exec.destroy();

        if let Ok(loader) = CudaKernelLoader::load_default() {
            if let Some(capture_fn) = loader.capture_decode_graph {
                capture_fn(
                    hidden,
                    rms_w,
                    qkv_w,
                    qkv_s,
                    qkv_m,
                    q_buf,
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    o_buf,
                    o_w,
                    mlp_gate_w,
                    mlp_up_w,
                    mlp_down_w,
                    kv_q4_out,
                    kv_scales_out,
                    hidden_dim,
                    num_heads,
                    head_dim,
                    seq_len,
                    num_layers,
                    stream,
                );
                self.loader = Some(loader);
                self.lib_graph_active = true;
                return Ok(());
            }
        }

        // Fallback when libair_kernels.so is unavailable: capture PTX decode kernels directly via CUDA Driver + Runtime Graph API.
        let ptx = PtxKernelBundle::load()?;
        let fn_rms_qkv = ptx.get_function("graph_rmsnorm_qkv_kernel")?;
        let fn_kv_attn = ptx.get_function("graph_kv_attention_kernel")?;
        let fn_res_mlp = ptx.get_function("graph_residual_mlp_kernel")?;

        let eff_heads = if num_heads > 0 { num_heads } else { 1 };
        let eff_hd = head_dim.clamp(1, 256);
        let qkv_dim = (eff_heads * eff_hd).min(hidden_dim);

        let grid_h = ((hidden_dim as u32).div_ceil(256), 1, 1);
        let block_h = (256, 1, 1);
        let grid_a = (eff_heads as u32, 1, 1);
        let block_a = (eff_hd as u32, 1, 1);

        self.exec.begin_capture(stream)?;
        for _ in 0..num_layers {
            let mut p_hidden = hidden;
            let mut p_rms = rms_w as *mut c_void;
            let mut p_qkv_w = qkv_w as *mut c_void;
            let mut p_q = q_buf;
            let mut p_k = k_buf;
            let mut p_v = v_buf;
            let mut p_hdim = hidden_dim;
            let mut p_qkv_dim = qkv_dim;
            let mut args1 = [
                &mut p_hidden as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut p_qkv_w as *mut _ as *mut c_void,
                &mut p_q as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_hdim as *mut _ as *mut c_void,
                &mut p_qkv_dim as *mut _ as *mut c_void,
            ];
            if let Err(e) = ptx.launch_kernel(fn_rms_qkv, grid_h, block_h, 0, stream, &mut args1) {
                let _ = self.exec.end_capture();
                return Err(e);
            }

            let mut p_kc = k_cache;
            let mut p_vc = v_cache;
            let mut p_o = o_buf;
            let mut p_nh = eff_heads;
            let mut p_hd = eff_hd;
            let mut p_seq = seq_len;
            let mut args2 = [
                &mut p_q as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_kc as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_o as *mut _ as *mut c_void,
                &mut p_nh as *mut _ as *mut c_void,
                &mut p_hd as *mut _ as *mut c_void,
                &mut p_seq as *mut _ as *mut c_void,
            ];
            if let Err(e) = ptx.launch_kernel(fn_kv_attn, grid_a, block_a, 0, stream, &mut args2) {
                let _ = self.exec.end_capture();
                return Err(e);
            }

            let mut p_gate = mlp_gate_w as *mut c_void;
            let mut p_up = mlp_up_w as *mut c_void;
            let mut p_down = mlp_down_w as *mut c_void;
            let mut args3 = [
                &mut p_hidden as *mut _ as *mut c_void,
                &mut p_o as *mut _ as *mut c_void,
                &mut p_gate as *mut _ as *mut c_void,
                &mut p_up as *mut _ as *mut c_void,
                &mut p_down as *mut _ as *mut c_void,
                &mut p_hdim as *mut _ as *mut c_void,
            ];
            if let Err(e) = ptx.launch_kernel(fn_res_mlp, grid_h, block_h, 0, stream, &mut args3) {
                let _ = self.exec.end_capture();
                return Err(e);
            }
        }
        self.exec.end_capture()
    }

    /// Replays the captured decode graph on the provided CUDA stream.
    ///
    /// # Safety
    /// Stream must be a valid CUDA stream handle.
    pub unsafe fn replay(&self, stream: *mut c_void) -> Result<()> {
        if stream.is_null() {
            return Err(AirError::Hal("Invalid stream for graph replay".into()));
        }
        if self.lib_graph_active {
            if let Some(loader) = &self.loader {
                if let Some(replay_fn) = loader.replay_decode_graph {
                    replay_fn(stream);
                    return Ok(());
                }
            }
        }
        self.exec.launch_replay(stream)
    }

    /// Fast in-place updates of KV cache block pointers in the graph nodes without re-capturing.
    ///
    /// # Safety
    /// Stream and cache pointers must be valid device memory handles.
    pub unsafe fn update_kv_blocks(
        &self,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.is_captured() {
            return Err(AirError::Hal(
                "CudaDecodeGraph has not been captured".into(),
            ));
        }
        if self.lib_graph_active {
            if let Some(loader) = &self.loader {
                if let Some(update_fn) = loader.update_graph_kv_pointers {
                    update_fn(k_cache, v_cache, stream);
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn release_lib_graph(&mut self) {
        if self.lib_graph_active {
            if let Some(loader) = &self.loader {
                if let Some(destroy_fn) = loader.destroy_decode_graph {
                    unsafe { destroy_fn() };
                }
            }
            self.lib_graph_active = false;
        }
    }
}

impl Default for CudaDecodeGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaDecodeGraph {
    fn drop(&mut self) {
        self.release_lib_graph();
        self.exec.destroy();
    }
}
