// Air.rs CUDA Stream Manager & L2 Cache Persistence
// Pipelines kernel launches across non-blocking CUDA streams and configures L2 cache persistence policy.

use crate::cuda::ffi;
use air_core::error::Result;
use std::ffi::c_void;

use ffi::CUDA_STREAM_NON_BLOCKING;

pub type CudaStream = *mut c_void;

pub struct CudaStreamManager {
    pub compute_stream: CudaStream,
    pub kv_stream: CudaStream,
    pub io_stream: CudaStream,
}

impl CudaStreamManager {
    pub fn new() -> Result<Self> {
        let compute = ffi::cuda_stream_create(CUDA_STREAM_NON_BLOCKING)?;
        let kv = match ffi::cuda_stream_create(CUDA_STREAM_NON_BLOCKING) {
            Ok(s) => s,
            Err(e) => {
                let _ = ffi::cuda_stream_destroy(compute);
                return Err(e);
            }
        };
        let io = match ffi::cuda_stream_create(CUDA_STREAM_NON_BLOCKING) {
            Ok(s) => s,
            Err(e) => {
                let _ = ffi::cuda_stream_destroy(kv);
                let _ = ffi::cuda_stream_destroy(compute);
                return Err(e);
            }
        };
        Ok(Self {
            compute_stream: compute,
            kv_stream: kv,
            io_stream: io,
        })
    }

    /// Synchronize only once at token generation boundary, not per kernel launch.
    pub fn synchronize_compute(&self) -> Result<()> {
        ffi::cuda_stream_synchronize(self.compute_stream)
    }

    pub fn synchronize_all(&self) -> Result<()> {
        ffi::cuda_stream_synchronize(self.compute_stream)?;
        ffi::cuda_stream_synchronize(self.kv_stream)?;
        ffi::cuda_stream_synchronize(self.io_stream)?;
        Ok(())
    }
}

impl Default for CudaStreamManager {
    fn default() -> Self {
        Self::new().unwrap_or(Self {
            compute_stream: std::ptr::null_mut(),
            kv_stream: std::ptr::null_mut(),
            io_stream: std::ptr::null_mut(),
        })
    }
}

impl Drop for CudaStreamManager {
    fn drop(&mut self) {
        let _ = ffi::cuda_stream_destroy(self.compute_stream);
        let _ = ffi::cuda_stream_destroy(self.kv_stream);
        let _ = ffi::cuda_stream_destroy(self.io_stream);
        self.compute_stream = std::ptr::null_mut();
        self.kv_stream = std::ptr::null_mut();
        self.io_stream = std::ptr::null_mut();
    }
}

/// Enable L2 persistence policy window for KV cache.
/// Keeps active KV cache resident in L2 cache (up to 2 MiB window for 3 MiB L2 on RTX 3060).
///
/// # Safety
/// Caller must ensure `kv_ptr` points to valid CUDA VRAM memory.
pub unsafe fn enable_kv_l2_persistence(
    kv_ptr: *const u8,
    bytes: usize,
    stream: CudaStream,
) -> Result<()> {
    if kv_ptr.is_null() || bytes == 0 {
        return Ok(());
    }
    let window_bytes = bytes.min(2 * 1024 * 1024);
    ffi::cuda_stream_set_l2_persistence(stream, kv_ptr as *const c_void, window_bytes)
}
