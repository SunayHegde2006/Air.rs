// Air.rs CUDA Pre-Allocated Memory Pool
// Eliminates cudaMalloc allocation overhead during inference sessions.

use crate::cuda::ffi;
use air_core::error::{AirError, Result};
use std::ffi::c_void;

pub struct CudaMemoryPool {
    base_ptr: *mut u8,
    total_bytes: usize,
    offset: usize,
}

impl CudaMemoryPool {
    pub fn new(total_bytes: usize) -> Result<Self> {
        let ptr = ffi::cuda_malloc(total_bytes)?;
        Ok(Self {
            base_ptr: ptr as *mut u8,
            total_bytes,
            offset: 0,
        })
    }

    pub fn allocate(&mut self, bytes: usize) -> Result<*mut u8> {
        let aligned = (bytes + 255) & !255; // 256-byte alignment
        if self.offset + aligned > self.total_bytes {
            return Err(AirError::Hal("CudaMemoryPool exhausted".into()));
        }
        let ptr = unsafe { self.base_ptr.add(self.offset) };
        self.offset += aligned;
        Ok(ptr)
    }

    pub fn reset(&mut self) {
        // Instantaneous zero-cost reset for next token/batch (zero cudaFree calls)
        self.offset = 0;
    }

    pub fn zero(&mut self) -> Result<()> {
        ffi::cuda_memset(self.base_ptr as *mut c_void, 0, self.total_bytes)
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn utilization_pct(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.offset as f64 / self.total_bytes as f64) * 100.0
        }
    }

    pub fn base_ptr(&self) -> *mut u8 {
        self.base_ptr
    }
}

impl Drop for CudaMemoryPool {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() {
            let _ = ffi::cuda_free(self.base_ptr as *mut c_void);
            self.base_ptr = std::ptr::null_mut();
        }
    }
}
