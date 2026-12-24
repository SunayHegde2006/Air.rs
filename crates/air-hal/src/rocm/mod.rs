pub mod ffi;

pub use ffi::*;

use crate::buffer::DeviceBuffer;
use crate::device::ComputeDevice;
use air_core::error::{AirError, Result};
use air_core::types::{DeviceInfo, DeviceKind};
use std::ffi::{c_void, CStr};
use std::sync::Arc;

pub struct RocmBuffer {
    ffi: Arc<RocmFfi>,
    ptr: *mut c_void,
    size_bytes: usize,
}

unsafe impl Send for RocmBuffer {}
unsafe impl Sync for RocmBuffer {}

impl RocmBuffer {
    pub fn alloc(ffi: Arc<RocmFfi>, size_bytes: usize) -> Result<Self> {
        let ptr = ffi.malloc(size_bytes.max(1))?;
        Ok(Self {
            ffi,
            ptr,
            size_bytes,
        })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() > self.size_bytes {
            return Err(AirError::Hal("ROCm HtoD copy exceeds buffer size".into()));
        }
        unsafe {
            self.ffi.memcpy(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.size_bytes {
            return Err(AirError::Hal("ROCm DtoH copy exceeds buffer size".into()));
        }
        unsafe {
            self.ffi.memcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                dst.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        }
    }
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { self.ffi.free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct RocmDevice {
    ffi: Arc<RocmFfi>,
    ordinal: i32,
    info: DeviceInfo,
}

impl RocmDevice {
    pub fn new(ordinal: i32) -> Result<Self> {
        let ffi = Arc::new(RocmFfi::load()?);
        let count = ffi.device_count()?;
        if ordinal < 0 || ordinal >= count {
            return Err(AirError::Hal(format!(
                "ROCm device ordinal {ordinal} out of range (count={count})"
            )));
        }
        ffi.set_device(ordinal)?;
        let name = ffi.device_name(ordinal)?;
        let (free_vram, total_vram) = ffi.mem_info()?;
        Ok(Self {
            ffi,
            ordinal,
            info: DeviceInfo {
                kind: DeviceKind::Rocm,
                name,
                total_vram_bytes: total_vram,
                free_vram_bytes: free_vram,
                compute_capability: 0,
                sm_count: 1,
                memory_bus_bits: 256,
                max_bandwidth_gbps: 0.0,
            },
        })
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn alloc_rocm(&self, size_bytes: usize) -> Result<RocmBuffer> {
        RocmBuffer::alloc(Arc::clone(&self.ffi), size_bytes)
    }

    pub fn load_hsaco(&self, image: &[u8]) -> Result<*mut c_void> {
        self.ffi.module_load_data(image)
    }

    /// # Safety
    /// `module` and kernel argument pointers must be valid HIP handles.
    pub unsafe fn launch_hsaco_kernel(
        &self,
        module: *mut c_void,
        name: &CStr,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let func = self.ffi.module_get_function(module, name)?;
        self.ffi.module_launch_kernel(
            func,
            grid,
            block,
            shared_mem_bytes,
            std::ptr::null_mut(),
            params,
        )
    }
}

impl ComputeDevice for RocmDevice {
    fn info(&self) -> DeviceInfo {
        self.info.clone()
    }

    fn allocate(&self, size_bytes: usize) -> Result<DeviceBuffer> {
        let ptr = self.ffi.malloc(size_bytes.max(1))?;
        let _ = unsafe { self.ffi.free(ptr) };
        DeviceBuffer::alloc_cpu(size_bytes)
    }

    fn synchronize(&self) -> Result<()> {
        self.ffi.synchronize()
    }
}
