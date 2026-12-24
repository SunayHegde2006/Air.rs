pub mod ffi;

pub use ffi::*;

use crate::buffer::DeviceBuffer;
use crate::device::ComputeDevice;
use air_core::error::Result;
use air_core::types::{DeviceInfo, DeviceKind};
use std::ffi::c_void;
use std::sync::Arc;

pub struct MetalDevice {
    ffi: Arc<MetalFfi>,
    raw_device: *mut c_void,
    info: DeviceInfo,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn new() -> Result<Self> {
        let ffi = Arc::new(MetalFfi::load()?);
        let raw_device = ffi.system_default_device()?;
        let (name, total_vram) = unsafe {
            (
                ffi.device_name(raw_device)?,
                ffi.recommended_working_set_bytes(raw_device),
            )
        };
        Ok(Self {
            ffi,
            raw_device,
            info: DeviceInfo {
                kind: DeviceKind::Metal,
                name,
                total_vram_bytes: total_vram,
                free_vram_bytes: total_vram,
                compute_capability: 0,
                sm_count: 1,
                memory_bus_bits: 128,
                max_bandwidth_gbps: 0.0,
            },
        })
    }

    pub fn compile_air_kernels(&self) -> Result<*mut c_void> {
        unsafe { self.ffi.compile_air_kernels_library(self.raw_device) }
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        if !self.raw_device.is_null() {
            unsafe { self.ffi.release(self.raw_device) };
            self.raw_device = std::ptr::null_mut();
        }
    }
}

impl ComputeDevice for MetalDevice {
    fn info(&self) -> DeviceInfo {
        self.info.clone()
    }

    fn allocate(&self, size_bytes: usize) -> Result<DeviceBuffer> {
        let mtl_buf = unsafe { self.ffi.new_buffer(self.raw_device, size_bytes)? };
        unsafe { self.ffi.release(mtl_buf) };
        DeviceBuffer::alloc_cpu(size_bytes)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
