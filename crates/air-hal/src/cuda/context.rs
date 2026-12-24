use crate::cuda::ffi::{self, CudaDeviceProps, CudaFfi};
use crate::cuda::stream::{enable_kv_l2_persistence, CudaStream};
use air_core::error::Result;
use std::ffi::c_void;

pub struct CudaContext {
    _ffi: CudaFfi,
    device_id: i32,
    props: CudaDeviceProps,
}

impl CudaContext {
    pub fn new(device_id: i32) -> Result<Self> {
        let ffi = CudaFfi::load()?;
        ffi::cuda_set_device(device_id)?;
        let _ = ffi::ensure_primary_context(device_id)?;
        let props = ffi::device_query(device_id)?;
        Ok(Self {
            _ffi: ffi,
            device_id,
            props,
        })
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn device_props(&self) -> &CudaDeviceProps {
        &self.props
    }

    pub fn set_l2_persistence(&self, ptr: *const c_void, size_bytes: usize) -> Result<()> {
        unsafe { enable_kv_l2_persistence(ptr as *const u8, size_bytes, std::ptr::null_mut()) }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_l2_persistence_on_stream(
        &self,
        ptr: *const c_void,
        size_bytes: usize,
        stream: CudaStream,
    ) -> Result<()> {
        unsafe { enable_kv_l2_persistence(ptr as *const u8, size_bytes, stream) }
    }
}
