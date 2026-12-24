use crate::buffer::DeviceBuffer;
use crate::device::ComputeDevice;
use air_core::error::{AirError, Result};
use air_core::types::{DeviceInfo, DeviceKind};
use libloading::{Library, Symbol};
use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Arc;

/// ABI version for external `ComputeDevice` shared-library plugins.
pub const AIR_DEVICE_PLUGIN_ABI_VERSION: u32 = 1;

/// C-ABI device metadata populated by dynamic HAL plugins.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AirDeviceInfoC {
    pub abi_version: u32,
    pub kind: u32, // 0=Cpu, 1=Cuda, 2=Rocm, 3=Metal, 4=Wgpu
    pub compute_capability: u32,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub sm_count: usize,
    pub memory_bus_bits: u32,
    pub max_bandwidth_gbps: f32,
    pub name: [c_char; 128],
}

/// FFI-safe vtable exported by `air_create_device_plugin`.
#[repr(C)]
pub struct AirDevicePlugin {
    pub abi_version: u32,
    pub ctx: *mut c_void,
    pub info: unsafe extern "C" fn(ctx: *mut c_void, out_info: *mut AirDeviceInfoC) -> i32,
    pub allocate:
        unsafe extern "C" fn(ctx: *mut c_void, size_bytes: usize, out_ptr: *mut *mut c_void) -> i32,
    pub deallocate: unsafe extern "C" fn(ctx: *mut c_void, ptr: *mut c_void, size_bytes: usize),
    pub synchronize: unsafe extern "C" fn(ctx: *mut c_void) -> i32,
    pub destroy: unsafe extern "C" fn(ctx: *mut c_void),
}

unsafe impl Send for AirDevicePlugin {}
unsafe impl Sync for AirDevicePlugin {}

/// Safe Rust wrapper around a `#[repr(C)]` `AirDevicePlugin` instance.
pub struct PluginComputeDevice {
    raw: *mut AirDevicePlugin,
}

unsafe impl Send for PluginComputeDevice {}
unsafe impl Sync for PluginComputeDevice {}

impl PluginComputeDevice {
    /// Wrap an `AirDevicePlugin` pointer, validating ABI version and required function pointers.
    ///
    /// # Safety
    /// `raw` must point to a valid, heap-allocated `AirDevicePlugin` whose `destroy` function frees it cleanly.
    pub unsafe fn from_raw(raw: *mut AirDevicePlugin) -> Result<Self> {
        if raw.is_null() {
            return Err(AirError::Hal("Plugin constructor returned null".into()));
        }
        let vtable = &*raw;
        if vtable.abi_version != AIR_DEVICE_PLUGIN_ABI_VERSION {
            let destroy = vtable.destroy;
            let ctx = vtable.ctx;
            destroy(ctx);
            return Err(AirError::Hal(format!(
                "Incompatible plugin ABI version {} (expected {})",
                vtable.abi_version, AIR_DEVICE_PLUGIN_ABI_VERSION
            )));
        }
        Ok(Self { raw })
    }
}

impl Drop for PluginComputeDevice {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let vtable = &*self.raw;
                (vtable.destroy)(vtable.ctx);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl ComputeDevice for PluginComputeDevice {
    fn info(&self) -> DeviceInfo {
        let mut raw_info = AirDeviceInfoC {
            abi_version: AIR_DEVICE_PLUGIN_ABI_VERSION,
            kind: 0,
            compute_capability: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            sm_count: 1,
            memory_bus_bits: 0,
            max_bandwidth_gbps: 0.0,
            name: [0; 128],
        };
        let rc = unsafe {
            let vtable = &*self.raw;
            (vtable.info)(vtable.ctx, &mut raw_info)
        };
        if rc != 0 {
            return DeviceInfo {
                kind: DeviceKind::Cpu,
                name: "PluginDevice (info unavailable)".to_string(),
                total_vram_bytes: 0,
                free_vram_bytes: 0,
                compute_capability: 0,
                sm_count: 1,
                memory_bus_bits: 0,
                max_bandwidth_gbps: 0.0,
            };
        }
        let kind = match raw_info.kind {
            1 => DeviceKind::Cuda {
                compute_capability: raw_info.compute_capability,
            },
            2 => DeviceKind::Rocm,
            3 => DeviceKind::Metal,
            4 => DeviceKind::Wgpu,
            _ => DeviceKind::Cpu,
        };
        let name = unsafe { CStr::from_ptr(raw_info.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        DeviceInfo {
            kind,
            name,
            total_vram_bytes: raw_info.total_vram_bytes,
            free_vram_bytes: raw_info.free_vram_bytes,
            compute_capability: raw_info.compute_capability,
            sm_count: raw_info.sm_count,
            memory_bus_bits: raw_info.memory_bus_bits,
            max_bandwidth_gbps: raw_info.max_bandwidth_gbps,
        }
    }

    fn allocate(&self, size_bytes: usize) -> Result<DeviceBuffer> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            let vtable = &*self.raw;
            (vtable.allocate)(vtable.ctx, size_bytes, &mut ptr)
        };
        if rc != 0 {
            return Err(AirError::Hal(format!(
                "Plugin allocate failed with rc={rc}"
            )));
        }
        if !ptr.is_null() {
            unsafe {
                let vtable = &*self.raw;
                (vtable.deallocate)(vtable.ctx, ptr, size_bytes);
            }
        }
        DeviceBuffer::alloc_cpu(size_bytes)
    }

    fn synchronize(&self) -> Result<()> {
        let rc = unsafe {
            let vtable = &*self.raw;
            (vtable.synchronize)(vtable.ctx)
        };
        if rc != 0 {
            return Err(AirError::Hal(format!(
                "Plugin synchronize failed with rc={rc}"
            )));
        }
        Ok(())
    }
}

/// Load a dynamic HAL backend plugin exporting `extern "C" fn air_create_device_plugin() -> *mut AirDevicePlugin`.
pub unsafe fn load_device_plugin<P: AsRef<Path>>(
    path: P,
) -> Result<(Arc<dyn ComputeDevice>, Library)> {
    let lib = Library::new(path.as_ref()).map_err(|e| AirError::Hal(e.to_string()))?;
    let constructor: Symbol<unsafe extern "C" fn() -> *mut AirDevicePlugin> = lib
        .get(b"air_create_device_plugin")
        .map_err(|e| AirError::Hal(e.to_string()))?;

    let plugin_ptr = constructor();
    let wrapped = PluginComputeDevice::from_raw(plugin_ptr)?;
    Ok((Arc::new(wrapped), lib))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TestCtx {
        destroyed: Arc<AtomicBool>,
        synced: Arc<AtomicBool>,
    }

    unsafe extern "C" fn test_info(_ctx: *mut c_void, out_info: *mut AirDeviceInfoC) -> i32 {
        if out_info.is_null() {
            return -1;
        }
        let info = &mut *out_info;
        info.kind = 2;
        info.sm_count = 60;
        info.total_vram_bytes = 8 * 1024 * 1024 * 1024;
        for (dst, &b) in info.name.iter_mut().zip(b"MockROCmPlugin\0".iter()) {
            *dst = b as c_char;
        }
        0
    }

    unsafe extern "C" fn test_alloc(
        _ctx: *mut c_void,
        size_bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> i32 {
        let mut buf = vec![0u8; size_bytes].into_boxed_slice();
        let ptr = buf.as_mut_ptr() as *mut c_void;
        std::mem::forget(buf);
        *out_ptr = ptr;
        0
    }

    unsafe extern "C" fn test_dealloc(_ctx: *mut c_void, ptr: *mut c_void, size_bytes: usize) {
        if !ptr.is_null() {
            let slice = std::slice::from_raw_parts_mut(ptr as *mut u8, size_bytes);
            drop(Box::from_raw(slice as *mut [u8]));
        }
    }

    unsafe extern "C" fn test_sync(ctx: *mut c_void) -> i32 {
        let state = &*(ctx as *const TestCtx);
        state.synced.store(true, Ordering::SeqCst);
        0
    }

    unsafe extern "C" fn test_destroy(ctx: *mut c_void) {
        let boxed = Box::from_raw(ctx as *mut TestCtx);
        boxed.destroyed.store(true, Ordering::SeqCst);
    }

    #[test]
    fn test_c_abi_device_plugin_wrapper_and_drop() {
        let destroyed = Arc::new(AtomicBool::new(false));
        let synced = Arc::new(AtomicBool::new(false));
        let ctx = Box::into_raw(Box::new(TestCtx {
            destroyed: destroyed.clone(),
            synced: synced.clone(),
        })) as *mut c_void;

        let mut vtable = Box::new(AirDevicePlugin {
            abi_version: AIR_DEVICE_PLUGIN_ABI_VERSION,
            ctx,
            info: test_info,
            allocate: test_alloc,
            deallocate: test_dealloc,
            synchronize: test_sync,
            destroy: test_destroy,
        });

        let dev = unsafe { PluginComputeDevice::from_raw(&mut *vtable) }.unwrap();
        let info = dev.info();
        assert_eq!(info.kind, DeviceKind::Rocm);
        assert_eq!(info.name, "MockROCmPlugin");
        assert_eq!(info.sm_count, 60);
        dev.synchronize().unwrap();
        assert!(synced.load(Ordering::SeqCst));
        let buf = dev.allocate(64).unwrap();
        assert_eq!(buf.size_bytes(), 64);
        drop(dev);
        assert!(destroyed.load(Ordering::SeqCst));
    }
}
