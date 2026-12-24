use air_core::error::{AirError, Result};
use libloading::Library;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_void};

pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
pub type FnHipSetDevice = unsafe extern "C" fn(c_int) -> c_int;
pub type FnHipDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
pub type FnHipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
pub type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
pub type FnHipFree = unsafe extern "C" fn(*mut c_void) -> c_int;
pub type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
pub type FnHipDeviceSynchronize = unsafe extern "C" fn() -> c_int;
pub type FnHipModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
pub type FnHipModuleUnload = unsafe extern "C" fn(*mut c_void) -> c_int;
pub type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
pub type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    f: *mut c_void,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: *mut c_void,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> c_int;

pub struct RocmFfi {
    _lib: Library,
    hip_get_device_count: FnHipGetDeviceCount,
    hip_set_device: FnHipSetDevice,
    hip_device_get_name: FnHipDeviceGetName,
    hip_mem_get_info: FnHipMemGetInfo,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_memcpy: FnHipMemcpy,
    hip_device_synchronize: FnHipDeviceSynchronize,
    hip_module_load_data: FnHipModuleLoadData,
    hip_module_unload: FnHipModuleUnload,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_module_launch_kernel: FnHipModuleLaunchKernel,
}

unsafe impl Send for RocmFfi {}
unsafe impl Sync for RocmFfi {}

fn check_hip(err: c_int, op: &str) -> Result<()> {
    if err == 0 {
        Ok(())
    } else {
        Err(AirError::Hal(format!("{op} failed with hipError_t({err})")))
    }
}

impl RocmFfi {
    pub fn load() -> Result<Self> {
        unsafe {
            let candidates: &[&str] = if cfg!(target_os = "windows") {
                &["amdhip64_6.dll", "amdhip64.dll"]
            } else {
                &["libamdhip64.so", "libamdhip64.so.6"]
            };
            let mut last_err = String::new();
            let mut loaded = None;
            for name in candidates {
                match Library::new(name) {
                    Ok(lib) => {
                        loaded = Some(lib);
                        break;
                    }
                    Err(e) => last_err = format!("{name}: {e}"),
                }
            }
            let lib =
                loaded.ok_or_else(|| AirError::Hal(format!("ROCm load failed: {last_err}")))?;

            let hip_get_device_count = *lib
                .get(b"hipGetDeviceCount\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_set_device = *lib
                .get(b"hipSetDevice\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_device_get_name = *lib
                .get(b"hipDeviceGetName\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_mem_get_info = *lib
                .get(b"hipMemGetInfo\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_malloc = *lib
                .get(b"hipMalloc\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_free = *lib
                .get(b"hipFree\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_memcpy = *lib
                .get(b"hipMemcpy\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_device_synchronize = *lib
                .get(b"hipDeviceSynchronize\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_module_load_data = *lib
                .get(b"hipModuleLoadData\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_module_unload = *lib
                .get(b"hipModuleUnload\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_module_get_function = *lib
                .get(b"hipModuleGetFunction\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let hip_module_launch_kernel = *lib
                .get(b"hipModuleLaunchKernel\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;

            Ok(Self {
                _lib: lib,
                hip_get_device_count,
                hip_set_device,
                hip_device_get_name,
                hip_mem_get_info,
                hip_malloc,
                hip_free,
                hip_memcpy,
                hip_device_synchronize,
                hip_module_load_data,
                hip_module_unload,
                hip_module_get_function,
                hip_module_launch_kernel,
            })
        }
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut count: c_int = 0;
        check_hip(
            unsafe { (self.hip_get_device_count)(&mut count) },
            "hipGetDeviceCount",
        )?;
        Ok(count)
    }

    pub fn set_device(&self, ordinal: i32) -> Result<()> {
        check_hip(unsafe { (self.hip_set_device)(ordinal) }, "hipSetDevice")
    }

    pub fn device_name(&self, ordinal: i32) -> Result<String> {
        let mut buf = [0 as c_char; 256];
        check_hip(
            unsafe { (self.hip_device_get_name)(buf.as_mut_ptr(), 256, ordinal) },
            "hipDeviceGetName",
        )?;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        check_hip(
            unsafe { (self.hip_mem_get_info)(&mut free, &mut total) },
            "hipMemGetInfo",
        )?;
        Ok((free, total))
    }

    pub fn malloc(&self, size: usize) -> Result<*mut c_void> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check_hip(unsafe { (self.hip_malloc)(&mut ptr, size) }, "hipMalloc")?;
        Ok(ptr)
    }

    /// # Safety
    /// `ptr` must have been allocated by `hipMalloc`.
    pub unsafe fn free(&self, ptr: *mut c_void) -> Result<()> {
        if ptr.is_null() {
            return Ok(());
        }
        check_hip((self.hip_free)(ptr), "hipFree")
    }

    /// # Safety
    /// Caller must ensure valid pointers and `size_bytes`.
    pub unsafe fn memcpy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: c_int,
    ) -> Result<()> {
        check_hip((self.hip_memcpy)(dst, src, size_bytes, kind), "hipMemcpy")
    }

    pub fn synchronize(&self) -> Result<()> {
        check_hip(
            unsafe { (self.hip_device_synchronize)() },
            "hipDeviceSynchronize",
        )
    }

    pub fn module_load_data(&self, image: &[u8]) -> Result<*mut c_void> {
        let mut module: *mut c_void = std::ptr::null_mut();
        check_hip(
            unsafe { (self.hip_module_load_data)(&mut module, image.as_ptr() as *const c_void) },
            "hipModuleLoadData",
        )?;
        Ok(module)
    }

    /// # Safety
    /// `module` must be a valid loaded HIP module handle.
    pub unsafe fn module_unload(&self, module: *mut c_void) -> Result<()> {
        if module.is_null() {
            return Ok(());
        }
        check_hip((self.hip_module_unload)(module), "hipModuleUnload")
    }

    /// # Safety
    /// `module` must be valid.
    pub unsafe fn module_get_function(
        &self,
        module: *mut c_void,
        name: &CStr,
    ) -> Result<*mut c_void> {
        let mut func: *mut c_void = std::ptr::null_mut();
        check_hip(
            (self.hip_module_get_function)(&mut func, module, name.as_ptr()),
            "hipModuleGetFunction",
        )?;
        Ok(func)
    }

    /// # Safety
    /// Caller must ensure `func`, `stream`, and `params` match kernel signature.
    pub unsafe fn module_launch_kernel(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        check_hip(
            (self.hip_module_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        )
    }
}
