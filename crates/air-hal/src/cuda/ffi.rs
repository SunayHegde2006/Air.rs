#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::cuda::kernel_loader::CudaKernelLoader;
use air_core::error::{AirError, Result};
use libloading::Library;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::sync::OnceLock;

pub type CudaError = c_int;
pub type CuResult = c_int;
pub type CudaStreamT = *mut c_void;
pub type CudaEventT = *mut c_void;
pub type CudaGraphT = *mut c_void;
pub type CudaGraphExecT = *mut c_void;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;

pub const CUDA_SUCCESS: c_int = 0;

pub const CUDA_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_MEMCPY_DEFAULT: c_int = 4;

pub const CUDA_STREAM_DEFAULT: u32 = 0x00;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;

pub const CUDA_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CUDA_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CUDA_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CUDA_ACCESS_PROPERTY_PERSISTING: c_int = 2;

pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;

pub const CU_JIT_MAX_REGISTERS: c_int = 0;
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
pub const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;
pub const CU_JIT_TARGET_FROM_CUCONTEXT: c_int = 8;
pub const CU_JIT_FALLBACK_STRATEGY: c_int = 10;
pub const CU_PREFER_PTX: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union CudaStreamAttrValue {
    pub pad: [u8; 64],
    pub access_policy_window: CudaAccessPolicyWindow,
}

#[derive(Debug, Clone)]
pub struct CudaDeviceProps {
    pub device_id: i32,
    pub name: String,
    pub sm_count: i32,
    pub compute_capability: (i32, i32),
    pub total_vram_bytes: usize,
    pub l2_cache_bytes: i32,
    pub shared_mem_per_sm: i32,
    pub max_threads_per_sm: i32,
    pub core_clock_khz: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
}

type FnCudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> CudaError;
type FnCudaFree = unsafe extern "C" fn(*mut c_void) -> CudaError;
type FnCudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> CudaError;
type FnCudaMemset = unsafe extern "C" fn(*mut c_void, c_int, usize) -> CudaError;
type FnCudaMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, CudaStreamT) -> CudaError;
type FnCudaDeviceSynchronize = unsafe extern "C" fn() -> CudaError;
type FnCudaSetDevice = unsafe extern "C" fn(c_int) -> CudaError;
type FnCudaGetErrorString = unsafe extern "C" fn(CudaError) -> *const c_char;
type FnCudaStreamCreateWithFlags = unsafe extern "C" fn(*mut CudaStreamT, c_uint) -> CudaError;
type FnCudaStreamDestroy = unsafe extern "C" fn(CudaStreamT) -> CudaError;
type FnCudaStreamSynchronize = unsafe extern "C" fn(CudaStreamT) -> CudaError;
type FnCudaStreamSetAttribute =
    unsafe extern "C" fn(CudaStreamT, c_int, *const CudaStreamAttrValue) -> CudaError;
type FnCudaEventCreate = unsafe extern "C" fn(*mut CudaEventT) -> CudaError;
type FnCudaEventDestroy = unsafe extern "C" fn(CudaEventT) -> CudaError;
type FnCudaEventRecord = unsafe extern "C" fn(CudaEventT, CudaStreamT) -> CudaError;
type FnCudaEventSynchronize = unsafe extern "C" fn(CudaEventT) -> CudaError;
type FnCudaEventElapsedTime = unsafe extern "C" fn(*mut f32, CudaEventT, CudaEventT) -> CudaError;
type FnCudaStreamBeginCapture = unsafe extern "C" fn(CudaStreamT, c_int) -> CudaError;
type FnCudaStreamEndCapture = unsafe extern "C" fn(CudaStreamT, *mut CudaGraphT) -> CudaError;
type FnCudaGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CudaGraphExecT, CudaGraphT, c_ulonglong) -> CudaError;
type FnCudaGraphLaunch = unsafe extern "C" fn(CudaGraphExecT, CudaStreamT) -> CudaError;
type FnCudaGraphExecDestroy = unsafe extern "C" fn(CudaGraphExecT) -> CudaError;
type FnCudaGraphDestroy = unsafe extern "C" fn(CudaGraphT) -> CudaError;

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuGetErrorString = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;

pub struct CudaApi {
    _driver_lib: Library,
    _runtime_lib: Library,
    // Runtime API
    pub cuda_malloc: FnCudaMalloc,
    pub cuda_free: FnCudaFree,
    pub cuda_memcpy: FnCudaMemcpy,
    pub cuda_memset: FnCudaMemset,
    pub cuda_memset_async: FnCudaMemsetAsync,
    pub cuda_device_synchronize: FnCudaDeviceSynchronize,
    pub cuda_set_device: FnCudaSetDevice,
    pub cuda_get_error_string: FnCudaGetErrorString,
    pub cuda_stream_create_with_flags: FnCudaStreamCreateWithFlags,
    pub cuda_stream_destroy: FnCudaStreamDestroy,
    pub cuda_stream_synchronize: FnCudaStreamSynchronize,
    pub cuda_stream_set_attribute: FnCudaStreamSetAttribute,
    pub cuda_event_create: FnCudaEventCreate,
    pub cuda_event_destroy: FnCudaEventDestroy,
    pub cuda_event_record: FnCudaEventRecord,
    pub cuda_event_synchronize: FnCudaEventSynchronize,
    pub cuda_event_elapsed_time: FnCudaEventElapsedTime,
    pub cuda_stream_begin_capture: FnCudaStreamBeginCapture,
    pub cuda_stream_end_capture: FnCudaStreamEndCapture,
    pub cuda_graph_instantiate_with_flags: FnCudaGraphInstantiateWithFlags,
    pub cuda_graph_launch: FnCudaGraphLaunch,
    pub cuda_graph_exec_destroy: FnCudaGraphExecDestroy,
    pub cuda_graph_destroy: FnCudaGraphDestroy,
    // Driver API
    pub cu_init: FnCuInit,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_total_mem: FnCuDeviceTotalMem,
    pub cu_ctx_create: FnCuCtxCreate,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_ctx_get_current: FnCuCtxGetCurrent,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
    pub cu_module_load_data_ex: FnCuModuleLoadDataEx,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_get_error_string: FnCuGetErrorString,
}

static CUDA_API: OnceLock<std::result::Result<CudaApi, String>> = OnceLock::new();

fn open_first(candidates: &[&str], kind: &str) -> std::result::Result<Library, String> {
    let mut errs = Vec::new();
    for name in candidates {
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => errs.push(format!("{name}: {e}")),
        }
    }
    Err(format!("Failed to load {kind} ({})", errs.join("; ")))
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> std::result::Result<T, String> {
    lib.get::<T>(name)
        .map(|s| *s)
        .map_err(|e| format!("Missing symbol {}: {e}", String::from_utf8_lossy(name)))
}

impl CudaApi {
    fn init() -> std::result::Result<Self, String> {
        let driver_candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so"]
        };
        let runtime_candidates: &[&str] = if cfg!(target_os = "windows") {
            &["cudart64_12.dll", "cudart64_110.dll", "cudart.dll"]
        } else {
            &[
                "libcudart.so.12",
                "libcudart.so",
                "/usr/local/cuda/lib64/libcudart.so",
            ]
        };

        let driver_lib = open_first(driver_candidates, "CUDA driver")?;
        let runtime_lib = open_first(runtime_candidates, "CUDA runtime")?;

        unsafe {
            let api = Self {
                cuda_malloc: load_sym(&runtime_lib, b"cudaMalloc\0")?,
                cuda_free: load_sym(&runtime_lib, b"cudaFree\0")?,
                cuda_memcpy: load_sym(&runtime_lib, b"cudaMemcpy\0")?,
                cuda_memset: load_sym(&runtime_lib, b"cudaMemset\0")?,
                cuda_memset_async: load_sym(&runtime_lib, b"cudaMemsetAsync\0")?,
                cuda_device_synchronize: load_sym(&runtime_lib, b"cudaDeviceSynchronize\0")?,
                cuda_set_device: load_sym(&runtime_lib, b"cudaSetDevice\0")?,
                cuda_get_error_string: load_sym(&runtime_lib, b"cudaGetErrorString\0")?,
                cuda_stream_create_with_flags: load_sym(
                    &runtime_lib,
                    b"cudaStreamCreateWithFlags\0",
                )?,
                cuda_stream_destroy: load_sym(&runtime_lib, b"cudaStreamDestroy\0")?,
                cuda_stream_synchronize: load_sym(&runtime_lib, b"cudaStreamSynchronize\0")?,
                cuda_stream_set_attribute: load_sym(&runtime_lib, b"cudaStreamSetAttribute\0")?,
                cuda_event_create: load_sym(&runtime_lib, b"cudaEventCreate\0")?,
                cuda_event_destroy: load_sym(&runtime_lib, b"cudaEventDestroy\0")?,
                cuda_event_record: load_sym(&runtime_lib, b"cudaEventRecord\0")?,
                cuda_event_synchronize: load_sym(&runtime_lib, b"cudaEventSynchronize\0")?,
                cuda_event_elapsed_time: load_sym(&runtime_lib, b"cudaEventElapsedTime\0")?,
                cuda_stream_begin_capture: load_sym(&runtime_lib, b"cudaStreamBeginCapture\0")?,
                cuda_stream_end_capture: load_sym(&runtime_lib, b"cudaStreamEndCapture\0")?,
                cuda_graph_instantiate_with_flags: load_sym(
                    &runtime_lib,
                    b"cudaGraphInstantiateWithFlags\0",
                )
                .or_else(|_| load_sym(&runtime_lib, b"cudaGraphInstantiate\0"))?,
                cuda_graph_launch: load_sym(&runtime_lib, b"cudaGraphLaunch\0")?,
                cuda_graph_exec_destroy: load_sym(&runtime_lib, b"cudaGraphExecDestroy\0")?,
                cuda_graph_destroy: load_sym(&runtime_lib, b"cudaGraphDestroy\0")?,

                cu_init: load_sym(&driver_lib, b"cuInit\0")?,
                cu_device_get: load_sym(&driver_lib, b"cuDeviceGet\0")?,
                cu_device_get_name: load_sym(&driver_lib, b"cuDeviceGetName\0")?,
                cu_device_get_attribute: load_sym(&driver_lib, b"cuDeviceGetAttribute\0")?,
                cu_device_total_mem: load_sym(&driver_lib, b"cuDeviceTotalMem_v2\0")
                    .or_else(|_| load_sym(&driver_lib, b"cuDeviceTotalMem\0"))?,
                cu_ctx_create: load_sym(&driver_lib, b"cuCtxCreate_v2\0")
                    .or_else(|_| load_sym(&driver_lib, b"cuCtxCreate\0"))?,
                cu_device_primary_ctx_retain: load_sym(&driver_lib, b"cuDevicePrimaryCtxRetain\0")?,
                cu_ctx_set_current: load_sym(&driver_lib, b"cuCtxSetCurrent\0")?,
                cu_ctx_get_current: load_sym(&driver_lib, b"cuCtxGetCurrent\0")?,
                cu_ctx_synchronize: load_sym(&driver_lib, b"cuCtxSynchronize\0")?,
                cu_module_load_data_ex: load_sym(&driver_lib, b"cuModuleLoadDataEx\0")?,
                cu_module_get_function: load_sym(&driver_lib, b"cuModuleGetFunction\0")?,
                cu_launch_kernel: load_sym(&driver_lib, b"cuLaunchKernel\0")?,
                cu_module_unload: load_sym(&driver_lib, b"cuModuleUnload\0")?,
                cu_get_error_string: load_sym(&driver_lib, b"cuGetErrorString\0")?,

                _driver_lib: driver_lib,
                _runtime_lib: runtime_lib,
            };

            let rc = (api.cu_init)(0);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuInit(0) failed with code {rc}"));
            }
            Ok(api)
        }
    }

    pub fn get() -> Result<&'static CudaApi> {
        match CUDA_API.get_or_init(Self::init) {
            Ok(api) => Ok(api),
            Err(msg) => Err(AirError::Hal(msg.clone())),
        }
    }

    fn check_rt(&self, err: CudaError, op: &str) -> Result<()> {
        if err == CUDA_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.cuda_get_error_string)(err);
            if ptr.is_null() {
                "unknown CUDA runtime error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(AirError::Hal(format!("{op} failed (err={err}): {msg}")))
    }

    fn check_cu(&self, err: CuResult, op: &str) -> Result<()> {
        if err == CUDA_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let mut ptr: *const c_char = std::ptr::null();
            let _ = (self.cu_get_error_string)(err, &mut ptr);
            if ptr.is_null() {
                "unknown CUDA driver error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(AirError::Hal(format!("{op} failed (cu={err}): {msg}")))
    }
}

pub struct CudaFfi {
    api: &'static CudaApi,
}

impl CudaFfi {
    pub fn load() -> Result<Self> {
        Ok(Self {
            api: CudaApi::get()?,
        })
    }

    pub fn api(&self) -> &'static CudaApi {
        self.api
    }
}

pub fn ensure_primary_context(device_id: i32) -> Result<CuContext> {
    let api = CudaApi::get()?;
    unsafe {
        let mut cur: CuContext = std::ptr::null_mut();
        api.check_cu((api.cu_ctx_get_current)(&mut cur), "cuCtxGetCurrent")?;
        if !cur.is_null() {
            return Ok(cur);
        }
        let mut dev: CuDevice = 0;
        api.check_cu((api.cu_device_get)(&mut dev, device_id), "cuDeviceGet")?;
        let mut ctx: CuContext = std::ptr::null_mut();
        api.check_cu(
            (api.cu_device_primary_ctx_retain)(&mut ctx, dev),
            "cuDevicePrimaryCtxRetain",
        )?;
        api.check_cu((api.cu_ctx_set_current)(ctx), "cuCtxSetCurrent")?;
        Ok(ctx)
    }
}

pub fn cuda_set_device(device_id: i32) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_set_device)(device_id), "cudaSetDevice") }
}

pub fn device_query(device_id: i32) -> Result<CudaDeviceProps> {
    let api = CudaApi::get()?;
    unsafe {
        let mut dev: CuDevice = 0;
        api.check_cu((api.cu_device_get)(&mut dev, device_id), "cuDeviceGet")?;

        let mut name_buf = [0u8; 256];
        api.check_cu(
            (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 256, dev),
            "cuDeviceGetName",
        )?;
        let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .into_owned();

        let attr = |attrib: c_int, label: &str| -> Result<i32> {
            let mut val: c_int = 0;
            api.check_cu((api.cu_device_get_attribute)(&mut val, attrib, dev), label)?;
            Ok(val)
        };

        let mut total_vram_bytes: usize = 0;
        api.check_cu(
            (api.cu_device_total_mem)(&mut total_vram_bytes, dev),
            "cuDeviceTotalMem",
        )?;

        Ok(CudaDeviceProps {
            device_id,
            name,
            sm_count: attr(
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT",
            )?,
            compute_capability: (
                attr(
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR",
                )?,
                attr(
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR",
                )?,
            ),
            total_vram_bytes,
            l2_cache_bytes: attr(
                CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                "CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE",
            )?,
            shared_mem_per_sm: attr(
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
            )?,
            max_threads_per_sm: attr(
                CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                "CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR",
            )?,
            core_clock_khz: attr(
                CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
                "CU_DEVICE_ATTRIBUTE_CLOCK_RATE",
            )?,
            memory_clock_khz: attr(
                CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
                "CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE",
            )?,
            memory_bus_width_bits: attr(
                CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
                "CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH",
            )?,
        })
    }
}

pub fn cuda_malloc(bytes: usize) -> Result<*mut c_void> {
    if bytes == 0 {
        return Err(AirError::Hal("cudaMalloc called with 0 bytes".into()));
    }
    let api = CudaApi::get()?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        api.check_rt((api.cuda_malloc)(&mut ptr, bytes), "cudaMalloc")?;
    }
    if ptr.is_null() {
        return Err(AirError::Hal("cudaMalloc returned null pointer".into()));
    }
    Ok(ptr)
}

pub fn cuda_free(ptr: *mut c_void) -> Result<()> {
    if ptr.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_free)(ptr), "cudaFree") }
}

pub fn cuda_memcpy_htod(dst_dev: *mut c_void, src_host: *const c_void, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_memcpy)(dst_dev, src_host, bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
            "cudaMemcpy(HtoD)",
        )
    }
}

pub fn cuda_memcpy_dtoh(dst_host: *mut c_void, src_dev: *const c_void, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_memcpy)(dst_host, src_dev, bytes, CUDA_MEMCPY_DEVICE_TO_HOST),
            "cudaMemcpy(DtoH)",
        )
    }
}

pub fn cuda_memcpy_dtod(dst_dev: *mut c_void, src_dev: *const c_void, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_memcpy)(dst_dev, src_dev, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE),
            "cudaMemcpy(DtoD)",
        )
    }
}

pub fn cuda_memset(dst_dev: *mut c_void, value: i32, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_memset)(dst_dev, value, bytes), "cudaMemset") }
}

pub fn cuda_memset_async(
    dst_dev: *mut c_void,
    value: i32,
    bytes: usize,
    stream: CudaStreamT,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_memset_async)(dst_dev, value, bytes, stream),
            "cudaMemsetAsync",
        )
    }
}

pub fn cuda_device_synchronize() -> Result<()> {
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_device_synchronize)(), "cudaDeviceSynchronize") }
}

pub fn cuda_stream_create(flags: u32) -> Result<CudaStreamT> {
    let api = CudaApi::get()?;
    let mut stream: CudaStreamT = std::ptr::null_mut();
    unsafe {
        api.check_rt(
            (api.cuda_stream_create_with_flags)(&mut stream, flags),
            "cudaStreamCreateWithFlags",
        )?;
    }
    Ok(stream)
}

pub fn cuda_stream_destroy(stream: CudaStreamT) -> Result<()> {
    if stream.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_stream_destroy)(stream), "cudaStreamDestroy") }
}

pub fn cuda_stream_synchronize(stream: CudaStreamT) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_stream_synchronize)(stream),
            "cudaStreamSynchronize",
        )
    }
}

pub fn cuda_stream_set_l2_persistence(
    stream: CudaStreamT,
    ptr: *const c_void,
    bytes: usize,
) -> Result<()> {
    if ptr.is_null() || bytes == 0 {
        return Ok(());
    }
    let api = CudaApi::get()?;
    let mut val = CudaStreamAttrValue { pad: [0u8; 64] };
    val.access_policy_window = CudaAccessPolicyWindow {
        base_ptr: ptr as *mut c_void,
        num_bytes: bytes,
        hit_ratio: 1.0,
        hit_prop: CUDA_ACCESS_PROPERTY_PERSISTING,
        miss_prop: CUDA_ACCESS_PROPERTY_STREAMING,
    };
    unsafe {
        api.check_rt(
            (api.cuda_stream_set_attribute)(
                stream,
                CUDA_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &val,
            ),
            "cudaStreamSetAttribute(AccessPolicyWindow)",
        )
    }
}

pub fn cuda_event_create() -> Result<CudaEventT> {
    let api = CudaApi::get()?;
    let mut event: CudaEventT = std::ptr::null_mut();
    unsafe { api.check_rt((api.cuda_event_create)(&mut event), "cudaEventCreate")? };
    Ok(event)
}

pub fn cuda_event_destroy(event: CudaEventT) -> Result<()> {
    if event.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_event_destroy)(event), "cudaEventDestroy") }
}

pub fn cuda_event_record(event: CudaEventT, stream: CudaStreamT) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_event_record)(event, stream), "cudaEventRecord") }
}

pub fn cuda_event_synchronize(event: CudaEventT) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_event_synchronize)(event), "cudaEventSynchronize") }
}

pub fn cuda_event_elapsed_ms(start: CudaEventT, end: CudaEventT) -> Result<f32> {
    let api = CudaApi::get()?;
    let mut ms: f32 = 0.0;
    unsafe {
        api.check_rt(
            (api.cuda_event_elapsed_time)(&mut ms, start, end),
            "cudaEventElapsedTime",
        )?;
    }
    Ok(ms)
}

pub struct CudaEvent {
    raw: CudaEventT,
}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        Ok(Self {
            raw: cuda_event_create()?,
        })
    }

    pub fn raw(&self) -> CudaEventT {
        self.raw
    }

    pub fn record(&self, stream: CudaStreamT) -> Result<()> {
        cuda_event_record(self.raw, stream)
    }

    pub fn synchronize(&self) -> Result<()> {
        cuda_event_synchronize(self.raw)
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32> {
        cuda_event_elapsed_ms(start.raw, self.raw)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = cuda_event_destroy(self.raw);
        self.raw = std::ptr::null_mut();
    }
}

pub fn cuda_stream_begin_capture(stream: CudaStreamT, mode: c_int) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_stream_begin_capture)(stream, mode),
            "cudaStreamBeginCapture",
        )
    }
}

pub fn cuda_stream_end_capture(stream: CudaStreamT) -> Result<CudaGraphT> {
    let api = CudaApi::get()?;
    let mut graph: CudaGraphT = std::ptr::null_mut();
    unsafe {
        api.check_rt(
            (api.cuda_stream_end_capture)(stream, &mut graph),
            "cudaStreamEndCapture",
        )?;
    }
    Ok(graph)
}

pub fn cuda_graph_instantiate(graph: CudaGraphT) -> Result<CudaGraphExecT> {
    let api = CudaApi::get()?;
    let mut exec: CudaGraphExecT = std::ptr::null_mut();
    unsafe {
        api.check_rt(
            (api.cuda_graph_instantiate_with_flags)(&mut exec, graph, 0),
            "cudaGraphInstantiateWithFlags",
        )?;
    }
    Ok(exec)
}

pub fn cuda_graph_launch(graph_exec: CudaGraphExecT, stream: CudaStreamT) -> Result<()> {
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_graph_launch)(graph_exec, stream),
            "cudaGraphLaunch",
        )
    }
}

pub fn cuda_graph_exec_destroy(graph_exec: CudaGraphExecT) -> Result<()> {
    if graph_exec.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe {
        api.check_rt(
            (api.cuda_graph_exec_destroy)(graph_exec),
            "cudaGraphExecDestroy",
        )
    }
}

pub fn cuda_graph_destroy(graph: CudaGraphT) -> Result<()> {
    if graph.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_rt((api.cuda_graph_destroy)(graph), "cudaGraphDestroy") }
}

pub fn cu_module_load_ptx(ptx_bytes: &[u8]) -> Result<CuModule> {
    let api = CudaApi::get()?;
    let _ = ensure_primary_context(0)?;

    let mut owned;
    let image_ptr = if ptx_bytes.ends_with(&[0]) {
        ptx_bytes.as_ptr() as *const c_void
    } else {
        owned = Vec::with_capacity(ptx_bytes.len() + 1);
        owned.extend_from_slice(ptx_bytes);
        owned.push(0);
        owned.as_ptr() as *const c_void
    };

    let mut error_log = vec![0u8; 8192];
    let mut info_log = vec![0u8; 4096];
    let error_size = error_log.len() as c_uint;
    let info_size = info_log.len() as c_uint;
    let opt_level: c_uint = 4;
    let fallback: c_int = CU_PREFER_PTX;

    let mut options = [
        CU_JIT_OPTIMIZATION_LEVEL,
        CU_JIT_TARGET_FROM_CUCONTEXT,
        CU_JIT_FALLBACK_STRATEGY,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    ];
    let mut values: [*mut c_void; 7] = [
        opt_level as usize as *mut c_void,
        std::ptr::null_mut(),
        fallback as usize as *mut c_void,
        error_log.as_mut_ptr() as *mut c_void,
        error_size as usize as *mut c_void,
        info_log.as_mut_ptr() as *mut c_void,
        info_size as usize as *mut c_void,
    ];

    let mut module: CuModule = std::ptr::null_mut();
    let rc = unsafe {
        (api.cu_module_load_data_ex)(
            &mut module,
            image_ptr,
            options.len() as c_uint,
            options.as_mut_ptr(),
            values.as_mut_ptr(),
        )
    };
    if rc != CUDA_SUCCESS {
        let log_str = CStr::from_bytes_until_nul(&error_log)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(AirError::Hal(format!(
            "cuModuleLoadDataEx failed (cu={rc}): {log_str}"
        )));
    }
    Ok(module)
}

pub fn cu_module_get_function(module: CuModule, name: &str) -> Result<CuFunction> {
    let api = CudaApi::get()?;
    let cname = CString::new(name)
        .map_err(|e| AirError::Hal(format!("Invalid kernel name {name}: {e}")))?;
    let mut func: CuFunction = std::ptr::null_mut();
    unsafe {
        api.check_cu(
            (api.cu_module_get_function)(&mut func, module, cname.as_ptr()),
            &format!("cuModuleGetFunction({name})"),
        )?;
    }
    Ok(func)
}

pub fn cu_launch_kernel(
    func: CuFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    stream: CuStream,
    params: &mut [*mut c_void],
) -> Result<()> {
    let api = CudaApi::get()?;
    let params_ptr = if params.is_empty() {
        std::ptr::null_mut()
    } else {
        params.as_mut_ptr()
    };
    unsafe {
        api.check_cu(
            (api.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params_ptr,
                std::ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }
}

pub fn cu_module_unload(module: CuModule) -> Result<()> {
    if module.is_null() {
        return Ok(());
    }
    let api = CudaApi::get()?;
    unsafe { api.check_cu((api.cu_module_unload)(module), "cuModuleUnload") }
}

pub fn launch_eagle2_draft(
    target_hidden: *const c_void,
    eagle_proj_w: *const c_void,
    eagle_lm_head: *const c_void,
    draft_tokens: *mut i32,
    draft_probs: *mut f32,
    hidden_dim: usize,
    vocab_size: usize,
    stream: *mut c_void,
) -> Result<()> {
    let loader = CudaKernelLoader::load_default()?;
    let func = loader.eagle2_draft.ok_or_else(|| {
        AirError::Hal("launch_eagle2_draft symbol unavailable in libair_kernels.so".into())
    })?;
    unsafe {
        func(
            target_hidden,
            eagle_proj_w,
            eagle_lm_head,
            draft_tokens,
            draft_probs,
            hidden_dim as i32,
            vocab_size as i32,
            stream,
        );
    }
    Ok(())
}

pub fn launch_tree_attention_verify(
    q_draft: *const c_void,
    k_cache: *const c_void,
    v_cache: *const c_void,
    k_draft: *const c_void,
    v_draft: *const c_void,
    o_verify: *mut c_void,
    seq_len: usize,
    head_dim: usize,
    stream: *mut c_void,
) -> Result<()> {
    let loader = CudaKernelLoader::load_default()?;
    let func = loader.tree_attention_verify.ok_or_else(|| {
        AirError::Hal("launch_tree_attention_verify symbol unavailable in libair_kernels.so".into())
    })?;
    unsafe {
        func(
            q_draft,
            k_cache,
            v_cache,
            k_draft,
            v_draft,
            o_verify,
            seq_len as i32,
            head_dim as i32,
            stream,
        );
    }
    Ok(())
}
