use air_core::error::{AirError, Result};
use libloading::Library;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_uint, c_void};

pub const METAL_KERNELS_SOURCE: &str =
    include_str!("../../../../kernels/src/metal/air_kernels.metal");

pub type FnMtlCreateSystemDefaultDevice = unsafe extern "C" fn() -> *mut c_void;
pub type FnObjcGetClass = unsafe extern "C" fn(*const c_char) -> *mut c_void;
pub type FnSelRegisterName = unsafe extern "C" fn(*const c_char) -> *mut c_void;

pub struct MetalFfi {
    _lib: Library,
    _objc_lib: Library,
    create_system_default_device: FnMtlCreateSystemDefaultDevice,
    objc_get_class: FnObjcGetClass,
    sel_register_name: FnSelRegisterName,
    objc_msg_send: *const c_void,
}

unsafe impl Send for MetalFfi {}
unsafe impl Sync for MetalFfi {}

impl MetalFfi {
    pub fn load() -> Result<Self> {
        unsafe {
            let lib = Library::new("/System/Library/Frameworks/Metal.framework/Metal")
                .map_err(|e| AirError::Hal(format!("Metal framework load failed: {e}")))?;
            let objc_lib = Library::new("/usr/lib/libobjc.A.dylib")
                .map_err(|e| AirError::Hal(format!("libobjc load failed: {e}")))?;

            let create_system_default_device: FnMtlCreateSystemDefaultDevice = *lib
                .get(b"MTLCreateSystemDefaultDevice\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let objc_get_class: FnObjcGetClass = *objc_lib
                .get(b"objc_getClass\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let sel_register_name: FnSelRegisterName = *objc_lib
                .get(b"sel_registerName\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;
            let objc_msg_send = *objc_lib
                .get::<*const c_void>(b"objc_msgSend\0")
                .map_err(|e| AirError::Hal(e.to_string()))?;

            Ok(Self {
                _lib: lib,
                _objc_lib: objc_lib,
                create_system_default_device,
                objc_get_class,
                sel_register_name,
                objc_msg_send,
            })
        }
    }

    pub fn system_default_device(&self) -> Result<*mut c_void> {
        let dev = unsafe { (self.create_system_default_device)() };
        if dev.is_null() {
            return Err(AirError::Hal(
                "MTLCreateSystemDefaultDevice returned null".into(),
            ));
        }
        Ok(dev)
    }

    pub fn sel(&self, name: &CStr) -> *mut c_void {
        unsafe { (self.sel_register_name)(name.as_ptr()) }
    }

    pub fn class(&self, name: &CStr) -> *mut c_void {
        unsafe { (self.objc_get_class)(name.as_ptr()) }
    }

    /// Queries UTF-8 device name (`[device name] -> UTF8String`).
    ///
    /// # Safety
    /// `device` must be a valid `id<MTLDevice>`.
    pub unsafe fn device_name(&self, device: *mut c_void) -> Result<String> {
        let sel_name = self.sel(c"name");
        let sel_utf8 = self.sel(c"UTF8String");
        let send_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(self.objc_msg_send);
        let ns_str = send_ptr(device, sel_name);
        if ns_str.is_null() {
            return Ok("Apple Metal GPU".to_string());
        }
        let send_cstr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
            std::mem::transmute(self.objc_msg_send);
        let cstr = send_cstr(ns_str, sel_utf8);
        if cstr.is_null() {
            return Ok("Apple Metal GPU".to_string());
        }
        Ok(CStr::from_ptr(cstr).to_string_lossy().into_owned())
    }

    /// Queries `[device recommendedMaxWorkingSetSize]`.
    ///
    /// # Safety
    /// `device` must be a valid `id<MTLDevice>`.
    pub unsafe fn recommended_working_set_bytes(&self, device: *mut c_void) -> usize {
        let sel = self.sel(c"recommendedMaxWorkingSetSize");
        let send_u64: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
            std::mem::transmute(self.objc_msg_send);
        send_u64(device, sel) as usize
    }

    /// Allocates an `MTLBuffer` via `[device newBufferWithLength:len options:0]`.
    ///
    /// # Safety
    /// `device` must be a valid `id<MTLDevice>`.
    pub unsafe fn new_buffer(&self, device: *mut c_void, length: usize) -> Result<*mut c_void> {
        let sel = self.sel(c"newBufferWithLength:options:");
        let send_buf: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, c_uint) -> *mut c_void =
            std::mem::transmute(self.objc_msg_send);
        let buf = send_buf(device, sel, length.max(1), 0);
        if buf.is_null() {
            return Err(AirError::Hal("Metal newBufferWithLength failed".into()));
        }
        Ok(buf)
    }

    /// Releases any Objective-C/Metal retained object via `[obj release]`.
    ///
    /// # Safety
    /// `obj` must be a valid retained Objective-C object pointer or null.
    pub unsafe fn release(&self, obj: *mut c_void) {
        if !obj.is_null() {
            let sel = self.sel(c"release");
            let send_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(self.objc_msg_send);
            send_void(obj, sel);
        }
    }

    /// Compiles `METAL_KERNELS_SOURCE` into an `id<MTLLibrary>` via `[device newLibraryWithSource:options:error:]`.
    ///
    /// # Safety
    /// `device` must be a valid `id<MTLDevice>`.
    pub unsafe fn compile_air_kernels_library(&self, device: *mut c_void) -> Result<*mut c_void> {
        let ns_string_cls = self.class(c"NSString");
        let sel_str = self.sel(c"stringWithUTF8String:");
        let src_c = std::ffi::CString::new(METAL_KERNELS_SOURCE)
            .map_err(|e| AirError::Hal(format!("Invalid Metal kernel source CString: {e}")))?;
        let send_str: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void =
            std::mem::transmute(self.objc_msg_send);
        let ns_src = send_str(ns_string_cls, sel_str, src_c.as_ptr());
        if ns_src.is_null() {
            return Err(AirError::Hal(
                "NSString creation failed for Metal kernels".into(),
            ));
        }
        let sel_new_lib = self.sel(c"newLibraryWithSource:options:error:");
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        let send_lib: unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut *mut c_void,
        ) -> *mut c_void = std::mem::transmute(self.objc_msg_send);
        let lib = send_lib(
            device,
            sel_new_lib,
            ns_src,
            std::ptr::null_mut(),
            &mut err_ptr,
        );
        if lib.is_null() {
            return Err(AirError::Hal(
                "Metal shader library compilation failed".into(),
            ));
        }
        let _: c_int = 0;
        Ok(lib)
    }
}
