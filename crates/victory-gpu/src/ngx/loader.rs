//! Dynamic `dlopen("libnvidia-ngx.so.1")` loader and Vulkan C ABI bindings (D3).
//!
//! Resolves `NVSDK_NGX_VULKAN_*` entry points at runtime via `libloading`
//! without linking any NVIDIA static or import library. Missing libraries or
//! missing symbols surface typed errors that map directly to honest UI reasons.

#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::path::Path;

pub const NGX_LIB_NAME: &str = "libnvidia-ngx.so.1";
pub const NGX_SDK_VERSION: c_uint = 0x0000_0015;
pub const NGX_RESULT_SUCCESS: c_int = 1;
pub const NGX_RESULT_FAIL: c_int = 0xBAD0_0000_u32 as c_int;
pub const NGX_FEATURE_SUPER_SAMPLING: c_int = 1;
pub const NGX_FEATURE_FRAME_GENERATION: c_int = 12;
pub const NGX_FEATURE_LATEWARP: c_int = 15;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxHandle {
    pub id: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxVersion {
    pub major: c_uint,
    pub minor: c_uint,
    pub patch: c_uint,
    pub reserved: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxProjectIdDescription {
    pub project_id: *const c_char,
    pub engine_type: c_int,
    pub engine_version: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union NgxAppIdValue {
    pub project_desc: NgxProjectIdDescription,
    pub application_id: c_ulonglong,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NgxApplicationIdentifier {
    pub identifier_type: c_int, // 0 = ApplicationId, 1 = ProjectId
    pub v: NgxAppIdValue,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxFeatureCommonInfo {
    pub path_list_info: NgxPathListInfo,
    pub internal_data: *mut c_void,
    pub logging_info: NgxLoggingInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxPathListInfo {
    pub path: *const *const u32, // wchar_t* on Linux (UTF-32)
    pub length: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxLoggingInfo {
    pub logging_callback: Option<unsafe extern "C" fn(*const c_char, c_int, c_int)>,
    pub minimum_logging_level: c_int,
    pub disable_other_logging_sinks: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxFeatureDiscoveryInfo {
    pub sdk_version: c_uint,
    pub feature_id: c_int,
    pub application_id: u64,
    pub feature_info: *const NgxFeatureCommonInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxFeatureRequirement {
    pub feature_supported: c_int,
    pub min_hw_architecture: c_uint,
    pub min_os_version: [c_char; 256],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxImageViewInfoVk {
    pub image_view: u64,
    pub image: u64,
    pub subresource_range: [u32; 5], // aspectMask, baseMipLevel, levelCount, baseArrayLayer, layerCount
    pub format: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgxResourceVk {
    pub image_view_info: NgxImageViewInfoVk,
    pub resource_type: c_int, // 0 = Image, 1 = Buffer
    pub read_write: bool,
}

#[repr(C)]
pub struct NgxParameter {
    pub vtable: *const NgxParameterVtbl,
}

/// Itanium/C++ vtable matching `NVSDK_NGX_Parameter` in `nvsdk_ngx_params.h`.
#[repr(C)]
pub struct NgxParameterVtbl {
    pub set_void_pointer: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    pub set_d3d12_resource: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    pub set_d3d11_resource: unsafe extern "C" fn(*mut NgxParameter, *const c_char, *mut c_void),
    pub set_i: unsafe extern "C" fn(*mut NgxParameter, *const c_char, c_int),
    pub set_ui: unsafe extern "C" fn(*mut NgxParameter, *const c_char, c_uint),
    pub set_d: unsafe extern "C" fn(*mut NgxParameter, *const c_char, f64),
    pub set_f: unsafe extern "C" fn(*mut NgxParameter, *const c_char, f32),
    pub set_ull: unsafe extern "C" fn(*mut NgxParameter, *const c_char, c_ulonglong),
    pub get_void_pointer:
        unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> c_int,
    pub get_d3d12_resource:
        unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> c_int,
    pub get_d3d11_resource:
        unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut *mut c_void) -> c_int,
    pub get_i: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut c_int) -> c_int,
    pub get_ui: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut c_uint) -> c_int,
    pub get_d: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut f64) -> c_int,
    pub get_f: unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut f32) -> c_int,
    pub get_ull:
        unsafe extern "C" fn(*const NgxParameter, *const c_char, *mut c_ulonglong) -> c_int,
    pub reset: unsafe extern "C" fn(*mut NgxParameter),
}

pub type FnVulkanInit = unsafe extern "C" fn(
    c_ulonglong,
    *const u32,
    u64, // VkInstance
    u64, // VkPhysicalDevice
    u64, // VkDevice
    *const c_void,
    *const c_void,
    *const NgxFeatureCommonInfo,
    c_uint,
) -> c_int;

pub type FnVulkanInitProjectId = unsafe extern "C" fn(
    *const c_char,
    c_int,
    *const c_char,
    *const u32,
    u64,
    u64,
    u64,
    *const c_void,
    *const c_void,
    c_uint,
    *const NgxFeatureCommonInfo,
) -> c_int;

pub type FnVulkanShutdown = unsafe extern "C" fn() -> c_int;
pub type FnVulkanShutdown1 = unsafe extern "C" fn(u64) -> c_int;
pub type FnVulkanGetParameters = unsafe extern "C" fn(*mut *mut NgxParameter) -> c_int;
pub type FnVulkanDestroyParameters = unsafe extern "C" fn(*mut NgxParameter) -> c_int;
pub type FnVulkanGetScratchBufferSize =
    unsafe extern "C" fn(c_int, *const NgxParameter, *mut usize) -> c_int;
pub type FnVulkanCreateFeature = unsafe extern "C" fn(
    u64, // VkCommandBuffer
    c_int,
    *mut NgxParameter,
    *mut *mut NgxHandle,
) -> c_int;
pub type FnVulkanCreateFeature1 = unsafe extern "C" fn(
    u64, // VkDevice
    u64, // VkCommandBuffer
    c_int,
    *mut NgxParameter,
    *mut *mut NgxHandle,
) -> c_int;
pub type FnVulkanReleaseFeature = unsafe extern "C" fn(*mut NgxHandle) -> c_int;
pub type FnVulkanEvaluateFeature = unsafe extern "C" fn(
    u64, // VkCommandBuffer
    *const NgxHandle,
    *const NgxParameter,
    *const c_void,
) -> c_int;
pub type FnVulkanGetFeatureRequirements =
    unsafe extern "C" fn(u64, u64, *const NgxFeatureDiscoveryInfo, *mut NgxFeatureRequirement) -> c_int;
pub type FnVulkanGetExtensionReqs = unsafe extern "C" fn(
    *const NgxFeatureDiscoveryInfo,
    *mut c_uint,
    *mut *mut c_void,
) -> c_int;

/// Why NGX could not be loaded or initialized cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    MissingLibrary(String),
    MissingSymbol(&'static str),
    InitFailed(c_int),
}

impl LoadError {
    /// Honest short reason for UI capability tooltips and logs.
    pub fn disabled_reason(&self) -> &'static str {
        match self {
            Self::MissingLibrary(_) => "not installed — Get",
            Self::MissingSymbol(_) | Self::InitFailed(_) => "reinstall",
        }
    }
}

/// Resolved `libnvidia-ngx.so.1` Vulkan entry points.
pub struct NgxLibrary {
    _lib: libloading::Library,
    pub init: FnVulkanInit,
    pub init_project_id: FnVulkanInitProjectId,
    pub shutdown: FnVulkanShutdown,
    pub shutdown1: Option<FnVulkanShutdown1>,
    pub allocate_parameters: FnVulkanGetParameters,
    pub get_capability_parameters: FnVulkanGetParameters,
    pub get_parameters: FnVulkanGetParameters,
    pub destroy_parameters: FnVulkanDestroyParameters,
    pub get_scratch_buffer_size: FnVulkanGetScratchBufferSize,
    pub create_feature: FnVulkanCreateFeature,
    pub create_feature1: Option<FnVulkanCreateFeature1>,
    pub release_feature: FnVulkanReleaseFeature,
    pub evaluate_feature: FnVulkanEvaluateFeature,
    pub get_feature_requirements: Option<FnVulkanGetFeatureRequirements>,
    pub get_device_ext_reqs: Option<FnVulkanGetExtensionReqs>,
    pub get_instance_ext_reqs: Option<FnVulkanGetExtensionReqs>,
}

// SAFETY: loaded C entry points in `libnvidia-ngx.so.1` remain valid for the lifetime of `_lib`.
unsafe impl Send for NgxLibrary {}
unsafe impl Sync for NgxLibrary {}

fn sym<T: Copy>(lib: &libloading::Library, name: &'static CStr, label: &'static str) -> Result<T, LoadError> {
    // SAFETY: `name` matches the exported C function signature in `libnvidia-ngx.so.1`.
    let symbol = unsafe { lib.get::<T>(name.to_bytes_with_nul()) }
        .map_err(|_| LoadError::MissingSymbol(label))?;
    Ok(*symbol)
}

fn opt_sym<T: Copy>(lib: &libloading::Library, name: &'static CStr) -> Option<T> {
    // SAFETY: `name` matches an optional exported C function signature.
    unsafe { lib.get::<T>(name.to_bytes_with_nul()) }.ok().map(|s| *s)
}

impl NgxLibrary {
    /// Loads `libnvidia-ngx.so.1` (or `VICTORY_NGX_DIR/libnvidia-ngx.so.1`) dynamically.
    pub fn load() -> Result<Self, LoadError> {
        if let Some(dir) = std::env::var_os("VICTORY_NGX_DIR") {
            let candidate = Path::new(&dir).join(NGX_LIB_NAME);
            if candidate.exists() {
                return Self::load_path(&candidate);
            }
        }
        Self::load_path(Path::new(NGX_LIB_NAME))
    }

    pub fn load_path(path: &Path) -> Result<Self, LoadError> {
        // SAFETY: dynamically opens `libnvidia-ngx.so.1` via `dlopen`.
        let lib = unsafe { libloading::Library::new(path) }
            .map_err(|e| LoadError::MissingLibrary(format!("{}: {e}", path.display())))?;
        Self::from_library(lib)
    }

    fn from_library(lib: libloading::Library) -> Result<Self, LoadError> {
        Ok(Self {
            init: sym(&lib, c"NVSDK_NGX_VULKAN_Init", "NVSDK_NGX_VULKAN_Init")?,
            init_project_id: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_Init_ProjectID",
                "NVSDK_NGX_VULKAN_Init_ProjectID",
            )?,
            shutdown: sym(&lib, c"NVSDK_NGX_VULKAN_Shutdown", "NVSDK_NGX_VULKAN_Shutdown")?,
            shutdown1: opt_sym(&lib, c"NVSDK_NGX_VULKAN_Shutdown1"),
            allocate_parameters: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_AllocateParameters",
                "NVSDK_NGX_VULKAN_AllocateParameters",
            )?,
            get_capability_parameters: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_GetCapabilityParameters",
                "NVSDK_NGX_VULKAN_GetCapabilityParameters",
            )?,
            get_parameters: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_GetParameters",
                "NVSDK_NGX_VULKAN_GetParameters",
            )?,
            destroy_parameters: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_DestroyParameters",
                "NVSDK_NGX_VULKAN_DestroyParameters",
            )?,
            get_scratch_buffer_size: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_GetScratchBufferSize",
                "NVSDK_NGX_VULKAN_GetScratchBufferSize",
            )?,
            create_feature: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_CreateFeature",
                "NVSDK_NGX_VULKAN_CreateFeature",
            )?,
            create_feature1: opt_sym(&lib, c"NVSDK_NGX_VULKAN_CreateFeature1"),
            release_feature: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_ReleaseFeature",
                "NVSDK_NGX_VULKAN_ReleaseFeature",
            )?,
            evaluate_feature: sym(
                &lib,
                c"NVSDK_NGX_VULKAN_EvaluateFeature",
                "NVSDK_NGX_VULKAN_EvaluateFeature",
            )?,
            get_feature_requirements: opt_sym(&lib, c"NVSDK_NGX_VULKAN_GetFeatureRequirements"),
            get_device_ext_reqs: opt_sym(
                &lib,
                c"NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements",
            ),
            get_instance_ext_reqs: opt_sym(
                &lib,
                c"NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements",
            ),
            _lib: lib,
        })
    }

    pub fn is_success(code: c_int) -> bool {
        code == NGX_RESULT_SUCCESS
    }
}
