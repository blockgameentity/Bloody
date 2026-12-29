//! NVIDIA NGX & Reflex Vulkan device readiness (D1).
//!
//! Probes for NVIDIA vendor (`0x10DE`) and `libnvidia-ngx.so.1` via
//! `libloading` at runtime. When present and offered by the physical device,
//! enables `VK_NVX_binary_import`, `VK_NVX_image_view_handle`,
//! `VK_NV_low_latency2`, `VK_KHR_present_id`, and `VK_KHR_present_wait` at
//! `vkCreateDevice` time. Non-NVIDIA adapters and hosts without NGX skip
//! cleanly with zero overhead.

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use ash::vk;

/// PCI vendor ID for NVIDIA GPUs.
pub const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// NGX Vulkan shared library, loaded dynamically: `libnvidia-ngx.so.1` on Linux,
/// `nvngx.dll` (in the driver store, found through the system search path) on Windows.
#[cfg(not(windows))]
pub const NGX_LIB_NAME: &str = "libnvidia-ngx.so.1";
#[cfg(windows)]
pub const NGX_LIB_NAME: &str = "nvngx.dll";

/// Device extensions required/used by Linux NGX DLSS + DLSS-G + Reflex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Offered {
    pub vendor_id: u32,
    pub ngx_lib_present: bool,
    pub binary_import: bool,
    pub image_view_handle: bool,
    pub low_latency2: bool,
    pub present_id: bool,
    pub present_wait: bool,
}

impl Offered {
    pub(super) fn ngx_extensions_enabled(&self) -> bool {
        self.vendor_id == NVIDIA_VENDOR_ID
            && self.ngx_lib_present
            && self.binary_import
            && self.image_view_handle
    }

    pub(super) fn low_latency2_enabled(&self) -> bool {
        self.vendor_id == NVIDIA_VENDOR_ID && self.low_latency2
    }

    pub(super) fn present_id_wait_enabled(&self) -> bool {
        self.present_id && self.present_wait
    }

    pub(super) fn extensions(&self) -> Vec<&'static CStr> {
        let mut names = Vec::new();
        let mut add = |on: bool, name: &'static CStr| {
            if on {
                names.push(name);
            }
        };
        add(self.binary_import, vk::NVX_BINARY_IMPORT_NAME);
        add(self.image_view_handle, vk::NVX_IMAGE_VIEW_HANDLE_NAME);
        add(self.low_latency2, vk::NV_LOW_LATENCY2_NAME);
        add(self.present_id, vk::KHR_PRESENT_ID_NAME);
        add(self.present_id && self.present_wait, vk::KHR_PRESENT_WAIT_NAME);
        names
    }
}

/// Probes whether `libnvidia-ngx.so.1` is loadable on this host without linking
/// any NVIDIA library at compile time.
pub fn library_present() -> bool {
    static PRESENT: OnceLock<bool> = OnceLock::new();
    *PRESENT.get_or_init(|| probe_library_path(NGX_LIB_NAME))
}

pub(crate) fn probe_library_path(path: &str) -> bool {
    #[cfg(any(target_os = "linux", windows))]
    {
        // SAFETY: `dlopen` / `LoadLibrary` only loads the named shared object if present on the
        // host library path and drops the handle immediately after probing.
        unsafe { libloading::Library::new(path) }.is_ok()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = path;
        false
    }
}

/// Pure capability planner for unit testing without a physical Vulkan driver.
pub(super) fn plan_from_support(
    vendor_id: u32,
    ngx_lib_present: bool,
    available: &[String],
    present_id_feat: bool,
    present_wait_feat: bool,
) -> Offered {
    if vendor_id != NVIDIA_VENDOR_ID {
        return Offered {
            vendor_id,
            ngx_lib_present,
            ..Offered::default()
        };
    }
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let present_id = has(vk::KHR_PRESENT_ID_NAME) && present_id_feat;
    let present_wait = present_id && has(vk::KHR_PRESENT_WAIT_NAME) && present_wait_feat;
    Offered {
        vendor_id,
        ngx_lib_present,
        binary_import: ngx_lib_present && has(vk::NVX_BINARY_IMPORT_NAME),
        image_view_handle: ngx_lib_present && has(vk::NVX_IMAGE_VIEW_HANDLE_NAME),
        // `VK_NV_low_latency2` is a pure Vulkan driver extension and works without `libnvidia-ngx`.
        low_latency2: has(vk::NV_LOW_LATENCY2_NAME),
        present_id,
        present_wait,
    }
}

/// Queries physical device support for NGX/Reflex extensions on NVIDIA GPUs.
pub(super) fn query(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vendor_id: u32,
    available: &[String],
) -> Offered {
    if vendor_id != NVIDIA_VENDOR_ID {
        return Offered {
            vendor_id,
            ..Offered::default()
        };
    }
    let ngx_lib_present = library_present();
    if !ngx_lib_present {
        tracing::info!(
            "NVIDIA GPU detected without {NGX_LIB_NAME}; NGX DLSS extensions skipped (VK_NV_low_latency2 still probed)"
        );
    }
    let has = |name: &CStr| available.iter().any(|a| name.to_string_lossy() == *a);
    let want_id = has(vk::KHR_PRESENT_ID_NAME);
    let want_wait = want_id && has(vk::KHR_PRESENT_WAIT_NAME);
    let (mut id_feat, mut wait_feat) = (
        vk::PhysicalDevicePresentIdFeaturesKHR::default(),
        vk::PhysicalDevicePresentWaitFeaturesKHR::default(),
    );
    let mut tail: *mut c_void = std::ptr::null_mut();
    if want_id {
        id_feat.p_next = tail;
        tail = std::ptr::from_mut(&mut id_feat).cast::<c_void>();
    }
    if want_wait {
        wait_feat.p_next = tail;
        tail = std::ptr::from_mut(&mut wait_feat).cast::<c_void>();
    }
    if !tail.is_null() {
        let mut features2 = vk::PhysicalDeviceFeatures2 {
            p_next: tail,
            ..Default::default()
        };
        // SAFETY: `physical` belongs to `instance`, and `id_feat`/`wait_feat` outlive the call.
        unsafe { instance.get_physical_device_features2(physical, &mut features2) };
    }
    let offered = plan_from_support(
        vendor_id,
        ngx_lib_present,
        available,
        id_feat.present_id == vk::TRUE,
        wait_feat.present_wait == vk::TRUE,
    );
    tracing::info!(
        ngx_extensions = offered.ngx_extensions_enabled(),
        low_latency2 = offered.low_latency2_enabled(),
        present_id = offered.present_id,
        present_wait = offered.present_wait,
        "NVIDIA NGX device extension probe"
    );
    offered
}

#[derive(Default)]
pub(super) struct Chain {
    present_id: vk::PhysicalDevicePresentIdFeaturesKHR<'static>,
    present_wait: vk::PhysicalDevicePresentWaitFeaturesKHR<'static>,
}

impl Chain {
    pub(super) fn link(&mut self, o: &Offered, mut tail: *mut c_void) -> *mut c_void {
        if o.present_id {
            self.present_id.present_id = vk::TRUE;
            self.present_id.p_next = tail;
            tail = std::ptr::from_mut(&mut self.present_id).cast::<c_void>();
        }
        if o.present_id && o.present_wait {
            self.present_wait.present_wait = vk::TRUE;
            self.present_wait.p_next = tail;
            tail = std::ptr::from_mut(&mut self.present_wait).cast::<c_void>();
        }
        tail
    }
}

impl super::Device {
    /// PCI vendor ID of the selected physical device (`0x10DE` for NVIDIA).
    pub fn vendor_id(&self) -> u32 {
        self.ngx.vendor_id
    }

    /// True when NVIDIA (`0x10DE`), `libnvidia-ngx.so.1` was found, and
    /// `VK_NVX_binary_import` + `VK_NVX_image_view_handle` were enabled.
    pub fn ngx_extensions_enabled(&self) -> bool {
        self.ngx.ngx_extensions_enabled()
    }

    /// True when NVIDIA `VK_NV_low_latency2` was enabled on this device.
    pub fn low_latency2_enabled(&self) -> bool {
        self.ngx.low_latency2_enabled()
    }

    /// True when `VK_KHR_present_id` and `VK_KHR_present_wait` were enabled.
    pub fn present_id_wait_enabled(&self) -> bool {
        self.ngx.present_id_wait_enabled()
    }

    /// Raw `VkDevice` handle for dynamic C interop (e.g. NGX Vulkan Init).
    pub fn device_handle(&self) -> u64 {
        use ash::vk::Handle as _;
        self.device.handle().as_raw()
    }

    /// Raw `VkPhysicalDevice` handle for dynamic C interop (NGX Init).
    pub fn physical_handle(&self) -> u64 {
        use ash::vk::Handle as _;
        self.physical.as_raw()
    }

    /// Raw `VkQueue` handle for dynamic C interop.
    pub fn queue_handle(&self) -> u64 {
        use ash::vk::Handle as _;
        self.queue.as_raw()
    }

    /// Resolves `vkGetDeviceProcAddr` dynamically for `VK_NV_low_latency2` / NGX.
    pub fn device_proc_addr(&self, name: &CStr) -> Option<*const c_void> {
        use ash::vk::Handle as _;
        if self.device.handle().is_null() {
            return None;
        }
        // SAFETY: `self.device` is live and belongs to `self.instance`.
        let pfn = unsafe {
            self.instance
                .get_device_proc_addr(self.device.handle(), name.as_ptr())
        };
        pfn.map(|f| f as *const c_void)
    }

    /// Calls `vkSetLatencySleepModeNV` when `VK_NV_low_latency2` is enabled.
    pub fn set_latency_sleep_mode_nv(
        &self,
        swapchain_raw: u64,
        low_latency_mode: bool,
        low_latency_boost: bool,
        minimum_interval_us: u32,
    ) -> Result<(), String> {
        use ash::vk::Handle as _;
        if !self.low_latency2_enabled() || swapchain_raw == 0 {
            return Ok(());
        }
        let Some(ptr) = self.device_proc_addr(c"vkSetLatencySleepModeNV") else {
            return Err("vkSetLatencySleepModeNV missing".to_owned());
        };
        let pfn: vk::PFN_vkSetLatencySleepModeNV = unsafe { std::mem::transmute(ptr) };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(low_latency_mode)
            .low_latency_boost(low_latency_boost)
            .minimum_interval_us(minimum_interval_us);
        let res = unsafe {
            pfn(
                self.device.handle(),
                vk::SwapchainKHR::from_raw(swapchain_raw),
                &info,
            )
        };
        if res != vk::Result::SUCCESS {
            return Err(format!("vkSetLatencySleepModeNV failed: {res:?}"));
        }
        Ok(())
    }

    /// Calls `vkLatencySleepNV` when `VK_NV_low_latency2` is enabled.
    pub fn latency_sleep_nv(
        &self,
        swapchain_raw: u64,
        signal_semaphore_raw: u64,
        value: u64,
    ) -> Result<(), String> {
        use ash::vk::Handle as _;
        if !self.low_latency2_enabled() || swapchain_raw == 0 || signal_semaphore_raw == 0 {
            return Ok(());
        }
        let Some(ptr) = self.device_proc_addr(c"vkLatencySleepNV") else {
            return Err("vkLatencySleepNV missing".to_owned());
        };
        let pfn: vk::PFN_vkLatencySleepNV = unsafe { std::mem::transmute(ptr) };
        let info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(vk::Semaphore::from_raw(signal_semaphore_raw))
            .value(value);
        let res = unsafe {
            pfn(
                self.device.handle(),
                vk::SwapchainKHR::from_raw(swapchain_raw),
                &info,
            )
        };
        if res != vk::Result::SUCCESS {
            return Err(format!("vkLatencySleepNV failed: {res:?}"));
        }
        Ok(())
    }

    /// Calls `vkSetLatencyMarkerNV` when `VK_NV_low_latency2` is enabled.
    pub fn set_latency_marker_nv(&self, swapchain_raw: u64, present_id: u64, marker_raw: i32) {
        use ash::vk::Handle as _;
        if !self.low_latency2_enabled() || swapchain_raw == 0 {
            return;
        }
        let Some(ptr) = self.device_proc_addr(c"vkSetLatencyMarkerNV") else {
            return;
        };
        let pfn: vk::PFN_vkSetLatencyMarkerNV = unsafe { std::mem::transmute(ptr) };
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(present_id)
            .marker(vk::LatencyMarkerNV::from_raw(marker_raw));
        // SAFETY: `self.device` and `swapchain_raw` are valid handles from this device.
        unsafe {
            pfn(
                self.device.handle(),
                vk::SwapchainKHR::from_raw(swapchain_raw),
                &info,
            )
        };
    }

    /// Queries the latest completed frame latency timings via `vkGetLatencyTimingsNV`.
    /// Returns `(present_id, pc_latency_us)` of the most recent valid sample, if any.
    pub fn latest_latency_us_nv(&self, swapchain_raw: u64) -> Option<(u64, u64)> {
        use ash::vk::Handle as _;
        if !self.low_latency2_enabled() || swapchain_raw == 0 {
            return None;
        }
        let ptr = self.device_proc_addr(c"vkGetLatencyTimingsNV")?;
        let pfn: vk::PFN_vkGetLatencyTimingsNV = unsafe { std::mem::transmute(ptr) };
        let mut samples = [vk::LatencyTimingsFrameReportNV::default(); 16];
        let mut info = vk::GetLatencyMarkerInfoNV::default().timings(&mut samples);
        // SAFETY: `self.device` and `swapchain_raw` are valid handles; `samples` outlives the call.
        unsafe {
            pfn(
                self.device.handle(),
                vk::SwapchainKHR::from_raw(swapchain_raw),
                &mut info,
            );
        }
        let n = (info.timing_count as usize).min(samples.len());
        samples[..n].iter().rev().find_map(|s| {
            let start = s.input_sample_time_us.max(s.sim_start_time_us);
            let end = s.gpu_render_end_time_us.max(s.present_end_time_us);
            (s.present_id != 0 && start != 0 && end > start).then_some((s.present_id, end - start))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_ngx_names() -> Vec<String> {
        [
            vk::NVX_BINARY_IMPORT_NAME,
            vk::NVX_IMAGE_VIEW_HANDLE_NAME,
            vk::NV_LOW_LATENCY2_NAME,
            vk::KHR_PRESENT_ID_NAME,
            vk::KHR_PRESENT_WAIT_NAME,
        ]
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect()
    }

    #[test]
    fn non_nvidia_vendor_skips_ngx_extensions_cleanly() {
        let avail = all_ngx_names();
        for vendor in [0x1002_u32, 0x8086_u32] {
            let offered = plan_from_support(vendor, true, &avail, true, true);
            assert!(!offered.ngx_extensions_enabled());
            assert!(!offered.low_latency2_enabled());
            assert!(!offered.present_id_wait_enabled());
            assert!(offered.extensions().is_empty());
        }
    }

    #[test]
    fn nvidia_without_ngx_library_skips_ngx_but_keeps_low_latency2() {
        let avail = all_ngx_names();
        let offered = plan_from_support(NVIDIA_VENDOR_ID, false, &avail, true, true);
        assert!(!offered.ngx_extensions_enabled());
        assert!(offered.low_latency2_enabled());
        assert!(offered.present_id_wait_enabled());
        let exts = offered.extensions();
        assert!(!exts.contains(&vk::NVX_BINARY_IMPORT_NAME));
        assert!(!exts.contains(&vk::NVX_IMAGE_VIEW_HANDLE_NAME));
        assert!(exts.contains(&vk::NV_LOW_LATENCY2_NAME));
    }

    #[test]
    fn nvidia_with_ngx_library_enables_all_supported_extensions() {
        let avail = all_ngx_names();
        let offered = plan_from_support(NVIDIA_VENDOR_ID, true, &avail, true, true);
        assert!(offered.ngx_extensions_enabled());
        assert!(offered.low_latency2_enabled());
        assert!(offered.present_id_wait_enabled());
        let exts = offered.extensions();
        assert_eq!(exts.len(), 5);
        assert!(exts.contains(&vk::NVX_BINARY_IMPORT_NAME));
        assert!(exts.contains(&vk::NVX_IMAGE_VIEW_HANDLE_NAME));
        assert!(exts.contains(&vk::NV_LOW_LATENCY2_NAME));
        assert!(exts.contains(&vk::KHR_PRESENT_ID_NAME));
        assert!(exts.contains(&vk::KHR_PRESENT_WAIT_NAME));
    }

    #[test]
    fn present_wait_requires_present_id_feature_bit() {
        let avail = all_ngx_names();
        let no_id = plan_from_support(NVIDIA_VENDOR_ID, true, &avail, false, true);
        assert!(!no_id.present_id);
        assert!(!no_id.present_wait);
        assert!(!no_id.present_id_wait_enabled());
        assert!(!no_id.extensions().contains(&vk::KHR_PRESENT_WAIT_NAME));

        let no_wait = plan_from_support(NVIDIA_VENDOR_ID, true, &avail, true, false);
        assert!(no_wait.present_id);
        assert!(!no_wait.present_wait);
        assert!(!no_wait.present_id_wait_enabled());
        assert!(no_wait.extensions().contains(&vk::KHR_PRESENT_ID_NAME));
        assert!(!no_wait.extensions().contains(&vk::KHR_PRESENT_WAIT_NAME));
    }

    #[test]
    fn missing_binary_import_or_image_view_handle_disables_ngx_ready() {
        let partial: Vec<String> = vec![
            vk::NVX_BINARY_IMPORT_NAME.to_string_lossy().into_owned(),
            vk::NV_LOW_LATENCY2_NAME.to_string_lossy().into_owned(),
        ];
        let offered = plan_from_support(NVIDIA_VENDOR_ID, true, &partial, false, false);
        assert!(!offered.ngx_extensions_enabled());
        assert!(offered.low_latency2_enabled());
    }

    #[test]
    fn probing_nonexistent_library_returns_false_cleanly() {
        assert!(!probe_library_path("libdefinitely-not-present-ngx-test.so.99"));
    }

    /// Windows takes the same NGX / Reflex / present-wait path as Linux, with its own
    /// library name, so the gate "NVIDIA without the NGX library" is not always shut there.
    #[cfg(windows)]
    #[test]
    fn windows_probes_nvngx_dll_and_loads_system_libraries() {
        assert_eq!(NGX_LIB_NAME, "nvngx.dll");
        assert!(probe_library_path("kernel32.dll"), "the probe really loads libraries on Windows");
        let avail = all_ngx_names();
        let offered = plan_from_support(NVIDIA_VENDOR_ID, true, &avail, true, true);
        assert!(offered.low_latency2_enabled() && offered.present_id_wait_enabled());
    }
}
