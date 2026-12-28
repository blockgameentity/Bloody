//! `VK_EXT_fragment_shader_interlock`: primitive-ordered pixel shading for the console's POPS programs.
//!
//! A translated primitive-ordered pixel program (`victory_shader::interlock`) declares
//! `FragmentShaderPixelInterlockEXT`; a device creates it only with the
//! `fragmentShaderPixelInterlock` feature (RTX 4090 and Pascal on NVIDIA, RADV RDNA2 on Mesa 24+).
//! Without it the title's unordered behaviour stays (counted `interlock.unsupported`).
//! `fragmentShaderSampleInterlock` is enabled when offered, for programs that run per sample.

use ash::vk;

/// What the adapter offers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offered {
    pub pixel: bool,
    pub sample: bool,
}

/// The device extension's name when it is listed and its pixel bit is offered.
pub fn extension(o: &Offered) -> Option<&'static std::ffi::CStr> {
    o.pixel.then_some(vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME)
}

/// The feature bits of `physical`, when `available` lists the extension.
pub fn query(instance: &ash::Instance, physical: vk::PhysicalDevice, available: &[String]) -> Offered {
    if !available.iter().any(|a| vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME.to_string_lossy() == *a) {
        return Offered::default();
    }
    let mut f = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut f).cast(),
        ..Default::default()
    };
    // SAFETY: `physical` belongs to `instance`; `f` outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    Offered {
        pixel: f.fragment_shader_pixel_interlock == vk::TRUE,
        sample: f.fragment_shader_sample_interlock == vk::TRUE,
    }
}

/// The feature struct, linked into the `vkCreateDevice` chain when `pixel` is offered.
#[derive(Default)]
pub(super) struct Chain {
    features: vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT<'static>,
}

impl Chain {
    pub(super) fn link(&mut self, o: &Offered, tail: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
        if !o.pixel {
            return tail;
        }
        self.features.fragment_shader_pixel_interlock = vk::TRUE;
        self.features.fragment_shader_sample_interlock = vk::Bool32::from(o.sample);
        self.features.p_next = tail;
        std::ptr::from_mut(&mut self.features).cast()
    }
}

/// Whether the best adapter offers the pixel interlock, for a translation made before any device
/// exists (`victory translate --warm`). `None` when there is no loader or adapter.
pub fn of_best_adapter() -> Option<bool> {
    let entry = crate::loader::entry().ok()?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory-interlock")
        .engine_name(c"victory")
        .api_version(crate::instance::requested_version());
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: a valid create info whose strings outlive the call; the loader is open.
    let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
    let on = super::adapter::pick(&instance).ok().flatten().map(|chosen| {
        let available = super::features::available_extensions(&instance, chosen.physical);
        query(&instance, chosen.physical, &available).pixel
    });
    super::adapter::close(&instance);
    on
}

/// States the best adapter's answer to the translator unless something (a device) already did:
/// what an offline translation (`translate --warm`, `precompile`) runs first, so its modules and
/// cache folder are the ones a run on this machine asks for. Returns the answer in force.
pub fn state_from_adapter() -> bool {
    if !victory_shader::interlock::stated()
        && let Some(on) = of_best_adapter()
    {
        victory_shader::interlock::set_supported(on);
    }
    victory_shader::interlock::supported()
}
