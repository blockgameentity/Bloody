//! What the adapter offers of `VK_KHR_shader_float_controls` (core 1.2), as
//! the translator's [`victory_shader::float_mode::support`] bits.
//!
//! The translator declares a denormal execution mode only where these say the
//! device takes it (`victory_shader::float_mode::plan`); the bits are part of
//! every shader cache key, so they come from the adapter, never from a table of
//! vendors. Measured 2026-12-12 (`vulkaninfo`): the RTX 4090 offers
//! `denormBehaviorIndependence = ALL`, `shaderDenormPreserveFloat16` and nothing
//! else (no flush and no preserve for 32 or 64 bits); Intel's iGPU offers flush
//! for 32/64 and preserve for all three.

use ash::vk;
use victory_shader::float_mode::support;

/// The support bits of one adapter's Vulkan 1.2 properties.
pub fn bits_of(p: &vk::PhysicalDeviceVulkan12Properties<'_>) -> u32 {
    let flag = |b: vk::Bool32, bit: u32| if b == vk::TRUE { bit } else { 0 };
    let independence = match p.denorm_behavior_independence {
        vk::ShaderFloatControlsIndependence::ALL => support::INDEPENDENT_ALL,
        vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => support::INDEPENDENT_32,
        _ => 0,
    };
    support::STATED
        | independence
        | flag(p.shader_denorm_flush_to_zero_float16, support::FTZ16)
        | flag(p.shader_denorm_flush_to_zero_float32, support::FTZ32)
        | flag(p.shader_denorm_flush_to_zero_float64, support::FTZ64)
        | flag(p.shader_denorm_preserve_float16, support::PRESERVE16)
        | flag(p.shader_denorm_preserve_float32, support::PRESERVE32)
        | flag(p.shader_denorm_preserve_float64, support::PRESERVE64)
        | flag(p.shader_signed_zero_inf_nan_preserve_float16, support::INFNAN16)
        | flag(p.shader_signed_zero_inf_nan_preserve_float32, support::INFNAN32)
        | flag(p.shader_signed_zero_inf_nan_preserve_float64, support::INFNAN64)
}

/// The support bits of `physical`, queried from the driver.
pub fn query(instance: &ash::Instance, physical: vk::PhysicalDevice) -> u32 {
    // SAFETY: `physical` came from `instance`; the property structs are locals
    // that outlive the call.
    let props = unsafe { instance.get_physical_device_properties(physical) };
    if props.api_version < vk::API_VERSION_1_2 {
        // No core float controls on a 1.1 device: nothing is declared.
        return support::STATED;
    }
    let mut twelve = vk::PhysicalDeviceVulkan12Properties::default();
    let mut query = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut twelve).cast(),
        ..Default::default()
    };
    // SAFETY: as above.
    unsafe { instance.get_physical_device_properties2(physical, &mut query) };
    bits_of(&twelve)
}

/// The support bits of the adapter a run would pick (`adapter::pick`), for a
/// translation made before any device exists (`victory translate --warm`).
/// `None` when there is no loader, no driver or no usable adapter.
pub fn of_best_adapter() -> Option<u32> {
    let entry = crate::loader::entry().ok()?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory-float-controls")
        .engine_name(c"victory")
        .api_version(crate::instance::requested_version());
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: a valid create info whose strings outlive the call; the loader is open.
    let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
    let bits = super::adapter::pick(&instance).ok().flatten().map(|chosen| query(&instance, chosen.physical));
    super::adapter::close(&instance);
    bits
}

/// The best adapter's float controls and SPIR-V feature bits (`spv_features`).
pub fn of_best_adapter_both() -> Option<(u32, u32)> {
    let entry = crate::loader::entry().ok()?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"victory-float-controls")
        .engine_name(c"victory")
        .api_version(crate::instance::requested_version());
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: a valid create info whose strings outlive the call; the loader is open.
    let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
    let bits = super::adapter::pick(&instance).ok().flatten().map(|chosen| {
        let available = super::features::available_extensions(&instance, chosen.physical);
        let extras = super::extras::query(&instance, chosen.physical, &available, &[]);
        (query(&instance, chosen.physical), extras.spv_feature_bits())
    });
    super::adapter::close(&instance);
    bits
}

/// The PCI vendor of the best adapter.
fn vendor_of_best_adapter() -> Option<u32> {
    let entry = crate::loader::entry().ok()?;
    let app = vk::ApplicationInfo::default().api_version(crate::instance::requested_version());
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: a valid create info that outlives the call; the loader is open.
    let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
    let vendor = super::adapter::pick(&instance).ok().flatten().map(|chosen| {
        // SAFETY: the adapter belongs to `instance`, which is live.
        unsafe { instance.get_physical_device_properties(chosen.physical) }.vendor_id
    });
    super::adapter::close(&instance);
    vendor
}

/// States the best adapter's float controls to the translator unless something
/// (a device, `VICTORY_FLOAT_CONTROLS`) already did: what an offline translation
/// (`translate --warm`, `precompile`, the shader gate) runs before anything
/// else, so its modules and cache folder are the ones a run on this machine
/// asks for. Returns the bits in force.
pub fn state_from_adapter() -> u32 {
    // The interlock answer rides along: every offline translation states both (`interlock.rs`).
    super::interlock::state_from_adapter();
    // And the pointer guard's form, which the translations and their folder follow.
    if let Some(vendor) = vendor_of_best_adapter() {
        crate::guard_form::settle_from_adapter(vendor);
    }
    let fc_stated = victory_shader::float_mode::float_controls_stated();
    let spv_stated = victory_shader::spv_features::stated();
    if (!fc_stated || !spv_stated)
        && let Some((fc, spv)) = of_best_adapter_both()
    {
        if !fc_stated {
            victory_shader::float_mode::set_float_controls(fc);
        }
        if !spv_stated {
            victory_shader::spv_features::set_device(spv);
        }
    }
    victory_shader::float_mode::float_controls()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_4090_s_answer_offers_only_preserve16() {
        let p = vk::PhysicalDeviceVulkan12Properties {
            denorm_behavior_independence: vk::ShaderFloatControlsIndependence::ALL,
            shader_denorm_preserve_float16: vk::TRUE,
            ..Default::default()
        };
        assert_eq!(bits_of(&p), support::STATED | support::INDEPENDENT_ALL | support::PRESERVE16);
    }

    #[test]
    fn a_device_with_every_mode_sharing_16_and_64_is_radv_like() {
        let p = vk::PhysicalDeviceVulkan12Properties {
            denorm_behavior_independence: vk::ShaderFloatControlsIndependence::TYPE_32_ONLY,
            shader_denorm_flush_to_zero_float16: vk::TRUE,
            shader_denorm_flush_to_zero_float32: vk::TRUE,
            shader_denorm_flush_to_zero_float64: vk::TRUE,
            shader_denorm_preserve_float16: vk::TRUE,
            shader_denorm_preserve_float32: vk::TRUE,
            shader_denorm_preserve_float64: vk::TRUE,
            shader_signed_zero_inf_nan_preserve_float16: vk::TRUE,
            shader_signed_zero_inf_nan_preserve_float32: vk::TRUE,
            shader_signed_zero_inf_nan_preserve_float64: vk::TRUE,
            ..Default::default()
        };
        assert_eq!(bits_of(&p), support::RADV_LIKE);
    }
}
