//! O10: Wave32 subgroup size specialization (`VK_EXT_subgroup_size_control`,
//! Vulkan 1.3 core).
//!
//! Supplies `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (`32`) for
//! wave32 shaders on NVIDIA / AMD GPUs so shaders without wave64 cross-lane
//! ops avoid 2×-lane wave64 emulation overhead (`VICTORY_WAVE32_SUBGROUP=0`
//! opts out).

use std::sync::OnceLock;

use ash::vk;

/// Whether O10 `requiredSubgroupSize = 32` specialization is enabled
/// (default ON; `VICTORY_WAVE32_SUBGROUP=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_WAVE32_SUBGROUP").is_some_and(|v| v == "0"))
}

/// Queries the adapter's default subgroup width
/// (`VkPhysicalDeviceSubgroupProperties::subgroupSize`: 32 on NVIDIA,
/// 32 or 64 on AMD).
pub fn query_size(instance: &ash::Instance, physical: vk::PhysicalDevice) -> u32 {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut subgroup).cast::<std::ffi::c_void>(),
        ..Default::default()
    };
    // SAFETY: `physical` belongs to `instance`, and both property structs
    // outlive the query.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    subgroup.subgroup_size
}

/// Builds a `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` requesting
/// wave size 32 when supported by the adapter's subgroup size range.
pub fn wave32_info(
    min_subgroup: u32,
    max_subgroup: u32,
) -> Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>> {
    if !enabled() || min_subgroup > 32 || max_subgroup < 32 {
        return None;
    }
    Some(
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave32_info_respects_adapter_subgroup_bounds() {
        let ok = wave32_info(32, 32).expect("NVIDIA wave32");
        assert_eq!(ok.required_subgroup_size, 32);
        assert!(wave32_info(32, 64).is_some(), "AMD wave32/64");
        assert!(wave32_info(64, 64).is_none(), "wave64-only adapter");
    }
}
