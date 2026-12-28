//! Physical-device sparse buffer & residency capabilities (`VkPhysicalDeviceProperties`,
//! `VkPhysicalDeviceSparseProperties`, and `VkPhysicalDeviceFeatures`).

use ash::vk;

/// Sparse-residency capabilities and limits reported by the physical device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseCaps {
    /// `VkPhysicalDeviceFeatures::sparseBinding`.
    pub binding: bool,
    /// `VkPhysicalDeviceFeatures::sparseResidencyBuffer`.
    pub residency_buffer: bool,
    /// `VkPhysicalDeviceFeatures::sparseResidencyAliased`.
    pub residency_aliased: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict` (unbound reads 0, writes drop).
    pub residency_non_resident_strict: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyStandard2DBlockShape`.
    pub residency_standard2d_block_shape: bool,
    /// `VkPhysicalDeviceLimits::sparseAddressSpaceSize`.
    pub address_space_size: u64,
    /// `VkPhysicalDeviceVulkan13Properties::maxBufferSize` (falls back to `address_space_size` on < 1.3).
    pub max_buffer_size: u64,
}

impl SparseCaps {
    /// Tightest non-zero limit between `maxBufferSize` and `sparseAddressSpaceSize` (0 if unknown).
    pub fn max_sparse_buffer_bytes(self) -> u64 {
        match (self.max_buffer_size, self.address_space_size) {
            (0, a) => a,
            (m, 0) => m,
            (m, a) => m.min(a),
        }
    }

    /// Default window cap: `min(desired, max_sparse_buffer_bytes())` when a limit is known.
    pub fn clamped_window_bytes(self, desired: u64) -> u64 {
        let limit = self.max_sparse_buffer_bytes();
        if limit > 0 { desired.min(limit) } else { desired }
    }
}

/// Queries sparse capabilities and limits from `physical`.
pub(super) fn query(instance: &ash::Instance, physical: vk::PhysicalDevice) -> SparseCaps {
    // SAFETY: `physical` was enumerated from `instance`.
    let props = unsafe { instance.get_physical_device_properties(physical) };
    // SAFETY: as above.
    let feats = unsafe { instance.get_physical_device_features(physical) };
    let api_1_3 = props.api_version >= vk::API_VERSION_1_3
        && crate::instance::requested_version() >= vk::API_VERSION_1_3;
    let max_buffer_size = if api_1_3 {
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2 {
            p_next: std::ptr::from_mut(&mut v13).cast(),
            ..Default::default()
        };
        // SAFETY: `p2` and `v13` outlive the call; `physical` came from `instance`.
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        if v13.max_buffer_size > 0 {
            v13.max_buffer_size
        } else {
            props.limits.sparse_address_space_size
        }
    } else {
        props.limits.sparse_address_space_size
    };
    SparseCaps {
        binding: feats.sparse_binding == vk::TRUE,
        residency_buffer: feats.sparse_residency_buffer == vk::TRUE,
        residency_aliased: feats.sparse_residency_aliased == vk::TRUE,
        residency_non_resident_strict: props.sparse_properties.residency_non_resident_strict == vk::TRUE,
        residency_standard2d_block_shape: props.sparse_properties.residency_standard2_d_block_shape == vk::TRUE,
        address_space_size: props.limits.sparse_address_space_size,
        max_buffer_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamped_window_respects_max_buffer_and_address_space() {
        let caps = SparseCaps {
            address_space_size: 1u64 << 40,
            max_buffer_size: 256u64 << 30,
            ..Default::default()
        };
        assert_eq!(caps.clamped_window_bytes(512u64 << 30), 256u64 << 30);
        let small_as = SparseCaps {
            address_space_size: 128u64 << 30,
            max_buffer_size: 512u64 << 30,
            ..Default::default()
        };
        assert_eq!(small_as.clamped_window_bytes(512u64 << 30), 128u64 << 30);
        assert_eq!(small_as.max_sparse_buffer_bytes(), 128u64 << 30);
        assert_eq!(caps.max_sparse_buffer_bytes(), 256u64 << 30);
        assert_eq!(
            SparseCaps {
                address_space_size: 512u64 << 30,
                max_buffer_size: 1u64 << 40,
                ..Default::default()
            }
            .max_sparse_buffer_bytes(),
            512u64 << 30
        );
        assert_eq!(
            SparseCaps {
                address_space_size: 0,
                max_buffer_size: 256u64 << 30,
                ..Default::default()
            }
            .max_sparse_buffer_bytes(),
            256u64 << 30
        );
        assert_eq!(
            SparseCaps {
                address_space_size: 128u64 << 30,
                max_buffer_size: 0,
                ..Default::default()
            }
            .max_sparse_buffer_bytes(),
            128u64 << 30
        );
        assert_eq!(SparseCaps::default().max_sparse_buffer_bytes(), 0);
        assert_eq!(SparseCaps::default().clamped_window_bytes(512u64 << 30), 512u64 << 30);
    }
}
