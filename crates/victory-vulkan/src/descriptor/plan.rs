//! Pure sizing, alignment, and fallback policy for Set 0 / Set 1 / Set 2
//! `VK_EXT_descriptor_buffer` layouts.
//!
//! Everything here is pure CPU arithmetic (`align_up`, [`Properties`],
//! [`SetBufferPlan`], `VICTORY_DESCRIPTOR_BUFFER` toggle) so it can be verified
//! thoroughly without a Vulkan driver.

use std::sync::OnceLock;

use ash::vk;

use crate::device::Device;
use crate::pipeline::{PARAMETERS_BINDING, SAMPLED_BINDING, STORAGE_BINDING};

/// Whether `VICTORY_DESCRIPTOR_BUFFER` permits descriptor-buffer mode.
/// Enabled by default; `0`, `off`, `false`, or `no` forces the `VkDescriptorSet`
/// fallback path.
pub fn env_enabled_for(value: Option<&str>) -> bool {
    !matches!(value, Some("0" | "off" | "false" | "no"))
}

/// Pure policy check combining device support and the `VICTORY_DESCRIPTOR_BUFFER`
/// environment toggle.
pub fn enabled_for(device_supported: bool, bda_supported: bool, env_value: Option<&str>) -> bool {
    device_supported && bda_supported && env_enabled_for(env_value)
}

/// Whether `VICTORY_DESCRIPTOR_BUFFER` is enabled in the process environment.
pub fn env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        env_enabled_for(std::env::var("VICTORY_DESCRIPTOR_BUFFER").ok().as_deref())
    })
}

/// Whether `device` has the extensions and environment toggle needed to try
/// `VK_EXT_descriptor_buffer` for Set 0 / Set 1 / Set 2.
pub fn enabled_on_device(device: &Device) -> bool {
    enabled_for(
        device.extensions.descriptor_buffer,
        device.extensions.buffer_device_address,
        std::env::var("VICTORY_DESCRIPTOR_BUFFER").ok().as_deref(),
    )
}

/// Rounds `value` up to a multiple of `alignment` (`alignment <= 1` is a no-op).
pub fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment <= 1 {
        return Some(value);
    }
    let rem = value % alignment;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - rem)
    }
}

/// Relevant `VkPhysicalDeviceDescriptorBufferPropertiesEXT` fields for Set 0/1/2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Properties {
    pub offset_alignment: u64,
    pub storage_buffer_size: u64,
    pub combined_image_sampler_size: u64,
    pub storage_image_size: u64,
    pub max_descriptor_buffer_bindings: u32,
    pub max_resource_descriptor_buffer_bindings: u32,
    pub max_sampler_descriptor_buffer_bindings: u32,
    pub max_resource_descriptor_buffer_range: u64,
    pub max_sampler_descriptor_buffer_range: u64,
    pub descriptor_buffer_address_space_size: u64,
    pub resource_descriptor_buffer_address_space_size: u64,
    pub sampler_descriptor_buffer_address_space_size: u64,
    pub combined_image_sampler_single_array: bool,
}

impl Properties {
    /// Queries `VkPhysicalDeviceDescriptorBufferPropertiesEXT` on `device`.
    pub fn query(device: &Device) -> Result<Properties, String> {
        if !device.extensions.descriptor_buffer {
            return Err("VK_EXT_descriptor_buffer is not enabled on this device".to_owned());
        }
        let mut p = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut q = vk::PhysicalDeviceProperties2 {
            p_next: std::ptr::from_mut(&mut p).cast::<std::ffi::c_void>(),
            ..Default::default()
        };
        // SAFETY: `device.physical()` belongs to `device.instance()`, and both
        // structs live across the query call.
        unsafe {
            device
                .instance()
                .get_physical_device_properties2(device.physical(), &mut q)
        };
        Ok(Properties {
            offset_alignment: p.descriptor_buffer_offset_alignment,
            storage_buffer_size: p.storage_buffer_descriptor_size as u64,
            combined_image_sampler_size: p.combined_image_sampler_descriptor_size as u64,
            storage_image_size: p.storage_image_descriptor_size as u64,
            max_descriptor_buffer_bindings: p.max_descriptor_buffer_bindings,
            max_resource_descriptor_buffer_bindings: p.max_resource_descriptor_buffer_bindings,
            max_sampler_descriptor_buffer_bindings: p.max_sampler_descriptor_buffer_bindings,
            max_resource_descriptor_buffer_range: p.max_resource_descriptor_buffer_range,
            max_sampler_descriptor_buffer_range: p.max_sampler_descriptor_buffer_range,
            descriptor_buffer_address_space_size: p.descriptor_buffer_address_space_size,
            resource_descriptor_buffer_address_space_size: p
                .resource_descriptor_buffer_address_space_size,
            sampler_descriptor_buffer_address_space_size: p
                .sampler_descriptor_buffer_address_space_size,
            combined_image_sampler_single_array: p.combined_image_sampler_descriptor_single_array
                == vk::TRUE,
        })
    }

    /// Returns whether this device's reported descriptor-buffer limits can host
    /// Set 0 (`param_slices`), Set 1 (`sampled_count`), and Set 2 (`sampled_count`).
    pub fn can_host_title_sets(&self, param_slices: u64, sampled_count: u32) -> bool {
        SetBufferPlan::estimate(*self, param_slices, sampled_count).is_ok()
    }
}

/// Whether Set 1 (`COMBINED_IMAGE_SAMPLER`) gets its own buffer or shares a
/// single unified buffer with Set 0 and Set 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferLayoutMode {
    /// Buffer 0 (`RESOURCE`): Set 0 + Set 2; Buffer 1 (`RESOURCE | SAMPLER`): Set 1.
    /// Keeps Set 0's 65,536 slices out of `samplerDescriptorBufferAddressSpaceSize`.
    Split2,
    /// Single unified buffer (`RESOURCE | SAMPLER`) for adapters with
    /// `maxResourceDescriptorBufferBindings == 1` or `maxDescriptorBufferBindings == 1`.
    Unified1,
}

/// Pure offset & sizing plan for Set 0 / Set 1 / Set 2 descriptor buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetBufferPlan {
    pub mode: BufferLayoutMode,
    pub offset_alignment: u64,
    pub storage_buffer_size: u64,
    pub combined_image_sampler_size: u64,
    pub storage_image_size: u64,
    pub param_slices: u64,
    pub sampled_count: u32,
    pub set0_binding_offset: u64,
    pub set0_stride: u64,
    pub set0_buffer_index: u32,
    pub set0_base_offset: u64,
    pub set1_binding_offset: u64,
    pub set1_buffer_index: u32,
    pub set1_base_offset: u64,
    pub set1_size: u64,
    pub set2_binding_offset: u64,
    pub set2_buffer_index: u32,
    pub set2_base_offset: u64,
    pub set2_size: u64,
    pub resource_buffer_bytes: u64,
    pub sampled_buffer_bytes: u64,
}

fn check_limit(name: &str, bytes: u64, limit: u64) -> Result<(), String> {
    if limit != 0 && bytes > limit {
        Err(format!(
            "descriptor buffer requires {bytes} bytes, exceeding {name} ({limit})"
        ))
    } else {
        Ok(())
    }
}

impl SetBufferPlan {
    /// Computes the exact aligned buffer sizes and per-set offsets from driver
    /// properties and queried layout sizes/binding offsets, verifying every
    /// `VK_EXT_descriptor_buffer` binding/range/address-space VUID limit.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        props: Properties,
        set0_layout_size: u64,
        set0_binding_offset: u64,
        set1_layout_size: u64,
        set1_binding_offset: u64,
        set2_layout_size: u64,
        set2_binding_offset: u64,
        param_slices: u64,
        sampled_count: u32,
    ) -> Result<SetBufferPlan, String> {
        if !props.combined_image_sampler_single_array {
            return Err(
                "driver reports combinedImageSamplerDescriptorSingleArray=false".to_owned(),
            );
        }
        if props.storage_buffer_size == 0
            || props.combined_image_sampler_size == 0
            || props.storage_image_size == 0
        {
            return Err("driver reported zero descriptor size".to_owned());
        }
        if props.max_descriptor_buffer_bindings == 0
            || props.max_resource_descriptor_buffer_bindings == 0
            || props.max_sampler_descriptor_buffer_bindings == 0
        {
            return Err("driver reports zero descriptor buffer binding slots".to_owned());
        }
        if param_slices == 0 || sampled_count == 0 {
            return Err("descriptor buffer requires non-zero slice and sampled counts".to_owned());
        }

        let align = props.offset_alignment.max(1);
        let set0_min = set0_binding_offset
            .checked_add(props.storage_buffer_size)
            .ok_or("set 0 size overflow")?;
        let set0_stride =
            align_up(set0_layout_size.max(set0_min), align).ok_or("set 0 stride overflow")?;
        let set0_total = set0_stride
            .checked_mul(param_slices)
            .and_then(|n| align_up(n, align))
            .ok_or("set 0 total bytes overflow")?;

        let set1_min = u64::from(sampled_count)
            .checked_mul(props.combined_image_sampler_size)
            .and_then(|n| n.checked_add(set1_binding_offset))
            .ok_or("set 1 size overflow")?;
        let set1_size =
            align_up(set1_layout_size.max(set1_min), align).ok_or("set 1 align overflow")?;

        let set2_min = u64::from(sampled_count)
            .checked_mul(props.storage_image_size)
            .and_then(|n| n.checked_add(set2_binding_offset))
            .ok_or("set 2 size overflow")?;
        let set2_size =
            align_up(set2_layout_size.max(set2_min), align).ok_or("set 2 align overflow")?;

        let split = props.max_resource_descriptor_buffer_bindings >= 2
            && props.max_descriptor_buffer_bindings >= 2;
        if split {
            let res_bytes = set0_total
                .checked_add(set2_size)
                .ok_or("resource descriptor buffer overflow")?;
            let samp_bytes = set1_size;
            let total_bytes = res_bytes
                .checked_add(samp_bytes)
                .ok_or("total descriptor buffer bytes overflow")?;
            check_limit(
                "maxResourceDescriptorBufferRange",
                res_bytes,
                props.max_resource_descriptor_buffer_range,
            )?;
            check_limit(
                "maxResourceDescriptorBufferRange",
                samp_bytes,
                props.max_resource_descriptor_buffer_range,
            )?;
            check_limit(
                "maxSamplerDescriptorBufferRange",
                samp_bytes,
                props.max_sampler_descriptor_buffer_range,
            )?;
            check_limit(
                "descriptorBufferAddressSpaceSize",
                total_bytes,
                props.descriptor_buffer_address_space_size,
            )?;
            check_limit(
                "resourceDescriptorBufferAddressSpaceSize",
                total_bytes,
                props.resource_descriptor_buffer_address_space_size,
            )?;
            check_limit(
                "samplerDescriptorBufferAddressSpaceSize",
                samp_bytes,
                props.sampler_descriptor_buffer_address_space_size,
            )?;
            Ok(SetBufferPlan {
                mode: BufferLayoutMode::Split2,
                offset_alignment: align,
                storage_buffer_size: props.storage_buffer_size,
                combined_image_sampler_size: props.combined_image_sampler_size,
                storage_image_size: props.storage_image_size,
                param_slices,
                sampled_count,
                set0_binding_offset,
                set0_stride,
                set0_buffer_index: 0,
                set0_base_offset: 0,
                set1_binding_offset,
                set1_buffer_index: 1,
                set1_base_offset: 0,
                set1_size,
                set2_binding_offset,
                set2_buffer_index: 0,
                set2_base_offset: set0_total,
                set2_size,
                resource_buffer_bytes: res_bytes,
                sampled_buffer_bytes: samp_bytes,
            })
        } else {
            let set1_base = set0_total;
            let set2_base = set1_base
                .checked_add(set1_size)
                .ok_or("unified descriptor buffer overflow")?;
            let total_bytes = set2_base
                .checked_add(set2_size)
                .ok_or("unified descriptor buffer total overflow")?;
            check_limit(
                "maxResourceDescriptorBufferRange",
                total_bytes,
                props.max_resource_descriptor_buffer_range,
            )?;
            check_limit(
                "maxSamplerDescriptorBufferRange",
                total_bytes,
                props.max_sampler_descriptor_buffer_range,
            )?;
            check_limit(
                "descriptorBufferAddressSpaceSize",
                total_bytes,
                props.descriptor_buffer_address_space_size,
            )?;
            check_limit(
                "resourceDescriptorBufferAddressSpaceSize",
                total_bytes,
                props.resource_descriptor_buffer_address_space_size,
            )?;
            check_limit(
                "samplerDescriptorBufferAddressSpaceSize",
                total_bytes,
                props.sampler_descriptor_buffer_address_space_size,
            )?;
            Ok(SetBufferPlan {
                mode: BufferLayoutMode::Unified1,
                offset_alignment: align,
                storage_buffer_size: props.storage_buffer_size,
                combined_image_sampler_size: props.combined_image_sampler_size,
                storage_image_size: props.storage_image_size,
                param_slices,
                sampled_count,
                set0_binding_offset,
                set0_stride,
                set0_buffer_index: 0,
                set0_base_offset: 0,
                set1_binding_offset,
                set1_buffer_index: 0,
                set1_base_offset: set1_base,
                set1_size,
                set2_binding_offset,
                set2_buffer_index: 0,
                set2_base_offset: set2_base,
                set2_size,
                resource_buffer_bytes: total_bytes,
                sampled_buffer_bytes: 0,
            })
        }
    }

    /// Lower-bound estimate before `VkDescriptorSetLayout` objects exist.
    pub fn estimate(
        props: Properties,
        param_slices: u64,
        sampled_count: u32,
    ) -> Result<SetBufferPlan, String> {
        Self::compute(props, 0, 0, 0, 0, 0, 0, param_slices, sampled_count)
    }

    /// Queries layout sizes and binding offsets from live `VkDescriptorSetLayout`s.
    pub fn from_layouts(
        device: &Device,
        props: Properties,
        set0: vk::DescriptorSetLayout,
        set1: vk::DescriptorSetLayout,
        set2: vk::DescriptorSetLayout,
        param_slices: u64,
        sampled_count: u32,
    ) -> Result<SetBufferPlan, String> {
        let loader = super::buffer::loader(device)?;
        // SAFETY: all three layouts were created on `device` with
        // `VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.
        let (s0_size, s0_off, s1_size, s1_off, s2_size, s2_off) = unsafe {
            (
                loader.get_descriptor_set_layout_size(set0),
                loader.get_descriptor_set_layout_binding_offset(set0, PARAMETERS_BINDING),
                loader.get_descriptor_set_layout_size(set1),
                loader.get_descriptor_set_layout_binding_offset(set1, SAMPLED_BINDING),
                loader.get_descriptor_set_layout_size(set2),
                loader.get_descriptor_set_layout_binding_offset(set2, STORAGE_BINDING),
            )
        };
        Self::compute(
            props,
            s0_size,
            s0_off,
            s1_size,
            s1_off,
            s2_size,
            s2_off,
            param_slices,
            sampled_count,
        )
    }

    /// Number of `VkBuffer`s bound by `vkCmdBindDescriptorBuffersEXT` (1 or 2).
    pub fn buffer_count(&self) -> usize {
        match self.mode {
            BufferLayoutMode::Split2 => 2,
            BufferLayoutMode::Unified1 => 1,
        }
    }

    /// Aligned Set 0 offset for a parameter-ring byte offset (`idx * slice_bytes`).
    pub fn set0_offset_for_param_bytes(&self, param_byte_offset: u64, slice_bytes: u64) -> u64 {
        let idx = param_byte_offset
            .checked_div(slice_bytes)
            .unwrap_or(0)
            .min(self.param_slices - 1);
        self.set0_base_offset + idx * self.set0_stride
    }

    /// Byte offset inside Buffer 0 where Set 0 slice `slice_index`'s descriptor lives.
    pub fn set0_descriptor_write_offset(&self, slice_index: u64) -> Option<u64> {
        (slice_index < self.param_slices)
            .then(|| self.set0_base_offset + slice_index * self.set0_stride + self.set0_binding_offset)
    }

    /// Byte offset inside the Set 1 buffer where sampled slot `slot` lives.
    pub fn sampled_slot_write_offset(&self, slot: u32) -> Option<u64> {
        (slot < self.sampled_count).then(|| {
            self.set1_base_offset
                + self.set1_binding_offset
                + u64::from(slot) * self.combined_image_sampler_size
        })
    }

    /// Byte offset inside Buffer 0 where storage slot `slot` lives.
    pub fn storage_slot_write_offset(&self, slot: u32) -> Option<u64> {
        (slot < self.sampled_count).then(|| {
            self.set2_base_offset
                + self.set2_binding_offset
                + u64::from(slot) * self.storage_image_size
        })
    }

    /// Descriptor buffer indices `[set0, set1, set2]` for `cmd_set_descriptor_buffer_offsets`.
    pub fn set_buffer_indices(&self) -> [u32; 3] {
        [
            self.set0_buffer_index,
            self.set1_buffer_index,
            self.set2_buffer_index,
        ]
    }

    /// Aligned byte offsets `[set0, set1, set2]` for `cmd_set_descriptor_buffer_offsets`.
    pub fn set_offsets(&self, param_byte_offset: u64, slice_bytes: u64) -> [u64; 3] {
        [
            self.set0_offset_for_param_bytes(param_byte_offset, slice_bytes),
            self.set1_base_offset,
            self.set2_base_offset,
        ]
    }
}
