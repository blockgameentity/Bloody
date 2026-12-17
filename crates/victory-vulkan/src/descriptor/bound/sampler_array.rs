//! Set 1 binding 1: the S# sampler array in the descriptor buffer
//! (`VICTORY_SAMPLER_STATE=1`, `crate::sampler_state`).

use super::*;
use crate::image::Sampler;
use victory_shader::sampler_state::{COMPARE_HALF, SAMPLER_COUNT};

/// Where element 0 of the array is, and how wide an element is.
pub(super) struct SamplerArray {
    /// Bytes from the start of the Set 1 buffer to element 0.
    first: u64,
    size: usize,
    /// The default of the comparison half, kept alive here.
    _compare_default: Sampler,
    registry: crate::sampler_state::Registry,
}

impl SamplerArray {
    /// Queries the binding and fills every element with its default:
    /// `stand_in_sampler` for the plain half, a less-equal comparison one for
    /// the other. `None` when the switch is off.
    pub(super) fn new(
        device: &Device,
        loader: &ash::ext::descriptor_buffer::Device,
        plan: &SetBufferPlan,
        set1: vk::DescriptorSetLayout,
        base: *mut u8,
        stand_in_sampler: vk::Sampler,
    ) -> Result<Option<SamplerArray>, String> {
        if !crate::sampler_state::enabled() {
            return Ok(None);
        }
        let mut p = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut q = vk::PhysicalDeviceProperties2::default();
        q.p_next = std::ptr::from_mut(&mut p).cast();
        // SAFETY: the structs live across the query.
        unsafe {
            device
                .instance()
                .get_physical_device_properties2(device.physical(), &mut q)
        };
        // The array and the combined-image-sampler array both count as samplers
        // in the set: the adapter must allow both (NVIDIA and Pascal report
        // 1M+; a smaller limit turns the switch off with this error).
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut q12 = vk::PhysicalDeviceProperties2::default();
        q12.p_next = std::ptr::from_mut(&mut v12).cast();
        // SAFETY: the structs live across the query.
        unsafe { device.instance().get_physical_device_properties2(device.physical(), &mut q12) };
        let need = SAMPLER_COUNT + crate::pipeline::SAMPLED_COUNT;
        if v12.max_descriptor_set_update_after_bind_samplers < need
            || v12.max_per_stage_descriptor_update_after_bind_samplers < need
        {
            return Err(format!(
                "the adapter allows {} / {} update-after-bind samplers (set / stage), {need} needed",
                v12.max_descriptor_set_update_after_bind_samplers, v12.max_per_stage_descriptor_update_after_bind_samplers
            ));
        }
        let size = p.sampler_descriptor_size;
        if size == 0 || size > 256 {
            return Err(format!("samplerDescriptorSize {size} is unusable"));
        }
        // SAFETY: `set1` was made with the sampler binding when the switch is on.
        let off = unsafe {
            loader.get_descriptor_set_layout_binding_offset(set1, crate::sampler_state::SAMPLER_BINDING)
        };
        let caps = crate::sampler_state::Caps::query(device);
        let compare_default = Sampler::from_info(device, &crate::sampler_state::default_info(true, caps))?;
        let me = SamplerArray {
            first: plan.set1_base_offset + off,
            size,
            _compare_default: compare_default,
            registry: crate::sampler_state::Registry::new(device),
        };
        if me.first + u64::from(SAMPLER_COUNT) * size as u64 > plan.set1_base_offset + plan.set1_size {
            return Err("the sampler array does not fit Set 1".to_owned());
        }
        let encode = |s: vk::Sampler| {
            let mut bytes = [0u8; 256];
            let mut info = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER);
            info.data.p_sampler = &s;
            // SAFETY: `s` outlives the call; `size <= 256` was checked above and
            // `bytes[..size]` has the driver's sampler descriptor size.
            unsafe { loader.get_descriptor(&info, &mut bytes[..size]) };
            bytes
        };
        let (plain, compare) = (encode(stand_in_sampler), encode(me._compare_default.handle()));
        for i in 0..SAMPLER_COUNT {
            let bytes = if i < COMPARE_HALF {
                &plain[..size]
            } else {
                &compare[..size]
            };
            // SAFETY: bounds checked above against Set 1's size.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    base.add((me.first + u64::from(i) * size as u64) as usize),
                    size,
                );
            }
        }
        Ok(Some(me))
    }
}

impl BoundDescriptorBuffers {
    /// Learns S# `words`: makes its samplers and writes them into the array.
    /// Returns how many samplers were new (0 when off or already known).
    pub fn learn_sampler(&self, words: [u32; 4], literal: bool) -> u32 {
        let Some(array) = &self.sampler_array else {
            return 0;
        };
        if crate::desc_heap::asked_once() {
            crate::desc_heap::sampler_slots::learn_bucket(words);
        }
        array.registry.learn(words, literal, |at, s| {
            self.write_sampler(at, s);
        })
    }

    /// How many samplers the S# seen so far made, and the bucket collisions.
    pub fn sampler_stats(&self) -> (usize, u32) {
        self.sampler_array
            .as_ref()
            .map_or((0, 0), |a| (a.registry.made(), a.registry.collisions()))
    }

    /// Lock-free `vkGetDescriptorEXT` write of element `index` of the S#
    /// sampler array; `false` when the switch is off or `index` is out of range.
    pub fn write_sampler(&self, index: u32, sampler: vk::Sampler) -> bool {
        let Some(array) = &self.sampler_array else {
            return false;
        };
        if index >= SAMPLER_COUNT {
            return false;
        }
        let Some(base) = self
            .sampled_buffer
            .as_ref()
            .unwrap_or(&self.resource_buffer)
            .mapped()
        else {
            return false;
        };
        let mut info = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER);
        info.data.p_sampler = &sampler;
        // SAFETY: element `index` lies inside Set 1 (checked in `new`).
        let dst = unsafe { base.add((array.first + u64::from(index) * array.size as u64) as usize) };
        get_descriptor_into(&self.loader, &info, array.size, dst);
        true
    }
}
