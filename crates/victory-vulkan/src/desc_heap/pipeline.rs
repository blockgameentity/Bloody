//! Heap-form compute pipelines (`VICTORY_DESC_HEAP=1`): made with
//! `PipelineCreateFlags2::DESCRIPTOR_HEAP_EXT`, no layout, and a mapping for
//! every legacy binding the module still declares.
//!
//! First slice: the parameter block (set 0, binding 0, the translator's u64
//! root-argument SSBO) is a `PUSH_ADDRESS` at push offset 0, so a dispatch
//! pushes the slice's device address with `vkCmdPushDataEXT` instead of binding
//! a descriptor buffer with a dynamic offset. A module that still declares Set 1
//! or Set 2 (sampled/storage image arrays) is not handled yet and must keep the
//! legacy pipeline ([`needs_legacy`]): mapping those needs the reserved heap
//! region of `docs/design/descheap.md`.

use ash::{ext::descriptor_heap as ext, vk};

use crate::device::{Device, ShaderModule};

/// Push data size of the block address.
pub const PUSH_BYTES: usize = 8;

/// Whether `spirv` declares a descriptor set other than set 0 and so cannot be
/// made as a heap pipeline by this slice. Module words, as `OpDecorate`s are
/// scanned for `DescriptorSet` (decoration 34) with a value above 0.
pub fn needs_legacy(spirv: &[u32]) -> bool {
    let mut i = 5;
    while i < spirv.len() {
        let word = spirv[i];
        let (op, len) = (word & 0xffff, (word >> 16) as usize);
        if len == 0 {
            return true;
        }
        if op == 71 && len >= 4 {
            let (dec, val) = (spirv.get(i + 2).copied(), spirv.get(i + 3).copied().unwrap_or(0));
            // Sets 0, 1 and 2 are mapped; any other set, or a binding other
            // than 0, has no mapping.
            if (dec == Some(34) && val > 2) || (dec == Some(33) && val > 0) {
                return true;
            }
        }
        i += len;
    }
    false
}

static HEAP_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn heap_set() -> &'static parking_lot::RwLock<crate::descriptor::fx::FxHashSet<u64>> {
    static SET: std::sync::OnceLock<parking_lot::RwLock<crate::descriptor::fx::FxHashSet<u64>>> =
        std::sync::OnceLock::new();
    SET.get_or_init(Default::default)
}

/// Records `pipeline` as a heap pipeline (no layout; block by push data).
pub fn register(pipeline: vk::Pipeline) {
    use ash::vk::Handle as _;
    if heap_set().write().insert(pipeline.as_raw()) {
        HEAP_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Forgets a destroyed heap pipeline.
pub fn unregister(pipeline: vk::Pipeline) {
    use ash::vk::Handle as _;
    if heap_set().write().remove(&pipeline.as_raw()) {
        HEAP_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Whether `pipeline` was made by [`make_raw`] and registered.
pub fn is_heap(pipeline: vk::Pipeline) -> bool {
    use ash::vk::Handle as _;
    if HEAP_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    heap_set().read().contains(&pipeline.as_raw())
}

/// A made heap compute pipeline: destroyed on drop.
pub struct HeapPipeline {
    device: crate::device::DeviceTable,
    api: ext::Device,
    pipeline: vk::Pipeline,
}

impl HeapPipeline {
    /// Makes the pipeline for `module`. Errors when the extension is not on the
    /// device; the caller keeps the legacy pipeline then.
    pub fn compute(device: &Device, module: &ShaderModule) -> Result<HeapPipeline, String> {
        let api = super::loader(device)?;
        let raw = device.device().clone();
        let pipeline = make_raw(&raw, module.handle())?;
        Ok(HeapPipeline { device: crate::device::DeviceTable::of(&raw), api, pipeline })
    }
}

/// The block-mapped heap compute pipeline of `module`, from raw handles (the
/// device gates have no `victory` device).
pub fn make_raw(raw: &ash::Device, module: vk::ShaderModule) -> Result<vk::Pipeline, String> {
    make_raw_inline(raw, module, None)
}

/// [`make_raw`] for a module given as inline code (no `VkShaderModule`).
pub fn make_raw_inline(
    raw: &ash::Device,
    module: vk::ShaderModule,
    inline: Option<&[u32]>,
) -> Result<vk::Pipeline, String> {
    {
        let sets = |set, resource_mask, base: u32| vk::DescriptorSetAndBindingMappingEXT {
            descriptor_set: set,
            first_binding: 0,
            binding_count: 1,
            resource_mask,
            source: vk::DescriptorMappingSourceEXT::HEAP_WITH_CONSTANT_OFFSET,
            source_data: vk::DescriptorMappingSourceDataEXT {
                constant_offset: vk::DescriptorMappingSourceConstantOffsetEXT {
                    heap_offset: base * 32,
                    heap_array_stride: 32,
                    // One shared sampler: sampler heap slot 0, array stride 0.
                    sampler_heap_offset: 0,
                    sampler_heap_array_stride: 0,
                    ..Default::default()
                },
            },
            ..Default::default()
        };
        let mapping = [
            vk::DescriptorSetAndBindingMappingEXT {
                descriptor_set: 0,
                first_binding: 0,
                binding_count: 1,
                resource_mask: vk::SpirvResourceTypeFlagsEXT::READ_WRITE_STORAGE_BUFFER
                    | vk::SpirvResourceTypeFlagsEXT::READ_ONLY_STORAGE_BUFFER,
                source: vk::DescriptorMappingSourceEXT::PUSH_ADDRESS,
                source_data: vk::DescriptorMappingSourceDataEXT { push_address_offset: 0 },
                ..Default::default()
            },
            sets(1, vk::SpirvResourceTypeFlagsEXT::COMBINED_SAMPLED_IMAGE, super::sets::SET1_BASE),
            sets(
                2,
                vk::SpirvResourceTypeFlagsEXT::READ_ONLY_IMAGE | vk::SpirvResourceTypeFlagsEXT::READ_WRITE_IMAGE,
                super::sets::SET2_BASE,
            ),
        ];
        let mut mapping_info =
            vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(&mapping);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut smci = inline.map(|code| vk::ShaderModuleCreateInfo::default().code(code));
        if let Some(ref mut smci) = smci {
            mapping_info.p_next = std::ptr::from_mut(smci).cast();
        }
        stage.p_next = std::ptr::from_mut(&mut mapping_info).cast();
        let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(vk::PipelineCreateFlags2KHR::DESCRIPTOR_HEAP_EXT);
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage);
        info.p_next = std::ptr::from_mut(&mut flags).cast();
        // SAFETY: the stage borrows a live module and the mapping outlives the
        // call; a heap pipeline has no layout.
        let made = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, e)| format!("vkCreateComputePipelines (heap): {e}"))?;
        Ok(made[0])
    }
}

impl HeapPipeline {

    /// The raw pipeline.
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// Records the bind: pipeline, both heaps, and the block address push.
    ///
    /// # Safety
    /// `cb` must be recording on this device; the heaps must be live.
    pub unsafe fn bind(
        &self,
        cb: vk::CommandBuffer,
        heaps: &(vk::BindHeapInfoEXT<'_>, vk::BindHeapInfoEXT<'_>),
        block_address: u64,
    ) {
        let bytes = block_address.to_le_bytes();
        let push = vk::PushDataInfoEXT {
            offset: 0,
            data: vk::HostAddressRangeConstEXT {
                address: bytes.as_ptr().cast(),
                size: PUSH_BYTES,
                _marker: std::marker::PhantomData,
            },
            ..Default::default()
        };
        // SAFETY: the caller's contract.
        unsafe {
            self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.api.cmd_bind_resource_heap(cb, &heaps.0);
            self.api.cmd_bind_sampler_heap(cb, &heaps.1);
            self.api.cmd_push_data(cb, &push);
        }
    }
}

impl Drop for HeapPipeline {
    fn drop(&mut self) {
        // SAFETY: made by this device; the owner guarantees the GPU is done.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

/// Whether `spirv` declares `DescriptorHeapEXT` (capability 5128), i.e. is a
/// heap-form module whose sampler constants are sampler heap slots.
pub fn declares_heap(spirv: &[u32]) -> bool {
    let mut i = 5;
    while i < spirv.len() {
        let (op, len) = (spirv[i] & 0xffff, (spirv[i] >> 16) as usize);
        if len == 0 {
            return false;
        }
        if op == 17 && spirv.get(i + 1) == Some(&5128) {
            return true;
        }
        // Capabilities, extensions and imports come before the memory model.
        if op == 14 {
            return false;
        }
        i += len;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::needs_legacy;

    fn module(decorations: &[(u32, u32)]) -> Vec<u32> {
        let mut m = vec![0x0723_0203, 0x10600, 0, 1, 0];
        for &(target, set) in decorations {
            m.extend([4 << 16 | 71, target, 34, set]);
        }
        m
    }

    #[test]
    fn sets_zero_to_two_binding_zero_are_mapped() {
        assert!(!needs_legacy(&module(&[(5, 0)])));
        assert!(!needs_legacy(&module(&[(5, 0), (6, 1), (7, 2)])));
        assert!(needs_legacy(&module(&[(6, 3)])));
        let mut binding = module(&[(5, 0)]);
        binding.extend([4 << 16 | 71, 5, 33, 1]);
        assert!(needs_legacy(&binding));
    }
}
