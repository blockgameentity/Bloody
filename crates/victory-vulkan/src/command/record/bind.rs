//! Pipeline and descriptor binds.

use super::*;

/// Pure bind-state transition used by [`CommandBuffer::bind_pipeline`]:
/// a null pipeline clears that bind point's flag even if a non-null pipeline
/// was previously bound on the same command buffer, suppressing subsequent
/// draws/dispatches for the uncompiled pipeline (preventing PBDMA Xid 32).
pub(crate) fn next_bind_state(
    pass_open: bool,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
    is_mesh: bool,
    graphics: bool,
    mesh: bool,
    compute: bool,
) -> (bool, bool, bool) {
    if pipeline == vk::Pipeline::null() {
        if bind_point == vk::PipelineBindPoint::GRAPHICS {
            (false, false, compute)
        } else {
            (graphics, mesh, false)
        }
    } else if bind_point == vk::PipelineBindPoint::GRAPHICS {
        (pass_open, pass_open && is_mesh, compute)
    } else {
        (graphics, mesh, true)
    }
}

/// Whether a compute pipeline bind with a folded sibling may be deferred until dispatch.
/// Heap pipelines are excluded because their parameter block is pushed at bind time.
pub(in crate::command) fn should_defer_fold_bind(lazy_enabled: bool, heap_compute: bool) -> bool {
    lazy_enabled && !heap_compute
}

/// Invalidates compute pipeline, all push constant words, and marks any active
/// folded-sibling binding deferred after an out-of-band raw compute bind/push.
pub(in crate::command) fn invalidate_compute_raw_state(
    state: &mut super::super::state_cache::StateCache,
    fold: &mut Option<crate::wg_fold::Bound>,
) {
    state.invalidate_compute_raw();
    if let Some(bound) = fold.as_mut() {
        bound.invalidate();
    }
}

impl<'a> CommandBuffer<'a> {

    /// Whether the compute pipeline bound now is a heap pipeline.
    pub fn heap_compute(&self) -> bool {
        self.heap_compute.get()
    }

    /// Pushes the parameter block at byte `offset` of the ring to the bound heap
    /// compute pipeline, binding the run's heaps first. Returns false when the
    /// ring or the mirror has no address (nothing recorded).
    pub fn push_heap_block(&self, offset: u64) -> bool {
        let Some(address) = crate::pipeline::parameters_address(offset) else {
            return false;
        };
        let Some(heaps) = crate::desc_heap::bind_infos() else {
            return false;
        };
        let Ok(api) = crate::desc_heap::loader(self.backend_device()) else {
            return false;
        };
        self.state.borrow_mut().invalidate_push();
        let bytes = address.to_le_bytes();
        let push = ash::vk::PushDataInfoEXT {
            offset: 0,
            data: ash::vk::HostAddressRangeConstEXT {
                address: bytes.as_ptr().cast(),
                size: bytes.len(),
                _marker: std::marker::PhantomData,
            },
            ..Default::default()
        };
        // SAFETY: recording is open, the extension is enabled, the heaps live as
        // long as the run, and `bytes` outlives the call.
        unsafe {
            api.cmd_bind_resource_heap(self.raw(), &heaps.0);
            api.cmd_bind_sampler_heap(self.raw(), &heaps.1);
            api.cmd_push_data(self.raw(), &push);
        }
        true
    }

    /// Binds a compute pipeline: `bind_pipeline` with the point fixed.
    pub fn bind_compute_pipeline(&self, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        self.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline, layout);
    }

    /// Writes `constants` into the layout's push constant range, as the
    /// bytes Vulkan takes: the `u32`s a shader declares, not a packed buffer.
    pub fn push_constants(
        &self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        constants: &[u32],
    ) {
        // A null layout is the same fault as a null pipeline, one call later:
        // `vkCmdPushConstants` walks the layout's ranges, and the driver reads
        // through the null handle. It is also the *usual* case once a bind has
        // been dropped, because the caller that binds a pipeline the device
        // could not make pushes its constants next.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(stages = ?stages, "push constants for a null layout were dropped");
            return;
        }
        if constants.is_empty() {
            return;
        }
        if let Some(word) = super::super::quad_mask::word_of(stages, offset, constants) {
            self.quad_mask.set(Some((layout, word)));
        }
        let bytes: &[u8] = bytemuck::cast_slice(constants);
        if super::super::state_cache::enabled()
            && self
                .state
                .borrow_mut()
                .same_or_set_push_constants(layout, stages, offset, bytes)
        {
            return;
        }
        // SAFETY: recording is open; `cast_slice` only reinterprets the
        // `u32`s as bytes, which are the same bytes in the same order.
        unsafe {
            self.device
                .device()
                .cmd_push_constants(self.buffer, layout, stages, offset, bytes);
        }
    }

    /// Binds the resource and sampler descriptor heaps
    /// (`VK_EXT_descriptor_heap`), so a title heap index is a shader-visible
    /// index with no descriptor set in between (P1).
    ///
    /// Dropped when the extension is not enabled: the entry points exist only
    /// on a device that asked for them, and a call on one that did not is a
    /// null dispatch rather than a validation message.
    pub fn bind_heaps(
        &self,
        resources: &ash::vk::BindHeapInfoEXT<'_>,
        samplers: &ash::vk::BindHeapInfoEXT<'_>,
    ) {
        let device = self.backend_device();
        if !device.extensions.descriptor_heap {
            tracing::warn!(
                "descriptor heaps for a device without VK_EXT_descriptor_heap were dropped"
            );
            return;
        }
        let Ok(api) = crate::desc_heap::loader(device) else {
            return;
        };
        // SAFETY: recording is open, the extension is enabled, and both
        // `BindHeapInfoEXT` borrow for the call. The sampler heap is a
        // separate call in this extension, so it follows.
        unsafe {
            api.cmd_bind_resource_heap(self.raw(), resources);
            api.cmd_bind_sampler_heap(self.raw(), samplers);
        }
        crate::stats::heaps_bound();
    }

    /// Binds descriptor sets starting at `first_set`.
    pub fn bind_descriptor_sets(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        // As above: a null layout here is a null dereference inside the
        // driver's validation-free path, and it is how the device is lost.
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(
                ?bind_point,
                "descriptor sets for a null layout were dropped"
            );
            return;
        }
        if sets.is_empty() {
            return;
        }
        if super::super::state_cache::enabled() {
            let mut state = self.state.borrow_mut();
            let skip = if super::super::state_cache::ext_enabled() {
                state.same_or_set_desc_sets_ext(bind_point, layout, first_set, sets, dynamic_offsets)
            } else {
                state.same_or_set_desc_sets(bind_point, layout, first_set, sets, dynamic_offsets)
            };
            if skip {
                return;
            }
        }
        // SAFETY: recording is open; the sets came from a layout compatible
        // with `layout`, which pairing them at bind time makes the caller's
        // one obligation.
        unsafe {
            self.device.device().cmd_bind_descriptor_sets(
                self.buffer,
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            );
        }
    }

    /// Pushes a single storage-buffer descriptor directly into the command
    /// buffer using Vulkan 1.4 `pushDescriptor` (`vkCmdPushDescriptorSet`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_descriptor_buffer(
        &self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        binding: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        range: vk::DeviceSize,
    ) {
        if layout == vk::PipelineLayout::null() {
            tracing::warn!(?bind_point, "push descriptor for a null layout was dropped");
            return;
        }
        self.state.borrow_mut().invalidate_desc_sets(bind_point);
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(range)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info)];
        // SAFETY: recording is open, `pushDescriptor` is enabled on this
        // device, `layout` declares `set` with `PUSH_DESCRIPTOR`, and `info`
        // outlives the call.
        unsafe {
            self.device.device().cmd_push_descriptor_set(
                self.buffer,
                bind_point,
                layout,
                set,
                &writes,
            );
        }
    }
}
