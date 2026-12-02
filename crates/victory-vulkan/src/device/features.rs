//! What this adapter offers: the features and extensions the backend asks
//! for, queried once so a device is created from facts rather than hopes.
//!
//! Split out of `create.rs` for the line cap; nothing here creates anything.

use ash::vk;

/// Which optional device extensions and core version features the backend got,
/// so a caller can tell a fast path from the fallback rather than assuming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extensions {
    /// `VK_KHR_buffer_device_address`: a heap can report a GPU address.
    pub buffer_device_address: bool,
    /// `VK_EXT_descriptor_buffer`: a descriptor heap can live in a buffer.
    pub descriptor_buffer: bool,
    /// `VK_EXT_multi_draw`: several draws behind one call, which is what a
    /// console command signature that concatenates draw arguments becomes.
    pub multi_draw: bool,
    /// `VK_EXT_conditional_rendering`: a draw or dispatch predicated on a
    /// word in memory, which is a console signature's predication.
    pub conditional_rendering: bool,
    /// `VK_KHR_swapchain`: a surface can be presented through the device.
    pub swapchain: bool,
    /// `VkPhysicalDeviceVulkan13Features::synchronization2`: the recording
    /// layer's barriers go through `vkCmdPipelineBarrier2`.
    pub synchronization2: bool,
    /// `VK_EXT_robustness2`: a null descriptor reads zero and an
    /// out-of-range buffer access is clamped.
    pub robustness2: bool,
    /// `VkPhysicalDeviceVulkan12Features::descriptorIndexing` and the four
    /// rules the console's heaps need.
    pub descriptor_indexing: bool,
    /// `VK_EXT_external_memory_dma_buf` with `VK_KHR_external_memory_fd`.
    pub dma_buf: bool,
    /// `VK_EXT_external_memory_host`: a page of the title's own memory can be
    /// imported as a `VkDeviceMemory`.
    pub external_memory_host: bool,
    /// `VkPhysicalDeviceVulkan13Features::dynamicRendering`.
    pub dynamic_rendering: bool,
    /// The adapter reports Vulkan 1.4 or newer (`vk::API_VERSION_1_4`).
    pub vulkan_1_4: bool,
    /// Vulkan 1.4 `pushDescriptor`: `vkCmdPushDescriptorSet` pushes descriptors
    /// directly into the command buffer without pool allocation.
    pub push_descriptor: bool,
    /// Vulkan 1.4 `hostImageCopy`: direct CPU<->GPU image copies and layout
    /// transitions (`vkCopyMemoryToImage`, `vkCopyImageToMemory`,
    /// `vkTransitionImageLayout`) without staging buffers or queue submits.
    pub host_image_copy: bool,
    /// Vulkan 1.4 `dynamicRenderingLocalRead`: input attachment reads inside
    /// dynamic rendering without ending the pass.
    pub dynamic_rendering_local_read: bool,
    /// Vulkan 1.4 `maintenance5`: inline `VkShaderModuleCreateInfo` in pipeline
    /// stages, `PipelineCreateFlags2`, and relaxed buffer usage rules.
    pub maintenance5: bool,
    /// Vulkan 1.4 `maintenance6`: `vkCmdBindDescriptorSets2`,
    /// `vkCmdPushConstants2`, and null descriptor/handle relaxation.
    pub maintenance6: bool,
    /// Vulkan 1.4 `indexTypeUint8`: 8-bit index buffers.
    pub index_type_uint8: bool,
    /// Vulkan 1.4 `vertexAttributeInstanceRateDivisor`.
    pub vertex_attribute_instance_rate_divisor: bool,
    /// Vulkan 1.4 `shaderSubgroupRotate`.
    pub shader_subgroup_rotate: bool,
    /// Vulkan 1.4 `pipelineRobustness`.
    pub pipeline_robustness: bool,
}

/// The features this adapter offers, queried once.
pub(super) struct Offered {
    pub(super) dynamic_rendering: bool,
    pub(super) synchronization2: bool,
    pub(super) robustness2: bool,
    pub(super) descriptor_indexing: bool,
    pub(super) timeline_semaphore: bool,
    pub(super) shader_int64: bool,
    pub(super) fragment_stores: bool,
    pub(super) vertex_stores: bool,
    /// `geometryShader`: the stage that completes a console rectangle list.
    pub(super) geometry_shader: bool,
    pub(super) vulkan_1_4: bool,
    pub(super) push_descriptor: bool,
    pub(super) host_image_copy: bool,
    pub(super) dynamic_rendering_local_read: bool,
    pub(super) maintenance5: bool,
    pub(super) maintenance6: bool,
    pub(super) index_type_uint8: bool,
    pub(super) vertex_attribute_instance_rate_divisor: bool,
    pub(super) vertex_attribute_instance_rate_zero_divisor: bool,
    pub(super) shader_subgroup_rotate: bool,
    pub(super) shader_float_controls2: bool,
    pub(super) shader_expect_assume: bool,
    pub(super) pipeline_robustness: bool,
}

impl Offered {
    /// The core features (`VkDeviceCreateInfo::pEnabledFeatures`) the backend
    /// enables on this adapter; `want_robust` asks for `robustBufferAccess`.
    pub(super) fn core_features(&self, want_robust: bool) -> vk::PhysicalDeviceFeatures {
        // `shaderInt64`, for the `u64` parameter block and every
        // `OpConvertUToPtr` a translated shader makes. A *core* feature, so it
        // goes in the `VkDeviceCreateInfo::pEnabledFeatures` struct rather than a
        // `p_next` node, and the backend refuses the device without it: a
        // translated shader cannot be created on one.
        let mut core = vk::PhysicalDeviceFeatures::default();
        if want_robust {
            // `robustBufferAccess2` requires `robustBufferAccess`
            // (`VUID-VkPhysicalDeviceRobustness2FeaturesKHR-robustBufferAccess2-04000`):
            // the core bit is in `pEnabledFeatures`, the 2 bit in the chain.
            core = core.robust_buffer_access(true);
        }
        if self.fragment_stores {
            core = core.fragment_stores_and_atomics(true);
        }
        // `VUID-RuntimeSpirv-NonWritable-06341`: a vertex shader's store to the
        // storage buffer at set 0 binding 0 needs `vertexPipelineStoresAndAtomics`,
        // as the fragment case above needs its own bit.
        if self.vertex_stores {
            core = core.vertex_pipeline_stores_and_atomics(true);
        } else {
            tracing::warn!(
                "this adapter has no vertexPipelineStoresAndAtomics, so a vertex shader's storage \
                 buffer store is not enabled: every VUID-RuntimeSpirv-NonWritable-06341 is expected"
            );
        }
        // `geometryShader`: a console rectangle list (topology 17) is three
        // corners whose fourth the hardware completes; the host completes it in a
        // geometry stage (`victory_spirv_emit::rect_gs`).
        if self.geometry_shader {
            core = core.geometry_shader(true);
        }
        if self.shader_int64 {
            core = core.shader_int64(true);
        } else {
            tracing::warn!(
                "this adapter has no shaderInt64 with bufferDeviceAddress, so no translated shader \\
                 can run: a console address is a physical pointer, and the parameter block is u64"
            );
        }
        core
    }

    /// Builds a `VkPhysicalDeviceVulkan14Features` struct enabling every
    /// offered Vulkan 1.4 core feature.
    pub(super) fn vulkan_1_4_features(&self) -> vk::PhysicalDeviceVulkan14Features<'static> {
        vk::PhysicalDeviceVulkan14Features::default()
            .push_descriptor(self.push_descriptor)
            .host_image_copy(self.host_image_copy)
            .dynamic_rendering_local_read(self.dynamic_rendering_local_read)
            .maintenance5(self.maintenance5)
            .maintenance6(self.maintenance6)
            .index_type_uint8(self.index_type_uint8)
            .vertex_attribute_instance_rate_divisor(self.vertex_attribute_instance_rate_divisor)
            .vertex_attribute_instance_rate_zero_divisor(
                self.vertex_attribute_instance_rate_zero_divisor,
            )
            .shader_subgroup_rotate(self.shader_subgroup_rotate)
            .shader_float_controls2(self.shader_float_controls2)
            .shader_expect_assume(self.shader_expect_assume)
            .pipeline_robustness(self.pipeline_robustness)
    }
}

pub(super) fn available_features(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Offered {
    // SAFETY: `physical` was enumerated from `instance`.
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let api_1_4 = props.api_version >= vk::API_VERSION_1_4
        && crate::instance::requested_version() >= vk::API_VERSION_1_4;

    let mut fourteen = vk::PhysicalDeviceVulkan14Features::default();
    let mut thirteen = vk::PhysicalDeviceVulkan13Features::default();
    let mut twelve = vk::PhysicalDeviceVulkan12Features::default();
    let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    // `ash` master has no `push_next`: the chain is a raw `p_next`, built
    // from the tail forward so every node's link is written once.
    if api_1_4 {
        robust.p_next = std::ptr::from_mut(&mut fourteen).cast::<std::ffi::c_void>();
    }
    twelve.p_next = std::ptr::from_mut(&mut robust).cast::<std::ffi::c_void>();
    thirteen.p_next = std::ptr::from_mut(&mut twelve).cast::<std::ffi::c_void>();
    query.p_next = std::ptr::from_mut(&mut thirteen).cast::<std::ffi::c_void>();
    // SAFETY: a physical device the caller's instance listed, and the query
    // structs are locals that outlive the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    let core = query.features;
    Offered {
        dynamic_rendering: thirteen.dynamic_rendering == vk::TRUE,
        synchronization2: thirteen.synchronization2 == vk::TRUE,
        robustness2: robust.null_descriptor == vk::TRUE
            && robust.robust_buffer_access2 == vk::TRUE,
        timeline_semaphore: twelve.timeline_semaphore == vk::TRUE,
        shader_int64: core.shader_int64 == vk::TRUE && twelve.buffer_device_address == vk::TRUE,
        fragment_stores: core.fragment_stores_and_atomics == vk::TRUE,
        vertex_stores: core.vertex_pipeline_stores_and_atomics == vk::TRUE,
        geometry_shader: core.geometry_shader == vk::TRUE,
        descriptor_indexing: twelve.runtime_descriptor_array == vk::TRUE
            && twelve.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && twelve.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE
            && twelve.descriptor_binding_partially_bound == vk::TRUE
            && twelve.descriptor_binding_variable_descriptor_count == vk::TRUE
            && twelve.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
        vulkan_1_4: api_1_4,
        push_descriptor: api_1_4 && fourteen.push_descriptor == vk::TRUE,
        host_image_copy: api_1_4 && fourteen.host_image_copy == vk::TRUE,
        dynamic_rendering_local_read: api_1_4 && fourteen.dynamic_rendering_local_read == vk::TRUE,
        maintenance5: api_1_4 && fourteen.maintenance5 == vk::TRUE,
        maintenance6: api_1_4 && fourteen.maintenance6 == vk::TRUE,
        index_type_uint8: api_1_4 && fourteen.index_type_uint8 == vk::TRUE,
        vertex_attribute_instance_rate_divisor: api_1_4
            && fourteen.vertex_attribute_instance_rate_divisor == vk::TRUE,
        vertex_attribute_instance_rate_zero_divisor: api_1_4
            && fourteen.vertex_attribute_instance_rate_zero_divisor == vk::TRUE,
        shader_subgroup_rotate: api_1_4 && fourteen.shader_subgroup_rotate == vk::TRUE,
        shader_float_controls2: api_1_4 && fourteen.shader_float_controls2 == vk::TRUE,
        shader_expect_assume: api_1_4 && fourteen.shader_expect_assume == vk::TRUE,
        pipeline_robustness: api_1_4 && fourteen.pipeline_robustness == vk::TRUE,
    }
}

pub(super) fn available_extensions(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Vec<String> {
    // SAFETY: a physical device the caller's instance listed; the call fills
    // an output list.
    let Ok(props) = (unsafe { instance.enumerate_device_extension_properties(physical) }) else {
        return Vec::new();
    };
    props
        .into_iter()
        .filter_map(|p| {
            Some(
                p.extension_name_as_c_str()
                    .ok()?
                    .to_string_lossy()
                    .into_owned(),
            )
        })
        .collect()
}
