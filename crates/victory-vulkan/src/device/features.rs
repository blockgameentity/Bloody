//! What this adapter offers: the features and extensions the backend asks
//! for, queried once so a device is created from facts rather than hopes.
//!
//! Split out of `create.rs` for the line cap; nothing here creates anything.

use ash::vk;

use super::dynamic_state;
pub use super::dynamic_state::Eds3;

/// Which optional device extensions and core version features the backend got,
/// so a caller can tell a fast path from the fallback rather than assuming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extensions {
    /// `shaderDemoteToHelperInvocation` (core 1.3), enabled with a 1.4 device.
    pub demote_to_helper: bool,
    /// `VK_KHR_buffer_device_address`: a heap can report a GPU address.
    pub buffer_device_address: bool,
    /// `VK_EXT_descriptor_buffer`: a descriptor heap can live in a buffer.
    pub descriptor_buffer: bool,
    /// `VK_EXT_descriptor_heap` (P1's fast path): a resource heap that *is*
    /// memory, so a title heap index is our heap index with no set, no ring
    /// and no stamping. Hidden by `VICTORY_CAPS_MASK=descriptor_heap` so the
    /// descriptor-buffer fallback is measurable on this card.
    pub descriptor_heap: bool,
    /// `VK_KHR_shader_untyped_pointers`: what makes `OpUntypedVariableKHR` and
    /// `OpUntypedAccessChainKHR` legal, which is how a shader indexes a
    /// descriptor heap (G4's form, `gates/g4_shader.rs`). Only the gate asked
    /// for it until P1; without it a heap-indexed shader cannot be created.
    pub shader_untyped_pointers: bool,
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
    pub mirror_clamp: bool,
    pub filter_minmax: bool,
    /// `VK_EXT_external_memory_dma_buf` with `VK_KHR_external_memory_fd`.
    pub dma_buf: bool,
    /// `VK_EXT_external_memory_host`: a page of the title's own memory can be
    /// imported as a `VkDeviceMemory`.
    pub external_memory_host: bool,
    /// `VK_EXT_full_screen_exclusive` (Windows only): a swapchain may ask for
    /// application-controlled exclusive full screen. Off unless `VICTORY_FULLSCREEN_EXCLUSIVE` asks.
    pub full_screen_exclusive: bool,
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
    /// Vulkan 1.4 `maintenance4`: `vkGetDeviceImageMemoryRequirements`,
    /// which sizes an image before it is created (`PLAN.md` §10).
    pub maintenance4: bool,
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
    /// `VK_KHR_pipeline_binary` with `pipelineBinaries` enabled (P11).
    pub pipeline_binary: bool,
    /// `VK_EXT_mesh_shader` with `meshShader` enabled (P12).
    pub mesh_shader: bool,
    /// `shaderFloat16` (1/64 rate on Pascal; `VICTORY_F16=f32` lowers packed f16 ALU to singles).
    pub shader_float16: bool,
    /// `VK_EXT_fragment_shader_interlock` with `fragmentShaderPixelInterlock` enabled: a primitive-ordered
    /// pixel program (`victory_shader::interlock`) may be created.
    pub fragment_shader_interlock: bool,
    /// `dualSrcBlend` enabled: `SRC1_*` blend factors read a pixel shader's `Location 0 Index 1`.
    pub dual_src_blend: bool,
    /// `depthBiasClamp` enabled: `vkCmdSetDepthBias` may bound the bias.
    pub depth_bias_clamp: bool,
    /// `VK_EXT_extended_dynamic_state` (core 1.3): cull, front face, topology,
    /// depth and stencil state, vertex strides as commands.
    pub extended_dynamic_state: bool,
    /// `VK_EXT_extended_dynamic_state2`: depth bias enable, primitive restart.
    pub extended_dynamic_state2: bool,
    /// ... and its `vkCmdSetLogicOpEXT`.
    pub extended_dynamic_state2_logic_op: bool,
    /// `VK_EXT_extended_dynamic_state3`: which of the ten bits the plan needs
    /// were enabled (blend enable/equation, write mask, polygon mode, ...).
    pub eds3: Eds3,
    /// `VK_EXT_vertex_input_dynamic_state`: `vkCmdSetVertexInputEXT`.
    pub vertex_input_dynamic_state: bool,
    /// `VK_EXT_dynamic_rendering_unused_attachments`: a pipeline need not name
    /// the formats of attachments it does not write.
    pub dynamic_rendering_unused_attachments: bool,
    /// `VK_EXT_graphics_pipeline_library` (with `VK_KHR_pipeline_library`).
    pub graphics_pipeline_library: bool,
    /// `graphicsPipelineLibraryFastLinking`: linking libraries is cheap.
    pub gpl_fast_linking: bool,
    /// `graphicsPipelineLibraryIndependentInterpolationDecoration`.
    pub gpl_independent_interpolation_decoration: bool,
    /// `VK_EXT_shader_object`.
    pub shader_object: bool,
    /// `VK_EXT_depth_clip_enable`.
    pub depth_clip_enable: bool,
    /// `VK_EXT_depth_bias_control`: a bias stated as a depth value rather than
    /// through the implementation's own scaling (`raster::bias`).
    pub depth_bias_control: bool,
    /// ... and its `depthBiasExact`, without which an implementation may still
    /// approximate the number it was given.
    pub depth_bias_exact: bool,
    /// Core 1.3 `pipelineCreationCacheControl`.
    pub pipeline_creation_cache_control: bool,
    /// EDS3 `dynamicPrimitiveTopologyUnrestricted`.
    pub dynamic_primitive_topology_unrestricted: bool,
    /// Memory budget/priority, device fault, swapchain maintenance, robust images
    /// (`device/extras.rs`).
    pub extras: super::extras::Extras,
    /// `VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_pipeline` and
    /// `VK_KHR_ray_query` with the feature bits each needs (`ray_tracing.rs`).
    pub ray_tracing: super::ray_tracing::RayTracing,
    /// `residencyNonResidentStrict` with sparse buffer binding enabled.
    pub sparse_strict: bool,
    /// Queried sparse buffer limits and residency features (`sparse_caps.rs`).
    pub sparse: super::sparse_caps::SparseCaps,
}

impl Extensions {
    /// Records the extras (`extras.rs`) that were enabled.
    pub(super) fn with_extras(mut self, extras: super::extras::Extras) -> Self {
        self.extras = extras;
        self
    }

    /// Records the dynamic-state groups that were enabled.
    pub(super) fn with_dynamic(mut self, o: &dynamic_state::Offered) -> Self {
        self.extended_dynamic_state = o.extended_dynamic_state;
        self.extended_dynamic_state2 = o.extended_dynamic_state2;
        self.extended_dynamic_state2_logic_op = o.extended_dynamic_state2_logic_op;
        self.eds3 = o.eds3;
        self.vertex_input_dynamic_state = o.vertex_input_dynamic_state;
        self.dynamic_rendering_unused_attachments = o.dynamic_rendering_unused_attachments;
        self.graphics_pipeline_library = o.graphics_pipeline_library;
        self.gpl_fast_linking = o.gpl_fast_linking;
        self.gpl_independent_interpolation_decoration = o.gpl_independent_interpolation_decoration;
        self.shader_object = o.shader_object;
        self.depth_clip_enable = o.depth_clip_enable;
        self.depth_bias_control = o.depth_bias_control;
        self.depth_bias_exact = o.depth_bias_exact;
        self.pipeline_creation_cache_control = o.pipeline_creation_cache_control;
        self.dynamic_primitive_topology_unrestricted = o.dynamic_primitive_topology_unrestricted;
        self
    }

    /// One line on the dynamic-state side of the device: what a later step may
    /// rely on, and what the adapter did not offer.
    pub fn describe(&self) -> String {
        let flag = |on: bool| if on { "yes" } else { "NO" };
        let off: Vec<&str> = self
            .eds3
            .bits()
            .iter()
            .filter(|(_, on)| !on)
            .map(|(name, _)| *name)
            .collect();
        format!(
            "extended_dynamic_state={} extended_dynamic_state2={} (logic_op={}) \
             extended_dynamic_state3={}/10 (missing: {}) vertex_input_dynamic_state={} \
             dynamic_rendering_unused_attachments={} graphics_pipeline_library={} \
             (fast_linking={}, independent_interpolation={}) shader_object={} \
             depth_clip_enable={} depth_bias_control={} (exact={}) \
             pipeline_creation_cache_control={} \
             dynamic_primitive_topology_unrestricted={} ray_tracing: {}",
            flag(self.extended_dynamic_state),
            flag(self.extended_dynamic_state2),
            flag(self.extended_dynamic_state2_logic_op),
            self.eds3.count(),
            if off.is_empty() {
                "none".to_owned()
            } else {
                off.join(",")
            },
            flag(self.vertex_input_dynamic_state),
            flag(self.dynamic_rendering_unused_attachments),
            flag(self.graphics_pipeline_library),
            flag(self.gpl_fast_linking),
            flag(self.gpl_independent_interpolation_decoration),
            flag(self.shader_object),
            flag(self.depth_clip_enable),
            flag(self.depth_bias_control),
            flag(self.depth_bias_exact),
            flag(self.pipeline_creation_cache_control),
            flag(self.dynamic_primitive_topology_unrestricted),
            self.ray_tracing.describe(),
        )
    }

    /// The two log lines every device logs: the backend's own bits, and the
    /// dynamic-state side (`describe`).
    pub(super) fn log(&self) {
        // The two extension bits decide whether a heap can carry an address
        // and whether a descriptor heap can live in a buffer, so which way
        // they went is the first thing to look at when a pointer model misbehaves.
        tracing::info!(
            buffer_device_address = self.buffer_device_address,
            descriptor_buffer = self.descriptor_buffer,
            descriptor_heap = self.descriptor_heap,
            shader_untyped_pointers = self.shader_untyped_pointers,
            multi_draw = self.multi_draw,
            conditional_rendering = self.conditional_rendering,
            robustness2 = self.robustness2,
            descriptor_indexing = self.descriptor_indexing,
            dma_buf = self.dma_buf,
            vulkan_1_4 = self.vulkan_1_4,
            push_descriptor = self.push_descriptor,
            host_image_copy = self.host_image_copy,
            dynamic_rendering_local_read = self.dynamic_rendering_local_read,
            maintenance5 = self.maintenance5,
            maintenance6 = self.maintenance6,
            pipeline_binary = self.pipeline_binary,
            mesh_shader = self.mesh_shader,
            dual_src_blend = self.dual_src_blend,
            depth_bias_clamp = self.depth_bias_clamp,
            fragment_shader_interlock = self.fragment_shader_interlock,
            sparse_strict = self.sparse_strict,
            sparse_residency_aliased = self.sparse.residency_aliased,
            "device created"
        );
        tracing::info!("device dynamic state: {}", self.describe());
        tracing::info!("device extras: {}", self.extras.describe());
        tracing::info!("device ray tracing: {}", self.ray_tracing.describe());
    }
}

/// The features this adapter offers, queried once.
pub(super) struct Offered {
    pub(super) dynamic_rendering: bool,
    pub(super) synchronization2: bool,
    pub(super) robustness2: bool,
    pub(super) descriptor_indexing: bool,
    pub(super) timeline_semaphore: bool,
    pub(super) shader_int64: bool,
    /// `shaderFloat64`: a translated shader that computes in doubles (`v_add_f64`).
    pub(super) shader_float64: bool,
    shader_resource_min_lod: bool,
    /// `samplerAnisotropy`: a console S# with an anisotropic filter (`VICTORY_SAMPLER_STATE`).
    pub(super) sampler_anisotropy: bool,
    pub(super) mirror_clamp: bool,
    pub(super) filter_minmax: bool,
    /// `hostQueryReset` (Vulkan 1.2): the CPU clears timestamp pools (`timestamps`).
    pub(super) host_query_reset: bool,
    /// `shaderFloat16` (Vulkan 1.2): native `OpCapability Float16` (`vec2<f16>`).
    pub(super) shader_float16: bool,
    pub(super) storage_write_without_format: bool,
    pub(super) storage_read_without_format: bool,
    pub(super) fragment_stores: bool,
    pub(super) vertex_stores: bool,
    /// `geometryShader`: the stage that completes a console rectangle list.
    pub(super) geometry_shader: bool,
    /// `dualSrcBlend`: `VK_BLEND_FACTOR_SRC1_*` in `vkCmdSetColorBlendEquationEXT`.
    pub(super) dual_src_blend: bool,
    /// `depthBiasClamp`: a title's `DepthBiasClamp` (`raster::bias`).
    pub(super) depth_bias_clamp: bool,
    /// `shaderClipDistance`, `shaderCullDistance`: what `exp pos1..` becomes.
    pub(super) clip_distance: bool,
    pub(super) cull_distance: bool,
    /// `independentBlend`: distinct blend state per MRT attachment.
    pub(super) independent_blend: bool,
    pub(super) vulkan_1_4: bool,
    pub(super) push_descriptor: bool,
    pub(super) host_image_copy: bool,
    pub(super) dynamic_rendering_local_read: bool,
    pub(super) maintenance4: bool,
    pub(super) maintenance5: bool,
    pub(super) maintenance6: bool,
    /// `VK_EXT_descriptor_buffer`'s `descriptorBuffer` feature bit.
    pub(super) descriptor_buffer: bool,
    /// `VK_EXT_descriptor_heap`'s `descriptorHeap` feature bit (P1). Queried in
    /// its own chain below, because it is not one of the core 1.4 bits.
    pub(super) descriptor_heap: bool,
    pub(super) index_type_uint8: bool,
    pub(super) vertex_attribute_instance_rate_divisor: bool,
    pub(super) vertex_attribute_instance_rate_zero_divisor: bool,
    pub(super) shader_subgroup_rotate: bool,
    pub(super) shader_float_controls2: bool,
    pub(super) shader_expect_assume: bool,
    pub(super) pipeline_robustness: bool,
    /// `VK_KHR_pipeline_binary`'s extension and feature bit (P11).
    pub(super) pipeline_binary: bool,
    /// `VK_EXT_mesh_shader`'s extension and `meshShader` feature bit (P12).
    pub(super) mesh_shader: bool,
    /// `ray_tracing.rs`: the ray-tracing groups this adapter offers. What the
    /// adapter offers, not what a run may use: `VICTORY_CAPS_MASK` is applied
    /// to the finished `Extensions` (`caps.rs`).
    pub(super) ray_tracing: super::ray_tracing::RayTracing,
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
        if self.storage_write_without_format {
            core = core.shader_storage_image_write_without_format(true);
        }
        if self.storage_read_without_format {
            core = core.shader_storage_image_read_without_format(true);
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
        if self.dual_src_blend {
            core = core.dual_src_blend(true);
        }
        core = core.depth_bias_clamp(self.depth_bias_clamp);
        core = core.shader_clip_distance(self.clip_distance).shader_cull_distance(self.cull_distance);
        if self.independent_blend {
            core = core.independent_blend(true);
        }
        core = core
            .sampler_anisotropy(self.sampler_anisotropy)
            .shader_float64(self.shader_float64)
            .shader_resource_min_lod(self.shader_resource_min_lod);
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

    /// The `VK_KHR_pipeline_binary` feature struct, chained only when its
    /// extension name is enabled too.
    pub(super) fn pipeline_binary_features(
        &self,
    ) -> vk::PhysicalDevicePipelineBinaryFeaturesKHR<'static> {
        vk::PhysicalDevicePipelineBinaryFeaturesKHR::default()
            .pipeline_binaries(self.pipeline_binary)
    }

    /// The `VK_EXT_mesh_shader` feature struct, chained only when its extension
    /// name is enabled too.
    pub(super) fn mesh_shader_features(
        &self,
    ) -> vk::PhysicalDeviceMeshShaderFeaturesEXT<'static> {
        vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(self.mesh_shader)
    }

    /// The `VK_EXT_descriptor_buffer` feature struct, chained when its
    /// extension name and `descriptorBuffer` feature bit are both available.
    pub(super) fn descriptor_buffer_features(
        &self,
    ) -> vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static> {
        vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default()
            .descriptor_buffer(self.descriptor_buffer)
    }

    /// The `VK_EXT_descriptor_heap` feature struct (P1): enabling the
    /// extension's *name* without its feature bit is not a usable device, and
    /// `descriptorHeap` is what every `vkCmdBindResourceHeapEXT` rests on.
    pub(super) fn descriptor_heap_features(
        &self,
    ) -> vk::PhysicalDeviceDescriptorHeapFeaturesEXT<'static> {
        vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default().descriptor_heap(self.descriptor_heap)
    }
}

/// `VK_EXT_descriptor_heap`'s `descriptorHeap` bit, queried in a chain of its
/// own because it is not part of the core 1.4 struct.
fn query_pipeline_binary(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    offered: bool,
) -> bool {
    if !offered {
        return false;
    }
    let mut binaries = vk::PhysicalDevicePipelineBinaryFeaturesKHR::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = std::ptr::from_mut(&mut binaries).cast::<std::ffi::c_void>();
    // SAFETY: `physical` belongs to `instance`, and the feature structs live
    // across this query.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    binaries.pipeline_binaries == vk::TRUE
}

fn query_mesh_shader(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    offered: bool,
) -> bool {
    if !offered {
        return false;
    }
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = std::ptr::from_mut(&mut mesh).cast::<std::ffi::c_void>();
    // SAFETY: `physical` belongs to `instance`, and the feature structs live
    // across this query.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    mesh.mesh_shader == vk::TRUE
}

fn query_descriptor_buffer(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    offered: bool,
) -> bool {
    if !offered {
        return false;
    }
    let mut desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = std::ptr::from_mut(&mut desc_buf).cast::<std::ffi::c_void>();
    // SAFETY: `physical` belongs to `instance`, and `desc_buf` outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    desc_buf.descriptor_buffer == vk::TRUE
}

fn query_descriptor_heap(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    offered: bool,
) -> bool {
    // Without the extension its struct may not be in the chain (`VUID-VkPhysicalDeviceFeatures2-pNext-pNext`).
    if !offered {
        return false;
    }
    let mut heap = vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    query.p_next = std::ptr::from_mut(&mut heap).cast::<std::ffi::c_void>();
    // SAFETY: `physical` came from `instance`, and `heap` outlives the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    heap.descriptor_heap == vk::TRUE
}

pub(super) fn available_features(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Offered {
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
    // Said once: the ray-tracing update-after-bind bit rides on this group.
    let descriptor_indexing = twelve.runtime_descriptor_array == vk::TRUE
        && twelve.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
        && twelve.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE
        && twelve.descriptor_binding_partially_bound == vk::TRUE
        && twelve.descriptor_binding_variable_descriptor_count == vk::TRUE
        && twelve.descriptor_binding_sampled_image_update_after_bind == vk::TRUE;
    let exts = available_extensions(instance, physical);
    Offered {
        dynamic_rendering: thirteen.dynamic_rendering == vk::TRUE,
        synchronization2: thirteen.synchronization2 == vk::TRUE,
        robustness2: robust.null_descriptor == vk::TRUE && robust.robust_buffer_access2 == vk::TRUE,
        timeline_semaphore: twelve.timeline_semaphore == vk::TRUE,
        shader_int64: core.shader_int64 == vk::TRUE && twelve.buffer_device_address == vk::TRUE,
        shader_float64: core.shader_float64 == vk::TRUE,
        shader_resource_min_lod: core.shader_resource_min_lod == vk::TRUE,
        // Only with the switch: the device is otherwise exactly main's.
        sampler_anisotropy: crate::sampler_state::enabled() && core.sampler_anisotropy == vk::TRUE,
        mirror_clamp: crate::sampler_state::enabled() && twelve.sampler_mirror_clamp_to_edge == vk::TRUE,
        filter_minmax: crate::sampler_state::enabled() && twelve.sampler_filter_minmax == vk::TRUE,
        host_query_reset: twelve.host_query_reset == vk::TRUE,
        shader_float16: twelve.shader_float16 == vk::TRUE,
        storage_write_without_format: core.shader_storage_image_write_without_format == vk::TRUE,
        storage_read_without_format: core.shader_storage_image_read_without_format == vk::TRUE,
        fragment_stores: core.fragment_stores_and_atomics == vk::TRUE,
        vertex_stores: core.vertex_pipeline_stores_and_atomics == vk::TRUE,
        geometry_shader: core.geometry_shader == vk::TRUE,
        dual_src_blend: core.dual_src_blend == vk::TRUE,
        depth_bias_clamp: core.depth_bias_clamp == vk::TRUE,
        clip_distance: core.shader_clip_distance == vk::TRUE,
        cull_distance: core.shader_cull_distance == vk::TRUE,
        independent_blend: core.independent_blend == vk::TRUE,
        descriptor_indexing,
        vulkan_1_4: api_1_4,
        push_descriptor: api_1_4 && fourteen.push_descriptor == vk::TRUE,
        // `VICTORY_HOST_IMAGE_COPY=0`: images without `HOST_TRANSFER`, uploads
        // through a staging heap. NVIDIA maps every `HOST_TRANSFER` image into
        // BAR1 and keeps the mapping; tens of thousands of title textures ran
        // BAR1 out ("dmaAllocMapping_GM107: can't alloc VA space").
        host_image_copy: api_1_4
            && fourteen.host_image_copy == vk::TRUE
            && std::env::var("VICTORY_HOST_IMAGE_COPY").as_deref() != Ok("0"),
        dynamic_rendering_local_read: api_1_4 && fourteen.dynamic_rendering_local_read == vk::TRUE,
        // `maintenance4` is core 1.3 (`VkPhysicalDeviceMaintenance4Features`),
        // not one of the 1.4 bits: it is what sizes an image before it is
        // created (`PLAN.md` §10).
        maintenance4: props.api_version >= vk::API_VERSION_1_3
            && crate::instance::requested_version() >= vk::API_VERSION_1_3
            && thirteen.maintenance4 == vk::TRUE,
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
        descriptor_buffer: query_descriptor_buffer(
            instance,
            physical,
            exts.iter().any(|name| name == "VK_EXT_descriptor_buffer"),
        ),
        descriptor_heap: query_descriptor_heap(
            instance,
            physical,
            exts.iter().any(|name| name == "VK_EXT_descriptor_heap"),
        ),
        pipeline_binary: query_pipeline_binary(
            instance,
            physical,
            exts.iter().any(|name| name == "VK_KHR_pipeline_binary"),
        ),
        mesh_shader: query_mesh_shader(
            instance,
            physical,
            exts.iter().any(|name| name == "VK_EXT_mesh_shader"),
        ),
        // A new `p_next` chain of its own (`ray_tracing.rs`): the three
        // ray-tracing structs are not in the 1.4 one above. What comes back is
        // offered, not granted: `VICTORY_CAPS_MASK` hides it afterwards.
        ray_tracing: super::ray_tracing::query(instance, physical, &exts, descriptor_indexing),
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
        .filter_map(|p| p.extension_name_as_c_str().ok().map(|name| name.to_string_lossy().into_owned()))
        .collect()
}
