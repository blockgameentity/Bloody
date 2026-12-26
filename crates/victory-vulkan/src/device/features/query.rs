//! What the device offers.

use super::*;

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

pub(in crate::device) fn available_features(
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
        ray_tracing: super::super::ray_tracing::query(instance, physical, &exts, descriptor_indexing),
    }
}

pub(in crate::device) fn available_extensions(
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
