//! What this adapter offers: the features and extensions the backend asks
//! for, queried once so a device is created from facts rather than hopes.
//!
//! Split out of `create.rs` for the line cap; nothing here creates anything.

use ash::vk;

/// The features this adapter offers, queried once.
///
/// A feature that is offered but not enabled leaves the entry point the driver
/// resolved for it unusable; asking here is what keeps the backend from calling
/// `vkCmdPipelineBarrier2` on a device that never enabled `synchronization2` —
/// which is a SIGSEGV, not an error.
/// The core features the backend cannot work without, which live in
/// different feature structs: dynamic rendering is Vulkan 1.2's and
/// synchronization 2 is 1.3's.
pub(super) struct Offered {
    pub(super) dynamic_rendering: bool,
    pub(super) synchronization2: bool,
    /// `VK_EXT_robustness2` is available *and* offers `nullDescriptor` and
    /// `robustBufferAccess2`. Both are needed: the first is the unbound
    /// descriptor rule, the second the out-of-range rule, and a driver with
    /// one and not the other cannot be treated as either.
    pub(super) robustness2: bool,
    /// The four descriptor-indexing rules the console's heaps need, all
    /// offered.
    pub(super) descriptor_indexing: bool,
    /// `timelineSemaphore`: what every fence this backend makes needs.
    pub(super) timeline_semaphore: bool,
    /// `shaderInt64` and `bufferDeviceAddress`: the two a translated shader
    /// needs the moment it turns a console address into a physical pointer.
    /// The emitter's parameter block is `u64[]` and every buffer access is an
    /// `OpConvertUToPtr` under `PhysicalStorageBuffer64`, so a device without
    /// `shaderInt64` does not merely draw wrong -- creating the module is
    /// `VUID-VkShaderModuleCreateInfo-pCode-08740`, and the device is lost on
    /// the submission that uses it.
    pub(super) shader_int64: bool,
    /// `fragmentStoresAndAtomics`: a pixel shader writes a storage buffer or
    /// image. A console pixel shader does that as a matter of course (the
    /// title's UAVs are storage buffers here), and without the feature
    /// `vkCreateGraphicsPipelines` is
    /// `VUID-RuntimeSpirv-NonWritable-06340` -- "uses descriptor [Set 0,
    /// Binding 0] (type VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) which is not
    /// marked with NonWritable". The alternative is to declare every one of
    /// them `NonWritable`, which is a lie about what the shader does.
    pub(super) fragment_stores: bool,
    /// `VK_EXT_buffer_device_address` is available *and* offers
    /// `bufferDeviceAddress`.
    ///
    /// `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress` is a different
    /// bit: it satisfies the *KHR* feature, but a module that declares
    /// `SPV_EXT_physical_storage_buffer` is checked against the extension's
    /// own feature struct, which is
    /// `VUID-VkShaderModuleCreateInfo-pCode-08742`.
    pub(super) buffer_device_address_ext: bool,
    /// `vertexPipelineStoresAndAtomics`: a *vertex* shader writes a storage
    /// buffer or image. The emitter translates a console vertex shader's UAV
    /// writes as-is, and without this bit `vkCreateGraphicsPipelines` is
    /// `VUID-RuntimeSpirv-NonWritable-06341`.
    pub(super) vertex_stores: bool,
}

pub(super) fn available_features(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Offered {
    let mut thirteen = vk::PhysicalDeviceVulkan13Features::default();
    let mut twelve = vk::PhysicalDeviceVulkan12Features::default();
    let mut robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut ext_bda = vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    // `ash` master has no `push_next`: the chain is a raw `p_next`, built
    // from the tail forward so every node's link is written once.
    robust.p_next = std::ptr::from_mut(&mut ext_bda).cast::<std::ffi::c_void>();
    twelve.p_next = std::ptr::from_mut(&mut robust).cast::<std::ffi::c_void>();
    thirteen.p_next = std::ptr::from_mut(&mut twelve).cast::<std::ffi::c_void>();
    query.p_next = std::ptr::from_mut(&mut thirteen).cast::<std::ffi::c_void>();
    // SAFETY: a physical device the caller's instance listed, and the query
    // structs are locals that outlive the call.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    // `shaderInt64` is a *core* feature, not a 1.2 struct's: the query above
    // never asked for it, so the backend enabled neither it nor the storage
    // class that needs it.
    let core = query.features;
    Offered {
        // Dynamic rendering was promoted in 1.3, so the 1.3 struct carries
        // it; a 1.2 adapter reports the same bit through the KHR struct.
        dynamic_rendering: thirteen.dynamic_rendering == vk::TRUE,
        synchronization2: thirteen.synchronization2 == vk::TRUE,
        // Both robustness rules, together: a driver with one and not the
        // other cannot carry the console's either.
        robustness2: robust.null_descriptor == vk::TRUE
            && robust.robust_buffer_access2 == vk::TRUE,
        // The indexing rules the console's heaps need, all of them.
        timeline_semaphore: twelve.timeline_semaphore == vk::TRUE,
        shader_int64: core.shader_int64 == vk::TRUE && twelve.buffer_device_address == vk::TRUE,
        fragment_stores: core.fragment_stores_and_atomics == vk::TRUE,
        vertex_stores: core.vertex_pipeline_stores_and_atomics == vk::TRUE,
        // The extension's feature bit is only meaningful when the extension
        // itself is there to be enabled, so both are asked for together.
        buffer_device_address_ext: ext_bda.buffer_device_address == vk::TRUE
            && available_extensions(instance, physical)
                .iter()
                .any(|name| name == "VK_EXT_buffer_device_address"),
        descriptor_indexing: twelve.runtime_descriptor_array == vk::TRUE
            && twelve.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && twelve.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE
            && twelve.descriptor_binding_partially_bound == vk::TRUE
            && twelve.descriptor_binding_variable_descriptor_count == vk::TRUE,
    }
}

pub(super) fn available_extensions(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<String> {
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
