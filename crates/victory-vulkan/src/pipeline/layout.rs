//! The pipeline layout and its descriptor set layouts.

use super::*;

/// The bindings a pipeline layout offers: the parameter block, and the
/// sampled-image array a shader that samples a texture reads.
///
/// A shader with no root parameters declares no block; an unused binding in
/// a layout is legal, so this is stated once rather than per module.
pub fn bindings() -> Vec<vk::DescriptorSetLayoutBinding<'static>> {
    vec![
        vk::DescriptorSetLayoutBinding::default()
            .binding(PARAMETERS_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(SAMPLED_BINDING)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(SAMPLED_COUNT)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(STORAGE_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(SAMPLED_COUNT)
            .stage_flags(vk::ShaderStageFlags::ALL),
    ]
}

/// Descriptor type for Set 0 (`PARAMETERS_SET`): `STORAGE_BUFFER` under
/// `VK_EXT_descriptor_buffer` (`VUID-VkDescriptorSetLayoutCreateInfo-flags-08005`
/// forbids `_DYNAMIC` types) or `pushDescriptor` (`VUID-...-00280`), else
/// `STORAGE_BUFFER_DYNAMIC`.
pub fn set0_descriptor_type(descriptor_buffer: bool, push_parameters: bool) -> vk::DescriptorType {
    if descriptor_buffer || push_parameters {
        vk::DescriptorType::STORAGE_BUFFER
    } else {
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    }
}

/// `VkDescriptorSetLayoutCreateFlags` for `set_index` (`0`, `1`, or `2`).
///
/// Under `VK_EXT_descriptor_buffer`, every set carries `DESCRIPTOR_BUFFER_EXT`
/// (`VUID-VkPipelineLayoutCreateInfo-pSetLayouts-08008`) and omits
/// `UPDATE_AFTER_BIND_POOL` (`-08002`) and `PUSH_DESCRIPTOR` (`-08001`).
pub fn set_layout_create_flags(
    set_index: u32,
    descriptor_buffer: bool,
    push_parameters: bool,
    descriptor_indexing: bool,
) -> vk::DescriptorSetLayoutCreateFlags {
    if descriptor_buffer {
        return vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT;
    }
    if set_index == PARAMETERS_SET && push_parameters {
        return vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR;
    }
    if (set_index == SAMPLED_SET || set_index == STORAGE_SET) && descriptor_indexing {
        return vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
    }
    vk::DescriptorSetLayoutCreateFlags::empty()
}

/// `VkDescriptorBindingFlags` for `set_index` when `descriptor_indexing` is on.
///
/// Under `VK_EXT_descriptor_buffer`, `UPDATE_AFTER_BIND` is forbidden
/// (`VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-flags-08003`); only
/// `PARTIALLY_BOUND` is attached to Set 1 and Set 2.
pub fn set_binding_flags(
    set_index: u32,
    descriptor_buffer: bool,
    descriptor_indexing: bool,
) -> Option<vk::DescriptorBindingFlags> {
    if !descriptor_indexing || (set_index != SAMPLED_SET && set_index != STORAGE_SET) {
        return None;
    }
    if descriptor_buffer {
        Some(vk::DescriptorBindingFlags::PARTIALLY_BOUND)
    } else {
        Some(
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
        )
    }
}

static DESCRIPTOR_BUFFER_FALLBACK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Returns the device's descriptor-buffer properties when `VK_EXT_descriptor_buffer`
/// is active and can host title sets.
fn descriptor_buffer_props(device: &Device) -> Option<crate::descriptor::bound::Properties> {
    if DESCRIPTOR_BUFFER_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
        || !crate::descriptor::bound::enabled_on_device(device)
    {
        return None;
    }
    crate::descriptor::bound::Properties::query(device)
        .ok()
        .filter(|p| p.can_host_title_sets(PARAMETERS_SLICES, SAMPLED_COUNT))
}

/// Whether `device` should create title layouts & pipelines with
/// `VK_EXT_descriptor_buffer` (`VICTORY_DESCRIPTOR_BUFFER != 0` and driver
/// properties satisfy Set 0 / Set 1 / Set 2 limits).
pub fn descriptor_buffer_active(device: &Device) -> bool {
    descriptor_buffer_props(device).is_some()
}

/// Set 1 binding 1: the S# sampler array (`sampler_state`).
fn samplers_binding() -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(crate::sampler_state::SAMPLER_BINDING)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .descriptor_count(victory_shader::sampler_state::SAMPLER_COUNT)
        .stage_flags(vk::ShaderStageFlags::ALL)
}

fn create_title_set_layouts(
    device: &Device,
    use_descriptor_buffer: bool,
    push_parameters: bool,
) -> Result<Vec<vk::DescriptorSetLayout>, String> {
    let wanted = bindings();
    let mut sets = Vec::with_capacity(wanted.len());
    for (set_index, binding) in wanted.iter().enumerate() {
        let mut b = *binding;
        if set_index == PARAMETERS_SET as usize {
            b.descriptor_type = set0_descriptor_type(use_descriptor_buffer, push_parameters);
        }
        // Set 1 also carries the S# sampler array when `VICTORY_SAMPLER_STATE=1`.
        let with_samplers = set_index == SAMPLED_SET as usize
            && use_descriptor_buffer
            && crate::sampler_state::enabled();
        let sampler_binding = samplers_binding();
        let both = [b, sampler_binding];
        let one_only = [b];
        let one: &[vk::DescriptorSetLayoutBinding<'_>] = if with_samplers { &both } else { &one_only };
        let create_flags = set_layout_create_flags(
            set_index as u32,
            use_descriptor_buffer,
            push_parameters,
            device.extensions.descriptor_indexing,
        );
        let mut set_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(one)
            .flags(create_flags);
        let binding_flag = set_binding_flags(
            set_index as u32,
            use_descriptor_buffer,
            device.extensions.descriptor_indexing,
        );
        let flag = binding_flag.unwrap_or_else(vk::DescriptorBindingFlags::empty);
        let flags_both = [flag, vk::DescriptorBindingFlags::PARTIALLY_BOUND];
        let flags_one = [flag];
        let flags_arr: &[vk::DescriptorBindingFlags] = if with_samplers { &flags_both } else { &flags_one };
        let mut partial =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(flags_arr);
        if binding_flag.is_some() {
            partial.p_next = set_info.p_next;
            set_info.p_next = std::ptr::from_mut(&mut partial).cast();
        }
        // SAFETY: the create info borrows `one` and `flags_arr`, which live
        // for the call, and the device outlives every set made here.
        let set = match unsafe {
            device
                .device()
                .create_descriptor_set_layout(&set_info, None)
        } {
            Ok(set) => set,
            Err(e) => {
                for set in sets {
                    // SAFETY: created above and owned here.
                    unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                }
                return Err(format!("vkCreateDescriptorSetLayout: {e}"));
            }
        };
        sets.push(set);
    }
    Ok(sets)
}

/// The push-constant ranges declared by [`Layout::new`]. Stage masks stay
/// disjoint (`quad_mask` is `FRAGMENT`, `wg_fold` is `COMPUTE`) so both can be
/// active together (`VUID-VkPipelineLayoutCreateInfo-pPushConstantRanges-00292`),
/// and `wg_fold` is only declared when `max_push_constants_size` covers it
/// (`VUID-VkPushConstantRange-size-00299`).
pub(crate) fn title_push_ranges(
    quad_mask_on: bool,
    wg_fold_on: bool,
    max_push_constants_size: u32,
) -> ([vk::PushConstantRange; 2], usize, bool) {
    let mut ranges = [vk::PushConstantRange::default(); 2];
    let mut len = 0;
    if quad_mask_on {
        ranges[len] = crate::command::quad_mask_range();
        len += 1;
    }
    let wg_fold_push = wg_fold_on
        && crate::wg_fold::X_PUSH_OFFSET.saturating_add(crate::wg_fold::X_PUSH_SIZE)
            <= max_push_constants_size;
    if wg_fold_push {
        ranges[len] = crate::wg_fold::push_range();
        len += 1;
    }
    (ranges, len, wg_fold_push)
}

/// A pipeline layout: the descriptor sets and push constants a pipeline
/// binds.
pub struct Layout {
    pub(super) device: crate::device::DeviceTable,
    pub(super) layout: vk::PipelineLayout,
    pub(super) sets: Vec<vk::DescriptorSetLayout>,
    pub(super) push_parameters: bool,
    pub(super) descriptor_buffer: bool,
    pub(super) wg_fold_push: bool,
}

impl Layout {
    /// The layout every emitted module matches.
    ///
    /// Uses `VK_EXT_descriptor_buffer` on all three sets (Set 0/1/2) by default
    /// when supported and `VICTORY_DESCRIPTOR_BUFFER != 0`. Otherwise falls back
    /// cleanly to Vulkan 1.4 `pushDescriptor` (or pooled `STORAGE_BUFFER_DYNAMIC`)
    /// + `VkDescriptorSet`s for Set 1 and Set 2.
    pub fn new(device: &Device) -> Result<Layout, String> {
        let db_props = descriptor_buffer_props(device);
        let mut use_descriptor_buffer = db_props.is_some();
        // `VICTORY_PUSH_DESCRIPTORS=0`: use pooled descriptor sets for the
        // parameter block instead of Vulkan 1.4's push descriptors (fallback path).
        let want_push = device.extensions.push_descriptor
            && std::env::var_os("VICTORY_PUSH_DESCRIPTORS").is_none_or(|v| v != "0");
        let mut push_parameters = !use_descriptor_buffer && want_push;
        let mut sets = create_title_set_layouts(device, use_descriptor_buffer, push_parameters)?;
        if let Some(props) = db_props {
            let plan_ok = crate::descriptor::bound::SetBufferPlan::from_layouts(
                device,
                props,
                sets[0],
                sets[1],
                sets[2],
                PARAMETERS_SLICES,
                SAMPLED_COUNT,
            );
            if let Err(why) = plan_ok {
                tracing::warn!(
                    %why,
                    "VK_EXT_descriptor_buffer layout exceeds driver limits; falling back to VkDescriptorSet"
                );
                DESCRIPTOR_BUFFER_FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
                for set in sets {
                    // SAFETY: created above and owned here.
                    unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                }
                use_descriptor_buffer = false;
                push_parameters = want_push;
                sets = create_title_set_layouts(device, false, push_parameters)?;
            }
        }
        // SAFETY: plain physical-device property query on this device's adapter.
        let max_push_bytes = unsafe {
            device
                .instance()
                .get_physical_device_properties(device.physical())
        }
        .limits
        .max_push_constants_size;
        let (push_ranges, push_len, wg_fold_push) = title_push_ranges(
            crate::command::quad_mask_dynamic(),
            crate::wg_fold::enabled(),
            max_push_bytes,
        );
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        if push_len > 0 {
            info = info.push_constant_ranges(&push_ranges[..push_len]);
        }
        // SAFETY: all set layouts were created just above and live until
        // this layout's `Drop`; the create info borrows them for the call.
        let layout = match unsafe { device.device().create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(e) => {
                for set in sets {
                    // SAFETY: created above and owned here.
                    unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                }
                return Err(format!("vkCreatePipelineLayout: {e}"));
            }
        };
        Ok(Layout {
            device: crate::device::DeviceTable::of(device.device()),
            layout,
            sets,
            push_parameters,
            descriptor_buffer: use_descriptor_buffer,
            wg_fold_push,
        })
    }

    /// A layout from a translated root signature
    /// ([`crate::signature::Signature::lower`]): the bindings a title's
    /// parameters became, and the push-constant range its inline blocks
    /// asked for.
    ///
    /// This is where the translation stops being a description and becomes
    /// the object a pipeline is created against, which is the whole point of
    /// lowering a signature at all: the numbers a title wrote end up in a
    /// `VkDescriptorSetLayout`, with its inline constants as the push
    /// constant range.
    pub fn from_signature(
        device: &Device,
        lowered: &crate::signature::Lowered,
    ) -> Result<Layout, String> {
        let mut set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&lowered.bindings);
        // The heap form indexes a runtime-sized array, which is only legal
        // with this flag; the direct form has no array and is unaffected.
        if matches!(lowered.shape, crate::signature::Shape::Heap { .. }) {
            set_info = set_info.flags(
                vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
                    | vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
            );
        }
        // SAFETY: the create info borrows `lowered.bindings`, which outlives
        // the call, and the device is live.
        let set = unsafe {
            device
                .device()
                .create_descriptor_set_layout(&set_info, None)
        }
        .map_err(|e| format!("vkCreateDescriptorSetLayout (signature): {e}"))?;
        let sets = vec![set];
        let mut ranges = vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::ALL)
                .offset(0)
                .size(lowered.push_constants),
        ];
        // `VICTORY_PTR_CHECK`: the guard's table address lives past the
        // title's own inline constants (`command::POINTER_CHECK_OFFSET`), in a
        // range of its own. Declared only when the switch is on, so a layout
        // never carries a range whose shader does not exist.
        if crate::command::guard_range_wanted() {
            ranges.push(
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::ALL)
                    .offset(crate::command::POINTER_CHECK_OFFSET)
                    .size(8),
            );
        }
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        if lowered.push_constants > 0 || crate::command::guard_range_wanted() {
            // Vulkan refuses a `size` of zero, so an empty range is omitted
            // rather than declared — which is also what a signature with no
            // inline blocks means.
            info = info.push_constant_ranges(&ranges);
        }
        // SAFETY: the set layout was created above and lives until this
        // layout's `Drop`; `ranges` outlives the call.
        let layout = match unsafe { device.device().create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(e) => {
                // SAFETY: created above and owned here.
                unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                return Err(format!("vkCreatePipelineLayout (signature): {e}"));
            }
        };
        Ok(Layout {
            device: crate::device::DeviceTable::of(device.device()),
            layout,
            sets,
            push_parameters: false,
            descriptor_buffer: matches!(lowered.shape, crate::signature::Shape::Heap { .. }),
            wg_fold_push: false,
        })
    }

    /// The handle a pipeline is created against.
    pub fn handle(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// Whether this layout declares `wg_fold`'s `COMPUTE` push-constant range
    /// at [`crate::wg_fold::X_PUSH_OFFSET`] (`VUID-vkCmdPushConstants-offset-01795`).
    pub fn supports_wg_fold_push(&self) -> bool {
        self.wg_fold_push
    }

    /// The descriptor set layouts, in set order.
    pub fn sets(&self) -> &[vk::DescriptorSetLayout] {
        &self.sets
    }

    /// Whether set 0 (the parameters block) uses Vulkan 1.4 `pushDescriptor`.
    pub fn uses_push_descriptor(&self) -> bool {
        self.push_parameters
    }

    /// Whether all sets in this layout use `VK_EXT_descriptor_buffer`.
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.descriptor_buffer
    }

    /// Pipeline creation flags required when building pipelines against `self`.
    pub(crate) fn pipeline_create_flags(&self) -> vk::PipelineCreateFlags {
        if self.descriptor_buffer {
            vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        }
    }
}
