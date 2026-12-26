//! Pipelines: what a translated SPIR-V module becomes.
//!
//! A shader module is not runnable on its own: Vulkan needs a
//! `VkPipeline`, which fixes the stages together with the state a draw or a
//! dispatch uses. This module owns both halves of that — the [`Layout`]
//! (what a shader binds: the emitter's parameter block, set 0 binding 0) and
//! the [`Pipeline`] built from modules emitted for that same layout.
//!
//! Rendering is dynamic throughout, as [`crate::command`] records it: a
//! graphics pipeline is created with `VkRenderPass::null()` and a
//! `PipelineRenderingCreateInfo` in its `p_next` chain, naming the formats
//! its rendering pass will use. That is the device contract
//! `device/create.rs` states — `VK_KHR_dynamic_rendering` (core in 1.3) must
//! be enabled.
//!
//! Nothing here assumes a driver: creating a layout or a pipeline answers
//! `Err` naming what the driver refused, and the descriptions below are
//! plain data, so what a pipeline *is* can be tested with no device at all.

use ash::vk;

use crate::device::Device;
use crate::device::ShaderModule;
use crate::image::{Image, ImageView, Sampler};
use crate::vram_ledger::Ledger as _;

/// The one descriptor set every emitted module declares.
///
/// `victory-spirv-emit` writes a title's root parameters as a runtime array
/// of `u32` at set 0, binding 0 (`module::parameters`): a root parameter's
/// value on the console *is* the address of what it describes, so the block
/// carries addresses and the shader turns each into a physical pointer.
pub const PARAMETERS_SET: u32 = 0;

/// The binding of the parameter block within [`PARAMETERS_SET`].
pub const PARAMETERS_BINDING: u32 = 0;

/// The name every module `victory-spirv-emit` finishes is given.
pub const ENTRY_POINT: &std::ffi::CStr = c"main";

/// The descriptor set sampled images live in.
///
/// Set 0 is the root-parameter block, which carries *addresses*; a texture is
/// not an address, so a shader that samples one reads a combined image sampler
/// from set 1 instead of turning a number into a pointer.
pub const SAMPLED_SET: u32 = 1;

/// The binding of the sampled-image array within [`SAMPLED_SET`].
pub const SAMPLED_BINDING: u32 = 0;
/// The storage-image array's set; it shares the sampled slots at `+24`.
pub const STORAGE_SET: u32 = 2;
/// The binding of the storage-image array within [`STORAGE_SET`].
pub const STORAGE_BINDING: u32 = 0;

/// How many sampled images a set offers: the largest index a shader can name.
/// Must match `victory_spirv_emit::emitter::SAMPLED_COUNT`. Half (`1..PLACED_BASE`)
/// holds ordinary sampled textures and half (`PLACED_BASE..SAMPLED_COUNT`) holds
/// placed textures, so 131,072 placed slots fit a full world load without wrapping.
pub const SAMPLED_COUNT: u32 = 262_144;

/// Flag bit stamped into word `+24` (`s[rsrc + 6]`) when the bound image view
/// has an unsigned integer format (`*_UINT`). Shaders mask the slot index with
/// `SAMPLED_COUNT - 1` (`0x3FFFF`) and branch on this bit to select the
/// aliased `OpTypeImage(%uint)` array on Set 1 / Set 2, avoiding
/// `VUID-vkCmdDispatch-format-07753` and float FTZ corruption of bitmasks.
/// Must match `victory_spirv_emit::emitter::UINT_IMAGE_BIT`.
pub const UINT_IMAGE_BIT: u32 = 1 << 31;
/// Word `+24` flag of a buffer-form view of a texture (`VICTORY_UAV_TEX_BUFFER`); log2 of the texel bytes
/// sit at [`TEXBUF_DWORDS_SHIFT`]. Must match `victory_spirv_emit::emitter::texbuf`.
pub const TEXBUF_BIT: u32 = 1 << 27;
pub const TEXBUF_DWORDS_SHIFT: u32 = 24;

/// Word `+24` of a typed buffer view (`VICTORY_TYPED_FORMAT=1`): the element stride in bits
/// `0..24` and a 7-bit format code split around bit 27 ([`TEXBUF_BIT`]): code bits 0..=3 at
/// [`TYPED_FORMAT_LOW_SHIFT`], bits 4..=6 at [`TYPED_FORMAT_HIGH_SHIFT`]. 0 = whole dwords per
/// channel / unknown. Must match `victory_spirv_emit::emitter::typed_format`.
pub const TYPED_FORMAT_LOW_SHIFT: u32 = 28;
pub const TYPED_FORMAT_HIGH_SHIFT: u32 = 24;
/// The stride bits of that word.
pub const TYPED_STRIDE_MASK: u32 = 0x00FF_FFFF;

/// Flag bit 27 of the same word, set only with `VICTORY_SAMPLER_STATE=1`, when
/// the image view has a depth format: a comparison sampler may only sample
/// those (`VUID-vkCmdDraw-None-06479`), so `image_sample_c*` tests it.
/// Must match `victory_spirv_emit::emitter::DEPTH_IMAGE_BIT`; the slot is
/// 18 bits (`SAMPLED_COUNT - 1`) and the dimension tag starts at bit 28.
pub const DEPTH_IMAGE_BIT: u32 = 1 << 27;

/// Three-bit image-dimension tag stamped into bits `28..=30` of word `+24`
/// (`s[rsrc + 6]`) so shaders never access a `VkImageView` through a
/// mismatched `OpTypeImage` (`VUID-vkCmdDispatch-viewType-07752`), including
/// the 2D `StandIn` at slot `0`. `2D` is zero, so a plain 2D slot is its index.
/// A cube or cube array is stamped [`IMAGE_DIM_2D_ARRAY`]: shaders read it as
/// a layered 2D image with the face as the layer.
/// Must match `victory_spirv_emit::emitter::ImageDim::encoded_bits`.
pub const IMAGE_DIM_SHIFT: u32 = 28;
pub const IMAGE_DIM_MASK: u32 = 7 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_2D: u32 = 0 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_1D: u32 = 1 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_3D: u32 = 2 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_2D_ARRAY: u32 = 3 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_1D_ARRAY: u32 = 4 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_2D_MS: u32 = 5 << IMAGE_DIM_SHIFT;
pub const IMAGE_DIM_2D_MS_ARRAY: u32 = 6 << IMAGE_DIM_SHIFT;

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
    device: ash::Device,
    layout: vk::PipelineLayout,
    sets: Vec<vk::DescriptorSetLayout>,
    push_parameters: bool,
    descriptor_buffer: bool,
    wg_fold_push: bool,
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
            device: device.device().clone(),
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
            device: device.device().clone(),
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

/// The descriptor sets a pipeline binds, and the pool they come from.
///
/// [`Layout`] says what a set looks like; this is a set that exists. One
/// pool per `Sets`, sized for exactly the sets it hands out: a console's
/// parameter block is one storage buffer, so a title's frame allocates one
/// set per in-flight frame and nothing else.
///
/// Updating a set is how a drawing caller hands the shader the console
/// memory it reads: the parameter block is a `VkBuffer` whose device address
/// `descriptor::Buffer` already writes, so pointing the set at it is the
/// whole of "bind the root parameters".
pub struct Sets {
    device: ash::Device,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
}

impl Sets {
    /// `count` sets of `layout`, from a pool made for them.
    ///
    /// The pool takes `layout`'s bindings as its limits, so asking for a set
    /// the pool cannot give fails here rather than at the first bind.
    pub fn new(device: &Device, layout: &Layout, count: u32) -> Result<Sets, String> {
        if count == 0 {
            return Err("a descriptor pool needs at least one set".to_owned());
        }
        let wanted = bindings();
        let skip = usize::from(layout.uses_push_descriptor());
        let sizes: Vec<vk::DescriptorPoolSize> = wanted
            .iter()
            .skip(skip)
            .map(|b| {
                vk::DescriptorPoolSize::default()
                    .ty(b.descriptor_type)
                    .descriptor_count(b.descriptor_count * count)
            })
            .collect();
        let pooled_layouts = &layout.sets()[skip..];
        let mut info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count.saturating_mul(pooled_layouts.len() as u32))
            .pool_sizes(&sizes);
        if device.extensions.descriptor_indexing {
            info = info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        }
        // SAFETY: no set is allocated outside this pool, and the create info
        // borrows `sizes`, a local that outlives the call.
        let pool = unsafe { device.device().create_descriptor_pool(&info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
        let layouts: Vec<vk::DescriptorSetLayout> = (0..count)
            .flat_map(|_| pooled_layouts.iter().copied())
            .collect();
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: every layout in `layouts` was created from this device and
        // the pool has room for `count` sets of it.
        let sets = match unsafe { device.device().allocate_descriptor_sets(&allocate) } {
            Ok(sets) => sets,
            Err(e) => {
                // SAFETY: the pool was created just above and owns nothing
                // else.
                unsafe { device.device().destroy_descriptor_pool(pool, None) };
                return Err(format!("vkAllocateDescriptorSets: {e}"));
            }
        };
        Ok(Sets {
            device: device.device().clone(),
            pool,
            sets,
        })
    }

    /// The sets, in the order they were allocated.
    pub fn all(&self) -> &[vk::DescriptorSet] {
        &self.sets
    }

    /// The set at `index`, for a frame that takes its own from a ring.
    pub fn get(&self, index: usize) -> Option<vk::DescriptorSet> {
        self.sets.get(index).copied()
    }

    /// How many sets the pool handed out.
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// Whether there are no sets, which `new` never makes.
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// Points `index`'s parameter block at `buffer`, whole.
    ///
    /// This is the one update the layout has a binding for, so it is named
    /// after the root parameters it carries rather than taking a generic
    /// `WriteDescriptorSet`: a caller cannot pass the wrong binding, and the
    /// range is the buffer's own.
    pub fn set_parameters(
        &self,
        index: usize,
        buffer: vk::Buffer,
        size: vk::DeviceSize,
    ) -> Result<(), String> {
        let Some(set) = self.get(index) else {
            return Err(format!(
                "no descriptor set at {index}: the pool holds {}",
                self.sets.len()
            ));
        };
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(size)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(PARAMETERS_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .buffer_info(&info)];
        // SAFETY: the write names a set this pool owns, a binding the layout
        // declares, and a buffer-info array that outlives the call.
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
        Ok(())
    }

    /// Points `index`'s sampled-image array at `image`: one descriptor, the
    /// rest of `SAMPLED_COUNT` deliberately unwritten.
    ///
    /// A draw samples whatever index its shader names, so a set whose array
    /// nobody wrote is `VUID-vkCmdDraw-None-08114` at the first draw. Writing
    /// entry zero to a real image and sampler makes the bind legal; the
    /// remaining entries are legal unwritten because the set-1 layout states
    /// `PARTIALLY_BOUND` (`Layout::new`). A null image view is not the same
    /// thing: it needs `nullDescriptor`, which this device has but which says
    /// the read is zero rather than that the descriptor exists.
    pub fn set_sampled_placeholder(
        &self,
        index: usize,
        image: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let Some(set) = self.get(index) else {
            return Err(format!(
                "no descriptor set at {index}: the pool holds {}",
                self.sets.len()
            ));
        };
        let one = vk::DescriptorImageInfo::default()
            .image_view(crate::image::array_twin::sampled(image))
            .sampler(sampler)
            .image_layout(layout);
        const CHUNK: u32 = 1024;
        let chunk = [one; CHUNK as usize];
        let mut offset = 0u32;
        while offset < SAMPLED_COUNT {
            let count = (SAMPLED_COUNT - offset).min(CHUNK);
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(SAMPLED_BINDING)
                .dst_array_element(offset)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&chunk[..count as usize])];
            // SAFETY: the write names a set this pool owns, a binding the layout
            // declares, and an image-info array that outlives the call; the view
            // and sampler belong to the caller and outlive the set.
            unsafe { self.device.update_descriptor_sets(&write, &[]) };
            offset += count;
        }
        Ok(())
    }
}

impl Drop for Sets {
    fn drop(&mut self) {
        // SAFETY: this object created the pool and holds the device clone
        // that keeps it valid; destroying a pool frees every set from it, so
        // the sets are not freed separately.
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: this object created both, in this order, and holds the
        // device clone that made them, so the device cannot be gone yet.
        unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            for set in &self.sets {
                self.device.destroy_descriptor_set_layout(*set, None);
            }
        }
    }
}

/// The image set 1's array points at until a title binds a texture: one
/// opaque white texel, sampled linearly and clamped.
///
/// A descriptor must name a real image: a `VK_NULL_HANDLE` view is only legal
/// with `nullDescriptor` and reads zero rather than proving the descriptor was
/// written, which is the whole of `VUID-vkCmdDraw-None-08114`.
pub struct StandIn {
    /// Taken before the image it views, which is why it is declared first.
    view: ImageView,
    sampler: Sampler,
    /// Dropped after the view: a `VkImageView` over freed memory is the
    /// use-after-free validation reports.
    _image: Image,
    /// 1x1 `R8G8B8A8_UNORM` storage-capable stand-in in `GENERAL` layout used
    /// to clear retired Set 2 (`STORAGE_IMAGE`) descriptor slots safely.
    storage_view: ImageView,
    _storage_image: Image,
}

impl StandIn {
    /// A `1x1` `R8G8B8A8_UNORM` image filled zero (matching D3D12 null SRV `(0,0,0,0)`),
    /// its view, and a clamped sampler — the layout the upload leaves it in.
    fn new(device: &Device) -> Result<StandIn, String> {
        let description = crate::image::Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 1, 1);
        let image = Image::new(device, description)?;
        // `upload` submits and waits, so the texel is there before the
        // descriptor can name it and the layout is `SHADER_READ_ONLY_OPTIMAL`.
        // `VICTORY_STAND_IN=RRGGBBAA` tints it: a draw that samples the
        // stand-in (no texture resolved for its slot) then shows in that
        // colour instead of passing for transparent black content.
        let texel = std::env::var("VICTORY_STAND_IN")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim_start_matches('#'), 16).ok())
            .map_or([0x00; 4], u32::to_be_bytes);
        crate::upload::upload(device, &image, &texel)?;
        let view = ImageView::new(device, &image, vk::ImageAspectFlags::COLOR)?;
        let sampler = Sampler::new(
            device,
            crate::image::SamplerDescription {
                filter: vk::Filter::LINEAR,
                address: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                mipmap_mode: Some(vk::SamplerMipmapMode::LINEAR),
            },
        )?;
        let mut storage_desc =
            crate::image::Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 1, 1);
        storage_desc.usage |= vk::ImageUsageFlags::STORAGE;
        let storage_image = Image::new(device, storage_desc)?;
        crate::upload::transition_to_general(device, &storage_image)?;
        let storage_view = ImageView::new(device, &storage_image, vk::ImageAspectFlags::COLOR)?;
        Ok(StandIn {
            view,
            sampler,
            _image: image,
            storage_view,
            _storage_image: storage_image,
        })
    }

    /// The view a descriptor names.
    fn view(&self) -> vk::ImageView {
        self.view.handle()
    }

    /// The `GENERAL`-layout storage view used when clearing retired Set 2 slots.
    fn storage_view(&self) -> vk::ImageView {
        self.storage_view.handle()
    }

    /// The sampler that descriptor carries.
    fn sampler(&self) -> vk::Sampler {
        self.sampler.handle()
    }

    /// The layout `upload` left the image in.
    fn layout() -> vk::ImageLayout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

/// The descriptor sets a pipeline binds, and the buffer its parameters read.
///
/// [`Layout`] says what the sets look like and [`Sets`] is a set of them; this
/// owns both together with the memory set 0 points at, because a set that
/// names a buffer nobody owns is a descriptor the shader dereferences into
/// nothing.
///
/// **The parameters buffer is a zeroed placeholder and nothing writes it.** A
/// draw with a pipeline bound and no descriptor set is
/// `VUID-vkCmdDraw-None-08600`; a set is a set whatever it points at, so
/// binding one is what lets the draw reach the driver at all. What a shader
/// reads through it is therefore zeros rather than the title's root
/// parameters: this change makes the draw *run*, not run correctly. Filling
/// the block from the title's root arguments is the next change, and it writes
/// into this same buffer.
pub struct Bound {
    /// Persistently-mapped Set 0 / Set 1 / Set 2 descriptor buffers when
    /// `VK_EXT_descriptor_buffer` is active (dropped before `buffer` / `_stand_in`).
    desc_buffers: Option<crate::descriptor::bound::BoundDescriptorBuffers>,
    /// Taken in `Drop` before the memory the sets name goes away (fallback path).
    sets: Option<Sets>,
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Set 1's stand-in texture & sampler, outliving `desc_buffers` and `sets`.
    _stand_in: StandIn,
    /// Whether set 0 uses Vulkan 1.4 `pushDescriptor` (not allocated in `sets`).
    push_parameters: bool,
    /// Serializes `vkUpdateDescriptorSets` on Set 1/2 in the fallback path only.
    update_lock: parking_lot::Mutex<()>,
}

/// Where the parameters block is mapped, once [`Bound`] has made one.
///
/// A title's root arguments are GPU addresses, and the block the emitters read
/// them from is a runtime array of them. Writing through this is how a console
/// `SetGraphicsRootDescriptorTable`/`SRV`/`CBV` reaches a shader: without it
/// every address a shader converts from the block is zero, which is a vertex
/// with no position and no fragment at all.
///
/// Set once when the ring is mapped (0 = not yet); read on every slice write by every recording
/// thread, so an atomic load rather than the mutex it was (a contended lock per draw).
static PARAMETERS: ParametersBase = ParametersBase(std::sync::atomic::AtomicUsize::new(0));

struct ParametersBase(std::sync::atomic::AtomicUsize);

impl ParametersBase {
    fn get(&self) -> Option<usize> {
        Some(self.0.load(std::sync::atomic::Ordering::Acquire)).filter(|&p| p != 0)
    }
    fn set(&self, pointer: usize) {
        self.0.store(pointer, std::sync::atomic::Ordering::Release);
    }
}

/// The mapped base of the parameters ring (`table_mirror::patch_slice`). Who writes through it tells `slice_lines`.
pub(crate) fn parameters_base() -> Option<usize> {
    PARAMETERS.get()
}

/// Whether the parameters block's memory is `HOST_COHERENT`. `Class::Upload`
/// asks for it; the memory type the driver picks is the answer, and a host write
/// reaches the GPU without a flush only when it is.
static PARAMETERS_COHERENT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// One draw's parameter slice: 64 `u64` root-argument slots (bytes 0..512)
/// plus 64 `u64` slots (128 `u32`s, bytes 512..1024) for inline 32-bit root
/// constants (`Set*Root32BitConstant(s)`), 1024 bytes total (a multiple of
/// 256, satisfying every GPU's `minStorageBufferOffsetAlignment`).
pub const PARAMETERS_SLICE_BYTES: u64 = 1024;

/// Ring capacity: 65,536 per-draw parameter slices = 32 MiB.
///
/// It was 4,096 (2 MiB), which a scene load overruns: the 60 s saved-profile
/// run recorded a submission with 31,807 slices, and 39,547 slices were
/// overwritten while the submission that named them had not run. A slice that
/// is rewritten under a draw that has not executed is that draw reading
/// another draw's root arguments -- wrong addresses, wrong descriptors, and on
/// this driver a hang (Xid 109 CTX SWITCH TIMEOUT at 41.6 s).
///
/// [`write_slice`] now also waits for the GPU before reusing a slice it has
/// not reached, so the size only decides how often that wait happens.
pub const PARAMETERS_SLICES: u64 = 65_536;

/// Total size of the parameters ring buffer.
pub const PARAMETERS_BYTES: u64 = PARAMETERS_SLICE_BYTES * PARAMETERS_SLICES;

/// The device address of the parameter ring (0 until the descriptor-buffer
/// path made it): what a heap pipeline's `PUSH_ADDRESS` block is offset from.
static PARAMETERS_ADDRESS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The device address of byte `offset` of the parameter ring, or `None`.
pub fn parameters_address(offset: u64) -> Option<u64> {
    match PARAMETERS_ADDRESS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        base => Some(base + offset),
    }
}

#[repr(align(64))]
struct CacheAligned<T>(T);

static PARAMETERS_RING: CacheAligned<std::sync::atomic::AtomicU64> =
    CacheAligned(std::sync::atomic::AtomicU64::new(0));
static LAST_PARAM_OFFSET: CacheAligned<std::sync::atomic::AtomicU32> =
    CacheAligned(std::sync::atomic::AtomicU32::new(0));

/// The `u64` of a slice that says *which* slice it is (slot 63, the last of the
/// 64 a 512-byte slice holds).
///
/// `VICTORY_SLICE_STAMP=1` writes a counter there, and
/// `VICTORY_VERTEX_TEST=slice` exports it from a vertex program as colour. A
/// draw whose block reads zeros is then two different facts -- the block is
/// not bound, or it is bound to a slice nobody wrote -- and only the number
/// distinguishes them from a draw that read the slice the host had just
/// published. It is off by default because a signature could name slot 63;
/// when one does, the stamp is skipped rather than clobbering it.
pub const SLICE_STAMP_SLOT: u32 = 63;

/// The slot that carries the slice's own *index* (`offset / 512`) when the
/// stamping is on, so a shader's pixel can be compared with the index the
/// host's log names for the slice it last wrote: equal means the binding
/// reached the shader, different means it read an older slice, and the
/// difference is how many writes stale.
pub const SLICE_INDEX_SLOT: u32 = 62;

/// The slot that carries the *serial* of the publish that wrote the slice: one
/// per [`write_parameters`] call, so a shader can say which publish its draw
/// read while the host's log says which publish was last. The two numbers are
/// the staleness in publishes, not an inference about a sampled log line.
pub const SLICE_SERIAL_SLOT: u32 = 61;

/// The slot that carries the address of `VICTORY_PTR_CHECK`'s imported-range
/// table (`crate::sanitize`), so a guarded shader reads it from the same
/// parameter block as every other root argument.
///
/// A parameter-block slot rather than a push constant: a console root
/// argument already reaches the shader through this block
/// (`PARAMETERS_SET`), and a push constant would need a producer that does
/// not exist plus a user of the one that does. Slots 61-63 are the slice
/// stamping's (off by default, `VICTORY_SLICE_STAMP=1`); this one is only
/// written when the pointer check is on, so the two can be on together
/// without fighting over a slot only if the stamping keeps to its own two.
pub const POINTER_CHECK_SLOT: u32 = 62;

/// Cached env switch encoded as `0` = uninitialized, `1` = false, `2` = true.
#[inline(always)]
fn cached_flag(slot: &std::sync::atomic::AtomicU8, init: fn() -> bool) -> bool {
    match slot.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_cached_flag(slot, init),
    }
}

#[cold]
#[inline(never)]
fn init_cached_flag(slot: &std::sync::atomic::AtomicU8, init: fn() -> bool) -> bool {
    let on = init();
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
    on
}

static SLICE_STAMPING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static SLICE_SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LAST_STAMP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn init_stamping() -> bool {
    std::env::var_os("VICTORY_SLICE_STAMP").is_some_and(|v| v == "1")
}

#[inline(always)]
fn stamping() -> bool {
    cached_flag(&SLICE_STAMPING, init_stamping)
}

/// The stamp the last written slice carries: the number a shader's `slice`
/// pixel is compared against, and zero when the stamping is off.
pub fn last_stamp() -> u32 {
    LAST_STAMP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Returns the dynamic byte offset of the most recently published parameter slice.
pub fn last_parameters_offset() -> u32 {
    LAST_PARAM_OFFSET.0.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`write_parameters`] for a compute dispatch: a slice of its own that does
/// not become [`last_parameters_offset`], which graphics binds re-read.
pub fn write_compute_parameters(words: &[(u32, u64)]) -> u32 {
    write_slice(words)
}

/// A copy of `len` bytes of the parameters ring at byte `offset`: what a frame
/// capture keeps of the slices its draws read. `None` before the block exists
/// or past its end.
pub fn read_parameters(offset: u64, len: u64) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    if offset.checked_add(len)? > PARAMETERS_BYTES {
        return None;
    }
    let mut out = vec![0u8; len as usize];
    // SAFETY: the ring is mapped for the process's life with `PARAMETERS_BYTES`
    // bytes and the range was just bounds-checked.
    unsafe { std::ptr::copy_nonoverlapping((base + offset as usize) as *const u8, out.as_mut_ptr(), len as usize) };
    Some(out)
}

/// Like [`read_parameters`] over the whole ring, but only the 1 KiB slices that start at
/// `offsets` (byte offsets, `span` bytes each) are read from the mapping; every other byte of the
/// returned `PARAMETERS_BYTES` vector stays zero. The ring is write-combined memory and a full
/// read of it took ~2 s on the title's thread (a world capture stalled the title that long).
/// `len` bytes of the parameters ring from `offset` (clamped to the ring), copied now: a capture
/// reading one block's root slots at submission, without copying the whole ring.
pub fn read_parameter_span(offset: u64, len: u64) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    let end = offset.saturating_add(len).min(PARAMETERS_BYTES);
    if offset >= end {
        return None;
    }
    let mut out = vec![0u8; (end - offset) as usize];
    // SAFETY: `offset..end` is inside the ring, which stays mapped for the process's life.
    unsafe { std::ptr::copy_nonoverlapping((base + offset as usize) as *const u8, out.as_mut_ptr(), out.len()) };
    Some(out)
}

const PARAMETER_SLICE_WORDS: usize = (PARAMETERS_SLICES as usize).div_ceil(64);

/// Marks the 1 KiB parameter slices touched by each `(byte_offset, byte_span)` pair in a bitset.
fn mark_slice_bits(offsets: impl IntoIterator<Item = (u64, u64)>) -> [u64; PARAMETER_SLICE_WORDS] {
    let mut bits = [0u64; PARAMETER_SLICE_WORDS];
    for (off, span) in offsets {
        let first = off / PARAMETERS_SLICE_BYTES;
        if first >= PARAMETERS_SLICES {
            continue;
        }
        let last = (off.saturating_add(span.max(1) - 1) / PARAMETERS_SLICE_BYTES)
            .min(PARAMETERS_SLICES - 1);
        for s in first..=last {
            let idx = s as usize;
            bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    bits
}

pub fn read_parameter_slices(offsets: impl IntoIterator<Item = (u64, u64)>) -> Option<Vec<u8>> {
    let base = PARAMETERS.get()?;
    let mut out = vec![0u8; PARAMETERS_BYTES as usize];
    let bits = mark_slice_bits(offsets);
    for (word_idx, mut word) in bits.into_iter().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let s = word_idx * 64 + bit;
            if s < PARAMETERS_SLICES as usize {
                let at = s * PARAMETERS_SLICE_BYTES as usize;
                // SAFETY: `at + slice` is inside the ring (`s < PARAMETERS_SLICES`), mapped for the process's life.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (base + at) as *const u8,
                        out.as_mut_ptr().add(at),
                        PARAMETERS_SLICE_BYTES as usize,
                    )
                };
            }
        }
    }
    Some(out)
}

/// Overwrites the start of the parameters ring with `bytes`: a frame replay
/// restoring the slices a capture kept. `false` when the block does not exist
/// or `bytes` is longer than it.
pub fn restore_parameters(bytes: &[u8]) -> bool {
    let Some(base) = PARAMETERS.get() else { return false };
    if bytes.len() as u64 > PARAMETERS_BYTES {
        return false;
    }
    // SAFETY: the ring is mapped for the process's life with `PARAMETERS_BYTES` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, bytes.len()) };
    slice_lines::restored(bytes.len());
    true
}

/// Writes the root argument at each slot into a fresh 512-byte slice of the
/// parameters ring buffer and returns its dynamic byte offset.
pub fn write_parameters(words: &[(u32, u64)]) -> u32 {
    let off = write_slice(words);
    LAST_PARAM_OFFSET.0.store(off, std::sync::atomic::Ordering::Relaxed);
    // The offset a push must name to read this write. Two numbers, one line:
    // a shader that loads zeros while the host wrote an address is either a
    // different slice (these disagree) or the same one (they agree, and the
    // fault is elsewhere).
    {
        // Counted per thread: a shared counter was a contended line on every publish.
        thread_local! { static SAID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
        let n = SAID.with(|c| {
            c.set(c.get() + 1);
            c.get()
        });
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                serial = PUBLISH_SERIAL.0.load(std::sync::atomic::Ordering::Relaxed),
                offset = off,
                slice = off / PARAMETERS_SLICE_BYTES as u32,
                stamp = last_stamp(),
                words = words.len(),
                first = words
                    .first()
                    .map(|(slot, at)| format!("{slot}:{at:#x}"))
                    .unwrap_or_default(),
                "the block a frame reads was written"
            );
        }
    }
    off
}

/// The number of stamped publishes [`write_slice`] has made: the serial a slice
/// carries in [`SLICE_SERIAL_SLOT`] when `VICTORY_SLICE_STAMP=1`.
static PUBLISH_SERIAL: CacheAligned<std::sync::atomic::AtomicU64> =
    CacheAligned(std::sync::atomic::AtomicU64::new(0));

/// Test hook: 0 = the switch decides, 1 = compose, 2 = in place.
#[cfg(test)]
static COMPOSE_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static SLICE_COMPOSE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn init_slice_compose() -> bool {
    std::env::var_os("VICTORY_SLICE_COMPOSE").is_none_or(|v| v != "0")
}

/// `VICTORY_SLICE_COMPOSE` (default on, `=0` = zero the slice in the ring and patch it in place).
#[inline(always)]
fn slice_compose() -> bool {
    #[cfg(test)]
    match COMPOSE_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    cached_flag(&SLICE_COMPOSE_STATE, init_slice_compose)
}

static PTR_CHECK_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline(always)]
fn ptr_check_enabled() -> bool {
    cached_flag(&PTR_CHECK_STATE, crate::command::pointer_check_enabled)
}

#[inline(always)]
fn next_publish_serial(is_stamping: bool) -> u64 {
    if is_stamping {
        PUBLISH_SERIAL.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        0
    }
}

/// Populates `u64_ptr` (pointing to `PARAMETERS_SLICE_BYTES` zeroed bytes).
///
/// # Safety
/// `u64_ptr` must be valid for unaligned writes across `PARAMETERS_SLICE_BYTES` bytes.
#[inline]
unsafe fn fill_slice(
    u64_ptr: *mut u64,
    words: &[(u32, u64)],
    seq_index: u64,
    is_stamping: bool,
    serial: u64,
) {
    unsafe {
        const SLOTS: usize = (PARAMETERS_SLICE_BYTES / 8) as usize;
        const SEEN_SERIAL: u8 = 1 << 0;
        const SEEN_INDEX_OR_PTR: u8 = 1 << 1;
        const SEEN_STAMP: u8 = 1 << 2;
        const SEEN_MESH_PROBE: u8 = 1 << 3;
        const _: () = assert!(POINTER_CHECK_SLOT == SLICE_INDEX_SLOT);
        let mut seen = 0u8;
        for &(slot, value) in words {
            let idx = slot as usize;
            if idx >= SLOTS {
                continue;
            }
            if slot == SLICE_SERIAL_SLOT {
                seen |= SEEN_SERIAL;
            } else if slot == SLICE_INDEX_SLOT {
                seen |= SEEN_INDEX_OR_PTR;
            } else if slot == SLICE_STAMP_SLOT {
                seen |= SEEN_STAMP;
            }
            if slot == crate::mesh_probe::SLOT {
                seen |= SEEN_MESH_PROBE;
            }
            u64_ptr.add(idx).write_unaligned(value);
        }
        // `VICTORY_PTR_CHECK`: the guard reads the imported-range table's
        // address from [`POINTER_CHECK_SLOT`], so every slice carries it. Only
        // when the switch is on — unset, the slot keeps whatever the title
        // wrote there and the guard's null test refuses every access, so an
        // unchecked run is unaffected.
        if ptr_check_enabled()
            && (seen & SEEN_INDEX_OR_PTR) == 0
            && let Some(address) = crate::sanitize::table_address()
        {
            u64_ptr
                .add(POINTER_CHECK_SLOT as usize)
                .write_unaligned(address);
        }
        if is_stamping && (seen & (SEEN_STAMP | SEEN_INDEX_OR_PTR)) == 0 {
            let seq = SLICE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            LAST_STAMP.store(seq, std::sync::atomic::Ordering::Relaxed);
            u64_ptr
                .add(SLICE_STAMP_SLOT as usize)
                .write_unaligned(u64::from(seq));
            u64_ptr
                .add(SLICE_INDEX_SLOT as usize)
                .write_unaligned(seq_index);
        }
        // `VICTORY_MESH_PROBE`: the counter buffer, in the slot the stamping would take.
        if !is_stamping
            && (seen & SEEN_MESH_PROBE) == 0
            && let Some(address) = crate::mesh_probe::address()
        {
            u64_ptr
                .add(crate::mesh_probe::SLOT as usize)
                .write_unaligned(address);
        }
        if is_stamping && (seen & SEEN_SERIAL) == 0 {
            u64_ptr
                .add(SLICE_SERIAL_SLOT as usize)
                .write_unaligned(serial);
        }
    }
}

fn write_slice(words: &[(u32, u64)]) -> u32 {
    let Some(base) = PARAMETERS.get() else {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 3 {
            tracing::warn!(
                words = words.len(),
                "root arguments written before the block exists"
            );
        }
        return 0;
    };
    let is_stamping = stamping();
    let serial = next_publish_serial(is_stamping);
    trace_words(words);
    // The GPU must have run everything that carried this slice before it is
    // rewritten: a draw whose root arguments are replaced under it reads
    // another draw's addresses. Only after a full lap is any wait possible, so
    // the steady state is one `vkGetSemaphoreCounterValue` per slice and a
    // wait only when the ring actually laps the GPU. A slice whose carrier is
    // not issued yet (a list held behind a title `Wait`) is skipped, a bounded
    // number of times (`crate::slice_carry`).
    let mut tries = 0;
    let turn = loop {
        let turn = PARAMETERS_RING.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tries += 1;
        if crate::stats::claim_slice(turn % PARAMETERS_SLICES, turn / PARAMETERS_SLICES) {
            break turn;
        }
        if tries >= 64 {
            crate::slice_carry::FORCED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            break turn;
        }
    };
    let idx = turn % PARAMETERS_SLICES;
    let byte_offset = (idx * PARAMETERS_SLICE_BYTES) as usize;
    let seq_index = u64::from(idx);
    crate::stats::slice_written(seq_index, turn / PARAMETERS_SLICES);
    // SAFETY: the ring buffer is mapped for the process's life with size
    // `PARAMETERS_BYTES`; `byte_offset + PARAMETERS_SLICE_BYTES <= PARAMETERS_BYTES`.
    unsafe {
        let slice_ptr = (base as *mut u8).add(byte_offset);
        // `VICTORY_SLICE_COMPOSE` (default on): the slice is built in a stack copy and written to the ring once, line by line.
        // The ring is write-combined memory: zeroing 1 KiB and then patching its lines word by word opens the combining
        // buffers again for lines already pushed out.
        if slice_compose() {
            let mut staged = [0u64; (PARAMETERS_SLICE_BYTES / 8) as usize];
            fill_slice(staged.as_mut_ptr(), words, seq_index, is_stamping, serial);
            if slice_lines::enabled() {
                slice_lines::write(idx as usize, slice_ptr, &staged);
            } else {
                std::ptr::copy_nonoverlapping(staged.as_ptr(), slice_ptr.cast::<u64>(), staged.len());
                slice_lines::whole(idx as usize);
            }
        } else {
            std::ptr::write_bytes(slice_ptr, 0, PARAMETERS_SLICE_BYTES as usize);
            fill_slice(slice_ptr.cast::<u64>(), words, seq_index, is_stamping, serial);
            slice_lines::whole(idx as usize);
        }
    }
    byte_offset as u32
}

#[inline(always)]
fn trace_words(words: &[(u32, u64)]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAID: AtomicU64 = AtomicU64::new(0);
    // Read first: past the first four this is a load of a line nobody writes any more.
    if SAID.load(Ordering::Relaxed) < 4 {
        trace_words_cold(&SAID, words);
    }
}

#[cold]
#[inline(never)]
fn trace_words_cold(said: &std::sync::atomic::AtomicU64, words: &[(u32, u64)]) {
    if said.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(
            words = ?words.iter().take(4).collect::<Vec<_>>(),
            "root arguments written into the block"
        );
    }
}

impl Bound {
    /// The sets `layout` declares, with set 0 pointing at a fresh zeroed
    /// parameters buffer.
    ///
    /// `layout` must be the one the pipelines bound with these sets were made
    /// against: Vulkan compares the two at the bind, and a mismatch is no bind
    /// at all.
    pub fn new(device: &Device, layout: &Layout) -> Result<Bound, String> {
        let raw = device.device();
        let shared = device.compute_sharing_families();
        let use_descriptor_buffer = layout.uses_descriptor_buffer();
        let buf_usage = if use_descriptor_buffer {
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            vk::BufferUsageFlags::STORAGE_BUFFER
        };
        let mut info = vk::BufferCreateInfo::default()
            .size(PARAMETERS_BYTES)
            .usage(buf_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(ref families) = shared {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        }
        // SAFETY: `info` describes one buffer on this device and outlives the
        // call; nothing else owns either handle yet.
        let buffer = match unsafe { raw.create_buffer(&info, None) } {
            Ok(buffer) => buffer,
            Err(e) => return Err(format!("vkCreateBuffer(parameters): {e}")),
        };
        // SAFETY: the buffer was created just above and is unbound.
        let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        // SAFETY: the adapter belongs to this instance, and this returns the
        // table for it.
        let properties = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let want = crate::resource::Class::Upload.properties();
        let index =
            crate::resource::memory_type(needs.memory_type_bits, &properties.memory_types, want);
        // What the allocator asked for, against what the driver returned: a
        // non-coherent mapping needs a flush per write, and without one the
        // shader reads the allocation's initial zeros.
        let coherent = index.is_some_and(|i| {
            properties.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        });
        PARAMETERS_COHERENT.store(coherent, std::sync::atomic::Ordering::Relaxed);
        if !coherent {
            tracing::warn!("the parameters block is not in coherent memory: writes are flushed");
        }
        let Some(index) = index else {
            // SAFETY: created above, unbound, and owned here.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err("no host-visible memory type for the parameters buffer".to_owned());
        };
        let mut addr_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut hint = crate::budget::Hint::new(crate::budget::level::CRITICAL);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index);
        allocate.p_next = if use_descriptor_buffer {
            hint.link(std::ptr::from_mut(&mut addr_flags).cast())
        } else {
            hint.link(std::ptr::null())
        };
        // SAFETY: the type index is one of this adapter's and the size is the
        // driver's own requirement.
        let memory = match unsafe { raw.allocate_counted(&allocate) } {
            Ok(memory) => memory,
            Err(e) => {
                // SAFETY: as above.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory(parameters): {e}"));
            }
        };
        // SAFETY: `memory` is this object's and `buffer` was created for it, at
        // offset zero of a block sized for exactly that.
        if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: both were created above, in the reverse order.
            unsafe {
                raw.free_counted(memory);
                raw.destroy_buffer(buffer, None);
            }
            return Err(format!("vkBindBufferMemory(parameters): {e}"));
        }
        // Zeroed through the mapping it keeps, and published so a title's root
        // arguments can be written into it (`write_parameters`).
        // SAFETY: the memory is host visible, is not mapped elsewhere, and
        // `needs.size` is the size it was allocated with.
        match unsafe { raw.map_memory(memory, 0, needs.size, vk::MemoryMapFlags::empty()) } {
            // SAFETY: the mapping covers `needs.size` bytes and nothing else
            // reads or writes them.
            Ok(pointer) => {
                unsafe { std::ptr::write_bytes(pointer.cast::<u8>(), 0, needs.size as usize) };
                slice_lines::forget();
                PARAMETERS.set(pointer as usize);
            }
            Err(e) => {
                // SAFETY: as above, in the reverse order of creation.
                unsafe {
                    raw.free_counted(memory);
                    raw.destroy_buffer(buffer, None);
                }
                return Err(format!("vkMapMemory(parameters): {e}"));
            }
        }
        if use_descriptor_buffer {
            let stand_in = match StandIn::new(device) {
                Ok(stand_in) => stand_in,
                Err(e) => {
                    unsafe {
                        raw.destroy_buffer(buffer, None);
                        raw.free_counted(memory);
                    }
                    return Err(e);
                }
            };
            let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and
            // bound to `DEVICE_ADDRESS` memory just above.
            let params_address = unsafe { raw.get_buffer_device_address(&addr_info) };
            let params_addr_for_heap = params_address;
            PARAMETERS_ADDRESS.store(params_addr_for_heap, std::sync::atomic::Ordering::Relaxed);
            crate::desc_heap::sets::prefill(
                ash::vk::Handle::as_raw(stand_in.view()),
                ash::vk::Handle::as_raw(stand_in.storage_view()),
                &crate::image::SamplerDescription {
                    filter: vk::Filter::LINEAR,
                    address: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    mipmap_mode: Some(vk::SamplerMipmapMode::LINEAR),
                }
                .create_info(),
            );
            let desc_buffers = match crate::descriptor::bound::BoundDescriptorBuffers::new(
                device,
                layout.handle(),
                layout.sets(),
                params_address,
                crate::image::array_twin::sampled(stand_in.view()),
                stand_in.sampler(),
                StandIn::layout(),
                stand_in.storage_view(),
            ) {
                Ok(db) => db,
                Err(e) => {
                    drop(stand_in);
                    unsafe {
                        raw.destroy_buffer(buffer, None);
                        raw.free_counted(memory);
                    }
                    return Err(e);
                }
            };
            return Ok(Bound {
                desc_buffers: Some(desc_buffers),
                sets: None,
                device: raw.clone(),
                buffer,
                memory,
                _stand_in: stand_in,
                push_parameters: false,
                update_lock: parking_lot::Mutex::new(()),
            });
        }
        // Fallback path: pooled `VkDescriptorSet`s (plus optional `pushDescriptor` for Set 0).
        let sets = match Sets::new(device, layout, 1) {
            Ok(sets) => sets,
            Err(e) => {
                // SAFETY: both were created above, in the reverse order.
                unsafe {
                    raw.free_counted(memory);
                    raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        };
        let push_parameters = layout.uses_push_descriptor();
        if !push_parameters {
            if let Err(e) =
                sets.set_parameters(PARAMETERS_SET as usize, buffer, PARAMETERS_SLICE_BYTES)
            {
                drop(sets);
                unsafe {
                    raw.free_counted(memory);
                    raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        }
        let stand_in = match StandIn::new(device) {
            Ok(stand_in) => stand_in,
            Err(e) => {
                drop(sets);
                unsafe {
                    raw.free_counted(memory);
                    raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        };
        let sampled_index = if push_parameters {
            0
        } else {
            SAMPLED_SET as usize
        };
        if let Err(e) = sets.set_sampled_placeholder(
            sampled_index,
            stand_in.view(),
            stand_in.sampler(),
            StandIn::layout(),
        ) {
            drop(sets);
            unsafe {
                raw.free_counted(memory);
                raw.destroy_buffer(buffer, None);
            }
            return Err(e);
        }
        Ok(Bound {
            desc_buffers: None,
            sets: Some(sets),
            device: raw.clone(),
            buffer,
            memory,
            _stand_in: stand_in,
            push_parameters,
            update_lock: parking_lot::Mutex::new(()),
        })
    }

    /// The sets, in set order, which is what a bind takes.
    pub fn all(&self) -> &[vk::DescriptorSet] {
        self.sets.as_ref().map_or(&[], Sets::all)
    }

    /// The set index the bind starts at: set 0, the parameters.
    pub fn first_set(&self) -> u32 {
        PARAMETERS_SET
    }

    /// Whether set 0 uses Vulkan 1.4 `pushDescriptor`.
    pub fn uses_push_descriptor(&self) -> bool {
        self.push_parameters
    }

    /// Whether Set 0 / Set 1 / Set 2 are backed by `VK_EXT_descriptor_buffer`.
    pub fn uses_descriptor_buffer(&self) -> bool {
        self.desc_buffers.is_some()
    }

    /// The parameters ring `VkBuffer` handle (for `vkCmdPushDescriptorSet`).
    pub fn parameters_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Set 2 (the storage-image descriptor set).
    pub fn storage_set(&self) -> Option<vk::DescriptorSet> {
        let index = if self.push_parameters {
            STORAGE_SET as usize - 1
        } else {
            STORAGE_SET as usize
        };
        self.sets.as_ref().and_then(|sets| sets.get(index))
    }

    /// Set 1 (the sampled-image descriptor set).
    pub fn sampled_set(&self) -> Option<vk::DescriptorSet> {
        let index = if self.push_parameters {
            0
        } else {
            SAMPLED_SET as usize
        };
        self.sets.as_ref().and_then(|sets| sets.get(index))
    }

    /// The stand-in sampler, usable for binding real title textures into Set 1.
    pub fn stand_in_sampler(&self) -> vk::Sampler {
        self._stand_in.sampler()
    }

    /// Writes a real title texture into slot `slot` (`0..SAMPLED_COUNT`) of Set 1.
    pub fn update_sampled(&self, slot: u32, image: vk::ImageView, layout: vk::ImageLayout) {
        if slot >= SAMPLED_COUNT {
            return;
        }
        if crate::capture::shadow::armed() {
            use ash::vk::Handle as _;
            let stand_in = image == self._stand_in.view();
            crate::capture::shadow::note_sampled(slot, if stand_in { 0 } else { image.as_raw() }, layout.as_raw());
        }
        crate::desc_heap::sets::sampled(slot, ash::vk::Handle::as_raw(image), layout);
        if let Some(ref db) = self.desc_buffers {
            db.write_sampled(slot, crate::image::array_twin::sampled(image), self._stand_in.sampler(), layout);
            return;
        }
        self.write_sampled_descriptor(slot, image, layout);
    }

    fn write_sampled_descriptor(&self, slot: u32, image: vk::ImageView, layout: vk::ImageLayout) {
        let Some(set) = self.sampled_set() else {
            return;
        };
        let info = [vk::DescriptorImageInfo::default()
            .image_view(crate::image::array_twin::sampled(image))
            .sampler(self._stand_in.sampler())
            .image_layout(layout)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(SAMPLED_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info)];
        // SAFETY: `set` belongs to `self.sets` on `self.device`, `slot < SAMPLED_COUNT`,
        // and `image` is a live `VkImageView` whose layout matches `layout`.
        let _guard = self.update_lock.lock();
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
    }

    /// Resets `slot` (`1..SAMPLED_COUNT`) back to the stand-in texture so a
    /// retired `VkImageView` is never left dangling in Set 1.
    pub fn clear_sampled(&self, slot: u32) {
        if slot == 0 || slot >= SAMPLED_COUNT {
            return;
        }
        crate::capture::shadow::note_sampled(slot, 0, 0);
        crate::desc_heap::sets::sampled(slot, ash::vk::Handle::as_raw(self._stand_in.view()), StandIn::layout());
        if let Some(ref db) = self.desc_buffers {
            db.clear_sampled(slot);
            return;
        }
        self.write_sampled_descriptor(slot, self._stand_in.view(), StandIn::layout());
    }

    /// Writes a UAV into slot `slot` (`1..SAMPLED_COUNT`) of Set 2, in the
    /// image's `GENERAL` layout. Slot zero is deliberately left unwritten and
    /// guarded in SPIR-V.
    pub fn update_storage_raw(&self, slot: u32, view_raw: u64) {
        use ash::vk::Handle as _;
        if slot == 0 || slot >= SAMPLED_COUNT || view_raw == 0 {
            return;
        }
        if crate::capture::shadow::armed() {
            crate::capture::shadow::note_storage(slot, if view_raw == self._stand_in.storage_view().as_raw() { 0 } else { view_raw });
        }
        crate::desc_heap::sets::storage(slot, view_raw);
        if let Some(ref db) = self.desc_buffers {
            db.write_storage(slot, vk::ImageView::from_raw(view_raw));
            return;
        }
        self.write_storage_descriptor(slot, view_raw);
    }

    fn write_storage_descriptor(&self, slot: u32, view_raw: u64) {
        use ash::vk::Handle as _;
        let Some(set) = self.storage_set() else { return };
        let info = [vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::from_raw(view_raw))
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(STORAGE_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&info)];
        // SAFETY: `set` belongs to this bound pipeline and the caller owns a
        // live whole-resource colour view of a storage-capable image.
        let _guard = self.update_lock.lock();
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
    }

    /// Resets Set 2 `slot` (`1..SAMPLED_COUNT`) back to the storage stand-in
    /// image in `GENERAL` layout so a retired `VkImageView` is never left
    /// dangling in Set 2.
    pub fn clear_storage(&self, slot: u32) {
        use ash::vk::Handle as _;
        if slot == 0 || slot >= SAMPLED_COUNT {
            return;
        }
        let stand_in_raw = self._stand_in.storage_view().as_raw();
        crate::capture::shadow::note_storage(slot, 0);
        if let Some(ref db) = self.desc_buffers {
            db.clear_storage(slot);
            return;
        }
        crate::desc_heap::sets::storage(slot, stand_in_raw);
        self.write_storage_descriptor(slot, stand_in_raw);
    }

    /// Learns the console sampler words `words` (`VICTORY_SAMPLER_STATE=1`): the
    /// host writes the Vulkan sampler into Set 1 binding 1 where a shader that
    /// hashes the same words will look. Returns the number of samplers made.
    pub fn learn_sampler(&self, words: [u32; 4], literal: bool) -> u32 {
        self.desc_buffers.as_ref().map_or(0, |db| db.learn_sampler(words, literal))
    }

    /// `(samplers made, bucket collisions)` of the S# registry.
    pub fn sampler_stats(&self) -> (usize, u32) {
        self.desc_buffers.as_ref().map_or((0, 0), |db| db.sampler_stats())
    }

    /// Raw-handle form of [`update_sampled`](Self::update_sampled) for callers
    /// that do not depend on `ash` directly.
    pub fn update_sampled_raw(&self, slot: u32, view_raw: u64, shader_read_only: bool) {
        use ash::vk::Handle as _;
        let layout = if shader_read_only {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::GENERAL
        };
        self.update_sampled(slot, vk::ImageView::from_raw(view_raw), layout);
    }

    /// The set the parameters block lives in, already written.
    pub fn parameters(&self) -> Option<vk::DescriptorSet> {
        if self.push_parameters {
            return None;
        }
        self.sets
            .as_ref()
            .and_then(|sets| sets.get(PARAMETERS_SET as usize))
    }
}

/// Compact `Copy` descriptor-bind metadata cached once alongside [`Layout`] and
/// [`Bound`] so callers can build `Command::PushDescriptorBuffer` with one load.
#[derive(Clone, Copy, Debug)]
pub struct SetsTemplate {
    uses_push_descriptor: bool,
    layout: vk::PipelineLayout,
    buffer: vk::Buffer,
    sampled_set: Option<vk::DescriptorSet>,
    storage_set: Option<vk::DescriptorSet>,
}

impl SetsTemplate {
    /// Builds the template for a `(layout, bound)` pair.
    pub fn new(layout: &Layout, bound: &Bound) -> Self {
        Self {
            uses_push_descriptor: bound.uses_push_descriptor(),
            layout: layout.handle(),
            buffer: bound.parameters_buffer(),
            sampled_set: bound.sampled_set(),
            storage_set: bound.storage_set(),
        }
    }

    /// Whether set 0 uses Vulkan 1.4 `pushDescriptor`.
    #[inline(always)]
    pub fn uses_push_descriptor(self) -> bool {
        self.uses_push_descriptor
    }

    /// Builds `Command::PushDescriptorBuffer` directly from this template, or
    /// `None` when push descriptors are not enabled.
    #[inline(always)]
    pub fn push_command(
        self,
        offset: u32,
        point: vk::PipelineBindPoint,
    ) -> Option<crate::stream::Command> {
        if !self.uses_push_descriptor {
            return None;
        }
        Some(crate::stream::Command::PushDescriptorBuffer {
            point,
            layout: self.layout,
            set: PARAMETERS_SET,
            binding: PARAMETERS_BINDING,
            buffer: self.buffer,
            offset: u64::from(offset),
            range: PARAMETERS_SLICE_BYTES,
            sampled_set: self.sampled_set,
            storage_set: self.storage_set,
        })
    }
}

impl Drop for Bound {
    fn drop(&mut self) {
        // Descriptor buffers and sets go first: a descriptor naming a destroyed
        // buffer is the use-after-free validation reports.
        drop(self.desc_buffers.take());
        drop(self.sets.take());
        // SAFETY: this object created both on this device, and holds the clone
        // that keeps it alive until after this call.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_counted(self.memory);
        }
    }
}

/// A shader stage and the module that implements it.
pub struct Stage<'a> {
    pub stage: vk::ShaderStageFlags,
    pub module: &'a ShaderModule,
}

/// The rasterization state every title pipeline has: filled. The faces it culls, its front and its
/// depth bias are dynamic (`crate::raster_mode`, `crate::raster::bias`); what stands here for them is not used.
pub(crate) fn raster_state() -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0)
}

impl Stage<'_> {
    /// The `VkPipelineShaderStageCreateInfo` for this stage.
    pub(crate) fn info(&self) -> vk::PipelineShaderStageCreateInfo<'_> {
        let info = vk::PipelineShaderStageCreateInfo::default()
            .stage(self.stage)
            .module(self.module.handle())
            .name(ENTRY_POINT);
        match self.module.specialization() {
            Some(spec) => info.specialization_info(spec),
            None => info,
        }
    }
}

/// What a graphics pipeline draws.
///
/// A console vertex shader reads its attributes through fetched signature
/// rows rather than as Vulkan vertex inputs, so a pipeline declares no
/// vertex bindings and the draw is a plain whole-vertex one; a title whose
/// pipeline does want real buffers is a shape to add with it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graphics {
    /// The primitive the draw assembles, `None` for the console's default.
    pub topology: Option<vk::PrimitiveTopology>,
    /// The depth comparison, `None` when the target has no depth attachment.
    pub depth: Option<vk::CompareOp>,
    /// The title's own depth and stencil state, when its description
    /// named one: it replaces the default test of [`Self::depth`] (which
    /// still says whether there is a depth attachment at all).
    pub depth_stencil: Option<crate::depth_stencil::DepthStencil>,
    /// How the first colour target blends, already translated from the
    /// console's numbering ([`crate::translate::blends`]). `None` writes the
    /// target opaquely, which is what a title's default state block says.
    pub blend: Option<Blend>,
    /// Which faces the rasterizer drops, from the console's cull mode
    /// ([`crate::translate::cull`]).
    pub cull: Cull,
    /// The vertex attributes the shader declares: `(location, components)`,
    /// one per fetched row, and the stride of the vertex buffer they come
    /// from.
    ///
    /// A console vertex shader fetches its attributes itself; on this target
    /// the hardware does it, which means the pipeline has to describe exactly
    /// the locations the module declares (`VUID-VkGraphicsPipelineCreateInfo-
    /// Input-07904`) and the stride the title's `D3D12_VERTEX_BUFFER_VIEW`
    /// stated. Empty for a pipeline with no vertex inputs, and for a draw
    /// whose view the caller never saw.
    pub vertex: VertexInput,
}

/// What a graphics pipeline needs to know about its vertex data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexInput {
    /// `(location, components, format bits, byte offset)` of each attribute, in
    /// the shader's order.
    ///
    /// `format` is a `DXGI_FORMAT` from the title's input layout, or 0 for a
    /// location it did not describe -- and then the attribute is a `vec4` at
    /// `location * 16`, which is what the emitter declares.
    pub attributes: Vec<(u32, u8, i32, u32)>,
    /// The bytes between two vertices in binding 0.
    pub stride: u32,
}

/// The console's cull mode, in Vulkan's terms.
///
/// D3D12's numbering: 1 none, 2 front, 3 back. The default here is "none",
/// which draws both faces — a pipeline that culled faces the title wanted
/// would lose geometry the title drew, which is the more visible failure of
/// the two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cull {
    /// Both faces are drawn.
    #[default]
    None,
    /// Front faces are dropped.
    Front,
    /// Back faces are dropped.
    Back,
}

impl Cull {
    /// The Vulkan flags.
    ///
    /// Vulkan culls the face named, so the console's `FRONT` culls Vulkan's
    /// front and vice versa — the two enumerations name the same face, and
    /// the flag means the same thing, which is why this is a straight
    /// mapping and not a swap.
    pub fn to_vulkan(self) -> vk::CullModeFlags {
        match self {
            Cull::None => vk::CullModeFlags::NONE,
            Cull::Front => vk::CullModeFlags::FRONT,
            Cull::Back => vk::CullModeFlags::BACK,
        }
    }
}

/// One colour target's blend, in Vulkan's terms.
///
/// The console's description is four numbers; this is what they mean, which
/// is why it is built by [`crate::translate`] rather than here: a pipeline
/// created from a title's state block should carry the translated state, not
/// the numbers it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    /// The source factor of the colour and the alpha channel.
    pub src: vk::BlendFactor,
    /// The destination factor of both.
    pub dst: vk::BlendFactor,
    /// How the two are combined.
    pub op: vk::BlendOp,
    /// The alpha channel's own `(src, dst, op)`, when the title names separate
    /// alpha factors; `None` blends alpha as colour.
    pub alpha: Option<(vk::BlendFactor, vk::BlendFactor, vk::BlendOp)>,
}

impl Blend {
    /// The attachment state this describes: colour and alpha the same, which
    /// is what the console's own default does and what a title that does not
    /// name separate alpha factors means.
    pub fn attachment(&self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(self.src)
            .dst_color_blend_factor(self.dst)
            .color_blend_op(self.op)
            .src_alpha_blend_factor(self.alpha.map_or(self.src, |a| a.0))
            .dst_alpha_blend_factor(self.alpha.map_or(self.dst, |a| a.1))
            .alpha_blend_op(self.alpha.map_or(self.op, |a| a.2))
            // Every channel is written: a title's mask is a separate field,
            // and a pipeline that dropped channels would be a silently wrong
            // image rather than a visible one.
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    }
}

impl Graphics {
    /// The topology to record, with the console's default filled in.
    pub fn topology(&self) -> vk::PrimitiveTopology {
        self.topology
            .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST)
    }

    /// The depth-stencil state for this description.
    ///
    /// A pipeline with a depth attachment tests and writes it; one without
    /// says so, which is what a pass over a colour target alone requires.
    pub fn depth_stencil(&self) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
        if let (Some(_), Some(own)) = (self.depth, self.depth_stencil) {
            return own.state();
        }
        match self.depth {
            Some(op) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(op)
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0),
            None => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0),
        }
    }
}

/// A created pipeline. Dropping it destroys the `VkPipeline` and nothing
/// else: the layout and the modules belong to their own owners.
pub struct Pipeline {
    device: ash::Device,
    pipeline: vk::Pipeline,
    /// The layout the pipeline was made against: binding a pipeline without
    /// its set is never what a caller means, so `bind` does both.
    layout: vk::PipelineLayout,
    /// Which set index the bind starts at: the parameter block is set 0.
    first_set: u32,
    /// Graphics or compute, decided once at creation.
    point: vk::PipelineBindPoint,
    /// What it is, for the live counts (`crate::pipeline_live`).
    kind: crate::pipeline_live::LiveKind,
    /// Bytes of the stored binary it was imported from (0: compiled, or from the cache).
    binary_bytes: u64,
    /// The driver object was destroyed ahead of the drop ([`Pipeline::destroy_early`]).
    gone: std::sync::atomic::AtomicBool,
    /// Whether this pipeline's handle is registered in the mesh-pipeline set.
    is_mesh: std::sync::atomic::AtomicBool,
}

/// Dynamic states for mesh-shader graphics pipelines: `PIPELINE_STATES` without
/// vertex-input / primitive-topology states.
const MESH_PIPELINE_STATES: [vk::DynamicState; 18] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
    vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
    vk::DynamicState::COLOR_WRITE_MASK_EXT,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
];

impl Pipeline {
    /// A graphics pipeline from `stages` into `color` targets and, when
    /// `state.depth` names one, a depth target.
    ///
    /// Created outside any render pass, so the formats are declared here and
    /// a mismatch with the attachments of a rendering pass is a validation
    /// error rather than a silently wrong frame.
    ///
    /// `cache` is the run's pipeline cache ([`crate::cache::Cache`]); pass
    /// `vk::PipelineCache::null()` for a run that wants none.
    pub fn graphics(
        device: &Device,
        layout: &Layout,
        stages: &[Stage<'_>],
        color: &[vk::Format],
        depth: Option<vk::Format>,
        state: Graphics,
        cache: vk::PipelineCache,
    ) -> Result<Pipeline, String> {
        if stages.is_empty() {
            return Err("a graphics pipeline needs a stage".to_owned());
        }
        // Vulkan 1.4 `maintenance5`: keep inline `VkShaderModuleCreateInfo`
        // structs alive in a SmallVec so their pointers remain valid
        // across `vkCreateGraphicsPipelines` without heap-allocating for common stage counts.
        let mut inline_modules: smallvec::SmallVec<[Option<vk::ShaderModuleCreateInfo<'_>>; 4]> =
            stages
                .iter()
                .map(|s| {
                    s.module
                        .inline_code()
                        .map(|code| vk::ShaderModuleCreateInfo::default().code(code))
                })
                .collect();
        let infos: smallvec::SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 4]> = stages
            .iter()
            .zip(inline_modules.iter_mut())
            .map(|(s, inline)| {
                let mut info = s.info();
                if let Some(smci) = inline {
                    info.p_next = std::ptr::from_mut(smci).cast::<std::ffi::c_void>();
                }
                info
            })
            .collect();
        // Everything a title states per draw is dynamic state, set by the
        // recorder before the draw (`crate::dynamic`): vertex input (bindings,
        // attributes, strides), topology, blend enable and equation, depth
        // test/write/compare and the stencil test, ops, masks and reference.
        // What stays in the pipeline is what cannot move: the shaders, the
        // layout and the attachment formats (`docs/vulkan-dynamic-state.md`).
        let missing = crate::dynamic::missing(device);
        if !missing.is_empty() {
            return Err(format!(
                "a graphics pipeline needs dynamic state this device lacks: {}",
                missing.join(", ")
            ));
        }
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        // The topology here only names the class; the recorder sets the real
        // one (`vkCmdSetPrimitiveTopology`).
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(state.topology());
        // Viewport and scissor are dynamic: a title changes them per draw and
        // the recording layer sets them, so the pipeline only declares them.
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let has_mesh = stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT);
        let dynamic: &[vk::DynamicState] = if has_mesh {
            &MESH_PIPELINE_STATES
        } else {
            &crate::dynamic::PIPELINE_STATES
        };
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
        // Culling is the console's: a title that culls back faces gets the
        // same winding rule it was compiled for, and one that culls nothing
        // (the default here) draws every triangle.
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(state.cull.to_vulkan())
            // Clockwise: the console's default front face, which the flipped
            // viewport (`crate::stream::handles::viewport`) keeps clockwise
            // on the target.
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Test, write, compare and the stencil are dynamic; the bounds are not.
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);
        // Blend enable and equation are dynamic; every channel is written.
        let blends: smallvec::SmallVec<[vk::PipelineColorBlendAttachmentState; 8]> = color
            .iter()
            .map(|_| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            })
            .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        // `p_next` is written by hand because this fork's `ash` has no
        // `push_next` (the same reason `device/create.rs` chains its feature
        // structs that way). `rendering` outlives the create call below.
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(color)
            .depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED))
            // A combined depth-stencil target is the stencil attachment too
            // (`Command::BeginTarget`), and a pipeline must say so for its
            // stencil test to run.
            .stencil_attachment_format(
                depth
                    .filter(|f| crate::format::aspect(*f).contains(vk::ImageAspectFlags::STENCIL))
                    .unwrap_or(vk::Format::UNDEFINED),
            );
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(layout.pipeline_create_flags() | crate::shader_stats::flags(device))
            .stages(&infos)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_state)
            .layout(layout.handle())
            .render_pass(vk::RenderPass::null())
            .subpass(0);
        if !has_mesh {
            info = info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }
        info.p_next = std::ptr::from_mut(&mut rendering).cast::<std::ffi::c_void>();
        let raw = device.device().clone();
        let original_p_next = std::ptr::from_ref(&rendering).cast::<std::ffi::c_void>();
        // Through the pipeline store (`crate::pipeline_binary`): with
        // `VICTORY_PIPELINE_STORE=binary` a stored binary is imported or the
        // compile is captured and stored; otherwise this is the plain create.
        let flags = info.flags;
        let mut pipeline_create = vk::PipelineCreateInfoKHR::default();
        pipeline_create.p_next = std::ptr::from_ref(&info).cast::<std::ffi::c_void>().cast_mut();
        let mut chained = info;
        let created = crate::pipeline_binary::create(device, &pipeline_create, flags, original_p_next, |p_next, cached| {
            chained.p_next = p_next;
            let cache = if cached { cache } else { vk::PipelineCache::null() };
            // SAFETY: every pointer inside `chained` is a local of this
            // function that outlives the call, the layout was made by this
            // device, and each stage borrows a live module.
            unsafe { raw.create_graphics_pipelines(cache, &[chained], None) }
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        });
        match created {
            Ok(pipelines) => match pipelines.first() {
                Some(pipeline) => {
                    crate::indirect_clamp::writes::register_many(
                        vk::Handle::as_raw(*pipeline),
                        stages.iter().map(|s| s.module.code()),
                    );
                    let built = Pipeline::new(
                        device,
                        *pipeline,
                        layout.handle(),
                        vk::PipelineBindPoint::GRAPHICS,
                        crate::pipeline_live::LiveKind::Whole,
                    );
                    if has_mesh {
                        built.mark_mesh();
                    }
                    Ok(built)
                }
                None => Err("vkCreateGraphicsPipelines made nothing".to_owned()),
            },
            Err(e) => Err(e),
        }
    }

    /// A graphics pipeline (or library) another module made: wraps the handle so
    /// it is destroyed with the object, like any other.
    pub(crate) fn from_raw(
        device: &Device,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        kind: crate::pipeline_live::LiveKind,
    ) -> Pipeline {
        Pipeline::new(device, pipeline, layout, vk::PipelineBindPoint::GRAPHICS, kind)
    }

    /// Records that this pipeline was built with `VK_EXT_mesh_shader`.
    pub(crate) fn mark_mesh(&self) {
        self.is_mesh.store(true, std::sync::atomic::Ordering::Relaxed);
        register_mesh_pipeline(self.pipeline);
    }

    /// The handle a bind call takes.
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// This pipeline as the stream command that binds it.
    ///
    /// A caller that records into a stream (the console's list, replaying a
    /// title's bind) needs the command rather than the call: a stream is a
    /// value that can be built and replayed with no recording open, and the
    /// bind is what `CommandBuffer::can_draw` is waiting for.
    pub fn bind_command(&self) -> crate::stream::Command {
        crate::stream::Command::BindPipeline {
            point: self.point,
            pipeline: self.pipeline,
            layout: self.layout,
        }
    }

    /// Records a `vkCmdBindPipeline` plus the one descriptor set the layout
    /// has, so a caller cannot bind a pipeline without the parameters its
    /// shaders read.
    ///
    /// The bind point follows from the stages the pipeline was made for; a
    /// pipeline remembers which, so this needs no flag from the caller.
    pub fn bind(&self, buffer: vk::CommandBuffer, set: vk::DescriptorSet) {
        // SAFETY: `buffer` is recording (the caller records between begin and
        // end) and both handles were created on this pipeline's device.
        unsafe {
            self.device
                .cmd_bind_pipeline(buffer, self.point, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                buffer,
                self.point,
                self.layout,
                self.first_set,
                &[set],
                &[],
            );
        }
    }
}

/// Fast non-cryptographic hasher for raw `u64` Vulkan handles (avoids SipHash).
#[derive(Clone, Copy, Default)]
pub(crate) struct U64BuildHasher;

#[derive(Default)]
pub(crate) struct U64Hasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline(always)]
pub(crate) fn hash_u64(x: u64) -> u64 {
    let z = x.wrapping_mul(FX_K);
    z ^ (z >> 32)
}

impl std::hash::Hasher for U64Hasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(FX_K);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = hash_u64(self.0.rotate_left(5) ^ i);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl std::hash::BuildHasher for U64BuildHasher {
    type Hasher = U64Hasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        U64Hasher(0)
    }
}

const MESH_SHARDS: usize = 16;

#[repr(align(64))]
struct MeshShard {
    count: std::sync::atomic::AtomicUsize,
    set: parking_lot::RwLock<Option<std::collections::HashSet<u64, U64BuildHasher>>>,
}

impl MeshShard {
    const fn new() -> Self {
        Self {
            count: std::sync::atomic::AtomicUsize::new(0),
            set: parking_lot::RwLock::new(None),
        }
    }

    fn insert(&self, raw: u64) -> bool {
        let mut guard = self.set.write();
        let set = guard.get_or_insert_with(|| std::collections::HashSet::with_hasher(U64BuildHasher));
        if set.insert(raw) {
            self.count.fetch_add(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    }

    fn remove(&self, raw: u64) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        let mut guard = self.set.write();
        if let Some(set) = guard.as_mut()
            && set.remove(&raw)
        {
            self.count.fetch_sub(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn contains(&self, raw: u64) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        self.set
            .read()
            .as_ref()
            .is_some_and(|set| set.contains(&raw))
    }
}

/// Sharded registry of live graphics pipelines built with `VK_EXT_mesh_shader`.
static MESH_PIPELINES: [MeshShard; MESH_SHARDS] = [const { MeshShard::new() }; MESH_SHARDS];
static MESH_PIPELINE_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline(always)]
fn mesh_shard(raw: u64) -> &'static MeshShard {
    &MESH_PIPELINES[(hash_u64(raw) as usize) & (MESH_SHARDS - 1)]
}

pub(crate) fn register_mesh_pipeline(pipeline: vk::Pipeline) {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 {
        return;
    }
    if mesh_shard(raw).insert(raw) {
        MESH_PIPELINE_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn unregister_mesh_pipeline(pipeline: vk::Pipeline) {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 || MESH_PIPELINE_TOTAL.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    if mesh_shard(raw).remove(raw) {
        MESH_PIPELINE_TOTAL.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Whether `pipeline` was created with a `Stage::Mesh` (`VK_EXT_mesh_shader`).
#[inline(always)]
pub(crate) fn is_mesh_pipeline(pipeline: vk::Pipeline) -> bool {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 || MESH_PIPELINE_TOTAL.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    mesh_shard(raw).contains(raw)
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // The same destroy as `destroy_early`, which may have run already.
        self.destroy_early();
    }
}

#[path = "pipeline_slice_lines.rs"]
mod slice_lines;
pub(crate) use slice_lines::counts as slice_line_counts;
/// The 8 bytes at ring byte `at` were rewritten (`table_mirror::patch_slice`). Call after the write.
pub(crate) fn parameters_patched(at: usize) {
    slice_lines::patched(at);
}
#[cfg(test)]
#[path = "pipeline_slice_tests.rs"]
mod slice_tests;
#[cfg(all(test, target_arch = "x86_64"))]
#[path = "pipeline_slice_lines_bench.rs"]
mod slice_lines_bench;
#[path = "pipeline_compute.rs"]
mod compute;
pub use compute::{Probe, probe_supported};

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout must describe exactly what the emitter declares, or a
    /// shader this pipeline was built for binds nothing.
    #[test]
    fn the_layout_offers_the_parameter_block_the_emitter_declares() {
        let bindings = bindings();
        assert_eq!(
            bindings.len(),
            3,
            "the parameter block, sampled images and storage images"
        );
        let binding = &bindings[0];
        assert_eq!(binding.binding, PARAMETERS_BINDING);
        assert_eq!(
            binding.descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            "root parameters are addresses in a dynamic dword array"
        );
        assert_eq!(binding.descriptor_count, 1);
        assert_eq!(binding.stage_flags, vk::ShaderStageFlags::ALL);
        assert_eq!(PARAMETERS_SET, 0);
        // A texture is not an address, so it is not in the parameter block:
        // the second set carries combined image samplers, and its length is
        // the largest index a shader can name.
        let sampled = &bindings[1];
        assert_eq!(sampled.binding, SAMPLED_BINDING);
        assert_eq!(
            sampled.descriptor_type,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            "a shader samples through a combined image sampler"
        );
        assert_eq!(sampled.descriptor_count, SAMPLED_COUNT);
        assert_eq!(sampled.stage_flags, vk::ShaderStageFlags::ALL);
        assert_eq!(SAMPLED_SET, 1);
        let storage = &bindings[2];
        assert_eq!(storage.binding, STORAGE_BINDING);
        assert_eq!(storage.descriptor_type, vk::DescriptorType::STORAGE_IMAGE);
        assert_eq!(storage.descriptor_count, SAMPLED_COUNT);
        assert_eq!(storage.stage_flags, vk::ShaderStageFlags::ALL);
        assert_eq!(STORAGE_SET, 2);
    }

    #[test]
    fn a_graphics_description_defaults_to_a_triangle_list_and_no_depth() {
        let plain = Graphics::default();
        assert_eq!(plain.topology(), vk::PrimitiveTopology::TRIANGLE_LIST);
        let depth = plain.depth_stencil();
        assert_eq!(depth.depth_test_enable, vk::FALSE);
        assert_eq!(depth.depth_write_enable, vk::FALSE);
    }

    #[test]
    fn a_depth_comparison_turns_the_test_and_the_write_on() {
        let tested = Graphics {
            topology: Some(vk::PrimitiveTopology::TRIANGLE_STRIP),
            depth: Some(vk::CompareOp::GREATER_OR_EQUAL),
            ..Graphics::default()
        };
        assert_eq!(tested.topology(), vk::PrimitiveTopology::TRIANGLE_STRIP);
        let depth = tested.depth_stencil();
        assert_eq!(depth.depth_test_enable, vk::TRUE);
        assert_eq!(depth.depth_write_enable, vk::TRUE);
        assert_eq!(depth.depth_compare_op, vk::CompareOp::GREATER_OR_EQUAL);
        assert_eq!(depth.min_depth_bounds, 0.0);
        assert_eq!(depth.max_depth_bounds, 1.0);
    }

    /// A translated signature becomes a set layout with the bindings its
    /// parameters named, and its inline constants become the push-constant
    /// range — checked here without a device, because the numbers are the
    /// whole of what a caller can get wrong.
    #[test]
    fn a_signature_lowers_to_the_layout_a_pipeline_takes() {
        use crate::signature::{Parameter, Shape, Signature};

        let direct = Signature::new(vec![
            Parameter::Constant {
                entry: 0,
                offset: 0,
                size: 256,
            },
            Parameter::Buffer {
                entry: 1,
                offset: 0,
                size: 4096,
            },
            Parameter::Constants { dwords: 4 },
        ])
        .lower(false)
        .expect("a direct signature");
        assert!(matches!(direct.shape, Shape::Direct { bindings: 2 }));
        assert_eq!(direct.bindings.len(), 2);
        assert_eq!(direct.push_constants, 16);

        let heap = Signature::new(vec![
            Parameter::Constant {
                entry: 0,
                offset: 0,
                size: 256,
            },
            Parameter::Sampled {
                entry: 2,
                sampler: Some(3),
            },
        ])
        .lower(true)
        .expect("a heap signature");
        assert!(matches!(heap.shape, Shape::Heap { parameters: 2 }));
        assert_eq!(
            heap.bindings.len(),
            1,
            "one array, not one binding per parameter"
        );
        assert_eq!(heap.push_constants, 0, "no inline block, so no range");
    }

    /// An opaque target is one with blending off, and a blending one carries
    /// the factors and the operation the console's numbers translated to.
    #[test]
    fn a_targets_blend_is_the_translated_state() {
        let blend = super::Blend {
            src: super::super::translate::blend_factor(5).unwrap(),
            dst: super::super::translate::blend_factor(6).unwrap(),
            op: super::super::translate::blend_op(1).unwrap(),
            alpha: None,
        };
        let attachment = blend.attachment();
        assert_eq!(attachment.blend_enable, vk::TRUE);
        assert_eq!(
            attachment.src_color_blend_factor,
            vk::BlendFactor::SRC_ALPHA
        );
        assert_eq!(
            attachment.dst_color_blend_factor,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(attachment.color_blend_op, vk::BlendOp::ADD);
        assert_eq!(attachment.color_write_mask, vk::ColorComponentFlags::RGBA);
    }

    /// The stage name is the one the emitter gives its entry point; a
    /// different one would be a pipeline Vulkan refuses with no useful reason.
    #[test]
    fn the_entry_point_is_the_name_the_emitter_uses() {
        assert_eq!(ENTRY_POINT.to_str(), Ok("main"));
    }

    #[test]
    fn sets_template_builds_push_descriptor_command_only_when_enabled() {
        use ash::vk::Handle as _;
        let layout = vk::PipelineLayout::from_raw(0x111);
        let buffer = vk::Buffer::from_raw(0x222);
        let sampled = vk::DescriptorSet::from_raw(0x333);
        let storage = vk::DescriptorSet::from_raw(0x444);

        let push = SetsTemplate {
            uses_push_descriptor: true,
            layout,
            buffer,
            sampled_set: Some(sampled),
            storage_set: Some(storage),
        };
        assert!(push.uses_push_descriptor());
        match push.push_command(2048, vk::PipelineBindPoint::COMPUTE) {
            Some(crate::stream::Command::PushDescriptorBuffer {
                point,
                layout: got_layout,
                set,
                binding,
                buffer: got_buffer,
                offset,
                range,
                sampled_set,
                storage_set,
            }) => {
                assert_eq!(point, vk::PipelineBindPoint::COMPUTE);
                assert_eq!(got_layout, layout);
                assert_eq!(set, PARAMETERS_SET);
                assert_eq!(binding, PARAMETERS_BINDING);
                assert_eq!(got_buffer, buffer);
                assert_eq!(offset, 2048);
                assert_eq!(range, PARAMETERS_SLICE_BYTES);
                assert_eq!(sampled_set, Some(sampled));
                assert_eq!(storage_set, Some(storage));
            }
            _ => panic!("expected PushDescriptorBuffer"),
        }

        let sets = SetsTemplate {
            uses_push_descriptor: false,
            ..push
        };
        assert!(!sets.uses_push_descriptor());
        assert!(sets.push_command(2048, vk::PipelineBindPoint::GRAPHICS).is_none());
    }

    #[test]
    fn cached_flag_and_publish_serial_fast_paths() {
        use std::sync::atomic::{AtomicU8, Ordering};
        let off = AtomicU8::new(0);
        assert!(!cached_flag(&off, || false));
        assert_eq!(off.load(Ordering::Relaxed), 1);
        assert!(!cached_flag(&off, || panic!("init must run once")));

        let on = AtomicU8::new(0);
        assert!(cached_flag(&on, || true));
        assert_eq!(on.load(Ordering::Relaxed), 2);
        assert!(cached_flag(&on, || panic!("init must run once")));

        assert!(std::mem::align_of::<CacheAligned<std::sync::atomic::AtomicU64>>() >= 64);
        assert!(std::mem::align_of::<CacheAligned<std::sync::atomic::AtomicU32>>() >= 64);
        let before = PUBLISH_SERIAL.0.load(Ordering::Relaxed);
        assert_eq!(next_publish_serial(false), 0);
        assert_eq!(PUBLISH_SERIAL.0.load(Ordering::Relaxed), before);
        assert!(next_publish_serial(true) > before);
    }

    #[test]
    fn mesh_pipeline_states_match_filtered_pipeline_states() {
        let expected: Vec<vk::DynamicState> = crate::dynamic::PIPELINE_STATES
            .iter()
            .copied()
            .filter(|s| {
                !matches!(
                    *s,
                    vk::DynamicState::VERTEX_INPUT_EXT
                        | vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                        | vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                )
            })
            .collect();
        assert_eq!(MESH_PIPELINE_STATES.as_slice(), expected.as_slice());
    }

    #[test]
    fn sharded_mesh_registry_tracks_register_unregister_and_spreads_aligned_handles() {
        use ash::vk::Handle as _;
        let mut shards_hit = 0u32;
        for i in 1..=64u64 {
            let h = i << 12; // page-aligned handle pattern
            shards_hit |= 1u32 << ((hash_u64(h) as usize) & (MESH_SHARDS - 1));
        }
        assert!(shards_hit.count_ones() >= 12, "expected good shard spread: {shards_hit:#x}");

        let p1 = vk::Pipeline::from_raw(0x1000_0001_0000);
        let p2 = vk::Pipeline::from_raw(0x1000_0002_0000);
        assert!(!is_mesh_pipeline(vk::Pipeline::null()));
        assert!(!is_mesh_pipeline(p1));
        register_mesh_pipeline(p1);
        register_mesh_pipeline(p1); // idempotent duplicate
        register_mesh_pipeline(p2);
        assert!(is_mesh_pipeline(p1));
        assert!(is_mesh_pipeline(p2));
        unregister_mesh_pipeline(p1);
        assert!(!is_mesh_pipeline(p1));
        assert!(is_mesh_pipeline(p2));
        unregister_mesh_pipeline(p1); // idempotent remove
        unregister_mesh_pipeline(p2);
        assert!(!is_mesh_pipeline(p2));
        assert!(std::mem::align_of::<MeshShard>() >= 64);
    }

    #[test]
    fn mark_slice_bits_marks_only_requested_unique_in_range_slices() {
        let bits = mark_slice_bits([
            (0, 16),
            (5 * PARAMETERS_SLICE_BYTES, PARAMETERS_SLICE_BYTES),
            (5 * PARAMETERS_SLICE_BYTES + 128, 32), // duplicate slice 5
            (63 * PARAMETERS_SLICE_BYTES + 1000, 100), // spans slice 63 and 64
            ((PARAMETERS_SLICES - 1) * PARAMETERS_SLICE_BYTES, 8),
            (PARAMETERS_SLICES * PARAMETERS_SLICE_BYTES, 16), // out of range, skipped
            (0, 0), // zero span still touches first slice
        ]);

        let expected = [0usize, 5, 63, 64, PARAMETERS_SLICES as usize - 1];
        let mut got = Vec::new();
        for (word_idx, mut word) in bits.into_iter().enumerate() {
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                got.push(word_idx * 64 + bit);
            }
        }
        assert_eq!(got, expected);
    }
}
