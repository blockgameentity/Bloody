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

mod layout;
pub use layout::{Layout, bindings, descriptor_buffer_active, set0_descriptor_type, set_binding_flags, set_layout_create_flags};
#[cfg(test)]
pub(crate) use layout::title_push_ranges;
mod sets;
pub use sets::{Sets, StandIn};
mod parameters;
pub use parameters::{PARAMETERS_BYTES, PARAMETERS_SLICES, PARAMETERS_SLICE_BYTES, POINTER_CHECK_SLOT, SLICE_INDEX_SLOT, SLICE_SERIAL_SLOT, SLICE_STAMP_SLOT, force_root_dispatch_fast, last_parameters_offset, last_stamp, note_reused_parameters, root_dispatch_fast, slice_reusable, parameters_address, read_parameter_slices, read_parameter_span, read_parameters, restore_parameters, write_compute_parameters, write_compute_parameters_with_lap, write_parameters, write_parameters_with_lap};
pub(crate) use parameters::parameters_base;
use parameters::{PARAMETERS, PARAMETERS_ADDRESS, PARAMETERS_COHERENT, cached_flag};
#[cfg(test)]
use parameters::{CacheAligned, PARAMETERS_RING, PUBLISH_SERIAL, fill_slice, mark_slice_bits, next_publish_serial, write_slice};
#[cfg(test)]
use parameters::COMPOSE_FORCE;
mod bound;
mod graphics;
pub use graphics::{Blend, Cull, Graphics, Pipeline, Stage, VertexInput};
pub(crate) use graphics::raster_state;
#[cfg(test)]
use graphics::MESH_PIPELINE_STATES;
mod mesh_registry;
pub(crate) use mesh_registry::{U64BuildHasher, is_mesh_pipeline, register_mesh_pipeline, unregister_mesh_pipeline};
#[cfg(test)]
pub(crate) use mesh_registry::hash_u64;
#[cfg(test)]
use mesh_registry::{MESH_SHARDS, MeshShard};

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
    device: crate::device::DeviceTable,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Set 1's stand-in texture & sampler, outliving `desc_buffers` and `sets`.
    _stand_in: StandIn,
    /// Whether set 0 uses Vulkan 1.4 `pushDescriptor` (not allocated in `sets`).
    push_parameters: bool,
    /// Serializes `vkUpdateDescriptorSets` on Set 1/2 in the fallback path only.
    update_lock: parking_lot::Mutex<()>,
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
                device: crate::device::DeviceTable::of(&raw),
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
            device: crate::device::DeviceTable::of(&raw),
            buffer,
            memory,
            _stand_in: stand_in,
            push_parameters,
            update_lock: parking_lot::Mutex::new(()),
        })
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
mod tests;
