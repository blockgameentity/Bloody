//! Set 0 / Set 1 / Set 2 `VK_EXT_descriptor_buffer` runtime backing.
//!
//! Replaces `VkDescriptorPool` / `VkDescriptorSet` + `vkUpdateDescriptorSets`
//! with persistently-mapped, host-coherent GPU descriptor buffers:
//! - **Set 0** (`PARAMETERS_SET`): `PARAMETERS_SLICES` pre-populated
//!   `STORAGE_BUFFER` descriptors, one per parameter ring slice, selected at
//!   draw/dispatch time via `vkCmdSetDescriptorBufferOffsetsEXT`.
//! - **Set 1** (`SAMPLED_SET`): `SAMPLED_COUNT` `COMBINED_IMAGE_SAMPLER`
//!   descriptors written lock-free via `vkGetDescriptorEXT` into a buffer with
//!   `RESOURCE_DESCRIPTOR_BUFFER_EXT | SAMPLER_DESCRIPTOR_BUFFER_EXT`.
//! - **Set 2** (`STORAGE_SET`): `SAMPLED_COUNT` `STORAGE_IMAGE` descriptors
//!   written lock-free via `vkGetDescriptorEXT`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;
use ash::vk::Handle as _;
use parking_lot::RwLock;

use super::buffer::Buffer;
pub use super::plan::{
    BufferLayoutMode, Properties, SetBufferPlan, align_up, enabled_for, enabled_on_device,
    env_enabled, env_enabled_for,
};
use crate::command::CommandBuffer;
use crate::device::Device;
use crate::pipeline::{PARAMETERS_SLICE_BYTES, PARAMETERS_SLICES, SAMPLED_COUNT};

/// Shared immutable command-buffer binding metadata registered per `VkPipelineLayout`.
pub struct BindingState {
    loader: ash::ext::descriptor_buffer::Device,
    plan: SetBufferPlan,
    bindings: [(u64, vk::BufferUsageFlags); 2],
    binding_count: usize,
}

impl BindingState {
    /// Emits `vkCmdBindDescriptorBuffersEXT` for this layout's descriptor buffer(s).
    pub fn bind_buffers(&self, commands: &CommandBuffer<'_>) {
        let mut infos = [vk::DescriptorBufferBindingInfoEXT::default(); 2];
        for (dst, &(addr, usage)) in infos.iter_mut().zip(&self.bindings[..self.binding_count]) {
            *dst = vk::DescriptorBufferBindingInfoEXT::default()
                .address(addr)
                .usage(usage);
        }
        // SAFETY: recording is open, descriptor buffers outlive the command buffer,
        // and `address`/`usage` satisfy `VUID-VkDescriptorBufferBindingInfoEXT-*`.
        unsafe {
            self.loader
                .cmd_bind_descriptor_buffers(commands.raw(), &infos[..self.binding_count]);
        }
    }

    /// Emits `vkCmdSetDescriptorBufferOffsetsEXT` for all three sets (0, 1, 2).
    pub fn set_all_offsets(
        &self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set0_offset: u64,
    ) {
        let indices = self.plan.set_buffer_indices();
        let offsets = [
            set0_offset,
            self.plan.set1_base_offset,
            self.plan.set2_base_offset,
        ];
        // SAFETY: recording is open, buffers were bound via `bind_buffers`, and
        // all offsets are aligned to `descriptorBufferOffsetAlignment`.
        unsafe {
            self.loader.cmd_set_descriptor_buffer_offsets(
                commands.raw(),
                point,
                layout,
                0,
                &indices,
                &offsets,
            );
        }
    }

    /// Emits `vkCmdSetDescriptorBufferOffsetsEXT` for Set 0 only (Set 1 & 2 stay bound).
    pub fn set_param_offset(
        &self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set0_offset: u64,
    ) {
        let indices = [self.plan.set0_buffer_index];
        let offsets = [set0_offset];
        // SAFETY: as in `set_all_offsets`; Set 1 and Set 2 remain intact for `layout`.
        unsafe {
            self.loader.cmd_set_descriptor_buffer_offsets(
                commands.raw(),
                point,
                layout,
                0,
                &indices,
                &offsets,
            );
        }
    }

    pub fn set0_offset_for_param_bytes(&self, param_byte_offset: u64) -> u64 {
        self.plan
            .set0_offset_for_param_bytes(param_byte_offset, PARAMETERS_SLICE_BYTES)
    }
}

fn registry() -> &'static RwLock<HashMap<u64, Arc<BindingState>>> {
    static MAP: OnceLock<RwLock<HashMap<u64, Arc<BindingState>>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn lookup_layout(layout: vk::PipelineLayout) -> Option<Arc<BindingState>> {
    let raw = layout.as_raw();
    if raw == 0 {
        return None;
    }
    registry().read().get(&raw).cloned()
}

/// Per-command-buffer descriptor-buffer state tracked during [`crate::stream::Stream::record_with`].
///
/// Binds the descriptor buffers once per command buffer, binds Set 0/1/2 on the
/// first draw/dispatch for each bind point, and updates only Set 0's offset
/// when the parameter-ring slice changes (skipping identical redundant binds).
#[derive(Default)]
pub struct CommandBindState {
    bound_layout: u64,
    graphics_all_bound: bool,
    graphics_set0: Option<(u64, u64)>,
    compute_all_bound: bool,
    compute_set0: Option<(u64, u64)>,
}

impl CommandBindState {
    /// Invalidates cached per-bind-point offsets (e.g. after an explicit
    /// `Command::SetDescriptorOffsets`).
    pub fn invalidate_offsets(&mut self) {
        self.graphics_all_bound = false;
        self.graphics_set0 = None;
        self.compute_all_bound = false;
        self.compute_set0 = None;
    }

    /// Resets all cached descriptor-buffer bindings (e.g. after an internal
    /// pass that uses `vkCmdPushDescriptorSet` on a non-descriptor-buffer layout).
    pub fn invalidate_all(&mut self) {
        *self = Self::default();
    }

    /// Attempts to record a `Command::BindDescriptorSets` through
    /// `VK_EXT_descriptor_buffer`. Returns `true` if handled, `false` to fall
    /// through to `vkCmdBindDescriptorSets`.
    pub fn try_record_bind_descriptor_sets(
        &mut self,
        commands: &CommandBuffer<'_>,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> bool {
        if !sets.is_empty() {
            return false;
        }
        let Some(state) = lookup_layout(layout) else {
            return false;
        };
        let layout_raw = layout.as_raw();
        if self.bound_layout != layout_raw {
            state.bind_buffers(commands);
            self.bound_layout = layout_raw;
            self.invalidate_offsets();
        }
        let param_bytes = u64::from(dynamic_offsets.first().copied().unwrap_or(0));
        let set0_off = state.set0_offset_for_param_bytes(param_bytes);
        let (all_bound, last_set0) = match point {
            vk::PipelineBindPoint::COMPUTE => (&mut self.compute_all_bound, &mut self.compute_set0),
            _ => (&mut self.graphics_all_bound, &mut self.graphics_set0),
        };
        if !*all_bound {
            state.set_all_offsets(commands, point, layout, set0_off);
            *all_bound = true;
            *last_set0 = Some((layout_raw, set0_off));
        } else if *last_set0 != Some((layout_raw, set0_off)) {
            state.set_param_offset(commands, point, layout, set0_off);
            *last_set0 = Some((layout_raw, set0_off));
        }
        true
    }
}

/// Owned Set 0 / Set 1 / Set 2 persistently-mapped GPU descriptor buffers.
pub struct BoundDescriptorBuffers {
    layout_raw: u64,
    loader: ash::ext::descriptor_buffer::Device,
    plan: SetBufferPlan,
    /// Buffer 0: Set 0 + Set 2 (`Split2`), or Set 0 + Set 1 + Set 2 (`Unified1`).
    resource_buffer: Buffer,
    /// Buffer 1: Set 1 (`Split2`), or `None` (`Unified1`).
    sampled_buffer: Option<Buffer>,
    /// Pre-encoded stand-in bytes for O(1) lock-free `clear_sampled` / `clear_storage`.
    stand_in_sampled: Vec<u8>,
    stand_in_storage: Vec<u8>,
    /// Set 1 binding 1, with `VICTORY_SAMPLER_STATE=1`.
    sampler_array: Option<sampler_array::SamplerArray>,
}

mod sampler_array;

impl BoundDescriptorBuffers {
    /// Allocates and initializes Set 0 (`PARAMETERS_SLICES` storage-buffer slices),
    /// Set 1 (`SAMPLED_COUNT` combined image samplers pre-filled with the stand-in),
    /// and Set 2 (`SAMPLED_COUNT` storage images pre-filled with the storage stand-in).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Device,
        layout_handle: vk::PipelineLayout,
        set_layouts: &[vk::DescriptorSetLayout],
        params_buffer_address: u64,
        stand_in_view: vk::ImageView,
        stand_in_sampler: vk::Sampler,
        stand_in_layout: vk::ImageLayout,
        stand_in_storage_view: vk::ImageView,
    ) -> Result<BoundDescriptorBuffers, String> {
        if set_layouts.len() < 3 {
            return Err(format!(
                "descriptor buffers require 3 set layouts, got {}",
                set_layouts.len()
            ));
        }
        let props = Properties::query(device)?;
        let plan = SetBufferPlan::from_layouts(
            device,
            props,
            set_layouts[0],
            set_layouts[1],
            set_layouts[2],
            PARAMETERS_SLICES,
            SAMPLED_COUNT,
        )?;
        let loader = super::buffer::loader(device)?;

        let (resource_buffer, sampled_buffer) = match plan.mode {
            BufferLayoutMode::Split2 => {
                let res = Buffer::allocate_host_visible(
                    device,
                    plan.resource_buffer_bytes,
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT,
                )?;
                let samp = Buffer::allocate_host_visible(
                    device,
                    plan.sampled_buffer_bytes,
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                )?;
                (res, Some(samp))
            }
            BufferLayoutMode::Unified1 => {
                let unified = Buffer::allocate_host_visible(
                    device,
                    plan.resource_buffer_bytes,
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                )?;
                (unified, None)
            }
        };

        if resource_buffer.address() % plan.offset_alignment != 0 {
            return Err(format!(
                "resource descriptor buffer address {:#x} not aligned to {}",
                resource_buffer.address(),
                plan.offset_alignment
            ));
        }
        if let Some(ref samp) = sampled_buffer
            && samp.address() % plan.offset_alignment != 0
        {
            return Err(format!(
                "sampled descriptor buffer address {:#x} not aligned to {}",
                samp.address(),
                plan.offset_alignment
            ));
        }

        let res_base = resource_buffer
            .mapped()
            .ok_or("resource descriptor buffer is not mapped")?;
        let samp_base = sampled_buffer
            .as_ref()
            .unwrap_or(&resource_buffer)
            .mapped()
            .ok_or("sampled descriptor buffer is not mapped")?;

        // Zero-initialize buffers before populating descriptors.
        // SAFETY: mapped for their exact `size()` bytes and exclusively owned here.
        unsafe {
            std::ptr::write_bytes(res_base, 0, resource_buffer.size() as usize);
            if let Some(ref samp) = sampled_buffer {
                std::ptr::write_bytes(samp_base, 0, samp.size() as usize);
            }
        }

        // 1. Pre-populate all `PARAMETERS_SLICES` Set 0 `STORAGE_BUFFER` descriptors.
        let sb_size = plan.storage_buffer_size as usize;
        for slice_idx in 0..plan.param_slices {
            let addr_info = vk::DescriptorAddressInfoEXT::default()
                .address(params_buffer_address + slice_idx * PARAMETERS_SLICE_BYTES)
                .range(PARAMETERS_SLICE_BYTES)
                .format(vk::Format::UNDEFINED);
            let mut info =
                vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER);
            info.data.p_storage_buffer = &addr_info;
            let dst_off = plan.set0_descriptor_write_offset(slice_idx).unwrap() as usize;
            // SAFETY: `dst_off + sb_size <= resource_buffer.size()` by `SetBufferPlan`.
            let dst = unsafe { res_base.add(dst_off) };
            get_descriptor_into(&loader, &info, sb_size, dst);
        }

        // 2. Encode stand-in Set 1 (`COMBINED_IMAGE_SAMPLER`) once and fill all slots.
        let cis_size = plan.combined_image_sampler_size as usize;
        let mut stand_in_sampled = vec![0u8; cis_size];
        {
            let img = vk::DescriptorImageInfo::default()
                .image_view(stand_in_view)
                .sampler(stand_in_sampler)
                .image_layout(stand_in_layout);
            let mut info =
                vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
            info.data.p_combined_image_sampler = &img;
            // SAFETY: `img` outlives `get_descriptor` and `stand_in_sampled` has `cis_size` bytes.
            unsafe { loader.get_descriptor(&info, &mut stand_in_sampled) };
        }
        for slot in 0..plan.sampled_count {
            let dst_off = plan.sampled_slot_write_offset(slot).unwrap() as usize;
            // SAFETY: `dst_off + cis_size <= sampled_buffer.size()` by `SetBufferPlan`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stand_in_sampled.as_ptr(),
                    samp_base.add(dst_off),
                    cis_size,
                );
            }
        }

        // 3. Encode stand-in Set 2 (`STORAGE_IMAGE`) once and fill all slots.
        let si_size = plan.storage_image_size as usize;
        let mut stand_in_storage = vec![0u8; si_size];
        {
            let img = vk::DescriptorImageInfo::default()
                .image_view(stand_in_storage_view)
                .image_layout(vk::ImageLayout::GENERAL);
            let mut info =
                vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_IMAGE);
            info.data.p_storage_image = &img;
            // SAFETY: `img` outlives `get_descriptor` and `stand_in_storage` has `si_size` bytes.
            unsafe { loader.get_descriptor(&info, &mut stand_in_storage) };
        }
        for slot in 0..plan.sampled_count {
            let dst_off = plan.storage_slot_write_offset(slot).unwrap() as usize;
            // SAFETY: `dst_off + si_size <= resource_buffer.size()` by `SetBufferPlan`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stand_in_storage.as_ptr(),
                    res_base.add(dst_off),
                    si_size,
                );
            }
        }
        let sampler_array = sampler_array::SamplerArray::new(
            device,
            &loader,
            &plan,
            set_layouts[1],
            samp_base,
            stand_in_sampler,
        )?;
        std::sync::atomic::fence(Ordering::Release);

        let mut bindings = [(0u64, vk::BufferUsageFlags::empty()); 2];
        bindings[0] = (resource_buffer.address(), resource_buffer.usage());
        let binding_count = if let Some(ref samp) = sampled_buffer {
            bindings[1] = (samp.address(), samp.usage());
            2
        } else {
            1
        };
        let layout_raw = layout_handle.as_raw();
        let state = Arc::new(BindingState {
            loader: loader.clone(),
            plan,
            bindings,
            binding_count,
        });
        registry().write().insert(layout_raw, state);

        tracing::info!(
            mode = ?plan.mode,
            offset_alignment = plan.offset_alignment,
            set0_stride = plan.set0_stride,
            cis_bytes = plan.combined_image_sampler_size,
            storage_img_bytes = plan.storage_image_size,
            res_mib = plan.resource_buffer_bytes / (1024 * 1024),
            samp_mib = plan.sampled_buffer_bytes / (1024 * 1024),
            "VK_EXT_descriptor_buffer active for Set 0 / Set 1 / Set 2"
        );

        Ok(BoundDescriptorBuffers {
            layout_raw,
            loader,
            plan,
            resource_buffer,
            sampled_buffer,
            stand_in_sampled,
            stand_in_storage,
            sampler_array,
        })
    }

    /// Lock-free `vkGetDescriptorEXT` write into Set 1 (`COMBINED_IMAGE_SAMPLER`).
    pub fn write_sampled(
        &self,
        slot: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) {
        let Some(off) = self.plan.sampled_slot_write_offset(slot) else {
            return;
        };
        let Some(base) = self
            .sampled_buffer
            .as_ref()
            .unwrap_or(&self.resource_buffer)
            .mapped()
        else {
            return;
        };
        let img = vk::DescriptorImageInfo::default()
            .image_view(view)
            .sampler(sampler)
            .image_layout(layout);
        let mut info =
            vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        info.data.p_combined_image_sampler = &img;
        // SAFETY: `off + combined_image_sampler_size <= buffer.size()` by `SetBufferPlan`.
        let dst = unsafe { base.add(off as usize) };
        get_descriptor_into(
            &self.loader,
            &info,
            self.plan.combined_image_sampler_size as usize,
            dst,
        );
    }

    /// Lock-free reset of Set 1 `slot` to the pre-encoded stand-in descriptor.
    pub fn clear_sampled(&self, slot: u32) {
        if slot == 0 {
            return;
        }
        let Some(off) = self.plan.sampled_slot_write_offset(slot) else {
            return;
        };
        let Some(base) = self
            .sampled_buffer
            .as_ref()
            .unwrap_or(&self.resource_buffer)
            .mapped()
        else {
            return;
        };
        // SAFETY: `off + stand_in_sampled.len() <= buffer.size()`.
        unsafe { write_mapped_bytes(base.add(off as usize), &self.stand_in_sampled) };
    }

    /// Lock-free `vkGetDescriptorEXT` write into Set 2 (`STORAGE_IMAGE`).
    pub fn write_storage(&self, slot: u32, view: vk::ImageView) {
        if slot == 0 {
            return;
        }
        let Some(off) = self.plan.storage_slot_write_offset(slot) else {
            return;
        };
        let Some(base) = self.resource_buffer.mapped() else {
            return;
        };
        let img = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL);
        let mut info = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_IMAGE);
        info.data.p_storage_image = &img;
        // SAFETY: `off + storage_image_size <= resource_buffer.size()`.
        let dst = unsafe { base.add(off as usize) };
        get_descriptor_into(&self.loader, &info, self.plan.storage_image_size as usize, dst);
    }

    /// Lock-free reset of Set 2 `slot` to the pre-encoded storage stand-in descriptor.
    pub fn clear_storage(&self, slot: u32) {
        if slot == 0 {
            return;
        }
        let Some(off) = self.plan.storage_slot_write_offset(slot) else {
            return;
        };
        let Some(base) = self.resource_buffer.mapped() else {
            return;
        };
        // SAFETY: `off + stand_in_storage.len() <= resource_buffer.size()`.
        unsafe { write_mapped_bytes(base.add(off as usize), &self.stand_in_storage) };
    }
}

impl Drop for BoundDescriptorBuffers {
    fn drop(&mut self) {
        registry().write().remove(&self.layout_raw);
    }
}

fn get_descriptor_into(
    loader: &ash::ext::descriptor_buffer::Device,
    info: &vk::DescriptorGetInfoEXT<'_>,
    size: usize,
    dst: *mut u8,
) {
    if size <= 256 {
        let mut scratch = [0u8; 256];
        // SAFETY: `info` is valid for the call and `scratch[..size]` matches
        // the driver's reported descriptor size.
        unsafe { loader.get_descriptor(info, &mut scratch[..size]) };
        // SAFETY: caller proved `dst..dst + size` lies inside the mapped buffer.
        unsafe { write_mapped_bytes(dst, &scratch[..size]) };
    } else {
        let mut scratch = vec![0u8; size];
        // SAFETY: as above.
        unsafe { loader.get_descriptor(info, &mut scratch) };
        // SAFETY: as above.
        unsafe { write_mapped_bytes(dst, &scratch) };
    }
}

/// Writes `src` into persistently-mapped host-coherent descriptor memory without
/// locks; uses single atomic stores for aligned 4/8-byte descriptors (NVIDIA).
unsafe fn write_mapped_bytes(dst: *mut u8, src: &[u8]) {
    let addr = dst as usize;
    if src.len() == 8 && addr.is_multiple_of(8) {
        let word = u64::from_ne_bytes(src.try_into().unwrap());
        // SAFETY: `dst` is 8-byte aligned and valid for 8 bytes in mapped memory.
        unsafe { (*dst.cast::<AtomicU64>()).store(word, Ordering::Release) };
    } else if src.len() == 4 && addr.is_multiple_of(4) {
        let word = u32::from_ne_bytes(src.try_into().unwrap());
        // SAFETY: `dst` is 4-byte aligned and valid for 4 bytes in mapped memory.
        unsafe { (*dst.cast::<AtomicU32>()).store(word, Ordering::Release) };
    } else if addr.is_multiple_of(8) && src.len().is_multiple_of(8) {
        let words = dst.cast::<AtomicU64>();
        for (i, chunk) in src.chunks_exact(8).enumerate() {
            let word = u64::from_ne_bytes(chunk.try_into().unwrap());
            // SAFETY: `dst` is 8-byte aligned and `i * 8 + 8 <= src.len()`.
            unsafe { (*words.add(i)).store(word, Ordering::Relaxed) };
        }
        std::sync::atomic::fence(Ordering::Release);
    } else {
        // SAFETY: `dst` is valid for `src.len()` bytes and disjoint from `src`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        std::sync::atomic::fence(Ordering::Release);
    }
}
