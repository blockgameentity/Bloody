//! Vulkan image/memory target lifecycle and barrier helpers for Frame Warp.

use ash::vk;

use super::format::WarpFormat;
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// Intermediate source and warped output images allocated for one extent and format.
pub(super) struct Targets {
    pub(super) extent: vk::Extent2D,
    pub(super) format: WarpFormat,
    pub(super) src_image: vk::Image,
    pub(super) src_view: vk::ImageView,
    pub(super) src_mem: vk::DeviceMemory,
    pub(super) dst_image: vk::Image,
    pub(super) dst_view: vk::ImageView,
    pub(super) dst_mem: vk::DeviceMemory,
    /// False before the first dispatch on these images (`UNDEFINED` layout);
    /// true afterwards so reuse barriers synchronize against prior-frame reads.
    pub(super) ever_used: bool,
}

/// Allocates the intermediate source (`TRANSFER_DST | SAMPLED`) and destination
/// (`STORAGE | TRANSFER_SRC`) images for `extent`/`format` and binds them to
/// `desc_set`.
pub(super) fn create_targets(
    device: &Device,
    sampler: vk::Sampler,
    desc_set: vk::DescriptorSet,
    extent: vk::Extent2D,
    format: WarpFormat,
) -> Result<Targets, String> {
    let dev = device.device();
    let vk_format = format.vk_format();
    let make = |usage: vk::ImageUsageFlags| -> Result<(vk::Image, vk::ImageView, vk::DeviceMemory), String> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { dev.create_image(&img_info, None) }
            .map_err(|e| format!("frame_warp image ({vk_format:?}): {e}"))?;
        let req = unsafe { dev.get_image_memory_requirements(image) };
        let mem_type = find_device_memory(device, req.memory_type_bits)
            .ok_or_else(|| "frame_warp: no device-local memory type".to_owned())?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let mem = unsafe { dev.allocate_named(&alloc, "frame_warp") }
            .map_err(|e| format!("frame_warp memory: {e}"))?;
        unsafe { dev.bind_image_memory(image, mem, 0) }
            .map_err(|e| format!("frame_warp bind image: {e}"))?;
        let view = unsafe {
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk_format)
                    .subresource_range(color_range()),
                None,
            )
        }
        .map_err(|e| format!("frame_warp image view ({vk_format:?}): {e}"))?;
        Ok((image, view, mem))
    };

    let (src_image, src_view, src_mem) =
        make(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)?;
    let (dst_image, dst_view, dst_mem) =
        make(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)?;

    let src_info = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(src_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let dst_info = [vk::DescriptorImageInfo::default()
        .image_view(dst_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&src_info),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&dst_info),
    ];
    // SAFETY: views and descriptor set belong to `dev` and are not in flight.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };

    Ok(Targets {
        extent,
        format,
        src_image,
        src_view,
        src_mem,
        dst_image,
        dst_view,
        dst_mem,
        ever_used: false,
    })
}

/// Releases all Vulkan handles and ledger-tracked memory belonging to `targets`.
pub(super) fn destroy_targets(dev: &ash::Device, t: Targets) {
    // SAFETY: caller ensures GPU is idle on presenter command buffers before destroy/resize.
    unsafe {
        dev.destroy_image_view(t.src_view, None);
        dev.destroy_image(t.src_image, None);
        dev.free_counted(t.src_mem);
        dev.destroy_image_view(t.dst_view, None);
        dev.destroy_image(t.dst_image, None);
        dev.free_counted(t.dst_mem);
    }
}

pub(super) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

pub(super) fn color_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}

pub(super) fn img_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn barrier_one(
    dev: &ash::Device,
    buffer: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let b = [img_barrier(image, old, new, src_access, dst_access)];
    // SAFETY: valid recording buffer.
    unsafe {
        dev.cmd_pipeline_barrier(
            buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

fn find_device_memory(device: &Device, type_bits: u32) -> Option<u32> {
    // SAFETY: `physical` belongs to `instance`.
    let props = unsafe {
        device
            .instance()
            .get_physical_device_memory_properties(device.physical())
    };
    let find = |flags: vk::MemoryPropertyFlags| {
        (0..props.memory_type_count).find(|&i| {
            (type_bits & (1 << i)) != 0
                && props.memory_types[i as usize].property_flags.contains(flags)
        })
    };
    find(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| find(vk::MemoryPropertyFlags::empty()))
}
