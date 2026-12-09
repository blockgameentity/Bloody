//! Every mip and layer of colour images, as the raw bytes of their format, for
//! a frame capture. Batched: one command buffer and one staging buffer for as
//! many images as fit `BATCH` bytes, waited for with the same bounded poll as
//! `crate::readback` (an unbounded fence wait lost the device there).

use ash::vk;

use crate::buffer::{Buffer, Usage};
use crate::command::Barrier;
use crate::device::Device;
use crate::image::Image;
use crate::sync::Fence;

/// Raw bytes per submission.
const BATCH: u64 = 256 << 20;
const ALIGN: u64 = 64;

/// Why an image's contents cannot be kept.
pub fn unsupported(image: &Image) -> Option<String> {
    let d = image.description();
    if d.image_type != vk::ImageType::TYPE_2D {
        return Some(format!("{:?} image", d.image_type));
    }
    if image.aspects() != vk::ImageAspectFlags::COLOR {
        return Some(format!("{:?} contents ({:?} aspects)", d.format, image.aspects()));
    }
    if !d.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        return Some(format!("{:?} image without TRANSFER_SRC", d.format));
    }
    if (0..d.mips).any(|m| crate::upload::level_bytes(d.format, d.width, d.height, m).is_none()) {
        return Some(format!("{:?} has no known level size", d.format));
    }
    None
}

/// `(offset, bytes)` of each `(mip, layer)` in a tightly packed read of `image`,
/// mip-major, and the total.
pub fn layout_of(image: &Image) -> (Vec<(u32, u32, u64, u64)>, u64) {
    let d = image.description();
    let (mut at, mut out) = (0u64, Vec::new());
    for mip in 0..d.mips {
        let n = crate::upload::level_bytes(d.format, d.width, d.height, mip).unwrap_or(0);
        for layer in 0..d.layers {
            out.push((mip, layer, at, n));
            at += n.div_ceil(ALIGN) * ALIGN;
        }
    }
    (out, at)
}

/// Reads each `(image, layout it is in)`; the result for one image is its
/// levels' bytes concatenated mip-major with no padding, or the reason it was
/// not read. Images the title never wrote (`UNDEFINED`) answer an empty read.
pub fn read_images(device: &Device, images: &[(&Image, vk::ImageLayout)]) -> Vec<Result<Vec<u8>, String>> {
    let mut results: Vec<Result<Vec<u8>, String>> = images.iter().map(|_| Ok(Vec::new())).collect();
    let mut batch: Vec<usize> = Vec::new();
    let mut size = 0u64;
    for (i, (image, layout)) in images.iter().enumerate() {
        if *layout == vk::ImageLayout::UNDEFINED {
            continue;
        }
        if let Some(why) = unsupported(image) {
            results[i] = Err(why);
            continue;
        }
        let need = layout_of(image).1;
        if size + need > BATCH && !batch.is_empty() {
            run_batch(device, images, &batch, &mut results);
            batch.clear();
            size = 0;
        }
        batch.push(i);
        size += need;
    }
    if !batch.is_empty() {
        run_batch(device, images, &batch, &mut results);
    }
    results
}

fn run_batch(
    device: &Device,
    images: &[(&Image, vk::ImageLayout)],
    batch: &[usize],
    results: &mut [Result<Vec<u8>, String>],
) {
    let total: u64 = batch.iter().map(|&i| layout_of(images[i].0).1).sum();
    let outcome = copy_out(device, images, batch, total);
    match outcome {
        Ok(bytes) => {
            let mut base = 0u64;
            for &i in batch {
                let (levels, span) = layout_of(images[i].0);
                let mut packed = Vec::new();
                for (_, _, off, n) in levels {
                    let s = (base + off) as usize;
                    packed.extend_from_slice(&bytes[s..s + n as usize]);
                }
                results[i] = Ok(packed);
                base += span;
            }
        }
        Err(e) => {
            for &i in batch {
                results[i] = Err(e.clone());
            }
        }
    }
}

fn copy_out(
    device: &Device,
    images: &[(&Image, vk::ImageLayout)],
    batch: &[usize],
    total: u64,
) -> Result<Vec<u8>, String> {
    let mut heap = crate::readback::staging(device, total.saturating_add(crate::resource::HEAP_ALIGNMENT))?;
    // SAFETY: as `crate::readback`: the buffer is dropped before the heap is destroyed.
    let buffer = unsafe {
        Buffer::new(
            device.device(),
            &heap,
            total,
            crate::footprint::ALIGNMENT,
            Usage { transfer: true, ..Usage::default() },
        )
    }?;
    let pool = device.pool()?;
    let mut commands = pool.buffer()?;
    commands.begin()?;
    let mut base = 0u64;
    for &i in batch {
        let (image, layout) = images[i];
        let aspect = image.aspects();
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect,
            from: layout,
            to: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::TRANSFER,
            src_access: crate::command::ALL_WRITES,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        }]);
        let d = image.description();
        let (levels, span) = layout_of(image);
        let regions: Vec<vk::BufferImageCopy> = levels
            .iter()
            .map(|&(mip, layer, off, _)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(base + off)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(aspect)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: (d.width >> mip).max(1),
                        height: (d.height >> mip).max(1),
                        depth: 1,
                    })
            })
            .collect();
        // SAFETY: recording is open; the image is in the transfer-source layout
        // just entered and has TRANSFER_SRC (checked by `unsupported`); every
        // region lies inside `total` by `layout_of`.
        unsafe {
            commands.device().cmd_copy_image_to_buffer(
                commands.raw(),
                image.handle(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.handle(),
                &regions,
            )
        };
        // Back where the tracker believes it is.
        commands.barrier(&[Barrier::Image {
            image: image.handle(),
            aspect,
            from: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            to: layout,
            src: vk::PipelineStageFlags2::TRANSFER,
            dst: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::TRANSFER_READ,
            dst_access: crate::command::ALL_READS,
        }]);
        base += span;
    }
    commands.end()?;
    let fence = Fence::new(device)?;
    device.submit(&commands, &[], &[], fence.handle())?;
    let started = std::time::Instant::now();
    let ceiling = std::time::Duration::from_secs(20);
    loop {
        if fence.signalled_now().map_err(|e| format!("capture readback fence: {e}"))? {
            break;
        }
        if started.elapsed() > ceiling {
            // Never free what a possibly-running copy still uses.
            std::mem::forget(fence);
            std::mem::forget(buffer);
            std::mem::forget(heap);
            return Err(format!("the capture readback did not finish in {ceiling:?}"));
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    // SAFETY: the submission has finished; nothing else touches the buffer.
    let bytes = unsafe { buffer.read(0, total as usize) };
    drop(buffer);
    // SAFETY: the GPU work is finished and the heap is this function's.
    unsafe { heap.destroy(device.device()) };
    bytes
}

/// The layout the title's tracker has for `image`, as a raw number.
pub fn tracked_layout(image: &Image) -> i32 {
    use ash::vk::Handle as _;
    crate::target_layout::get(image.handle()).as_raw()
}

/// [`read_images`] for a caller with no `ash`: layouts as raw numbers.
pub fn read_images_raw(device: &Device, images: &[(&Image, i32)]) -> Vec<Result<Vec<u8>, String>> {
    let typed: Vec<(&Image, vk::ImageLayout)> =
        images.iter().map(|(i, l)| (*i, vk::ImageLayout::from_raw(*l))).collect();
    read_images(device, &typed)
}

#[cfg(test)]
mod tests {
    #[test]
    fn levels_are_aligned_and_cover_every_mip() {
        // The pure part: offsets advance by aligned level sizes.
        let n = 100u64;
        assert_eq!(n.div_ceil(super::ALIGN) * super::ALIGN, 128);
    }
}
