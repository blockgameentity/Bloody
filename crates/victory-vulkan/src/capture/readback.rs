//! Every mip and layer of colour images, as the raw bytes of their format, for
//! a frame capture, split so the title is held only while copies are
//! *enqueued*:
//!
//! - [`enqueue`] (called with the title's submit locks held) records and
//!   submits the copies into staging buffers, a few batches at most, each with
//!   its own fence, and returns at once. The copies are ordered on the queue
//!   after everything submitted before them, so the images hold what the title
//!   had queued up to that point, and nothing waits for the GPU.
//! - [`Pending::finish`] (on the capture's own thread) waits for the fence,
//!   reads the staging buffer and frees it.

use ash::vk;

use crate::buffer::{Buffer, Usage};
use crate::command::Sem;
use crate::device::Device;
use crate::heap::Heap;
use crate::image::Image;
use crate::sync::Fence;

/// Raw bytes per batch (one staging buffer, one submission).
const BATCH: u64 = 256 << 20;
const ALIGN: u64 = 64;
/// How long [`Pending::finish`] polls one fence before giving up on it.
const CEILING: std::time::Duration = std::time::Duration::from_secs(120);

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

/// `(mip, layer, offset, bytes)` of each level in a read of `image`,
/// mip-major, and the total (each level starts at a multiple of 64).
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

/// The layout the title's tracker has for `image`, as a raw number.
pub fn tracked_layout(image: &Image) -> i32 {
    use ash::vk::Handle as _;
    crate::target_layout::get(image.handle()).as_raw()
}

/// One submitted batch of copies.
pub struct Pending {
    device: ash::Device,
    pool: vk::CommandPool,
    fence: Fence,
    heap: Heap,
    buffer: Buffer,
    /// `(caller index, level layout, offset of the image in the buffer)`.
    items: Vec<(usize, Vec<(u32, u32, u64, u64)>, u64)>,
}

// SAFETY: a `Pending` is moved to the capture thread and used by it alone; its
// buffer's mapping is only read after the fence signals.
unsafe impl Send for Pending {}

/// What [`enqueue`] made.
#[derive(Default)]
pub struct Enqueued {
    pub pending: Vec<Pending>,
    /// Images answered without a copy: `Ok(empty)` for one the title never
    /// wrote, `Err` for one that cannot be read or did not fit.
    pub immediate: Vec<(usize, Result<Vec<u8>, String>)>,
    /// Staging bytes the copies hold.
    pub staging: u64,
}

/// Records and submits copies of `images` (`(image, raw tracked layout)`),
/// `staging_budget` bytes of staging at most, waiting on `waits` (the other
/// queue's timeline) on the GPU, never on the host. The caller holds the
/// title's submit locks. Fails images, not the call.
pub fn enqueue(device: &Device, images: &[(&Image, i32)], staging_budget: u64, waits: &[Sem]) -> Enqueued {
    use ash::vk::Handle as _;
    let mut out = Enqueued::default();
    let (mut batch, mut size) = (Vec::<usize>::new(), 0u64);
    let mut flush = |batch: &mut Vec<usize>, size: &mut u64, out: &mut Enqueued| {
        if batch.is_empty() {
            return;
        }
        match submit_batch(device, images, batch, *size, waits) {
            Ok(p) => out.pending.push(p),
            Err(e) => out.immediate.extend(batch.iter().map(|&i| (i, Err(e.clone())))),
        }
        batch.clear();
        *size = 0;
    };
    for (i, (image, layout)) in images.iter().enumerate() {
        if vk::ImageLayout::from_raw(*layout) == vk::ImageLayout::UNDEFINED {
            out.immediate.push((i, Ok(Vec::new())));
            continue;
        }
        if let Some(why) = unsupported(image) {
            out.immediate.push((i, Err(why)));
            continue;
        }
        let need = layout_of(image).1;
        if out.staging + size + need > staging_budget {
            out.immediate.push((i, Err(format!("{} MiB did not fit the staging budget (VICTORY_CAPTURE_STAGING_MIB)", need >> 20))));
            continue;
        }
        if size + need > BATCH {
            out.staging += size;
            flush(&mut batch, &mut size, &mut out);
        }
        batch.push(i);
        size += need;
    }
    out.staging += size;
    flush(&mut batch, &mut size, &mut out);
    out
}

fn submit_batch(
    device: &Device,
    images: &[(&Image, i32)],
    batch: &[usize],
    total: u64,
    waits: &[Sem],
) -> Result<Pending, String> {
    use ash::vk::Handle as _;
    let raw = device.device();
    let mut heap = crate::readback::staging(device, total.saturating_add(crate::resource::HEAP_ALIGNMENT))?;
    // SAFETY: as `crate::readback`: the buffer is dropped before its heap is destroyed.
    let buffer = unsafe {
        Buffer::new(
            device.device(),
            &heap,
            total,
            crate::footprint::ALIGNMENT,
            Usage { transfer: true, ..Usage::default() },
        )
    };
    let buffer = match buffer {
        Ok(b) => b,
        Err(e) => {
            // SAFETY: nothing was submitted against the heap.
            unsafe { heap.destroy(raw) };
            return Err(e);
        }
    };
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(device.queue_family())
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: plain creation on a live device.
    let pool = unsafe { raw.create_command_pool(&pool_info, None) }.map_err(|e| format!("vkCreateCommandPool: {e}"))?;
    let fail = |e: String| {
        // SAFETY: nothing was submitted from the pool.
        unsafe { raw.destroy_command_pool(pool, None) };
        e
    };
    let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
    // SAFETY: the pool is ours.
    let cb = unsafe { raw.allocate_command_buffers(&alloc) }.map_err(|e| fail(format!("vkAllocateCommandBuffers: {e}")))?[0];
    // SAFETY: recording into a fresh buffer of our pool.
    unsafe { raw.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }
        .map_err(|e| fail(format!("vkBeginCommandBuffer: {e}")))?;
    let mut items = Vec::new();
    let mut base = 0u64;
    for &i in batch {
        let (image, layout_raw) = images[i];
        let layout = vk::ImageLayout::from_raw(layout_raw);
        let aspect = image.aspects();
        let d = image.description();
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(d.mips).layer_count(d.layers);
        let barrier = |from, to, src_stage, dst_stage, src_access, dst_access| {
            let b = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .dst_stage_mask(dst_stage)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.handle())
                .subresource_range(range)];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&b);
            // SAFETY: recording is open on `cb`.
            unsafe { raw.cmd_pipeline_barrier2(cb, &dep) };
        };
        barrier(
            layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::PipelineStageFlags2::TRANSFER,
            crate::command::ALL_WRITES,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let (levels, span) = layout_of(image);
        let regions: Vec<vk::BufferImageCopy> = levels
            .iter()
            .map(|&(mip, layer, off, _)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(base + off)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(mip).base_array_layer(layer).layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: (d.width >> mip).max(1), height: (d.height >> mip).max(1), depth: 1 })
            })
            .collect();
        // SAFETY: the image is in the transfer-source layout just entered and has
        // TRANSFER_SRC (`unsupported`); every region lies inside `total` (`layout_of`).
        unsafe { raw.cmd_copy_image_to_buffer(cb, image.handle(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer.handle(), &regions) };
        barrier(
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            layout,
            vk::PipelineStageFlags2::TRANSFER,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::TRANSFER_READ,
            crate::command::ALL_READS,
        );
        items.push((i, levels, base));
        base += span;
    }
    // SAFETY: recording is open.
    unsafe { raw.end_command_buffer(cb) }.map_err(|e| fail(format!("vkEndCommandBuffer: {e}")))?;
    let fence = Fence::new(device).map_err(&fail)?;
    {
        let _queue = device.queue_access();
        crate::submit2::submit(device, &[cb], waits, &[], fence.handle()).map_err(&fail)?;
    }
    Ok(Pending { device: raw.clone(), pool, fence, heap, buffer, items })
}

impl Pending {
    /// Waits (polling, bounded) for the copies, answers each image's bytes
    /// (levels concatenated mip-major, no padding), and frees the staging.
    pub fn finish(self) -> Vec<(usize, Result<Vec<u8>, String>)> {
        let started = std::time::Instant::now();
        loop {
            match self.fence.signalled_now() {
                Ok(true) => break,
                Ok(false) if started.elapsed() <= CEILING => std::thread::sleep(std::time::Duration::from_millis(2)),
                other => {
                    let why = match other {
                        Err(e) => e,
                        _ => format!("the capture readback did not finish in {CEILING:?}"),
                    };
                    // A copy that may still run keeps what it writes to.
                    let out = self.items.iter().map(|(i, ..)| (*i, Err(why.clone()))).collect();
                    std::mem::forget(self);
                    return out;
                }
            }
        }
        // SAFETY: the submission has finished; nothing else touches the buffer.
        let all = unsafe { self.buffer.read(0, self.buffer_len()) };
        let out = match all {
            Ok(bytes) => self
                .items
                .iter()
                .map(|(i, levels, base)| {
                    let mut packed = Vec::new();
                    for &(_, _, off, n) in levels {
                        let s = (base + off) as usize;
                        packed.extend_from_slice(&bytes[s..s + n as usize]);
                    }
                    (*i, Ok(packed))
                })
                .collect(),
            Err(e) => self.items.iter().map(|(i, ..)| (*i, Err(e.clone()))).collect(),
        };
        let Pending { device, pool, fence, mut heap, buffer, .. } = self;
        drop(buffer);
        // SAFETY: the GPU work is finished; the pool and heap are ours.
        unsafe {
            device.destroy_command_pool(pool, None);
            heap.destroy(&device);
        }
        drop(fence);
        out
    }

    fn buffer_len(&self) -> usize {
        self.items.last().map_or(0, |(_, levels, base)| {
            let span = levels.last().map_or(0, |&(_, _, off, n)| off + n.div_ceil(ALIGN) * ALIGN);
            (base + span) as usize
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_level_starts_on_a_64_byte_boundary() {
        assert_eq!(100u64.div_ceil(super::ALIGN) * super::ALIGN, 128);
        assert_eq!(64u64.div_ceil(super::ALIGN) * super::ALIGN, 64);
    }
}
