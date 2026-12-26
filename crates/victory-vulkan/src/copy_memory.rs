//! `CopyTextureRegion` where one side is title memory, not an image.
//!
//! Two shapes, both GPU work that runs in order on the queue and never makes
//! the host wait:
//!
//! * [`MemoryCopy`]: bytes of one range of title memory into another
//!   (`vkCmdCopyBuffer` between two imported ranges). A title's GPU texture
//!   compressor writes BC blocks into a UAV texture by address and copies the
//!   result into the BC texture mip by mip; neither side has an image, and
//!   when both are laid out alike (same swizzle, same block size, same mip
//!   geometry) the copy is a plain copy of the mip's bytes.
//! * [`ImageToBuffer`]: one rectangle of one subresource of an image into a
//!   placed footprint of a title buffer, rows `row_length` texels apart: a
//!   read back. The title reads it after its fence, which is the queue's
//!   timeline, so nothing here waits.
//!
//! Neither command may sit inside a rendering pass; the stream's replay
//! closes the pass around them as it does for a dispatch.

use ash::vk;

use crate::command::{Barrier, CommandBuffer};
use crate::target_layout::TargetWriter;

/// Bytes of one title memory range into another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryCopy {
    pub src: vk::Buffer,
    pub src_offset: vk::DeviceSize,
    pub dst: vk::Buffer,
    pub dst_offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
    /// The caller's own number for what this copy is (`0`: nothing). Nothing
    /// in this crate reads it: the submission path finds it again in the
    /// stream it just sent, which is how a caller learns the queue value its
    /// copy ran under.
    pub note: u64,
}

fn ranges_overlap(a_start: u64, a_size: u64, b_start: u64, b_size: u64) -> bool {
    let a_end = a_start.saturating_add(a_size);
    let b_end = b_start.saturating_add(b_size);
    a_start < b_end && b_start < a_end
}

/// Whether `next` can be placed in the same `vkCmdCopyBuffer` call as `batch`
/// (same `(src, dst)` buffers). For self-copies (`src == dst`), checks that
/// the union of source regions does not overlap the union of destination
/// regions (`VUID-vkCmdCopyBuffer-pRegions-00117`).
fn can_batch_into(batch: &[vk::BufferCopy], next: &MemoryCopy, same_buffer: bool) -> bool {
    if !same_buffer {
        return true;
    }
    !ranges_overlap(next.src_offset, next.size, next.dst_offset, next.size)
        && batch.iter().all(|b| {
            !ranges_overlap(b.src_offset, b.size, next.dst_offset, next.size)
                && !ranges_overlap(b.dst_offset, b.size, next.src_offset, next.size)
        })
}

/// Tries to merge `next` into `prev` when both source and destination byte
/// ranges are immediately contiguous. Callers must check [`can_batch_into`]
/// first so merged self-copy ranges remain disjoint.
fn try_coalesce(prev: &mut vk::BufferCopy, next: &MemoryCopy) -> bool {
    let Some(src_end) = prev.src_offset.checked_add(prev.size) else {
        return false;
    };
    let Some(dst_end) = prev.dst_offset.checked_add(prev.size) else {
        return false;
    };
    if src_end != next.src_offset || dst_end != next.dst_offset {
        return false;
    }
    let Some(new_size) = prev.size.checked_add(next.size) else {
        return false;
    };
    prev.size = new_size;
    true
}

/// Groups consecutive non-zero `copies` into coalesced `vkCmdCopyBuffer`
/// batches, calling `emit(src, dst, regions)` for each batch in order.
pub(crate) fn for_each_batch(
    copies: &[&MemoryCopy],
    mut emit: impl FnMut(vk::Buffer, vk::Buffer, &[vk::BufferCopy]),
) {
    let mut cur: Option<(vk::Buffer, vk::Buffer)> = None;
    let mut batch: smallvec::SmallVec<[vk::BufferCopy; 16]> = smallvec::SmallVec::new();
    for c in copies {
        if c.size == 0 {
            continue;
        }
        let pair = (c.src, c.dst);
        let same_buffer = c.src == c.dst;
        if cur == Some(pair) && can_batch_into(&batch, c, same_buffer) {
            if let Some(last) = batch.last_mut()
                && try_coalesce(last, c)
            {
                continue;
            }
            batch.push(vk::BufferCopy {
                src_offset: c.src_offset,
                dst_offset: c.dst_offset,
                size: c.size,
            });
            continue;
        }
        if let Some((src, dst)) = cur.replace(pair) {
            emit(src, dst, &batch);
            batch.clear();
        }
        batch.push(vk::BufferCopy {
            src_offset: c.src_offset,
            dst_offset: c.dst_offset,
            size: c.size,
        });
    }
    if let Some((src, dst)) = cur {
        emit(src, dst, &batch);
    }
}

/// Records a run of copies, between a barrier that makes what ran before
/// visible to them and one that makes them visible to what runs after. The
/// copies in a run are of different ranges and need nothing between them: a
/// title's compressor issues dozens in a row, and the replay gathers them
/// (a copy recorded inside a rendering pass waits for the pass to close).
///
/// Consecutive copies sharing `(src, dst)` are batched into one
/// `vkCmdCopyBuffer` call, and immediately contiguous ranges are coalesced
/// into a single `VkBufferCopy` region.
pub fn record_run(commands: &CommandBuffer<'_>, copies: &[&MemoryCopy]) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    if commands.pass_is_open() || copies.iter().all(|c| c.size == 0) {
        return;
    }
    let mut gpu = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::DRAW_INDIRECT
        | S::ALL_TRANSFER;
    if commands
        .backend_device()
        .extensions
        .ray_tracing
        .ray_tracing_pipeline
    {
        gpu |= S::RAY_TRACING_SHADER_KHR;
    }
    let pre = Barrier::MemoryScoped {
        src_stage: gpu,
        dst_stage: S::ALL_TRANSFER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE,
    };
    let post = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: gpu,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    commands.barrier(&[pre]);
    for_each_batch(copies, |src, dst, regions| {
        // SAFETY: recording is open outside a pass; both buffers are valid and
        // synchronized by `pre`/`post`, and `regions` borrows for the call.
        unsafe {
            commands
                .device()
                .cmd_copy_buffer(commands.raw(), src, dst, regions);
        }
    });
    commands.barrier(&[post]);
}

/// A buffer in host-cached memory that a [`MemoryCopy`] can land bytes in and
/// the host reads once the queue has completed the copy: a snapshot of a
/// range of title memory taken at one point of the card's work.
pub struct Staging {
    device: ash::Device,
    heap: crate::heap::Heap,
    buffer: vk::Buffer,
    /// Whether this made `buffer` (a device-class heap's own spanning buffer is the heap's to free).
    owned: bool,
    /// What was asked for; the heap may be rounded up past it.
    requested: u64,
}

impl Staging {
    /// A staging buffer of `bytes` in host-cached memory.
    pub fn new(device: &crate::device::Device, bytes: u64) -> Result<Staging, String> {
        Self::with_class(device, crate::resource::Class::Readback, bytes)
    }

    /// A staging buffer of `bytes` in device memory: the host cannot read it ([`Staging::bytes`]
    /// is empty), a [`crate::buffer_drain`] copy moves what it holds to a host window. It costs
    /// the process no host memory.
    pub fn new_device(device: &crate::device::Device, bytes: u64) -> Result<Staging, String> {
        Self::with_class(device, crate::resource::Class::Device, bytes)
    }

    fn with_class(device: &crate::device::Device, class: crate::resource::Class, bytes: u64) -> Result<Staging, String> {
        // SAFETY: the heap is destroyed in `Drop`, on this device, and
        // nothing else has the memory's address yet.
        let mut heap = unsafe { device.heap(class, bytes)? };
        let made = (|| {
            if class == crate::resource::Class::Readback && heap.pointer().is_none() {
                return Err("the staging heap is not mapped".to_owned());
            }
            // A device-class heap already carries a buffer spanning it (bound at offset zero, with
            // transfer usage): that is the staging buffer, and the heap frees it.
            if let Some(spanning) = heap.buffer() {
                return Ok((spanning, false));
            }
            let shared = device.compute_sharing_families();
            let mut info = vk::BufferCreateInfo::default()
                .size(heap.size())
                .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if let Some(ref families) = shared {
                info = info
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }
            // SAFETY: `info` describes one buffer and outlives the call.
            let buffer = unsafe { device.device().create_buffer(&info, None) }
                .map_err(|e| format!("vkCreateBuffer({} bytes) failed: {e}", heap.size()))?;
            // SAFETY: the heap's memory is at least `size` bytes and nothing
            // is bound at its offset zero (a readback heap has no buffer).
            if let Err(e) = unsafe { device.device().bind_buffer_memory(buffer, heap.memory(), 0) }
            {
                // SAFETY: created just above and unbound.
                unsafe { device.device().destroy_buffer(buffer, None) };
                return Err(format!("vkBindBufferMemory(staging): {e}"));
            }
            Ok((buffer, true))
        })();
        match made {
            Ok((buffer, owned)) => Ok(Staging {
                device: device.device().clone(),
                heap,
                buffer,
                owned,
                requested: bytes,
            }),
            Err(e) => {
                // SAFETY: made above on this device and not named anywhere.
                unsafe { heap.destroy(device.device()) };
                Err(e)
            }
        }
    }

    /// The buffer to name as a copy's destination.
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// How many bytes it was made for (its heap may hold more).
    pub fn size(&self) -> u64 {
        self.requested
    }

    /// Fills it with zeros and answers its host address, for a reader that looks on while copies
    /// land. `None` when the host cannot see it. Only for a buffer no command names yet.
    pub fn zeroed(&self) -> Option<std::ptr::NonNull<u8>> {
        let base = self.heap.pointer()?;
        // SAFETY: mapped for the buffer's life and at least `requested` bytes long.
        unsafe { base.as_ptr().write_bytes(0, self.requested as usize) };
        Some(base)
    }

    /// The first `len` bytes, as the host sees them.
    ///
    /// # Safety
    ///
    /// No copy into the buffer may still be in flight (the queue has completed
    /// the submission that ran it).
    pub unsafe fn bytes(&self, len: usize) -> &[u8] {
        let Some(base) = self.heap.pointer().map(|p| p.as_ptr().cast_const()) else {
            return &[];
        };
        // SAFETY: mapped for the buffer's life, `len` clamped inside it, no
        // writer (the caller's word).
        unsafe { std::slice::from_raw_parts(base, len.min(self.heap.size() as usize)) }
    }
}

// SAFETY: the heap's mapping is a plain pointer to host memory the buffer
// owns; the owner decides who reads it and when (after the queue completed the
// copy), and the Vulkan handles are numbers.
unsafe impl Send for Staging {}
// SAFETY: as above; `bytes` is the only access and it is `unsafe` for the same
// reason.
unsafe impl Sync for Staging {}

impl Drop for Staging {
    fn drop(&mut self) {
        // SAFETY: made on this device; the owner drops it once no submitted
        // command names the buffer.
        unsafe {
            if self.owned {
                self.device.destroy_buffer(self.buffer, None);
            }
            self.heap.destroy(&self.device);
        }
    }
}

/// One rectangle of one image subresource into a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageToBuffer {
    pub image: vk::Image,
    pub format: vk::Format,
    /// `(mip, array layer)`.
    pub sub: (u32, u32),
    /// Texel offset and size of the rectangle, in the image's texels.
    pub offset: (u32, u32),
    pub extent: (u32, u32),
    pub buffer: vk::Buffer,
    pub buffer_offset: vk::DeviceSize,
    /// Texels (not bytes) between the starts of two rows in the buffer.
    pub row_length: u32,
    /// `(columns, rows)`: instead of the whole rectangle, one texel from the middle of each cell of
    /// that grid over it, packed row by row (`row_length` is not used). `(0, 0)`: the rectangle.
    pub grid: (u32, u32),
    /// Slices (z extent) of a 3D image copied one after another, tightly (`1` = one slice, the old
    /// copy). Slice `k` starts at `buffer_offset + k * slice_bytes(..)`.
    pub depth: u32,
    /// Copy the stencil aspect (one byte a texel) of a depth-stencil image instead of its depth.
    pub stencil: bool,
}

impl ImageToBuffer {
    /// Mip 0 / layer 0 from `(0, 0)`, one slice, tight rows, into `buffer` at `buffer_offset`.
    pub fn rect(image: vk::Image, format: vk::Format, extent: (u32, u32), buffer: vk::Buffer, buffer_offset: vk::DeviceSize) -> Self {
        Self {
            image,
            format,
            sub: (0, 0),
            offset: (0, 0),
            extent,
            buffer,
            buffer_offset,
            row_length: 0,
            grid: (0, 0),
            depth: 1,
            stencil: false,
        }
    }

    pub fn sub(self, mip: u32, layer: u32) -> Self {
        Self { sub: (mip, layer), ..self }
    }

    pub fn at(self, x: u32, y: u32) -> Self {
        Self { offset: (x, y), ..self }
    }

    pub fn row_length(self, texels: u32) -> Self {
        Self { row_length: texels, ..self }
    }

    pub fn grid(self, columns: u32, rows: u32) -> Self {
        Self { grid: (columns, rows), ..self }
    }

    /// `slices` z slices of a 3D image (at least one).
    pub fn slices(self, slices: u32) -> Self {
        Self { depth: slices.max(1), ..self }
    }

    /// The stencil aspect instead of the depth.
    pub fn stencil_aspect(self) -> Self {
        Self { stencil: true, ..self }
    }

    /// The one aspect a buffer copy takes: the stencil when asked and the format has one, the depth of a
    /// depth-stencil image, else the format's own.
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        let all = crate::format::aspect(self.format);
        if self.stencil && all.contains(vk::ImageAspectFlags::STENCIL) {
            vk::ImageAspectFlags::STENCIL
        } else if all.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            all
        }
    }
}

/// Bytes between two slices of a tight multi-slice copy of `rows` rows of `row_texels` texels.
pub fn slice_bytes(rows: u32, row_texels: u32, texel_bytes: u64) -> u64 {
    u64::from(rows) * u64::from(row_texels) * texel_bytes
}

/// The `vkCmdCopyImageToBuffer` region this states.
pub fn region(r: &ImageToBuffer) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(r.buffer_offset)
        .buffer_row_length(r.row_length)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: r.aspect(),
            mip_level: r.sub.0,
            base_array_layer: r.sub.1,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: r.offset.0 as i32,
            y: r.offset.1 as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: r.extent.0,
            height: r.extent.1,
            depth: r.depth.max(1),
        })
}

/// Bytes between two cells of a grid copy: a texel, at least the 4 a depth copy is aligned to.
pub fn grid_stride(format: vk::Format) -> u64 {
    use vk::Format as F;
    match format {
        // The depth aspect alone, as a 32-bit word.
        F::D32_SFLOAT_S8_UINT | F::D24_UNORM_S8_UINT | F::D16_UNORM_S8_UINT => 4,
        _ => crate::format::byte_size(format, 1, 1).unwrap_or(16).max(4),
    }
}

/// The regions the copy is made of: the rectangle, or one texel per grid cell.
pub fn regions(r: &ImageToBuffer) -> Vec<vk::BufferImageCopy> {
    let (cols, rows) = r.grid;
    if cols == 0 || rows == 0 {
        return vec![region(r)];
    }
    let texel = grid_stride(r.format);
    let at = |i: u32, n: u32, size: u32| ((u64::from(i) * 2 + 1) * u64::from(size) / (u64::from(n) * 2)) as u32;
    (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (x, y)))
        .map(|(x, y)| {
            region(&ImageToBuffer {
                offset: (r.offset.0 + at(x, cols, r.extent.0), r.offset.1 + at(y, rows, r.extent.1)),
                extent: (1, 1),
                buffer_offset: r.buffer_offset + u64::from(y * cols + x) * texel,
                row_length: 0,
                depth: 1,
                ..*r
            })
        })
        .collect()
}

/// The row length, in texels, that puts rows `pitch_bytes` apart for a
/// format of `block_w` texels and `element` bytes per block; `None` when the
/// pitch is not a whole number of blocks (Vulkan has no way to say it) or is
/// narrower than the `width` copied.
pub fn row_length(pitch_bytes: u64, element: u64, block_w: u32, width: u32) -> Option<u32> {
    if element == 0 || !pitch_bytes.is_multiple_of(element) {
        return None;
    }
    let blocks = pitch_bytes / element;
    let texels = u32::try_from(blocks.checked_mul(u64::from(block_w))?).ok()?;
    (texels >= width).then_some(texels)
}

/// The writer to track for an image once its read back's barrier and copy are recorded.
///
/// An unknown history (never tracked, or `ALL`) was waited for by that barrier,
/// `ALL_COMMANDS -> ALL_TRANSFER`, so the next barrier of the image only has to chain on the
/// transfer stage. A known writer stays beside the transfer.
fn writer_after_read_back(was: vk::ImageLayout, writer: TargetWriter) -> TargetWriter {
    if was == vk::ImageLayout::UNDEFINED || writer.contains(TargetWriter::ALL) {
        TargetWriter::TRANSFER
    } else {
        writer.union(TargetWriter::TRANSFER)
    }
}

/// Records the read back. The image is taken as the GPU left it (a
/// never-recorded one counts as `GENERAL`, as in [`crate::copy_region`]) and
/// stays in `GENERAL`, the layout a title's target is sampled in.
pub fn record_to_buffer(commands: &CommandBuffer<'_>, r: &ImageToBuffer) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    if commands.pass_is_open() {
        return;
    }
    let (was, writer) = crate::target_layout::state_of(r.image);
    let (src_stage, src_access) = if was == L::UNDEFINED {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        writer.src_scope()
    };
    commands.barrier(&[Barrier::Image {
        image: r.image,
        aspect: crate::format::aspect(r.format),
        from: if was == L::UNDEFINED { L::GENERAL } else { was },
        to: L::GENERAL,
        src: src_stage,
        dst: S::ALL_TRANSFER,
        src_access,
        dst_access: A::TRANSFER_READ,
    }]);
    crate::target_layout::set_writer(r.image, L::GENERAL, writer_after_read_back(was, writer));
    let single;
    let owned;
    let regions: &[vk::BufferImageCopy] = if r.grid.0 == 0 || r.grid.1 == 0 {
        single = [region(r)];
        &single
    } else {
        owned = regions(r);
        &owned
    };
    // SAFETY: recording is open outside a pass, the image is in `GENERAL`
    // (the barrier above), `buffer` is an import of the title's memory made
    // with `TRANSFER_DST` (the caller found it with `device_span`), and the
    // region borrows for the call.
    unsafe {
        commands.device().cmd_copy_image_to_buffer(
            commands.raw(),
            r.image,
            L::GENERAL,
            r.buffer,
            regions,
        )
    };
    let mut dst_stage = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::DRAW_INDIRECT
        | S::ALL_TRANSFER
        | S::HOST;
    if commands
        .backend_device()
        .extensions
        .ray_tracing
        .ray_tracing_pipeline
    {
        dst_stage |= S::RAY_TRACING_SHADER_KHR;
    }
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
    }]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    /// The read back's region names the subresource, the rectangle and the
    /// buffer's row length in texels, and has no image height (tight).
    #[test]
    fn the_read_back_region_states_the_rows() {
        let r = ImageToBuffer {
            image: vk::Image::from_raw(1),
            format: vk::Format::R32G32B32A32_SFLOAT,
            sub: (2, 1),
            offset: (3, 4),
            extent: (5, 1),
            buffer: vk::Buffer::from_raw(2),
            buffer_offset: 512,
            row_length: 16,
            grid: (0, 0),
            depth: 1,
            stencil: false,
        };
        let c = region(&r);
        assert_eq!(
            (
                c.image_subresource.mip_level,
                c.image_subresource.base_array_layer
            ),
            (2, 1)
        );
        assert_eq!((c.image_offset.x, c.image_offset.y), (3, 4));
        assert_eq!(
            (
                c.image_extent.width,
                c.image_extent.height,
                c.image_extent.depth
            ),
            (5, 1, 1)
        );
        assert_eq!(
            (c.buffer_offset, c.buffer_row_length, c.buffer_image_height),
            (512, 16, 0)
        );
    }

    /// A read back behind an unknown history leaves only the transfer to wait
    /// for; a known writer is never forgotten, nor is the copy's own read.
    #[test]
    fn a_read_back_narrows_only_an_unknown_writer() {
        use vk::{ImageLayout as L, PipelineStageFlags2 as S};
        for (was, writer) in [(L::UNDEFINED, TargetWriter::NONE), (L::GENERAL, TargetWriter::ALL)] {
            let next = writer_after_read_back(was, writer);
            assert_eq!(next, TargetWriter::TRANSFER);
            assert_eq!(next.src_scope().0, S::ALL_TRANSFER, "chains on the read back's barrier");
        }
        for known in [TargetWriter::COLOR, TargetWriter::DEPTH_STENCIL, TargetWriter::COMPUTE, TargetWriter::GRAPHICS_SHADER] {
            let next = writer_after_read_back(L::GENERAL, known);
            assert!(next.contains(known) && next.contains(TargetWriter::TRANSFER), "{known:?}");
        }
    }

    /// A pitch in bytes becomes a row length in texels: 256 bytes of RGBA8
    /// is 64 texels, 256 bytes of BC7 blocks is 16 blocks of 4 texels, and
    /// a pitch that is not whole blocks, or narrower than the row, is none.
    #[test]
    fn a_pitch_in_bytes_is_a_row_length_in_texels() {
        assert_eq!(row_length(256, 4, 1, 40), Some(64));
        assert_eq!(row_length(256, 16, 4, 60), Some(64));
        assert_eq!(row_length(250, 4, 1, 10), None, "not whole texels");
        assert_eq!(row_length(256, 4, 1, 65), None, "narrower than the row");
        assert_eq!(row_length(256, 0, 1, 1), None);
    }
}
