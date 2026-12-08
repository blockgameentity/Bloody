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

/// Records a run of copies, between a barrier that makes what ran before
/// visible to them and one that makes them visible to what runs after. The
/// copies in a run are of different ranges and need nothing between them: a
/// title's compressor issues dozens in a row, and the replay gathers them
/// (a copy recorded inside a rendering pass waits for the pass to close).
pub fn record_run(commands: &CommandBuffer<'_>, copies: &[&MemoryCopy]) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    if commands.pass_is_open() || copies.iter().all(|c| c.size == 0) {
        return;
    }
    let pre = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        dst_stage: S::ALL_TRANSFER,
        src_access: A::SHADER_WRITE
            | A::COLOR_ATTACHMENT_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::TRANSFER_WRITE,
        dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE,
    };
    let post = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::DRAW_INDIRECT
            | S::ALL_GRAPHICS
            | S::COMPUTE_SHADER
            | S::ALL_TRANSFER
            | S::HOST,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ
            | A::INDEX_READ
            | A::VERTEX_ATTRIBUTE_READ
            | A::UNIFORM_READ
            | A::SHADER_READ
            | A::SHADER_WRITE
            | A::COLOR_ATTACHMENT_READ
            | A::COLOR_ATTACHMENT_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::HOST_READ,
    };
    commands.barrier(&[pre]);
    for c in copies {
        commands.copy_buffer(c.src, c.src_offset, c.dst, c.dst_offset, c.size);
    }
    commands.barrier(&[post]);
}

/// A buffer in host-cached memory that a [`MemoryCopy`] can land bytes in and
/// the host reads once the queue has completed the copy: a snapshot of a
/// range of title memory taken at one point of the card's work.
pub struct Staging {
    device: ash::Device,
    heap: crate::heap::Heap,
    buffer: vk::Buffer,
    /// What was asked for; the heap may be rounded up past it.
    requested: u64,
}

impl Staging {
    /// A staging buffer of `bytes`.
    pub fn new(device: &crate::device::Device, bytes: u64) -> Result<Staging, String> {
        // SAFETY: the heap is destroyed in `Drop`, on this device, and
        // nothing else has the memory's address yet.
        let mut heap = unsafe { device.heap(crate::resource::Class::Readback, bytes)? };
        let made = (|| {
            if heap.pointer().is_none() {
                return Err("the staging heap is not mapped".to_owned());
            }
            let info = vk::BufferCreateInfo::default()
                .size(heap.size())
                .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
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
            Ok(buffer)
        })();
        match made {
            Ok(buffer) => Ok(Staging {
                device: device.device().clone(),
                heap,
                buffer,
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

    /// The first `len` bytes, as the host sees them.
    ///
    /// # Safety
    ///
    /// No copy into the buffer may still be in flight (the queue has completed
    /// the submission that ran it).
    pub unsafe fn bytes(&self, len: usize) -> &[u8] {
        let base = self
            .heap
            .pointer()
            .map_or(std::ptr::null(), |p| p.as_ptr().cast_const());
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
            self.device.destroy_buffer(self.buffer, None);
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
}

/// The `vkCmdCopyImageToBuffer` region this states.
pub fn region(r: &ImageToBuffer) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(r.buffer_offset)
        .buffer_row_length(r.row_length)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: crate::format::aspect(r.format),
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
            depth: 1,
        })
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
    let next_writer = if was == L::UNDEFINED {
        crate::target_layout::TargetWriter::ALL
    } else {
        writer.union(crate::target_layout::TargetWriter::TRANSFER)
    };
    crate::target_layout::set_writer(r.image, L::GENERAL, next_writer);
    let regions = [region(r)];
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
            &regions,
        )
    };
    commands.barrier(&[Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::DRAW_INDIRECT
            | S::ALL_GRAPHICS
            | S::COMPUTE_SHADER
            | S::ALL_TRANSFER
            | S::HOST,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ
            | A::INDEX_READ
            | A::VERTEX_ATTRIBUTE_READ
            | A::UNIFORM_READ
            | A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::HOST_READ,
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
