//! What the window was given: a PNG of the swapchain image itself.
//!
//! `VICTORY_WINDOW_CAPTURE=<file>` copies the image the presenter just drew
//! (after the blit: scaled, letterboxed, in the swapchain's own format) into a
//! host-visible buffer once a second and writes it as a PNG on the next
//! present. A screenshot of the *title's* target says what the title drew; this
//! says what the window got, which is the only way to check the size, the bars
//! and the channel order without looking at a screen.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ash::vk;

use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// The buffer a capture copies into, and when it last did.
pub(super) struct Capture {
    path: PathBuf,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The mapping, as an address (a raw pointer would make the presenter
    /// `!Send`).
    mapped: usize,
    capacity: u64,
    last: Option<Instant>,
    /// The copy recorded last, until it is written: `(width, height, bgra)`.
    pending: Option<(u32, u32, bool)>,
}

impl Capture {
    /// `VICTORY_WINDOW_CAPTURE`, when set.
    pub(super) fn from_env() -> Option<Capture> {
        let path = std::env::var_os("VICTORY_WINDOW_CAPTURE")?;
        Some(Capture {
            path: PathBuf::from(path),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: 0,
            capacity: 0,
            last: None,
            pending: None,
        })
    }

    /// Whether this frame is the one to copy.
    pub(super) fn due(&self) -> bool {
        self.last
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(1))
    }

    /// Makes room for `bytes`, replacing the buffer when it is too small.
    fn ensure(&mut self, device: &Device, bytes: u64) -> Result<(), String> {
        if self.capacity >= bytes {
            return Ok(());
        }
        self.destroy(device);
        let d = device.device();
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: plain buffer creation on our device.
        let buffer = unsafe { d.create_buffer(&info, None) }
            .map_err(|e| format!("vkCreateBuffer (capture): {e}"))?;
        // SAFETY: the buffer was just created.
        let need = unsafe { d.get_buffer_memory_requirements(buffer) };
        // SAFETY: the adapter belongs to the instance.
        let props = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(index) =
            crate::resource::memory_type(need.memory_type_bits, &props.memory_types, want)
        else {
            // SAFETY: created above, unused.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err("no host-visible memory for the window capture".to_owned());
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(index);
        // SAFETY: a plain allocation of the size the buffer asked for.
        let memory = unsafe { d.allocate_counted(&alloc) }
            .map_err(|e| format!("vkAllocateMemory (capture): {e}"))?;
        // SAFETY: the memory is host-visible and fresh; binding and mapping it
        // once, for the life of the buffer.
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
        }
        .map_err(|e| format!("mapping the capture buffer: {e}"))?;
        self.buffer = buffer;
        self.memory = memory;
        self.mapped = mapped as usize;
        self.capacity = bytes;
        Ok(())
    }

    /// Records the copy of `image` (in `TRANSFER_SRC_OPTIMAL`) into the buffer.
    pub(super) fn record(
        &mut self,
        device: &Device,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        extent: vk::Extent2D,
        bgra: bool,
    ) -> Result<(), String> {
        self.ensure(
            device,
            u64::from(extent.width) * u64::from(extent.height) * 4,
        )?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        // SAFETY: the buffer is big enough for the extent and the image is in
        // the layout the copy names.
        unsafe {
            device.device().cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.buffer,
                &[region],
            );
        }
        self.last = Some(Instant::now());
        self.pending = Some((extent.width, extent.height, bgra));
        Ok(())
    }

    /// Writes the copy recorded earlier, once its submission has finished (the
    /// caller waited on the frame fence).
    pub(super) fn write(&mut self) {
        let Some((width, height, bgra)) = self.pending.take() else {
            return;
        };
        let bytes = width as usize * height as usize * 4;
        // SAFETY: `mapped` is the live mapping of `capacity >= bytes` bytes
        // and the copy that filled it has completed.
        let pixels = unsafe { std::slice::from_raw_parts(self.mapped as *const u8, bytes) };
        let mut rgba = pixels.to_vec();
        if victory_blood::bcn_decode_v2::enabled() {
            if bgra {
                victory_blood::bcn_decode_v2::bgra_to_rgba_opaque_inplace(&mut rgba);
            } else {
                victory_blood::bcn_decode_v2::set_alpha_opaque_inplace(&mut rgba);
            }
        } else {
            if bgra {
                for texel in rgba.as_chunks_mut::<4>().0 {
                    texel.swap(0, 2);
                }
            }
            // The swapchain is opaque: its alpha byte is whatever the blit left.
            for texel in rgba.as_chunks_mut::<4>().0 {
                texel[3] = 255;
            }
        }
        let png = crate::png::rgba_png(width, height, &rgba);
        match std::fs::write(&self.path, png) {
            Ok(()) => {
                tracing::info!(path = %self.path.display(), width, height, "the window's image was written")
            }
            Err(why) => {
                tracing::warn!(path = %self.path.display(), %why, "the window's image could not be written")
            }
        }
    }

    pub(super) fn destroy(&mut self, device: &Device) {
        if self.buffer == vk::Buffer::null() {
            return;
        }
        let d = device.device();
        // SAFETY: the copy that used the buffer finished (the frame fence was
        // waited on) and nothing else names it.
        unsafe {
            d.unmap_memory(self.memory);
            d.destroy_buffer(self.buffer, None);
            d.free_counted(self.memory);
        }
        self.buffer = vk::Buffer::null();
        self.memory = vk::DeviceMemory::null();
        self.mapped = 0;
        self.capacity = 0;
    }
}
