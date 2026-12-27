//! Buffers: a range of heap memory with a device address, which is what a
//! console resource is.
//!
//! The console's model is that a resource *is* memory: the title allocates a
//! range, writes it through a pointer, and hands the GPU the same address. A
//! `VkBuffer` is a handle, so the two are tied together here: a [`Buffer`]
//! suballocates from a [`Heap`], binds the buffer to that heap's
//! `VkDeviceMemory` at the suballocation's offset, and answers the address
//! a shader reads.
//!
//! That is the whole of "the GPU address is the CPU address": [`Buffer::address`]
//! is `vkGetBufferDeviceAddress` of a buffer over the heap, so a title's
//! pointer arithmetic and a shader's address arithmetic agree byte for byte —
//! the CPU side through [`Heap::with`], the GPU side through the descriptor.
//!
//! Nothing here assumes a driver exists to be *described*: [`Usage`] and the
//! alignment rules are plain data, so they are testable on a machine with no
//! Vulkan at all.

use ash::vk;

use crate::heap::Heap;

/// What a buffer is for, which decides the Vulkan usage bits.
///
/// A console resource's kind is not Vulkan's: the title says "this is a
/// vertex buffer I also read back", and the usage flags follow from that.
/// Spelled out rather than taking raw flags so a caller cannot forget
/// `SHADER_DEVICE_ADDRESS`, without which the buffer has no address at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Read as vertex data.
    pub vertex: bool,
    /// Read as index data.
    pub index: bool,
    /// Read as a uniform buffer.
    pub uniform: bool,
    /// Read as a storage buffer.
    pub storage: bool,
    /// The source or destination of a copy.
    pub transfer: bool,
    /// The four indirect argument kinds: draw, indexed draw, dispatch, and
    /// the counts a signature reads.
    pub indirect: bool,
}

impl Usage {
    /// A storage buffer that indirect arguments are read from, which is what
    /// most of a title's GPU-written memory is.
    pub fn storage_indirect() -> Usage {
        Usage {
            storage: true,
            transfer: true,
            indirect: true,
            ..Usage::default()
        }
    }

    /// The Vulkan usage bits, always including `SHADER_DEVICE_ADDRESS`: a
    /// buffer whose address nobody can take is not usable in this backend's
    /// memory model at all.
    pub fn flags(self) -> vk::BufferUsageFlags {
        let mut flags = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if self.vertex {
            flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
        }
        if self.index {
            flags |= vk::BufferUsageFlags::INDEX_BUFFER;
        }
        if self.uniform {
            flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        if self.storage {
            flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }
        if self.transfer {
            flags |= vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        }
        if self.indirect {
            flags |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        flags
    }
}

/// A buffer suballocated from a heap, with the address a shader reads.
pub struct Buffer {
    device: crate::device::DeviceTable,
    buffer: vk::Buffer,
    address: u64,
    offset: u64,
    size: u64,
    /// Where the CPU sees it, for a heap that is host-visible: the pointer a
    /// title would have been given.
    mapped: Option<*mut u8>,
}

impl Buffer {
    /// Suballocates `size` bytes of `heap` at `alignment` and binds a buffer
    /// of `usage` there.
    ///
    /// # Safety
    ///
    /// `device` must be the device `heap` was allocated on (a `Heap` does not
    /// own its device, so this cannot be checked), and the heap must not be
    /// [destroyed](Heap::destroy) while the buffer exists.
    pub unsafe fn new(
        device: &ash::Device,
        heap: &Heap,
        size: u64,
        alignment: u64,
        usage: Usage,
    ) -> Result<Buffer, String> {
        if size == 0 {
            return Err("a buffer needs at least one byte".to_owned());
        }
        let Some(offset) = heap.reserve(size, alignment) else {
            return Err(format!(
                "no room for {size} more bytes: the heap holds {} and has {} used",
                heap.size(),
                heap.used()
            ));
        };
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage.flags())
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a plain buffer creation on the caller's device.
        let buffer = match unsafe { device.create_buffer(&info, None) } {
            Ok(buffer) => buffer,
            Err(e) => return Err(format!("vkCreateBuffer({size} bytes): {e}")),
        };
        // SAFETY: the buffer was created above and the heap's memory is bound
        // at `offset`, which `reserve` aligned for exactly this binding.
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, heap.memory(), offset) } {
            // SAFETY: the buffer exists, is unbound, and this function owns
            // it.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(format!(
                "vkBindBufferMemory({size} bytes at {offset}): {e} — the heap's \
                 alignment may be smaller than this buffer's requirement"
            ));
        }
        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is bound and asks for `SHADER_DEVICE_ADDRESS`.
        let address = unsafe { device.get_buffer_device_address(&address_info) };
        // SAFETY: the heap range starting at `offset` is inside its mapping
        // (checked by `reserve`), so the pointer arithmetic stays in bounds.
        let mapped = heap
            .pointer()
            .map(|base| unsafe { base.as_ptr().add(offset as usize) });
        Ok(Buffer {
            device: crate::device::DeviceTable::of(&device),
            buffer,
            address,
            offset,
            size,
            mapped,
        })
    }

    /// The handle a bind, a copy or a descriptor names.
    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// The device address a shader reads, which is also the address a title
    /// may hold.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// Where in its heap the buffer sits.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// How many bytes it is.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The CPU pointer, for a buffer in a host-visible heap.
    pub fn mapped(&self) -> Option<*mut u8> {
        self.mapped
    }

    /// Copies `bytes` in at `offset`, for a host-visible buffer.
    ///
    /// Refuses rather than truncating: a caller that writes past the end of
    /// its own buffer is a caller whose size came from somewhere else, and a
    /// silent partial write is the bug this is meant to catch.
    ///
    /// # Safety
    ///
    /// No other thread may be reading or writing the same range, and the GPU
    /// must not be reading it either — which on the console's model means
    /// the caller has synchronised its own frame, not that this function
    /// does.
    pub unsafe fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), String> {
        let Some(base) = self.mapped else {
            return Err("this buffer's heap is not host-visible".to_owned());
        };
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| format!("{} bytes at {offset} wraps a u64", bytes.len()))?;
        if end > self.size {
            return Err(format!(
                "{} bytes at {offset} is past the buffer's {} bytes",
                bytes.len(),
                self.size
            ));
        }
        // SAFETY: the range was checked against the buffer's own size, which
        // is inside the heap's mapping, and the caller promises no aliasing
        // access.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset as usize), bytes.len())
        };
        Ok(())
    }

    /// Reads `len` bytes out at `offset`, for a host-visible buffer.
    ///
    /// # Safety
    ///
    /// As [`write`](Self::write).
    pub unsafe fn read(&self, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        let Some(base) = self.mapped else {
            return Err("this buffer's heap is not host-visible".to_owned());
        };
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| format!("{len} bytes at {offset} wraps a u64"))?;
        if end > self.size {
            return Err(format!(
                "{len} bytes at {offset} is past the buffer's {} bytes",
                self.size
            ));
        }
        let mut bytes = vec![0u8; len];
        // SAFETY: checked to be inside the buffer above, and the caller
        // promises no aliasing access.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(offset as usize), bytes.as_mut_ptr(), len)
        };
        Ok(bytes)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the buffer was created by this object on this device, and
        // the clone keeps the device alive until after this call. The heap's
        // range is not reclaimed: a console heap has no free, so reusing one
        // is the caller's bump allocator's business.
        unsafe { self.device.destroy_buffer(self.buffer, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every usage carries `SHADER_DEVICE_ADDRESS`: a buffer without it has
    /// no address, and the console's memory model needs one for everything.
    #[test]
    fn every_usage_can_be_addressed() {
        for usage in [
            Usage::default(),
            Usage::storage_indirect(),
            Usage {
                vertex: true,
                index: true,
                uniform: true,
                storage: true,
                transfer: true,
                indirect: true,
            },
        ] {
            assert!(
                usage
                    .flags()
                    .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                "{usage:?}"
            );
        }
    }

    /// The console's indirect memory is storage, transfer and indirect, and
    /// nothing it does not use: a wrong extra bit costs the driver a
    /// decision.
    #[test]
    fn the_indirect_usage_is_exactly_its_three_kinds() {
        let flags = Usage::storage_indirect().flags();
        assert!(flags.contains(vk::BufferUsageFlags::STORAGE_BUFFER));
        assert!(flags.contains(vk::BufferUsageFlags::TRANSFER_SRC));
        assert!(flags.contains(vk::BufferUsageFlags::TRANSFER_DST));
        assert!(flags.contains(vk::BufferUsageFlags::INDIRECT_BUFFER));
        assert!(!flags.contains(vk::BufferUsageFlags::VERTEX_BUFFER));
        assert!(!flags.contains(vk::BufferUsageFlags::INDEX_BUFFER));
        assert!(!flags.contains(vk::BufferUsageFlags::UNIFORM_BUFFER));
    }
}
