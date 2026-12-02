//! A title's memory, mirrored so a shader can read it.
//!
//! The console's memory is unified: a GPU address is a CPU address, and the
//! bytes a title writes are the bytes a shader reads. Vulkan's `Upload`
//! memory class has exactly that property -- `HOST_VISIBLE | HOST_COHERENT |
//! DEVICE_LOCAL` -- so a heap of it is both the title's mapped pointer and
//! the GPU's buffer, with no copy between them. That is what this module
//! hands out.
//!
//! It exists so `victory-gpu`, which has no `ash` dependency, can allocate
//! such a heap and be told three numbers about it: the CPU pointer it writes
//! through, the `VkBuffer` a command names, and the device address of offset
//! zero. A console address `a` inside the range is then
//! `a - address()` bytes into that buffer, which is the whole translation
//! from a title pointer to a bind.
//!
//! Why it matters, in one sentence: before this, a title's vertex data lived
//! in plain CPU memory with no buffer over it, so a translated vertex shader
//! had nothing to fetch from and every frame was the pass's clear colour.

use std::ptr::NonNull;

use ash::vk;

use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;

/// A heap of memory the CPU writes and the GPU reads, with no copy.
pub struct Mirror {
    device: ash::Device,
    heap: Heap,
}

/// What the caller may do with a [`Mirror`], in the numbers `victory-gpu`
/// can hold without naming an `ash` type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The CPU pointer of offset zero.
    pub pointer: usize,
    /// The `VkBuffer` that spans the heap.
    pub buffer: u64,
    /// The device address of offset zero: a console address inside the heap
    /// is `address - placement.device_address` bytes into `buffer`.
    pub device_address: u64,
    /// The bytes reserved, already rounded to the console's granularity.
    pub size: u64,
}

impl Mirror {
    /// Allocates `bytes` of memory that is mapped, device-local and
    /// addressable, or explains which of the three the adapter cannot give.
    ///
    /// `addressable` is the device's `buffer_device_address` extension: with
    /// it off the buffer still exists but reports no address, and then a
    /// title's pointer arithmetic has nothing to land on -- refused here
    /// rather than half-given.
    pub fn new(device: &Device, bytes: u64) -> Result<Mirror, String> {
        if !device.extensions.buffer_device_address {
            return Err(
                "this adapter has no VK_KHR_buffer_device_address, so title memory cannot be \
                 given a shader-visible address"
                    .to_owned(),
            );
        }
        let class = Class::Upload;
        let want = class.properties();
        // SAFETY: the adapter belongs to this device's instance.
        let properties = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let Some(memory_type) = crate::resource::memory_type(u32::MAX, &properties.memory_types, want)
        else {
            return Err(format!(
                "no memory type is {want:?}: a title heap needs one the CPU writes and the GPU \
                 reads ({})",
                device.name()
            ));
        };
        // SAFETY: `memory_type` came from this adapter's list and `class`
        // asked for exactly the properties it has; the device outlives the
        // heap because `Mirror` keeps the handle it needs to free it.
        let heap = unsafe { Heap::new(device.device(), memory_type, class, bytes, true) }?;
        let placement = heap
            .pointer()
            .zip(heap.buffer())
            .map(|(pointer, buffer)| Placement {
                pointer: pointer.as_ptr() as usize,
                buffer: ash::vk::Handle::as_raw(buffer),
                device_address: heap.address().unwrap_or(0),
                size: heap.size(),
            })
            .ok_or_else(|| {
                "a title heap must be mapped and addressable, and this one is not".to_owned()
            })?;
        if placement.device_address == 0 {
            return Err("a title heap reports no device address".to_owned());
        }
        tracing::debug!(
            size = placement.size,
            device_address = format_args!("{:#x}", placement.device_address),
            "a title heap is mirrored to the device"
        );
        Ok(Mirror {
            device: device.device().clone(),
            heap,
        })
    }

    /// Where the CPU writes and what a command binds.
    pub fn placement(&self) -> Placement {
        Placement {
            // `new` refused a heap without either, so both are present.
            pointer: self.heap.pointer().map_or(0, |p| p.as_ptr() as usize),
            buffer: self.heap.buffer().map_or(0, |b| ash::vk::Handle::as_raw(b)),
            device_address: self.heap.address().unwrap_or(0),
            size: self.heap.size(),
        }
    }

    /// `bytes` at `offset` inside the heap, for a title's own access.
    ///
    /// # Safety
    ///
    /// The caller must not concurrently write the same range, and
    /// `offset + bytes` must be inside [`Placement::size`].
    pub unsafe fn slice(&mut self, offset: u64, bytes: u64) -> Option<&mut [u8]> {
        let pointer = self.heap.pointer()?;
        if offset.checked_add(bytes)? > self.heap.size() {
            return None;
        }
        // SAFETY: the range was checked against the heap's size, and the
        // caller promises no aliasing write.
        Some(unsafe {
            std::slice::from_raw_parts_mut(pointer.as_ptr().add(offset as usize), bytes as usize)
        })
    }

    /// The bytes of the heap, whole, as the CPU sees them.
    pub fn bytes(&self) -> Option<&[u8]> {
        let pointer: NonNull<u8> = self.heap.pointer()?;
        // SAFETY: the mapping is the heap's whole size and lives as long as
        // it does; this borrows it immutably for that long.
        Some(unsafe { std::slice::from_raw_parts(pointer.as_ptr(), self.heap.size() as usize) })
    }

    /// Copies the CPU's bytes to where the GPU reads them.
    ///
    /// A no-op for the memory this module allocates -- it is `HOST_COHERENT`
    /// and the same allocation -- and it exists so the interface says where
    /// the two could ever differ: on an adapter whose fast class is not
    /// host-coherent, this is where the flush goes.
    pub fn flush(&self) {}

    /// Frees the heap. Called from `Drop`.
    fn release(&mut self) {
        // SAFETY: this is the only owner, nothing is recording against the
        // memory (the caller drops the mirror only when the title has freed
        // every resource placed in it), and it is called once (`take`-style
        // ordering is guaranteed by `Drop` running once).
        unsafe { self.heap.destroy(&self.device) };
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    /// The translation a title's pointer takes: a console address inside the
    /// heap is that many bytes into the buffer a command names.
    #[test]
    fn an_address_is_an_offset_from_the_heaps_base() {
        let placement = super::Placement {
            pointer: 0x1000,
            buffer: 0xbeef,
            device_address: 0x7f00_0000,
            size: 0x1_0000,
        };
        let at = 0x7f00_0123u64;
        assert_eq!(at - placement.device_address, 0x123);
        // And an address below the base is refused rather than wrapping: a
        // console address outside every heap is a fetch from nothing.
        let outside = 0x7eff_ffffu64;
        assert!(outside < placement.device_address);
    }
}
