//! The memory staged texture bytes live in: host RAM the CPU writes once and
//! the GPU reads once, kept mapped for life.
//!
//! It must **not** be the ReBAR type (`DEVICE_LOCAL | HOST_VISIBLE`) when
//! anything else exists: on NVIDIA that type is charged to BAR1 at twice its
//! size, and BAR1 running out is what ended the card's session (`can't alloc
//! VA space`, `AGENTS.md`). System RAM costs the card nothing of the kind.

use ash::vk;

use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;

/// Which kind of memory a staging buffer got, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Cached, coherent system RAM: the CPU writes at cache speed, the GPU
    /// reads over PCIe.
    SystemCached,
    /// Coherent, write-combined system RAM: sequential CPU writes are fast.
    SystemCoherent,
    /// Host-visible memory that is also device-local, cached: an integrated
    /// part's only memory (nothing is BAR-charged there).
    UnifiedCached,
    /// Host-visible, coherent and device-local: the ReBAR / BAR type of a
    /// discrete card. Only when nothing else is host-visible.
    DeviceBar,
}

/// The memory type to stage in among `bits` (the buffer's
/// `memoryTypeBits`), and what kind it is; `None` when no type is
/// host-visible and coherent.
pub fn pick(types: &[vk::MemoryType], bits: u32) -> Option<(u32, Kind)> {
    use vk::MemoryPropertyFlags as F;
    let visible = F::HOST_VISIBLE | F::HOST_COHERENT;
    let candidate = |want: F, reject: F| {
        types
            .iter()
            .enumerate()
            .find(|(i, t)| {
                bits & (1 << i) != 0
                    && t.property_flags.contains(want)
                    && !t.property_flags.intersects(reject)
            })
            .map(|(i, _)| i as u32)
    };
    candidate(visible | F::HOST_CACHED, F::DEVICE_LOCAL)
        .map(|i| (i, Kind::SystemCached))
        .or_else(|| candidate(visible, F::DEVICE_LOCAL).map(|i| (i, Kind::SystemCoherent)))
        .or_else(|| {
            candidate(visible | F::HOST_CACHED, F::empty()).map(|i| (i, Kind::UnifiedCached))
        })
        .or_else(|| candidate(visible, F::empty()).map(|i| (i, Kind::DeviceBar)))
}

/// A mapped host buffer the GPU copies from.
pub struct HostBuffer {
    heap: Heap,
    buffer: vk::Buffer,
    kind: Kind,
}

impl HostBuffer {
    /// A buffer of at least `bytes`, usable as a copy source.
    pub fn new(device: &Device, bytes: u64) -> Result<HostBuffer, String> {
        Self::with_families(device, bytes, None)
    }

    /// [`HostBuffer::new`], shared (`CONCURRENT`) by `families` when they are two or more: a
    /// copy source both title queues read (`ptr_pagedir`'s mirror).
    pub fn with_families(device: &Device, bytes: u64, families: Option<&[u32]>) -> Result<HostBuffer, String> {
        Self::with_usage(device, bytes, families, vk::BufferUsageFlags::empty())
    }

    /// A host buffer a shader reads by device address (`STORAGE_BUFFER | SHADER_DEVICE_ADDRESS` on top
    /// of the copy usages), and that address. `Err` on a device without `bufferDeviceAddress`.
    pub fn addressed(device: &Device, bytes: u64) -> Result<(HostBuffer, u64), String> {
        if !device.extensions.buffer_device_address {
            return Err("no bufferDeviceAddress".to_owned());
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = Self::with_usage(device, bytes, None, usage)?;
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer);
        // SAFETY: bound just above, with the device-address usage.
        let address = unsafe { device.device().get_buffer_device_address(&info) };
        Ok((buffer, address))
    }

    /// The mapping's base, for a writer that copies from a raw pointer.
    pub fn base(&self) -> Option<std::ptr::NonNull<u8>> {
        self.heap.pointer()
    }

    fn with_usage(device: &Device, bytes: u64, families: Option<&[u32]>, extra: vk::BufferUsageFlags) -> Result<HostBuffer, String> {
        let mut info = vk::BufferCreateInfo::default()
            .size(bytes.max(1))
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | extra)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if let Some(f) = families.filter(|f| f.len() > 1) {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f);
        }
        // SAFETY: `info` describes one buffer and outlives the call.
        let buffer = unsafe { device.device().create_buffer(&info, None) }
            .map_err(|e| format!("vkCreateBuffer(staging, {bytes} bytes): {e}"))?;
        // SAFETY: created just above on this device.
        let need = unsafe { device.device().get_buffer_memory_requirements(buffer) };
        // SAFETY: the adapter belongs to the instance of this device.
        let properties = unsafe {
            device
                .instance()
                .get_physical_device_memory_properties(device.physical())
        };
        let count = properties.memory_type_count as usize;
        let Some((index, kind)) = pick(&properties.memory_types[..count], need.memory_type_bits)
        else {
            // SAFETY: created above and unbound.
            unsafe { device.device().destroy_buffer(buffer, None) };
            return Err("no host-visible coherent memory type for a staging buffer".to_owned());
        };
        // SAFETY: `index` came from the adapter's table and the heap is
        // destroyed by `destroy` before the device goes.
        let mut heap = match unsafe {
            Heap::new(
                device.device(),
                index,
                Class::Readback,
                need.size.max(bytes),
                device.extensions.buffer_device_address,
            )
        } {
            Ok(heap) => heap,
            Err(e) => {
                // SAFETY: created above and unbound.
                unsafe { device.device().destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        if heap.pointer().is_none() {
            // SAFETY: both were made above and nothing refers to them.
            unsafe {
                device.device().destroy_buffer(buffer, None);
                heap.destroy(device.device());
            }
            return Err("the staging heap is not mapped".to_owned());
        }
        // SAFETY: the heap's memory is at least the buffer's size and nothing
        // else is bound to it.
        if let Err(e) = unsafe { device.device().bind_buffer_memory(buffer, heap.memory(), 0) } {
            // SAFETY: made above; the bind failed so nothing refers to them.
            unsafe {
                device.device().destroy_buffer(buffer, None);
                heap.destroy(device.device());
            }
            return Err(format!("vkBindBufferMemory(staging): {e}"));
        }
        Ok(HostBuffer { heap, buffer, kind })
    }

    /// The buffer a copy names.
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// What kind of memory it got.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The bytes allocated.
    pub fn size(&self) -> u64 {
        self.heap.size()
    }

    /// A writable view of `offset..offset + len`, or `None` outside the
    /// buffer.
    ///
    /// # Safety
    ///
    /// Nothing else may touch the range (the ring hands each range to one
    /// writer, and the GPU reads it only after the writer is done).
    pub unsafe fn bytes_mut(&self, offset: u64, len: u64) -> Option<&mut [u8]> {
        let base = self.heap.pointer()?;
        if offset.checked_add(len)? > self.heap.size() {
            return None;
        }
        // SAFETY: inside the mapping (checked); exclusivity is the caller's.
        Some(unsafe {
            std::slice::from_raw_parts_mut(base.as_ptr().add(offset as usize), len as usize)
        })
    }

    /// Frees the buffer and its memory.
    ///
    /// # Safety
    ///
    /// No submitted command may still read it, and `device` must be the one
    /// it was made on.
    pub unsafe fn destroy(mut self, device: &ash::Device) {
        // SAFETY: the same contract; `self` is consumed, so once.
        unsafe { self.destroy_in_place(device) };
    }

    /// [`destroy`](Self::destroy) for a buffer behind a reference; a second
    /// call does nothing.
    ///
    /// # Safety
    ///
    /// As [`destroy`](Self::destroy); nothing may use the buffer afterwards.
    pub unsafe fn destroy_in_place(&mut self, device: &ash::Device) {
        let buffer = std::mem::replace(&mut self.buffer, vk::Buffer::null());
        if buffer == vk::Buffer::null() {
            return;
        }
        // SAFETY: made on `device`; the null above stops a second destroy.
        unsafe {
            device.destroy_buffer(buffer, None);
            self.heap.destroy(device);
        }
    }
}

// SAFETY: the mapping is a pointer to memory the buffer owns; ranges are
// handed to one writer at a time by the ring, and the handles are numbers.
unsafe impl Send for HostBuffer {}
// SAFETY: as above.
unsafe impl Sync for HostBuffer {}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    fn ty(flags: F) -> vk::MemoryType {
        vk::MemoryType {
            property_flags: flags,
            heap_index: 0,
        }
    }

    /// An RTX 4090's layout on the driver measured here: VRAM, two uncached
    /// system types, a cached one, and the ReBAR type at index 4. The cached
    /// system type wins and the ReBAR type is never the answer.
    #[test]
    fn a_discrete_card_stages_in_cached_system_memory_not_the_bar() {
        let hv = F::HOST_VISIBLE | F::HOST_COHERENT;
        let types = [
            ty(F::DEVICE_LOCAL),
            ty(hv),
            ty(hv),
            ty(hv | F::HOST_CACHED),
            ty(F::DEVICE_LOCAL | hv),
        ];
        assert_eq!(pick(&types, u32::MAX), Some((3, Kind::SystemCached)));
        assert_eq!(
            pick(&types, 0b10110),
            Some((1, Kind::SystemCoherent)),
            "the cached type is not allowed for this buffer"
        );
        assert_eq!(
            pick(&types, 0b10001),
            Some((4, Kind::DeviceBar)),
            "only the BAR and VRAM are allowed: the BAR"
        );
        assert_eq!(
            pick(&types, 0b00001),
            None,
            "VRAM alone is not host-visible"
        );
    }

    /// A card without a cached system type (a GTX 1060-style layout) stages
    /// in coherent system memory; the 256 MiB BAR type is the last resort.
    #[test]
    fn an_old_card_uses_coherent_system_memory_before_its_small_bar() {
        let hv = F::HOST_VISIBLE | F::HOST_COHERENT;
        let types = [
            ty(F::DEVICE_LOCAL),
            ty(hv),
            ty(hv | F::HOST_CACHED),
            ty(F::DEVICE_LOCAL | hv),
        ];
        assert_eq!(pick(&types, u32::MAX), Some((2, Kind::SystemCached)));
        let no_cached = [ty(F::DEVICE_LOCAL), ty(hv), ty(F::DEVICE_LOCAL | hv)];
        assert_eq!(pick(&no_cached, u32::MAX), Some((1, Kind::SystemCoherent)));
        assert_eq!(pick(&no_cached, 0b101), Some((2, Kind::DeviceBar)));
    }

    /// An integrated part has one memory that is everything; it is used
    /// (cached first).
    #[test]
    fn an_integrated_part_uses_its_unified_memory() {
        let all = F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT;
        let types = [ty(all), ty(all | F::HOST_CACHED)];
        assert_eq!(pick(&types, u32::MAX), Some((1, Kind::UnifiedCached)));
        assert_eq!(pick(&types[..1], u32::MAX), Some((0, Kind::DeviceBar)));
    }

    /// Memory that is not coherent is not used: the ring never flushes.
    #[test]
    fn non_coherent_memory_is_refused() {
        let types = [ty(F::HOST_VISIBLE | F::HOST_CACHED)];
        assert_eq!(pick(&types, u32::MAX), None);
    }
}
