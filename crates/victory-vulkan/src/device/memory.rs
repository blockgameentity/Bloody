//! Allocating a heap on the device, with the type the class needs.
//!
//! The caller names a [`Class`], not a memory-type index: which index has
//! the right properties is a property of the machine, and a title has no
//! idea. [`crate::resource::memory_type`] does the lookup, and this checks
//! the answer before touching the driver so a missing capability is a clear
//! error rather than a `vkAllocateMemory` failure.

use ash::vk;

use super::Device;
use crate::heap::Heap;
use crate::resource::{Class, memory_type};

impl Device {
    /// [`Self::transfer_access`] with a deadline (`None`: still busy; a fault service must not block
    /// on a lock its parked thread may hold). For copies into and out of a [`crate::device_heap`].
    pub fn try_transfer_access_for(&self, wait: std::time::Duration) -> Option<parking_lot::MutexGuard<'_, ()>> {
        self.transfer.as_ref().map_or(&self.queue_access, |t| &t.access).try_lock_for(wait)
    }

    /// Creates a heap of `class` memory holding at least `bytes`.
    ///
    /// # Safety
    ///
    /// The returned heap borrows nothing, but its memory belongs to `self`,
    /// so it must be [destroyed](Heap::destroy) before this device is
    /// dropped. Nothing else may have been handed the address of the memory
    /// yet.
    /// `(integrated GPU, [(heap size, device-local, some type host-visible)])`: what unified-memory
    /// detection needs.
    pub fn memory_summary(&self) -> (bool, Vec<(u64, bool, bool)>) {
        // SAFETY: the device is live, which `&self` guarantees.
        let (props, mem) = unsafe {
            (
                self.instance().get_physical_device_properties(self.physical()),
                self.instance().get_physical_device_memory_properties(self.physical()),
            )
        };
        let heaps = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let visible = mem.memory_types[..mem.memory_type_count as usize].iter().any(|t| {
                    t.heap_index as usize == i && t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                });
                (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), visible)
            })
            .collect();
        (props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU, heaps)
    }

    /// Allocates a [`Heap`] of `bytes` from the memory type matching `class`.
    ///
    /// # Safety
    /// The caller must destroy the returned [`Heap`] only after no submitted
    /// GPU work references it.
    #[track_caller]
    pub unsafe fn heap(&self, class: Class, bytes: u64) -> Result<Heap, String> {
        // SAFETY: the device is live, which `&self` guarantees.
        let properties = unsafe {
            self.instance()
                .get_physical_device_memory_properties(self.physical())
        };
        let want = class.properties();
        let Some(index) = memory_type(u32::MAX, &properties.memory_types, want) else {
            return Err(format!(
                "no memory type has {want:?}, which {class:?} needs \
                 (the adapter reports {} types)",
                properties.memory_types.len()
            ));
        };
        let shared = self.compute_sharing_families();
        // SAFETY: the index came from the adapter's own table, and the
        // caller promises to free the heap before the device goes.
        unsafe {
            Heap::new_shared(
                self.device(),
                index,
                class,
                bytes,
                self.extensions.buffer_device_address,
                shared.as_ref().map(|f| f.as_slice()),
            )
        }
    }

    /// A mapped heap in *cached* system memory with a device address: for words a shader writes
    /// rarely and the CPU reads often, where reading [`Class::Upload`] (uncached memory across the
    /// bus) costs about a microsecond a word. Its [`Heap`] behaves as an upload heap.
    ///
    /// # Safety
    ///
    /// As for [`Self::heap`].
    #[track_caller]
    pub unsafe fn heap_cached_addressed(&self, bytes: u64) -> Result<Heap, String> {
        // SAFETY: the device is live, which `&self` guarantees.
        let properties = unsafe {
            self.instance()
                .get_physical_device_memory_properties(self.physical())
        };
        let want = Class::Readback.properties();
        let Some(index) = memory_type(u32::MAX, &properties.memory_types, want) else {
            return Err(format!("no memory type has {want:?}"));
        };
        let shared = self.compute_sharing_families();
        // SAFETY: a host-visible, coherent type from the adapter's table (what mapping needs; the
        // class only decides mapping and addressing), freed by the caller before the device goes.
        unsafe {
            Heap::new_shared(
                self.device(),
                index,
                Class::Upload,
                bytes,
                self.extensions.buffer_device_address,
                shared.as_ref().map(|f| f.as_slice()),
            )
        }
    }
}
