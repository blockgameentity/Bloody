//! A heap of GPU memory with a stable CPU pointer.
//!
//! This is where the console's memory model does not bend to Vulkan's. A
//! `VkDeviceMemory` is a handle; the console hands a title an address it
//! can dereference and pass to a shader. So a heap allocates one
//! `VkDeviceMemory`, maps it for life when the class is host-visible, and
//! answers [`Heap::pointer`] with a CPU address — which on a heap that
//! carries a buffer device address is also the address a shader sees, via
//! [`Heap::address`].
//!
//! Suballocation is [`crate::resource::place`]: the heap is a bump pointer
//! and the console's granularity does the rounding, so a title's
//! `VirtualAlloc` becomes an offset rather than a `VkDeviceMemory` of its
//! own. That is what keeps a title's thousands of small allocations from
//! exhausting the driver's allocation limit.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::resource::{Class, HEAP_ALIGNMENT, claim, reservation_size};
use crate::vram_ledger::Ledger as _;

/// A heap of device memory and the CPU pointer that stands for it.
pub struct Heap {
    memory: vk::DeviceMemory,
    size: u64,
    /// Where the CPU sees it, when the class is host-visible. `None` for a
    /// heap only the GPU touches, which has no CPU address at all.
    mapped: Option<NonNull<u8>>,
    /// A buffer whose address covers the heap, when it needs one.
    ///
    /// The console's GPU addresses are real pointers; Vulkan's equivalent is
    /// `vkGetBufferDeviceAddress`, which requires *a buffer*. One buffer
    /// spanning the whole heap gives every suballocation an address by
    /// offset, so a title's pointer arithmetic still lands on the right
    /// byte.
    buffer: Option<vk::Buffer>,
    /// The `vk::DeviceAddress` [`Heap::buffer`] reports at offset zero.
    base_address: u64,
    class: Class,
    /// The bump pointer: where the next suballocation goes.
    ///
    /// This is the allocator the console's model wants. A title reserves a
    /// large range once and suballocates inside it, so what a heap needs is
    /// where the next range may start, not a free list. A cursor makes that
    /// an atomic add rather than a `VkDeviceMemory` per `VirtualAlloc`, which
    /// is what the driver's allocation limit would otherwise cap.
    cursor: AtomicU64,
}

impl Heap {
    /// Allocates `bytes` of `class` memory, rounded to the console's
    /// granularity, and maps it when the class is host-visible.
    ///
    /// # Safety
    ///
    /// `memory_type` must be a memory type index the device reports, and it
    /// must have the properties `class` requires — checked by
    /// [`crate::resource::missing`]. The caller also owns the guarantee
    /// that nothing else frees `device` while this heap lives.
    #[track_caller]
    pub unsafe fn new(
        device: &ash::Device,
        memory_type: u32,
        class: Class,
        bytes: u64,
        addressable: bool,
    ) -> Result<Heap, String> {
        // SAFETY: caller upholds `new_shared`'s contract.
        unsafe { Self::new_shared(device, memory_type, class, bytes, addressable, None) }
    }

    /// Like [`Heap::new`], optionally creating the heap's spanning address
    /// buffer with `VK_SHARING_MODE_CONCURRENT` across `queue_families` (when
    /// `queue_families` has 2+ distinct families, e.g. `[graphics, compute]`).
    ///
    /// # Safety
    ///
    /// Same as [`Heap::new`]; any provided `queue_families` must be valid,
    /// distinct family indices on `device`.
    #[track_caller]
    pub unsafe fn new_shared(
        device: &ash::Device,
        memory_type: u32,
        class: Class,
        bytes: u64,
        addressable: bool,
        queue_families: Option<&[u32]>,
    ) -> Result<Heap, String> {
        // SAFETY: identical allocation with the ordinary title buffer usages.
        unsafe { Self::new_with_usage(device, memory_type, class, bytes, addressable, queue_families, vk::BufferUsageFlags::empty()) }
    }

    /// # Safety
    /// As for new_shared, with any extensions required by extra enabled.
    #[track_caller]
    pub(crate) unsafe fn new_with_usage(
        device: &ash::Device, memory_type: u32, class: Class, bytes: u64,
        addressable: bool, queue_families: Option<&[u32]>, extra: vk::BufferUsageFlags,
    ) -> Result<Heap, String> {
        let size = reservation_size(bytes);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type);
        // A heap that carries an address needs the flag at allocation time:
        // Vulkan will not hand out an address for memory allocated without
        // it.
        // `addressable` is false when the device did not enable
        // `VK_KHR_buffer_device_address`, and then asking for an address is
        // an ash panic rather than a Vulkan error, so the decision is made
        // here from what the device actually got.
        let mut flags = vk::MemoryAllocateFlagsInfo::default();
        // Every buffer this backend makes carries `SHADER_DEVICE_ADDRESS`
        // (`buffer::Usage::flags` says why), so *any* heap holding one must be
        // allocated with `DEVICE_ADDRESS` -- not only the classes that hand
        // out an address themselves. Binding such a buffer to memory without
        // it is `VUID-vkBindBufferMemory-bufferDeviceAddress-03339`.
        if addressable {
            flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            flags.p_next = std::ptr::null_mut();
        }
        let info = if addressable {
            let mut info = info;
            info.p_next = (&flags as *const vk::MemoryAllocateFlagsInfo).cast();
            info
        } else {
            info
        };
        // The title's heaps: the driver's default priority, the first to be
        // demoted below the critical (target, descriptor) allocations.
        let mut hint = crate::budget::Hint::new(crate::budget::level::NORMAL);
        let mut info = info;
        info.p_next = hint.link(info.p_next);
        // SAFETY: the caller vouches for `memory_type`, and `info` describes
        // one allocation with an outliving descriptor.
        let memory = unsafe { device.allocate_counted(&info) }.map_err(|e| {
            tracing::error!(size, memory_type, "vkAllocateMemory failed: {e}");
            format!("vkAllocateMemory({size} bytes) failed: {e}")
        })?;
        tracing::debug!(
            size,
            memory_type,
            class = ?class,
            addressable,
            "heap allocated"
        );

        // The mapping is kept for the process's life for a host-visible
        // class: the console's model says the pointer never moves, and an
        // unmap/remap would break every address a title already holds.
        let mapped = if class.is_mapped() {
            // SAFETY: `memory` was just allocated with these properties and
            // is not freed while this heap lives.
            let p = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }.map_err(|e| {
                // SAFETY: allocated above, unmapped and unused.
                unsafe { device.free_counted(memory) };
                format!("vkMapMemory({size} bytes) failed: {e}")
            })?;
            NonNull::new(p.cast::<u8>())
        } else {
            None
        };

        let (buffer, base_address) = if class.needs_address() && addressable {
            match create_address_buffer(device, memory, size, queue_families, extra) {
                Ok((buffer, base)) => (Some(buffer), base),
                Err(e) => {
                    // Undo what was made, so a failure here leaves nothing
                    // behind for the caller to track.
                    // SAFETY: both were created above and are unused.
                    unsafe {
                        if let Some(p) = mapped {
                            device.unmap_memory(memory);
                            let _ = p;
                        }
                        device.free_counted(memory);
                    }
                    return Err(e);
                }
            }
        } else {
            (None, 0)
        };

        Ok(Heap {
            memory,
            size,
            mapped,
            buffer,
            base_address,
            class,
            // The first suballocation starts one alignment past zero, so an
            // offset of 0 means "nothing allocated" to a caller.
            cursor: AtomicU64::new(HEAP_ALIGNMENT.min(size)),
        })
    }

    /// The size in bytes, already rounded.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Suballocates `bytes` at `alignment` inside the heap, answering its
    /// offset, or `None` when the heap is full.
    ///
    /// The cursor only moves forward: the console's model has no free, and a
    /// title that frees a range and reserves again gets a fresh one. The
    /// offset is aligned by [`crate::resource::align`], so it satisfies
    /// `vkGetBufferMemoryRequirements` for any binding whose alignment the
    /// caller passes in.
    pub fn reserve(&self, bytes: u64, alignment: u64) -> Option<u64> {
        // The cursor is bumped with `fetch_add` and then trimmed back when
        // the placement did not fit, so two threads cannot hand out the same
        // range and a full heap is a `None` rather than a wrapped offset.
        //
        // The advance is the *aligned* span, not the size asked for. Aligning
        // can move the start forward by up to `alignment - 1` bytes, and if
        // the cursor only moved by `size` the next request would begin inside
        // the range just handed out — two views over the same bytes, which is
        // the aliasing the whole suballocator exists to prevent. With an
        // alignment larger than the size that is most requests, so the old
        // form overlapped almost always rather than rarely.
        let size = bytes.max(1);
        let start = self.cursor.load(Ordering::Relaxed);
        // `claim` is the one place that decides both where the range starts
        // and how far the cursor moves, so the rule is tested without a
        // device (see `heap_tests`).
        let (aligned, span) = claim(start, self.size, size, alignment)?;
        // Claim the span atomically: a thread that loses the race sees the
        // newer cursor and tries again from there rather than reusing the
        // range the winner just took.
        if self
            .cursor
            .compare_exchange(start, start + span, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return self.reserve(bytes, alignment);
        }
        Some(aligned)
    }

    /// The offset the next suballocation will be tried at, for a size report.
    pub fn used(&self) -> u64 {
        self.cursor.load(Ordering::Relaxed)
    }

    /// The class this heap was made for.
    pub fn class(&self) -> Class {
        self.class
    }

    /// The CPU address of offset zero, for a host-visible heap.
    ///
    /// This is the pointer a title's `VirtualAlloc` returns to it.
    pub fn pointer(&self) -> Option<NonNull<u8>> {
        self.mapped
    }

    /// The GPU address of offset zero, for a heap that carries one.
    pub fn address(&self) -> Option<u64> {
        self.buffer.map(|_| self.base_address)
    }

    /// The `VkDeviceMemory` behind the heap.
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// The buffer whose address covers the heap, if it has one.
    pub fn buffer(&self) -> Option<vk::Buffer> {
        self.buffer
    }

    /// Reveals the bytes at `offset..offset + len` to `closure`.
    ///
    /// # Safety
    ///
    /// The caller must not concurrently read or write the same range, and
    /// `offset + len` must be inside the heap. This is the only way the
    /// contents are reachable, so the safety of every read and write goes
    /// through here rather than being assumed at each call site.
    pub unsafe fn with<T>(
        &self,
        offset: u64,
        len: u64,
        f: impl FnOnce(&mut [u8]) -> T,
    ) -> Option<T> {
        let base = self.mapped?;
        if offset.checked_add(len)? > self.size {
            return None;
        }
        // SAFETY: checked to be inside the mapping above, and the caller
        // promises no aliasing access.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(base.as_ptr().add(offset as usize), len as usize)
        };
        Some(f(bytes))
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        // The device is not stored here (a heap outliving its device is a
        // use-after-free the type system cannot see), so freeing is the
        // owner's job through [`Heap::destroy`].
        let _ = self.memory;
    }
}

impl Heap {
    /// Frees the heap's memory and buffer.
    ///
    /// # Safety
    ///
    /// `device` must be the device the heap was allocated on, nothing may
    /// be using the memory (no recording command buffer, no mapping taken
    /// through [`Heap::with`]), and this must be called at most once.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        tracing::debug!(size = self.size, class = ?self.class, "heap destroyed");
        if let Some(buffer) = self.buffer.take() {
            // SAFETY: created by this heap and not destroyed before.
            unsafe { device.destroy_buffer(buffer, None) };
        }
        if self.mapped.take().is_some() {
            // SAFETY: mapped by this heap and not unmapped before.
            unsafe { device.unmap_memory(self.memory) };
        }
        // SAFETY: allocated by this heap and not freed before.
        unsafe { device.free_counted(self.memory) };
    }
}

/// A buffer spanning `size` bytes, and the device address it reports.
fn create_address_buffer(
    device: &ash::Device,
    memory: vk::DeviceMemory,
    size: u64,
    queue_families: Option<&[u32]>,
    extra: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, u64), String> {
    // The address buffer stands for every suballocation of the heap, and a
    // suballocation is whatever the console asked for: a copy's source or
    // destination (`VUID-vkCmdCopyBufferToImage-srcBuffer-00174`) as often as
    // a shader's storage buffer. A buffer whose usage is only
    // `SHADER_DEVICE_ADDRESS` cannot be any of them.
    let mut info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER | extra,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if let Some(families) = queue_families
        && families.len() > 1
    {
        info = info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families);
    }
    // SAFETY: `info` describes one buffer and outlives the call.
    let buffer = unsafe { device.create_buffer(&info, None) }
        .map_err(|e| format!("vkCreateBuffer({size} bytes) failed: {e}"))?;
    // The buffer spans the heap's own memory from offset zero, and it must be
    // *bound* before it has an address or is a copy's source: an unbound
    // buffer is `VUID-vkGetBufferDeviceAddress-bufferDeviceAddress-03324` and
    // `VUID-vkCmdCopyBufferToImage-srcBuffer-00176`.
    // SAFETY: `memory` is this heap's, allocated for at least `size` bytes,
    // and nothing else is bound at offset zero of it.
    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: created just above and unbound.
        unsafe { device.destroy_buffer(buffer, None) };
        return Err(format!("vkBindBufferMemory(address): {e}"));
    }
    let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: `buffer` was just created on this device.
    let address = unsafe { device.get_buffer_device_address(&address_info) };
    Ok((buffer, address))
}
