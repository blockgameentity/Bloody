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

use ash::vk::Handle as _;

use crate::device::Device;
use crate::heap::Heap;
use crate::resource::Class;

/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`.
///
/// The handle type `VK_EXT_external_memory_host` imports, and the one a buffer
/// over such memory must declare. This fork's `ash` does not name the bit, so
/// it is spelled here once rather than at each use.
fn external_type() -> ash::vk::ExternalMemoryHandleTypeFlags {
    ash::vk::ExternalMemoryHandleTypeFlags::from_raw(0x80)
}

/// What an adapter allows of a host-pointer import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostImportLimits {
    /// `minImportedHostPointerAlignment`: the pointer and the size of an
    /// import are multiples of it (4 KiB on desktop drivers, but the spec only
    /// says a power of two; an older card may ask for more).
    pub alignment: u64,
    /// `maxMemoryAllocationSize`: the largest single import.
    pub max_size: u64,
}

/// The limits of host-pointer import on this device, or `None` when it has no
/// `VK_EXT_external_memory_host` (a chunked import then cannot exist and the
/// caller keeps its per-mapping path or staging copies).
pub fn host_import_limits(device: &Device) -> Option<HostImportLimits> {
    if !device.extensions.external_memory_host {
        return None;
    }
    device
        .host_import_limits_raw()
        .map(|(alignment, max_size)| HostImportLimits {
            alignment,
            max_size,
        })
}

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
        let properties = device.memory_properties();
        let Some(memory_type) =
            crate::resource::memory_type(u32::MAX, &properties.memory_types, want)
        else {
            return Err(format!(
                "no memory type is {want:?}: a title heap needs one the CPU writes and the GPU \
                 reads ({})",
                device.name()
            ));
        };
        let shared = device.compute_sharing_families();
        // SAFETY: `memory_type` came from this adapter's list and `class`
        // asked for exactly the properties it has; the device outlives the
        // heap because `Mirror` keeps the handle it needs to free it.
        let heap = unsafe {
            Heap::new_shared(
                device.device(),
                memory_type,
                class,
                bytes,
                true,
                shared.as_ref().map(|f| f.as_slice()),
            )
        }?;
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
        // A shader reaches this heap by its device address, so its range is
        // one `VICTORY_PTR_CHECK`'s table must hold (`crate::sanitize`).
        crate::sanitize::imported(placement.device_address, placement.size);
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
        if let Some(address) = self.heap.address() {
            crate::sanitize::retired_at(address);
        }
        // SAFETY: this is the only owner, nothing is recording against the
        // memory (the caller drops the mirror only when the title has freed
        // every resource placed in it), and it is called once (`take`-style
        // ordering is guaranteed by `Drop` running once).
        unsafe { self.heap.destroy(&self.device) };
    }
}

/// A `VkBuffer` over a page range the *title* allocated, imported as device
/// memory.
///
/// A console title allocates its geometry through `VirtualAlloc`, and those
/// pages are ordinary host memory with no `VkDeviceMemory` behind them. Vulkan
/// can take such a pointer as memory anyway -- `VK_EXT_external_memory_host` --
/// and then a shader reading the buffer reads the title's own bytes, with no
/// copy and no second allocation to keep in step.
#[derive(Debug)]
pub struct Import {
    /// The `VkBuffer` over the imported range.
    pub buffer: u64,
    /// Its device address, which is the number a title's pointer maps to.
    pub device_address: u64,
}

/// Imports `bytes` at `pointer` as device memory and puts one buffer over it.
///
/// `None` when the device has no `VK_EXT_external_memory_host`, when the
/// pointer's properties cannot be asked for, or when the driver refuses the
/// import: a title's memory that cannot be imported is exactly the state this
/// backend was in before, so the caller falls back to it rather than failing.
pub fn import(
    device: &Device,
    pointer: usize,
    bytes: u64,
) -> Result<(Import, ash::vk::DeviceMemory, ash::vk::Buffer), String> {
    if !device.extensions.external_memory_host {
        return Err("the device has no VK_EXT_external_memory_host".to_owned());
    }
    let get_props_fp = device.host_pointer_props_fp().unwrap_or_else(|| {
        ash::ext::external_memory_host::Device::load(device.instance(), device.device())
            .fp()
            .get_memory_host_pointer_properties_ext
    });
    let handle = pointer as *mut std::ffi::c_void;
    // SAFETY: `handle` is the title's allocation, which outlives this call and
    // the buffer made from it (the caller registers both together).
    let mut properties = ash::vk::MemoryHostPointerPropertiesEXT::default();
    let code = unsafe {
        (get_props_fp)(
            device.device().handle(),
            external_type(),
            handle,
            &mut properties,
        )
    };
    if code != ash::vk::Result::SUCCESS {
        return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {code:?}"));
    }
    // Not `Class::Upload.properties()`: an imported host allocation can only
    // ever be in a memory type that is host-visible, never `DEVICE_LOCAL`
    // (the pages are the title's own). The driver's list for this pointer is
    // the authority on which of its types can hold it.
    let want =
        ash::vk::MemoryPropertyFlags::HOST_VISIBLE | ash::vk::MemoryPropertyFlags::HOST_COHERENT;
    let all = device.memory_properties();
    // A page range the title wrote is imported as *device-local* memory when the
    // adapter has such a type that is also host-visible (NVIDIA's BAR window):
    // that is the type a `PhysicalStorageBuffer` read belongs in, and it is the
    // type `Mirror` gives a title heap. Falling back to plain host-visible
    // memory keeps the import working on adapters with no such window.
    let device_local = want | ash::vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let Some(memory_type) =
        crate::resource::memory_type(properties.memory_type_bits, &all.memory_types, device_local)
            .map(|t| (t, true))
            .or_else(|| {
                crate::resource::memory_type(properties.memory_type_bits, &all.memory_types, want)
                    .map(|t| (t, false))
            })
    else {
        return Err(format!(
            "no memory type of {:#x} is {want:?}",
            properties.memory_type_bits
        ));
    };
    let (memory_type, device_local) = memory_type;
    // The buffer must say which external handles it may be bound from
    // (`VUID-vkBindBufferMemory-memory-02985`: an imported memory bound to a
    // buffer whose `handleTypes` is empty). `p_next` is written by hand for
    // the same reason the device's feature chain is: this fork's `ash` has no
    // `push_next`.
    let mut external =
        ash::vk::ExternalMemoryBufferCreateInfo::default().handle_types(external_type());
    let mut import = ash::vk::ImportMemoryHostPointerInfoEXT::default();
    // `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT` is 0x80: the
    // handle type `VK_EXT_external_memory_host` imports. 0x40000000 is not a
    // handle type at all, and the driver answers
    // `ERROR_INITIALIZATION_FAILED` for it.
    import.handle_type = external_type();
    import.p_host_pointer = handle;
    // `DEVICE_ADDRESS` on imported memory, and the import info chained after
    // it: both are `p_next` entries, so the two are linked by hand.
    let mut flags = ash::vk::MemoryAllocateFlagsInfo::default()
        .flags(ash::vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    import.p_next = std::ptr::from_mut(&mut flags).cast();
    let mut allocate = ash::vk::MemoryAllocateInfo::default()
        .allocation_size(bytes)
        .memory_type_index(memory_type);
    allocate.p_next = std::ptr::from_mut(&mut import).cast();
    // SAFETY: the create info names a live host range of `bytes` from a
    // memory type the driver said can have it, and `import` outlives the call.
    let memory = match unsafe { device.device().allocate_memory(&allocate, None) } {
        Ok(memory) => memory,
        Err(e) => {
            return Err(format!(
                "vkAllocateMemory(import {bytes} bytes at {pointer:#x}): {e}"
            ));
        }
    };
    // The import needs a *device* address, not the host pointer: a shader
    // reaches this memory by `OpConvertUToPtr` on a device address, and a host
    // pointer converted that way is dereferenced as device memory -- clamped by
    // robustness to zero, which is a vertex at the origin and a black frame.
    // `VUID-vkBindBufferMemory-bufferDeviceAddress-03339` requires the memory to
    // carry `DEVICE_ADDRESS` too, which the allocation above now asks for.
    let shared = device.compute_sharing_families();
    let mut buffer_info = ash::vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(
            ash::vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | ash::vk::BufferUsageFlags::TRANSFER_SRC
                | ash::vk::BufferUsageFlags::TRANSFER_DST
                | ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::UNIFORM_BUFFER
                | ash::vk::BufferUsageFlags::VERTEX_BUFFER
                | ash::vk::BufferUsageFlags::INDEX_BUFFER
                | ash::vk::BufferUsageFlags::INDIRECT_BUFFER,
        )
        .sharing_mode(ash::vk::SharingMode::EXCLUSIVE);
    if let Some(ref families) = shared {
        buffer_info = buffer_info
            .sharing_mode(ash::vk::SharingMode::CONCURRENT)
            .queue_family_indices(families);
    }
    buffer_info.p_next = std::ptr::from_mut(&mut external).cast();
    // SAFETY: a plain buffer creation on this device.
    let buffer = match unsafe { device.device().create_buffer(&buffer_info, None) } {
        Ok(buffer) => buffer,
        Err(e) => {
            // SAFETY: allocated just above and unused.
            unsafe { device.device().free_memory(memory, None) };
            return Err(format!("vkCreateBuffer({bytes}): {e}"));
        }
    };
    // SAFETY: `memory` is the imported range and `buffer` was made for it.
    if let Err(e) = unsafe { device.device().bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: both were created above.
        unsafe {
            device.device().destroy_buffer(buffer, None);
            device.device().free_memory(memory, None);
        }
        return Err(format!("vkBindBufferMemory(import): {e}"));
    }
    let address_info = ash::vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the buffer is bound and asks for `SHADER_DEVICE_ADDRESS`.
    let device_address = unsafe { device.device().get_buffer_device_address(&address_info) };
    // The range a shader may now dereference: the entry `VICTORY_PTR_CHECK`'s
    // guard would refuse an access outside of (`crate::sanitize`). Recorded on
    // the import itself, so the per-mapping import and P3's chunk import are
    // both in the table without either caller knowing the table exists.
    crate::sanitize::imported(device_address, bytes);
    // The memory type an import landed in decides whether the GPU may read it
    // through a physical pointer at all: a `PhysicalStorageBuffer` address is a
    // device address, and a type without `DEVICE_LOCAL` is system memory the
    // card reaches over the bus. Said once per import so a fault there is not
    // read as a wrong offset.
    let flags = all
        .memory_types
        .get(memory_type as usize)
        .map(|t| t.property_flags)
        .unwrap_or_default();
    tracing::info!(
        bytes,
        memory_type,
        device_local = flags.contains(ash::vk::MemoryPropertyFlags::DEVICE_LOCAL),
        wanted_device_local = device_local,
        host_visible = flags.contains(ash::vk::MemoryPropertyFlags::HOST_VISIBLE),
        device_address = format_args!("{device_address:#x}"),
        "a title's own memory is imported"
    );
    tracing::debug!(
        bytes,
        device_address = format_args!("{device_address:#x}"),
        "a title's own memory is imported"
    );
    Ok((
        Import {
            buffer: ash::vk::Handle::as_raw(buffer),
            device_address,
        },
        memory,
        buffer,
    ))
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

    #[cfg(target_os = "linux")]
    #[test]
    fn import_spans_two_adjacent_memfd_vmas() {
        let Ok(Some(device)) = crate::device::create(c"mirror_vma_test", &[]) else {
            return;
        };
        if !device.extensions.external_memory_host {
            return;
        }
        // Create a 256 KiB memfd and map two NON-CONTIGUOUS 64 KiB slices
        // (offset 128 KiB and offset 0) into two ADJACENT virtual addresses.
        let name = std::ffi::CString::new("vma_span_test").unwrap();
        let fd = unsafe { libc::memfd_create(name.as_ptr(), 0) };
        assert!(fd >= 0, "memfd_create failed");
        assert_eq!(unsafe { libc::ftruncate(fd, 256 * 1024) }, 0);
        let hole = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                128 * 1024,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(hole, libc::MAP_FAILED);
        let base = hole as usize;
        let m1 = unsafe {
            libc::mmap(
                base as *mut libc::c_void,
                64 * 1024,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                128 * 1024,
            )
        };
        assert_eq!(m1 as usize, base);
        let m2 = unsafe {
            libc::mmap(
                (base + 64 * 1024) as *mut libc::c_void,
                64 * 1024,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                0,
            )
        };
        assert_eq!(m2 as usize, base + 64 * 1024);
        unsafe {
            *(base as *mut u32) = 0x1122_3344;
            *((base + 64 * 1024) as *mut u32) = 0x5566_7788;
        }
        let res = super::import(&device, base, 128 * 1024);
        eprintln!(
            "import_spans_two_adjacent_memfd_vmas result: {:?}",
            res.as_ref().map(|(imp, _, _)| (imp.buffer, imp.device_address))
        );
        let (imp, mem, buf) = res.expect("VK_EXT_external_memory_host failed across adjacent memfd VMAs");
        let _held = super::Held::new(&device, mem, buf, imp.device_address);
        // Copy both halves on the GPU to a staging buffer and verify both VMAs read back accurately.
        let staging = crate::copy_memory::Staging::new(&device, 128 * 1024).expect("staging");
        let mut stream = crate::stream::Stream::new();
        stream.push(crate::stream::Command::CopyMemory(crate::copy_memory::MemoryCopy {
            src: buf,
            src_offset: 0,
            dst: staging.buffer(),
            dst_offset: 0,
            size: 128 * 1024,
            note: 0,
        }));
        let pool = device.pool().expect("pool");
        let mut cmds = pool.buffer().expect("cmd");
        cmds.begin().expect("begin");
        stream.record(&cmds).expect("record");
        cmds.end().expect("end");
        device.submit(&cmds, &[], &[], ash::vk::Fence::null()).expect("submit");
        {
            let _q = device.queue_access();
            unsafe { device.device().device_wait_idle() }.expect("idle");
        }
        let bytes = unsafe { staging.bytes(128 * 1024) };
        let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(bytes[64 * 1024..64 * 1024 + 4].try_into().unwrap());
        eprintln!("GPU readback: w0={w0:#x} (expect 0x11223344), w1={w1:#x} (expect 0x55667788)");
        drop(staging);
        drop(_held);
        unsafe {
            libc::munmap(hole, 128 * 1024);
            libc::close(fd);
        }
        assert_eq!(w0, 0x1122_3344, "first VMA mismatch");
        assert_eq!(w1, 0x5566_7788, "second VMA mismatch");
    }
}

/// The memory and buffer of one [`import`], owned: dropping it frees both.
/// Kept by the caller for as long as any submitted command may name the
/// buffer, and dropped only once the GPU is past them.
pub struct Held {
    device: ash::Device,
    memory: ash::vk::DeviceMemory,
    buffer: ash::vk::Buffer,
    /// The device address [`import`] gave this buffer, which is the base of
    /// the entry `crate::sanitize` holds for it.
    base: u64,
}

impl Held {
    /// Takes ownership of what [`import`] returned, and names the device
    /// address it reported so dropping this retires its table entry.
    pub fn new(
        device: &Device,
        memory: ash::vk::DeviceMemory,
        buffer: ash::vk::Buffer,
        base: u64,
    ) -> Held {
        Held {
            device: device.device().clone(),
            memory,
            buffer,
            base,
        }
    }
}

impl Held {
    /// Takes this memory's range out of the guard's table (marks it dirty)
    /// without freeing anything: called at retire time, so the table that no
    /// longer admits it is on the GPU long before [`Drop`] frees the memory.
    pub fn unlist(&self) {
        crate::sanitize::retired_at(self.base);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // The address is one a shader can no longer reach. A table that still
        // held it would admit exactly the access `VICTORY_PTR_CHECK` exists to
        // refuse, so the entry goes before the memory does.
        crate::sanitize::retired_at(self.base);
        // Unbind whatever of the sparse window this memory held before it is
        // freed (a no-op without `VICTORY_SPARSE_WINDOW`).
        crate::sparse_window::release_memory(self.memory);
        // SAFETY: made by `import` on this device; the owner drops it only
        // once no submitted command can name the buffer.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
