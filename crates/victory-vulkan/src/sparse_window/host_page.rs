//! A 64 KiB page of a title memfd, imported as `VK_EXT_external_memory_host` memory and bound into the
//! sparse window at the page's title address (`VICTORY_VRAM_TILES_HOSTBIND`).
//!
//! The tile window serves a view from VRAM tiles; a page the CPU keeps writing (a view's unaligned
//! first or last page, shared with another allocation) cannot be a tile without a write trap per CPU
//! store. Bound as host memory it keeps one copy, the memfd page: the CPU writes it through the
//! title's own mapping, the GPU reads and writes it through the window (PCIe, one page only), and both
//! see the same bytes with no copy and no snapshot. The rest of the view stays VRAM, so the view is one
//! device-contiguous range.
//!
//! **Memory type.** The sparse buffer's `memoryTypeBits` normally excludes the host-visible types, so a
//! strictly conforming bind is refused ([`plan::type_ok`], `sparse.type_refused`). G7 found the 595
//! driver accepts such a bind with exact reads and writes both ways ("out of spec, accepted"), and
//! [`enqueue_host_pages`] binds past the check only when `force_type` says so (G15 measures it).

use std::ffi::c_void;
use std::sync::atomic::Ordering::{Relaxed, Release};

use ash::vk;
use ash::vk::Handle;

use super::pending::PendingBind;
use super::{COUNT, TYPE_REFUSED, window};
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// One imported memfd page (`len` bytes at file offset `offset`). Dropping it frees the memory and
/// unmaps the page: unbind it first ([`retire_host_page`]) and let the GPU pass its last use.
pub struct HostPage {
    memory: vk::DeviceMemory,
    device: crate::device::DeviceTable,
    map: *mut c_void,
    len: usize,
    /// The memory type the import used.
    pub memory_type: u32,
    /// Whether that type is in the sparse buffer's `memoryTypeBits` (a bind by the book).
    pub conforming: bool,
}

// SAFETY: the memory handle is a plain id; the mapping is private to this object and only handed out as a pointer.
unsafe impl Send for HostPage {}
// SAFETY: as above; nothing mutates the fields after construction.
unsafe impl Sync for HostPage {}

impl HostPage {
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Our own mapping of the page (the same physical memory the title's view shows).
    pub fn host_ptr(&self) -> *mut u8 {
        self.map.cast()
    }

    pub fn len(&self) -> u64 {
        self.len as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: the memory was made on this device and the caller unbound it (`retire_host_page`) and waited
        // for the GPU; the mapping is ours alone.
        unsafe {
            self.device.free_counted(self.memory);
            #[cfg(unix)]
            libc::munmap(self.map, self.len);
        }
    }
}

/// Maps `len` bytes of `fd` at `offset` (page aligned) shared and imports them. A fresh mapping, not the
/// title's view: its protection is ours (read-write), whatever the title's page is doing.
#[cfg(unix)]
pub fn import_page(device: &Device, fd: i32, offset: u64, len: u64) -> Result<HostPage, String> {
    let Some(w) = window(device) else { return Err("no sparse window".into()) };
    if !device.extensions.external_memory_host || len == 0 || offset % 4096 != 0 || len % 4096 != 0 {
        return Err("host import unavailable or the page is not 4 KiB aligned".into());
    }
    // SAFETY: a shared mapping of a descriptor the caller keeps open for the call.
    let map = unsafe {
        libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, offset as libc::off_t)
    };
    if map == libc::MAP_FAILED {
        return Err(format!("mmap: {}", std::io::Error::last_os_error()));
    }
    let unmap = |why: String| {
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(map, len as usize) };
        Err(why)
    };
    let fp = device.host_pointer_props_fp().unwrap_or_else(|| {
        ash::ext::external_memory_host::Device::load(device.instance(), device.device()).fp().get_memory_host_pointer_properties_ext
    });
    let mut props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: `map` is a live mapping of `len` bytes.
    let code = unsafe { fp(device.device().handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, map, &mut props) };
    if code != vk::Result::SUCCESS {
        return unmap(format!("vkGetMemoryHostPointerPropertiesEXT: {code:?}"));
    }
    let all = device.memory_properties();
    let types = &all.memory_types[..all.memory_type_count as usize];
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let conforming_bits = props.memory_type_bits & w.type_bits;
    let (ty, conforming) = match crate::resource::memory_type(conforming_bits, types, want) {
        Some(t) => (t, true),
        None => match crate::resource::memory_type(props.memory_type_bits, types, want) {
            Some(t) => (t, false),
            None => return unmap(format!("no host-coherent type in {:#x}", props.memory_type_bits)),
        },
    };
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut import = vk::ImportMemoryHostPointerInfoEXT {
        handle_type: vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        p_host_pointer: map,
        p_next: std::ptr::from_mut(&mut flags).cast(),
        ..Default::default()
    };
    let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(ty);
    alloc.p_next = std::ptr::from_mut(&mut import).cast();
    // SAFETY: a live, page-aligned host range of `len` bytes in a type the driver offered for it.
    match unsafe { device.device().import_counted(&alloc) } {
        Ok(memory) => Ok(HostPage { memory, device: crate::device::DeviceTable::of(device.device()), map, len: len as usize, memory_type: ty, conforming }),
        Err(e) => unmap(format!("vkAllocateMemory(import {len}): {e}")),
    }
}

/// Non-Unix hosts cannot `mmap` a memfd descriptor for `VK_EXT_external_memory_host`.
#[cfg(not(unix))]
pub fn import_page(_device: &Device, _fd: i32, _offset: u64, _len: u64) -> Result<HostPage, String> {
    Err("host import via memfd is Unix-only".into())
}

/// Queues the binds of `pages` (`(title va of the page, page)`) into the window. A page whose memory
/// type the sparse buffer does not list is refused unless `force_type`. Returns how many were queued;
/// [`super::flush_for_submit`] sends them before the next consumer submission, like tile binds.
pub fn enqueue_host_pages(device: &Device, pages: &[(u64, &HostPage)], force_type: bool) -> usize {
    if !super::requested() || pages.is_empty() {
        return 0;
    }
    let Some(w) = window(device) else { return 0 };
    let mut reqs = Vec::with_capacity(pages.len());
    for &(va, page) in pages {
        let len = page.len();
        let Some(off) = w.geometry.offset(va, len) else { continue };
        if len % w.geometry.page != 0 || va % w.geometry.page != 0 {
            continue;
        }
        if !page.conforming && !force_type {
            COUNT[TYPE_REFUSED].fetch_add(1, Relaxed);
            continue;
        }
        reqs.push(PendingBind { off, len, owner: page.memory.as_raw(), memory_offset: 0, typed: true });
    }
    let n = reqs.len();
    if n > 0 {
        let mut st = w.inner.lock();
        // A host import under the tiles' overlay: a tile made over it later is bound over it, and a demoted
        // tile restores it (the same book the window keeps for host imports).
        for req in reqs {
            st.push_import(req, true);
        }
        w.pending_hint.store(true, Release);
        drop(st);
        super::ahead::queued(true);
    }
    n
}

/// Ends a host page's binding once the GPU has passed every submission that could still read it
/// (`release_memory_after_gpu`); the caller then drops the [`HostPage`] a few submissions later.
pub fn retire_host_page(page: &HostPage) {
    super::release_memory_after_gpu(page.memory);
}
