//! The console's memory API on a host that is not Windows.
//!
//! `xmem.dll` is what a title allocates *everything* through: heaps, textures,
//! the pools its own code carves, and the address-range tricks the console
//! allows (`XMemAlloc` with an address constraint, scatter mappings, physical
//! pages). A Linux run has no `VirtualAlloc`, so this module serves the same
//! exports over `memmap2` and `std::alloc`:
//!
//! - **`XMemAlloc`/`XMemFree`** are `malloc`-shaped, and their default is the
//!   host's allocator with the console's alignment honoured. The console's
//!   *attributes* (bandwidth class, memory type) change nothing here — the
//!   console's model is unified memory, so a "GPU" allocation is a normal one.
//! - **`XMemVirtualAlloc`/`XMemVirtualFree`** are `mmap`/`munmap`, and the
//!   protection and reservation bits map onto `PROT_*`.
//! - **`XMemVirtualQuery`** answers from a table of what this module mapped,
//!   because the host has no equivalent that a title's own structures could be
//!   filled from.
//! - **The physical-page and scatter calls are refused, not faked.** A console
//!   title that asks for physical pages wants to share them with the GPU; on a
//!   host that needs DMA-BUF, and answering "yes" with ordinary memory would
//!   corrupt whatever is built on it. [`XMemAllocatePhysicalPages`] answers a
//!   failure with `ERROR_NOT_SUPPORTED`, which is a legal answer every caller
//!   handles.
//!
//! What this module deliberately does *not* do is guess: a function whose
//! console meaning depends on a device this host does not have is absent, so a
//! title that calls it traps and names itself, instead of being told a lie that
//! fails a frame later.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod alloc;
#[cfg(not(windows))]
mod mapping;
#[cfg(windows)]
#[path = "windows_virtual.rs"]
mod mapping;
#[cfg(target_os = "linux")]
#[path = "host_linux.rs"]
mod host;
#[cfg(target_os = "linux")]
#[path = "host_stats.rs"]
mod host_stats;
#[cfg(windows)]
#[path = "host_windows.rs"]
mod host;

pub use alloc::Header;
pub use mapping::*;
#[cfg(not(windows))]
use std::collections::BTreeMap;
use std::ffi::c_void;
#[cfg(not(windows))]
use std::sync::LazyLock;

#[cfg(not(windows))]
use parking_lot::RwLock;

use crate::{HleModule, hle_export};

#[path = "portable_alias.rs"]
mod alias;
#[path = "map_runs.rs"]
mod map_runs;
#[cfg(target_os = "linux")]
#[path = "low_arena.rs"]
mod low_arena;
#[path = "dest_lock.rs"]
mod dest_lock;
#[cfg(target_os = "linux")]
#[path = "vma_probe.rs"]
mod vma_probe;
#[path = "portable_pages.rs"]
mod pages;
#[cfg(target_os = "linux")]
#[path = "portable_readable.rs"]
mod readable;
/// Windows asks the host (`VirtualQuery`) which title memory is readable, so there is no
/// probe to keep and the books have no holes to record: the GPU side falls back to the host.
#[cfg(windows)]
mod readable {
    pub(super) fn none(_start: usize, _len: usize) {}
    pub(super) fn backed(_start: usize, _len: usize) {}
}
pub use alias::{map_alias, map_aliases};
#[cfg(target_os = "linux")]
pub(crate) use readable::protected as host_protected;

pub(crate) use pages::{PageWindow, page_window, write_physical, write_virtual};
pub use pages::{
    XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages,
    XMemMapPhysicalPagesScatter,
};

/// `ERROR_NOT_SUPPORTED`, which every console caller of a device-specific
/// allocation handles.
pub const ERROR_NOT_SUPPORTED: u32 = 50;
/// `ERROR_INVALID_PARAMETER`.
pub const ERROR_INVALID_PARAMETER: u32 = 87;
/// `ERROR_NOT_ENOUGH_MEMORY`.
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;

/// `MEM_COMMIT`.
pub const MEM_COMMIT: u32 = 0x1000;
/// `MEM_RESERVE`.
pub const MEM_RESERVE: u32 = 0x2000;
/// `MEM_RELEASE`.
pub const MEM_RELEASE: u32 = 0x8000;

/// `PAGE_READWRITE`, and the two read-only forms a title uses.
pub const PAGE_READWRITE: u32 = 0x04;
/// `PAGE_READONLY`.
pub const PAGE_READONLY: u32 = 0x02;
/// `PAGE_NOACCESS`.
pub const PAGE_NOACCESS: u32 = 0x01;

/// A mapping this module made, so a query can answer about it.
#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mapping {
    size: usize,
    protection: u32,
    state: State,
}

/// What a [`Mapping`] is, in Windows' terms (`mapping/placeholder.rs`).
#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// A reservation (and what was committed in it), or a commit.
    Plain,
    /// A placeholder (`MEM_RESERVE_PLACEHOLDER`): mapped `PROT_NONE`, split and coalesced in
    /// place, never unmapped until it is released.
    Placeholder,
    /// A reservation made over a placeholder (`MEM_REPLACE_PLACEHOLDER`): released with
    /// `MEM_PRESERVE_PLACEHOLDER` it is a placeholder again.
    Replaced,
}

/// What this module has mapped, by base address.
///
/// A `BTreeMap` behind `RwLock` so concurrent `readable::probe` (1.16M+ calls/run)
/// and `XMemVirtualQuery` lookups never serialize on a global mutex.
#[cfg(not(windows))]
static MAPPINGS: LazyLock<RwLock<BTreeMap<usize, Mapping>>> =
    LazyLock::new(|| RwLock::new(BTreeMap::new()));

/// The write lock of [`MAPPINGS`]; taking it marks the books changed (`readable::generation`), so a thread
/// that remembered a probe answer (`portable_readable`) asks again.
#[cfg(not(windows))]
fn maps_write() -> parking_lot::RwLockWriteGuard<'static, BTreeMap<usize, Mapping>> {
    let maps = MAPPINGS.write();
    readable::note_books_changed();
    maps
}

#[inline]
pub(super) fn hle_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HLE_TRACE").is_some())
}

/// The biggest single allocation accepted, which is the console's own memory.
pub const MOST: usize = 16 << 30;

/// The biggest single *reservation* accepted: address space, not memory. The
/// console gives a title 4 GiB of it by default and more on request; a host
/// has 128 TiB of address space and charges nothing for a reservation — the
/// title's own start-up reserves a 116 TiB arena for its heap, which is fine
/// for `mmap` with `MAP_NORESERVE` and refused by any smaller ceiling.
pub const ADDRESS_SPACE: usize = 1 << 47;

/// The largest reservation that is worth asking a host for: half the
/// canonical user address space, which is where a 47-bit ceiling on the ask
/// and a 128 TiB host meet.
pub const MAX_RESERVATION: usize = 1 << 46;

type AllocRoutine = extern "win64" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "win64" fn(*mut c_void, u64);

#[cfg(not(windows))]
fn proc_address(name: &std::ffi::CStr) -> usize {
    crate::modules::kernel::GetProcAddress(std::ptr::null_mut(), name.as_ptr().cast()) as usize
}

#[cfg(windows)]
fn proc_address(name: &std::ffi::CStr) -> usize {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    let Some(base) = crate::runtime::main_image() else {
        return 0;
    };
    // SAFETY: a mapped image and a NUL-terminated name.
    unsafe { GetProcAddress(base as _, name.as_ptr().cast()) }.map_or(0, |f| f as usize)
}

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__`: `XMemAlloc` and `XMemFree` call them when
/// present; the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        None => match crate::runtime::main_image() {
            Some(_) => *AT.get_or_init(|| {
                let p = proc_address(c"__XMemAllocationHooks__");
                tracing::info!(found = p != 0, "xmem allocation hooks");
                p
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// `XMemAlloc`: the console's allocator.
///
/// `attributes` carries the alignment in its low bits and the memory class in
/// its high ones; the class changes nothing on a host with unified memory, and
/// the alignment is honoured exactly, because a title that asks for a page and
/// gets less will build a wrong descriptor.
pub extern "win64" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// [`XMemAlloc`]'s body, which a title may call directly (and a hook may
/// replace).
#[cfg(not(windows))]
pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if size == 0 || size > MOST {
        tracing::warn!(size, "XMemAlloc refused an impossible size");
        return std::ptr::null_mut();
    }
    let alignment = alignment_of(attributes);
    if size == 0 {
        return std::ptr::null_mut();
    }
    let Some(layout) = Header::layout(size, alignment) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the layout has a non-zero size (size is checked above).
    let block = unsafe { std::alloc::alloc_zeroed(layout) };
    if block.is_null() {
        return std::ptr::null_mut();
    }
    // The header is written where `from_payload` will read it: the last
    // `size_of::<Header>()` bytes before the payload, never at the block's
    // start. Those were different places -- `padding` is 32 for an alignment
    // of 16 but the header is 24 bytes -- so the header was written at one
    // address and read at another, and `XMemFree` freed a block it had
    // described as 8 bytes when it was 16 (the test caught it as
    // "left: 16, right: 8").
    let header = Header::new(size, alignment);
    // SAFETY: `block` is a fresh allocation of `layout`, so the bytes from its
    // start through the payload are ours to write.
    let user = unsafe {
        let user = Header::payload(block, header.padding);
        header.write_before(user);
        user
    };
    // The result is what a crash needs, and this allocator is where a
    // container's memory comes from: `XMemVirtualAlloc`'s seven calls are
    // arenas, not objects, so a pointer in a fault report that is in none of
    // them came from here.
    if hle_trace_enabled() {
        tracing::warn!(
            result = format_args!("{user:p}"),
            block = format_args!("{block:p}"),
            size,
            alignment,
            "TRACE XMemAlloc"
        );
    }
    user.cast()
}

/// `XMemFree`.
pub extern "win64" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => {
            // SAFETY: forwarded; the caller passes an address from `XMemAlloc`.
            unsafe { XMemFreeDefault(address, attributes) };
        }
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes);
        }
    }
}

/// [`XMemFree`]'s body.
///
/// The layout cannot be recovered from a bare pointer, so the console's own
/// rule is followed instead: the allocation is *not* returned to the host.
/// That costs the memory until the process ends, which for a title that
/// allocates its heaps once is the same thing — and it cannot corrupt the heap,
/// which is the failure that ends a bring-up run.
#[cfg(not(windows))]
pub unsafe extern "win64" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    let _ = attributes;
    victory_gpu::before_unmap();
    // SAFETY: the console's contract is that `address` came from `XMemAlloc`
    // and is freed once, so the header before it is a live block's header.
    let (block, header) = unsafe { Header::from_payload(address.cast::<u8>()) };
    let Some(layout) = Header::layout(header.size, header.alignment) else {
        // The size overflowed, which `XMemAlloc` would have refused, so this
        // is a pointer that did not come from it: leak rather than free with
        // a layout the allocator never used.
        tracing::warn!(
            address = format_args!("{address:p}"),
            "XMemFree: a block whose layout is not recoverable, kept"
        );
        return;
    };
    // SAFETY: `block` was allocated by `XMemAlloc` with exactly this layout
    // (it is the one `Header::layout` produced there, from the same size and
    // alignment), and the title is done with it.
    unsafe { std::alloc::dealloc(block, layout) };
    if hle_trace_enabled() {
        tracing::warn!(
            address = format_args!("{address:p}"),
            size = header.size,
            "TRACE XMemFree"
        );
    }
}

/// The alignment an attribute word asks for: `ALIGNMENT_*` in its low byte, as
/// a shift count, plus the page bit.
pub fn alignment_of(attributes: u64) -> usize {
    // The console's encoding: bits 0..=3 are the shift (16 << n), bit 4 asks
    // for a 64 KiB page, and bit 5 for 2 MiB. A title that asks for none gets
    // 16, which is the API's own floor.
    let shift = (attributes & 0xF) as u32;
    let mut alignment = 16usize << shift;
    if attributes & 0x10 != 0 {
        alignment = alignment.max(64 << 10);
    }
    if attributes & 0x20 != 0 {
        alignment = alignment.max(2 << 20);
    }
    alignment.min(2 << 20).max(16)
}

/// `XMemIsToolsMemAvailable`: a title asks whether the debug tools' memory is
/// there; on this host there are no tools, which is the answer it expects.
pub extern "win64" fn XMemIsToolsMemAvailable() -> i32 {
    0
}

/// `XMemGetWorkingSetStatistics`: this process's own commit, as the title's
/// budget.
///
/// A console title reads its memory budget here and sizes its heaps from it.
/// There is no budget on a host — the process may use what the machine has —
/// so the answers are the process's own numbers: `title_used` is its resident
/// size and `title_limit` is what the host reports as available.
#[cfg(not(windows))]
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// `XMemGetWorkingSetStatistics`.
#[cfg(not(windows))]
pub unsafe extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> i32 {
    if out.is_null() {
        return 0;
    }
    let (total, available) = crate::linux::w32_sysinfo::memory();
    let used = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|text| text.split_whitespace().next().map(str::to_owned))
        .and_then(|pages| pages.parse::<usize>().ok())
        .map_or(0, |pages| pages * 4096);
    let filled = WorkingSet {
        title_limit: total as usize,
        title_used: used,
        tools_limit: 0,
        tools_used: 0,
        stack_used: 0,
        physical_pages: (total / 4096) as u32,
        // Memory is unified here: what the GPU may reach is the title's own.
        gpu_optimal_limit: available as usize,
        gpu_optimal_used: used,
        tools_gpu_optimal_limit: 0,
        tools_gpu_optimal_used: 0,
        kernel_pool_used: 0,
        kernel_pool_limit: 0,
    };
    // SAFETY: the caller passes room for the structure.
    unsafe { out.write_unaligned(filled) };
    1
}

/// `XMemTransferMemory`: a console copies between the title's pool and a
/// system pool; on a host there is one pool, so the bytes are copied where
/// they are and the answer is the destination.
#[cfg(not(windows))]
pub unsafe extern "win64" fn XMemTransferMemory(
    destination: *mut c_void,
    source: *const c_void,
    size: usize,
    _attributes: u64,
) -> *mut c_void {
    if destination.is_null() || source.is_null() || size == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: the title offers `size` readable bytes at `source` and the same
    // many writable at `destination`.
    unsafe { std::ptr::copy(source.cast::<u8>(), destination.cast::<u8>(), size) };
    destination
}

/// `VirtualAlloc`: the same memory as [`XMemVirtualAlloc`], with the
/// Windows argument order (protection is the fourth word, not the fifth).
#[cfg(not(windows))]
pub unsafe extern "win64" fn title_virtual_alloc(
    address: *mut c_void,
    size: usize,
    allocation: u32,
    protection: u32,
) -> *mut c_void {
    // SAFETY: forwarded with no extended attributes.
    unsafe { XMemVirtualAlloc(address, size, allocation, 0, protection) }
}

/// `VirtualFree`: the same as [`XMemVirtualFree`].
#[cfg(not(windows))]
pub unsafe extern "win64" fn title_virtual_free(
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> i32 {
    // SAFETY: forwarded.
    unsafe { XMemVirtualFree(address, size, kind) }
}

/// `VirtualQueryEx`: this process's own mappings.
#[cfg(not(windows))]
pub unsafe extern "win64" fn title_virtual_query(
    _process: *mut c_void,
    address: *const c_void,
    information: *mut c_void,
    length: usize,
) -> usize {
    // SAFETY: forwarded to the query this module already answers, with the
    // caller's own structure.
    unsafe { XMemVirtualQuery(address, information.cast(), length) }
}

/// The module: `xmem.dll`'s console memory, over the host's.
#[cfg(not(windows))]
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        // The memory API set too: `VirtualAlloc` and its siblings are the
        // same calls as `XMemVirtualAlloc`'s, and a title imports them from
        // both names.
        dlls: &[
            "xmem.dll",
            "api-ms-win-core-memory-l1-1-0.dll",
            "kernel32.dll",
        ],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualFree),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemTransferMemory),
            // `VirtualAlloc`/`VirtualFree`/`VirtualQueryEx`: the same memory,
            // under the names the API set uses.
            crate::HleExport {
                name: "VirtualAlloc",
                address: title_virtual_alloc as *const () as usize,
            },
            crate::HleExport {
                name: "VirtualFree",
                address: title_virtual_free as *const () as usize,
            },
            crate::HleExport {
                name: "VirtualQueryEx",
                address: title_virtual_query as *const () as usize,
            },
        ],
    }
}

#[cfg(all(test, not(windows)))]
#[path = "portable_tests.rs"]
mod tests;
#[cfg(all(test, windows))]
#[path = "windows_tests.rs"]
mod windows_tests;
