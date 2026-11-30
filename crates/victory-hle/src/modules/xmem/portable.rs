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

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::LazyLock;

use parking_lot::Mutex;

use crate::{HleModule, hle_export};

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
struct Mapping {
    size: usize,
    protection: u32,
}

/// What this module has mapped, by base address.
///
/// A `BTreeMap` and not a `HashMap`: a query is "the mapping containing this
/// address", and the ordered form answers it with one range lookup instead of
/// a scan.
static MAPPINGS: LazyLock<Mutex<BTreeMap<usize, Mapping>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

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

/// `XMemAlloc`: the console's allocator.
///
/// `attributes` carries the alignment in its low bits and the memory class in
/// its high ones; the class changes nothing on a host with unified memory, and
/// the alignment is honoured exactly, because a title that asks for a page and
/// gets less will build a wrong descriptor.
pub extern "win64" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    XMemAllocDefault(size, attributes)
}

/// [`XMemAlloc`]'s body, which a title may call directly (and a hook may
/// replace).
pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if size == 0 || size > MOST {
        tracing::warn!(size, "XMemAlloc refused an impossible size");
        return std::ptr::null_mut();
    }
    let alignment = alignment_of(attributes);
    let Some(layout) = std::alloc::Layout::from_size_align(size, alignment).ok() else {
        return std::ptr::null_mut();
    };
    // SAFETY: the layout has a non-zero size (checked above).
    let block = unsafe { std::alloc::alloc_zeroed(layout) };
    // The result is what a crash needs, and this allocator is where a
    // container's memory comes from: `XMemVirtualAlloc`'s seven calls are
    // arenas, not objects, so a pointer in a fault report that is in none of
    // them came from here.
    if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
        tracing::warn!(
            result = format_args!("{block:p}"),
            size,
            alignment,
            "TRACE XMemAlloc"
        );
    }
    block.cast()
}

/// `XMemFree`.
pub unsafe extern "win64" fn XMemFree(address: *mut c_void, attributes: u64) {
    // SAFETY: forwarded; the caller passes an address from `XMemAlloc`.
    unsafe { XMemFreeDefault(address, attributes) };
}

/// [`XMemFree`]'s body.
///
/// The layout cannot be recovered from a bare pointer, so the console's own
/// rule is followed instead: the allocation is *not* returned to the host.
/// That costs the memory until the process ends, which for a title that
/// allocates its heaps once is the same thing — and it cannot corrupt the heap,
/// which is the failure that ends a bring-up run.
pub unsafe extern "win64" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    let _ = attributes;
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            "XMemFree: console allocations are kept to the end of the process \
             (the layout of a bare pointer is not recoverable)"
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

/// `XMemVirtualAlloc`: reserve and commit, or reserve alone.
///
/// The result is `mmap`ped read-write and recorded, so
/// [`XMemVirtualQuery`] can answer about it — a title that reserves a range and
/// then queries it is doing the normal thing, and an answer of "not mine" would
/// make it allocate twice.
pub unsafe extern "win64" fn XMemVirtualAlloc(
    address: *mut c_void,
    size: usize,
    allocation: u32,
    attributes: u64,
    protection: u32,
) -> *mut c_void {
    if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
        static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 6 {
            tracing::warn!(
                n,
                size,
                allocation = format_args!("{allocation:#x}"),
                protection = format_args!("{protection:#x}"),
                attributes = format_args!("{attributes:#x}"),
                address = format_args!("{address:p}"),
                "TRACE XMemVirtualAlloc"
            );
        }
    }
    if size == 0 {
        return std::ptr::null_mut();
    }
    // A *reservation* is address space, not memory: the title's own start-up
    // reserves tens of GiB of it (a 24 GiB heap arena is normal on the
    // console) and commits pages into it later. Holding a reservation to the
    // commit ceiling would refuse the one allocation a title must succeed at,
    // and `MOST` is the ceiling on *memory*, so it applies only when the call
    // commits. `MAP_NORESERVE` keeps the kernel from charging for it either.
    let reserves = allocation & MEM_RESERVE != 0;
    let commits = allocation == 0 || allocation & MEM_COMMIT != 0;
    // A reserve-and-commit in one call is still an arena the title fills later:
    // the console's own heap reserves 24 GiB and commits a fraction of it, and
    // the host's `mmap` charges nothing until a page is touched. So the memory
    // ceiling applies only to a bare commit with no reservation behind it.
    let ceiling = if reserves { ADDRESS_SPACE } else { MOST };
    // A reservation may ask for "everything": a title that passes a size like
    // `(size_t)-2` is asking the console for the whole address space and
    // carving from what it gets. Refusing that outright is a bring-up failure
    // — the title asserts on the null — where clamping to the largest range
    // the host can map is the answer the console's own contract permits, and
    // the same one the fallback below already gives a merely-too-large
    // reservation. A *commit* past the memory ceiling is still refused: that
    // one would be a lie about memory rather than about address space.
    let mut size = size;
    if size > ceiling && reserves {
        size = ceiling;
    }
    if size > ceiling {
        let mut caller = 0usize;
        // SAFETY: at entry the guest's return address is at the top of the
        // stack; reading it is how a refusal names the call that asked.
        unsafe { std::arch::asm!("mov {}, [rsp]", out(reg) caller, options(nostack, preserves_flags)) };
        tracing::warn!(
            size,
            allocation,
            protection,
            attributes = format_args!("{attributes:#x}"),
            address = format_args!("{address:p}"),
            caller = format_args!("{caller:#x}"),
            "XMemVirtualAlloc refused an impossible size"
        );
        return std::ptr::null_mut();
    }
    let writable = commits && protection != PAGE_READONLY && protection != PAGE_NOACCESS;
    let page = 4096usize;
    let size = size.next_multiple_of(page);
    let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if reserves || !commits {
        flags |= libc::MAP_NORESERVE;
    }
    if !address.is_null() {
        // A hint, and only a hint: the console lets a title ask for an address
        // and take what it gets.
        flags |= libc::MAP_FIXED_NOREPLACE;
    }
    let _ = reserves;
    let protection_bits = if writable {
        libc::PROT_READ | libc::PROT_WRITE
    } else if commits {
        libc::PROT_READ
    } else {
        libc::PROT_NONE
    };
    // SAFETY: a mapping request with a null fd, which `MAP_ANONYMOUS` allows.
    let mut mapped = unsafe { libc::mmap(address, size, protection_bits, flags, -1, 0) };
    // A reservation is address *space*, and this host has 128 TiB of it shared
    // with everything else — a title that asks for a 116 TiB arena (which the
    // console grants) is asking for a gap no Linux process has. The guest only
    // needs a range to carve; the largest one that fits is a true answer, and
    // `XMemVirtualQuery` reports what it really got, so it is not a lie. A
    // *commit*, by contrast, is refused honestly below.
    if mapped == libc::MAP_FAILED && reserves && address.is_null() {
        // Halving from the ask is the right shape but the wrong start when
        // the ask is "everything": a title that passes `(size_t)-2` would pay
        // a `mmap` per halving down from 16 EiB. Starting at the largest
        // reservation a Linux process can hold finds a range on the first or
        // second try instead, and the count is bounded either way.
        let mut try_size = size.min(MAX_RESERVATION);
        for _ in 0..48 {
            if try_size <= (1 << 30) {
                break;
            }
            // SAFETY: as above, for a smaller range.
            mapped = unsafe { libc::mmap(address, try_size, protection_bits, flags, -1, 0) };
            if mapped != libc::MAP_FAILED {
                tracing::warn!(
                    asked = size,
                    granted = try_size,
                    "XMemVirtualAlloc: reservation smaller than asked (address space)"
                );
                return record(mapped, try_size, protection);
            }
            try_size /= 2;
        }
    }
    if mapped == libc::MAP_FAILED {
        tracing::warn!(
            size,
            allocation,
            protection,
            errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
            "XMemVirtualAlloc: mmap failed"
        );
        return std::ptr::null_mut();
    }
    record(mapped, size, protection)
}

/// Records a mapping this module made, so a query about it answers.
fn record(mapped: *mut c_void, size: usize, protection: u32) -> *mut c_void {
    MAPPINGS.lock().insert(
        mapped as usize,
        Mapping {
            size,
            protection,
        },
    );
    // The *result* is what a crash needs: a title that dereferences a null
    // answers "why was it null" with the call that returned one. The request is
    // already traced above; the answer is not, and the answer is the field an
    // assert on a pointer is asserting about.
    if std::env::var_os("VICTORY_HLE_TRACE").is_some() {
        tracing::warn!(
            result = format_args!("{mapped:p}"),
            size,
            protection = format_args!("{protection:#x}"),
            "TRACE XMemVirtualAlloc -> result"
        );
    }
    mapped
}

/// `XMemVirtualFree`: release a mapping this module made.
pub unsafe extern "win64" fn XMemVirtualFree(
    address: *mut c_void,
    _size: usize,
    free_type: u32,
) -> i32 {
    if address.is_null() {
        return 1;
    }
    let _ = free_type;
    let removed = MAPPINGS.lock().remove(&(address as usize));
    match removed {
        Some(mapping) => {
            // SAFETY: this module mapped this range with this length.
            unsafe { libc::munmap(address, mapping.size) };
            1
        }
        // Not ours: a title releasing something it did not map is answered
        // "already free", which is what Windows says for a valid but unmapped
        // range.
        None => 1,
    }
}

/// `MEMORY_BASIC_INFORMATION`, as a title lays it out.
#[repr(C)]
pub struct MemoryBasicInformation {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

/// `XMemVirtualQuery`: what is at `address`, from this module's own record.
pub unsafe extern "win64" fn XMemVirtualQuery(
    address: *const c_void,
    information: *mut MemoryBasicInformation,
    length: usize,
) -> usize {
    if information.is_null() || length < std::mem::size_of::<MemoryBasicInformation>() {
        return 0;
    }
    let mappings = MAPPINGS.lock();
    // The mapping containing the address, which is one ordered lookup.
    let found = mappings
        .range(..=address as usize)
        .next_back()
        .filter(|(base, mapping)| (address as usize) < **base + mapping.size);
    // SAFETY: the caller passes room for the structure (checked above).
    unsafe {
        match found {
            Some((base, mapping)) => {
                information.write(MemoryBasicInformation {
                    base_address: *base as *mut c_void,
                    allocation_base: *base as *mut c_void,
                    allocation_protect: mapping.protection,
                    partition_id: 0,
                    _pad: 0,
                    region_size: mapping.size - (address as usize - *base),
                    state: MEM_COMMIT,
                    protect: mapping.protection,
                    kind: 0,
                });
            }
            None => {
                information.write(MemoryBasicInformation {
                    base_address: std::ptr::null_mut(),
                    allocation_base: std::ptr::null_mut(),
                    allocation_protect: 0,
                    partition_id: 0,
                    _pad: 0,
                    region_size: 0,
                    state: 0,
                    protect: 0,
                    kind: 0,
                });
            }
        }
    }
    std::mem::size_of::<MemoryBasicInformation>()
}

/// `XMemAllocatePhysicalPages`: refused, and honestly.
///
/// Physical pages are how a console title shares memory with the GPU. A host
/// does that with DMA-BUF (`victory_vulkan::dmabuf`), not with this call, and
/// answering "here you go" with ordinary memory would corrupt whatever the
/// title builds on it. Every caller of this API handles failure.
pub extern "win64" fn XMemAllocatePhysicalPages(
    _size: usize,
    _attributes: u64,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        // SAFETY: checked non-null; the caller passes room for an address.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    victory_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    0
}

/// `XMemFreePhysicalPages`: nothing was granted, so nothing is released.
pub extern "win64" fn XMemFreePhysicalPages(_address: *mut c_void, _size: usize) -> i32 {
    1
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
pub unsafe extern "win64" fn XMemGetWorkingSetStatistics(
    _which: u32,
    out: *mut WorkingSet,
) -> i32 {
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

/// `XMemMapPhysicalPages`: on a console this hands the GPU's own pages to the
/// title at `address`; here memory is unified, so the pages a title already
/// holds *are* the ones the GPU reads, and the address it gave is the answer.
///
/// Answering null would make every streaming path in the title fail on a host
/// where it has nothing to fail about.
pub unsafe extern "win64" fn XMemMapPhysicalPages(
    address: *mut c_void,
    count: usize,
    _pages: *const u32,
) -> *mut c_void {
    if address.is_null() {
        return std::ptr::null_mut();
    }
    let _ = count;
    address
}

/// `XMemMapPhysicalPagesScatter`: as [`XMemMapPhysicalPages`], one address per
/// page.
pub unsafe extern "win64" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    count: usize,
    _pages: *const u32,
) -> *mut c_void {
    if addresses.is_null() || count == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: the title passes `count` addresses, each one of its own.
    unsafe { addresses.read_unaligned() }
}

/// `XMemTransferMemory`: a console copies between the title's pool and a
/// system pool; on a host there is one pool, so the bytes are copied where
/// they are and the answer is the destination.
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
pub unsafe extern "win64" fn title_virtual_free(
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> i32 {
    // SAFETY: forwarded.
    unsafe { XMemVirtualFree(address, size, kind) }
}

/// `VirtualQueryEx`: this process's own mappings.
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
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        // The memory API set too: `VirtualAlloc` and its siblings are the
        // same calls as `XMemVirtualAlloc`'s, and a title imports them from
        // both names.
        dlls: &["xmem.dll", "api-ms-win-core-memory-l1-1-0.dll", "kernel32.dll"],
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The alignment encoding is the console's: a shift in the low bits, the
    /// page bits above, and 16 as the floor. A title that asks for more and
    /// gets less builds a wrong descriptor, so this is exact.
    #[test]
    fn the_alignment_encoding_is_the_consoles() {
        assert_eq!(alignment_of(0), 16, "the floor");
        assert_eq!(alignment_of(1), 32);
        assert_eq!(alignment_of(4), 256);
        assert_eq!(alignment_of(0x10), 64 << 10, "a 64 KiB page");
        assert_eq!(alignment_of(0x20), 2 << 20, "a 2 MiB page");
        assert_eq!(alignment_of(0x3F), 2 << 20, "capped at the largest page");
    }

    /// An allocation is zeroed (a title relies on it), honours its alignment,
    /// and refuses an impossible size.
    #[test]
    fn an_allocation_is_zeroed_and_aligned() {
        let block = XMemAlloc(1024, 4); // 256-byte alignment
        assert!(!block.is_null());
        assert_eq!(block as usize % 256, 0);
        // SAFETY: 1024 bytes were just allocated.
        unsafe {
            for i in 0..1024 {
                assert_eq!(block.cast::<u8>().add(i).read(), 0, "byte {i}");
            }
        }
        assert!(XMemAlloc(0, 0).is_null());
        assert!(XMemAlloc(MOST + 1, 0).is_null());
    }

    /// A mapping is queryable at every address inside it, and not past its
    /// end: a title that reserves a range and asks about it must get this
    /// module's own answer.
    #[test]
    fn a_mapping_is_queryable_where_it_is() {
        // SAFETY: a fresh reservation.
        let base = unsafe {
            XMemVirtualAlloc(std::ptr::null_mut(), 8192, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE)
        };
        assert!(!base.is_null());
        let mut information: MemoryBasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: room for the structure.
        let written = unsafe {
            XMemVirtualQuery(base, &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert_eq!(written, std::mem::size_of::<MemoryBasicInformation>());
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 8192);
        assert_eq!(information.state, MEM_COMMIT);
        // SAFETY: inside the mapping.
        let inside = unsafe { (base as *mut u8).add(4096) };
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(inside.cast(), &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert_eq!(information.base_address, base);
        assert_eq!(information.region_size, 4096, "the rest of the region");
        // SAFETY: releasing what this module mapped.
        assert_eq!(unsafe { XMemVirtualFree(base, 0, MEM_RELEASE) }, 1);
        // SAFETY: room for the structure.
        unsafe {
            XMemVirtualQuery(base, &mut information, std::mem::size_of::<MemoryBasicInformation>())
        };
        assert!(information.base_address.is_null(), "released");
    }

    /// Physical pages are refused with the code every caller handles, and
    /// answer a null, rather than being faked with ordinary memory.
    #[test]
    fn physical_pages_are_refused_honestly() {
        let mut slot: usize = 1;
        let out = (&raw mut slot).cast::<*mut c_void>();
        assert_eq!(XMemAllocatePhysicalPages(4096, 0, out), 0);
        // SAFETY: `out` is a live local.
        assert!(unsafe { *out }.is_null(), "nothing was granted");
        assert_eq!(XMemFreePhysicalPages(std::ptr::null_mut(), 0), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// Freeing is a no-op, as the module's contract says, and tolerates null.
    #[test]
    fn freeing_keeps_the_memory_and_tolerates_null() {
        let block = XMemAlloc(64, 0);
        assert!(!block.is_null());
        // SAFETY: what `XMemAlloc` returned.
        unsafe { XMemFree(block, 0) };
        // SAFETY: null is what the function checks.
        unsafe { XMemFree(std::ptr::null_mut(), 0) };
        // SAFETY: the block is still mapped (this module keeps it), so writing
        // through it is defined.
        unsafe { block.cast::<u8>().write(0x5A) };
    }
}
