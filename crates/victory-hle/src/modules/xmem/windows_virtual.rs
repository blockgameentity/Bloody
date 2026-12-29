//! The Windows half of `xmem.dll`'s virtual memory (the page books, the physical
//! page pool and `XMemAlloc` are the portable ones, with `host_windows.rs` under
//! them).
//!
//! A title on Windows calls the host's own `VirtualAlloc`/`VirtualFree`/`VirtualQuery`
//! (nothing replaces them here); what is the console's is `XMemVirtualAlloc`: its
//! console flags are cleaned for the host, its address range is honoured
//! (`MEM_ADDRESS_REQUIREMENTS`: from 4 GiB to 2^40 by default, 64 KiB aligned by the
//! host's own granularity) and a reservation of 64 KiB pages that nothing is
//! committed into becomes a *placeholder*, which is where `XMemMapPhysicalPages`
//! shows section views (`host_windows.rs`).
#![allow(non_snake_case)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use windows_sys::Win32::Foundation::{ERROR_COMMITMENT_LIMIT, HANDLE};
use windows_sys::Win32::System::Memory::{
    MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MemExtendedParameterAddressRequirements,
    PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use super::*;

const MIB: usize = 1 << 20;
/// `MEM_COALESCE_PLACEHOLDERS` (not in windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 1;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
#[allow(dead_code)]
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console adds GPU
/// access bits (0x800-0x40000); write-combining and uncached are dropped too.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for 32-bit memory;
/// else from 4 GiB up to 46 down to 40 bits from the field at bit 12, or 40 bits
/// without one: the console keeps title memory there, and the title's BVH builder
/// refuses a destination above it (decision 0001).
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// The placeholder reservations `XMemVirtualAlloc` made, by base: their size, so the
/// release of one can take its views back first.
static ARENAS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// `XMemVirtualAlloc`: the host's `VirtualAlloc2` with the console's flags.
pub unsafe extern "win64" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the parameter
    // points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
        victory_core::output::target_heap_missing(size as u64, 0);
        return at;
    }
    if kind & MEM_RESERVE_PLACEHOLDER != 0 && kind & MEM_REPLACE_PLACEHOLDER == 0 {
        ARENAS.lock().insert(at as usize, size);
    }
    // The classes of title memory (cached / write-combined / GPU) the alias counters use.
    victory_gpu::counters::memory::reserved(at as u64, size as u64, asked, flags);
    if hle_trace_enabled() {
        tracing::warn!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            protect = format_args!("{protect:#x}"),
            at = format_args!("{at:p}"),
            "TRACE XMemVirtualAlloc (windows build)"
        );
    }
    at
}

/// The title's own `VirtualFree`. The pieces of a placeholder reservation it releases
/// go first (its section views, and what the page books show there): the host will
/// not release a placeholder that still holds views, and the address may be other
/// memory's the moment it is free.
pub(super) unsafe extern "win64" fn title_virtual_free(
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> BOOL {
    victory_gpu::before_unmap();
    let at = address as usize;
    if kind & MEM_RELEASE != 0 && kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        let arena = ARENAS.lock().remove(&at);
        let len = arena.unwrap_or(size);
        if len != 0 {
            super::alias::forget(at, len);
            super::host::release(at, len);
        }
        if arena.is_some() {
            // One placeholder again, as a release needs it.
            // SAFETY: the whole of a reservation we made.
            unsafe { VirtualFree(address, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) };
        }
        victory_gpu::counters::memory::released(at as u64);
    }
    // SAFETY: the title's own arguments.
    unsafe { VirtualFree(address, size, kind) }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the same), then the
/// XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since all of it
// is GPU-reachable here (the title's BVH builder, the only caller, wants graphics
// memory); remember the flags of `XMemVirtualAlloc` regions if a title tells CPU-only
// memory apart.
/// `XMemVirtualQuery(process, address, out)`: the host's query plus the XMem flags.
pub unsafe extern "win64" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

/// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up from 2),
/// then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

/// The system allocator behind [`XMemAlloc`].
pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        // SAFETY: a fresh reservation of our own.
        return unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                GRAPHICS | ADDRESS_32BIT,
                PAGE_READWRITE,
            )
        };
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub unsafe extern "win64" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a whole
    // reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(user.sub(align), Layout::from_size_align_unchecked(size, align));
    }
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it gets;
/// otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        let mut message = format!(
            "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
        );
        if queried {
            use std::fmt::Write;
            let committed = info.CommitTotal * info.PageSize / MIB;
            let limit = info.CommitLimit * info.PageSize / MIB;
            let _ = writeln!(message, "System commit: {committed} MiB of {limit} MiB in use.");
        }
        message.push_str(
            "Close other applications or increase the Windows paging file size, then retry.\n",
        );
        victory_loader::log_crash(&message);
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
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

/// The title's budget and our process's commit as what it uses. No tools memory: a
/// retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is not split
// by bandwidth class; track allocations per class if a title budgets from that field.
pub unsafe extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: (gpu_optimal + standard).saturating_sub(TRANSFERRED.load(Ordering::Relaxed)),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other transfers
/// involve tools memory, which a retail console has none of.
pub extern "win64" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM && loop {
        let cur = TRANSFERRED.load(Ordering::Relaxed);
        let Some(next) = cur.checked_add(size).filter(|&t| t <= standard) else {
            break false;
        };
        if TRANSFERRED
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break true;
        }
    };
    moved.into()
}

/// The module: `xmem.dll`'s console memory, over the host's.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &[
            "xmem.dll",
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-memory-*",
        ],
        exports: vec![
            crate::HleExport {
                name: "VirtualFree",
                address: title_virtual_free as *const () as usize,
            },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}
