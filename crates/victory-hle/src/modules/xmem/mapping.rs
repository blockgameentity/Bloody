//! The console's virtual-memory calls: `XMemVirtualAlloc`, its free, and the
//! query a title asks about a range it mapped.
//!
//! These are the *arenas* -- `XMemVirtualAlloc`'s handful of calls, not the
//! per-object `XMemAlloc` in `portable.rs`. A title reserves a range and asks
//! `VirtualQuery` about it, so a range this module mapped must answer for
//! itself rather than fall through to "not mine", which would make a title
//! allocate twice.
#![allow(non_snake_case)]

use super::*;

#[cfg(target_os = "linux")]
mod anon_memfd;
#[cfg(target_os = "linux")]
pub(super) mod decommit;
#[cfg(target_os = "linux")]
mod placeholder;
mod range;

/// The allocation granularity: Windows places every reservation on a 64 KiB
/// boundary, and a title's own pool allocator (`+0x209e230`) takes its pages
/// as `address & !0xffff`: a base that is only 4 KiB aligned puts every page
/// header 4-60 KiB before the page it describes (a free-list node whose
/// "header" is zeros: the allocator fault at `+0x209e606`).
const GRANULARITY: usize = 64 << 10;

/// `mmap` of `size` bytes anywhere, on a [`GRANULARITY`] boundary: mapped
/// larger, then the head and tail the boundary leaves are given back.
unsafe fn mmap_aligned(size: usize, protection: libc::c_int, flags: libc::c_int) -> *mut c_void {
    let Some(total) = size.checked_add(GRANULARITY) else {
        return libc::MAP_FAILED;
    };
    // SAFETY: an anonymous mapping request, as the caller's own.
    let raw = unsafe { libc::mmap(std::ptr::null_mut(), total, protection, flags, -1, 0) };
    if raw == libc::MAP_FAILED {
        return raw;
    }
    let start = (raw as usize).next_multiple_of(GRANULARITY);
    let (head, tail) = (start - raw as usize, raw as usize + total - (start + size));
    // SAFETY: pieces of the mapping made above, which nothing has seen yet.
    unsafe {
        if head > 0 {
            libc::munmap(raw, head);
        }
        if tail > 0 {
            libc::munmap((start + size) as *mut c_void, tail);
        }
    }
    start as *mut c_void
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
    if !address.is_null() {
        victory_gpu::before_unmap();
    }
    if hle_trace_enabled() {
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
    // A zero-byte request is not a no-op on the console.
    //
    // `VirtualAlloc(NULL, 0, MEM_RESERVE, ...)` legitimately returns a base
    // -- a reservation is address *space*, and zero of it is still an
    // allocation with a base. The title's static initialisers do exactly
    // that and assert the result is non-null (`+0x1e1d01b`:
    // `test rax, rax; jnz; int3`), so refusing here is what killed the boot.
    //
    // A zero-byte *commit* is still refused: there is no page to make.
    if size == 0 {
        let reserves = allocation & MEM_RESERVE != 0;
        let commits = allocation == 0 || allocation & MEM_COMMIT != 0;
        if !reserves && commits {
            return std::ptr::null_mut();
        }
        // Follow the Windows spelling literally: a zero-size mapping of the
        // smallest page the protection allows. The base is real, addressable
        // and recorded, so a later query about it answers rather than
        // saying "not mine" (which would make the title allocate twice).
        return unsafe {
            XMemVirtualAlloc(
                address,
                if attributes & 0x20 != 0 {
                    2 << 20
                } else if attributes & 0x10 != 0 {
                    64 << 10
                } else {
                    4096
                },
                allocation,
                attributes,
                protection,
            )
        };
    }
    // A commit inside a reservation of ours (the pages are mapped already: a new mapping there
    // would fail `MAP_FIXED_NOREPLACE` and answer null).
    #[cfg(target_os = "linux")]
    if !address.is_null()
        && allocation & MEM_RESERVE == 0
        && !placeholder::is_placeholder(address as usize)
        && let Some(at) = decommit::commit_in_place(address as usize, size, protection)
    {
        return at as *mut c_void;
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
        unsafe {
            std::arch::asm!("mov {}, [rsp]", out(reg) caller, options(nostack, preserves_flags))
        };
        tracing::warn!(
            size,
            allocation,
            protection,
            attributes = format_args!("{attributes:#x}"),
            address = format_args!("{address:p}"),
            caller = format_args!("{caller:#x}"),
            "XMemVirtualAlloc refused an impossible size"
        );
        victory_core::output::target_heap_missing(size as u64, 0);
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
    // A reservation is mapped read-write too, not `PROT_NONE`. The title
    // places GPU-only resources straight into reserved ranges (24 GiB at
    // protection 0x801, attributes 0x3: render targets, buffers its
    // descriptors name) and never commits them from the CPU, as the console
    // lets it. As `PROT_NONE` those pages had nothing a Vulkan import could
    // pin: imports failed, the GPU read memory with nothing behind it, and
    // the queue hung (Xid 109). `MAP_NORESERVE` (set above) keeps an
    // untouched page free, and `XMemVirtualQuery` still answers from the
    // protection the title asked for. `VICTORY_RESERVE_NONE=1` restores the
    // old mapping for comparison.
    static RESERVE_NONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let reserve_rw = !commits
        && !*RESERVE_NONE.get_or_init(|| std::env::var_os("VICTORY_RESERVE_NONE").is_some());
    // A placeholder (`MEM_RESERVE_PLACEHOLDER`) is never accessible: `PROT_NONE` until a
    // replace maps over it (`mapping/placeholder.rs`).
    #[cfg(target_os = "linux")]
    let state = if placeholder::enabled() && allocation & placeholder::MEM_RESERVE_PLACEHOLDER != 0 {
        State::Placeholder
    } else {
        State::Plain
    };
    #[cfg(not(target_os = "linux"))]
    let state = State::Plain;
    let protection_bits = if state == State::Placeholder {
        libc::PROT_NONE
    } else if writable || reserve_rw {
        libc::PROT_READ | libc::PROT_WRITE
    } else if commits {
        libc::PROT_READ
    } else {
        libc::PROT_NONE
    };
    // A reservation in place of a placeholder is mapped over the placeholder's own pages: the
    // range is never unmapped, so no other mapping can take it meanwhile.
    #[cfg(target_os = "linux")]
    if !address.is_null()
        && allocation & placeholder::MEM_REPLACE_PLACEHOLDER != 0
        && placeholder::enabled()
    {
        let done = placeholder::replace(address as usize, size, protection_bits, flags);
        placeholder::note("replace", address as usize, size, &done);
        match done {
            placeholder::Replaced::Mapped => {
                hugepages(address, size, commits);
                return record(
                    address,
                    size,
                    protection,
                    attributes,
                    protection_bits == libc::PROT_NONE,
                    State::Replaced,
                );
            }
            placeholder::Replaced::Refused => return std::ptr::null_mut(),
            placeholder::Replaced::NotPlaceholder => {}
        }
    }
    #[cfg(target_os = "linux")]
    let want_anon_memfd = anon_memfd::enabled()
        && anon_memfd::eligible(
            address.is_null(),
            commits,
            protection_bits,
            state == State::Placeholder,
            size,
        );
    #[cfg(target_os = "linux")]
    let size = if want_anon_memfd {
        size.next_multiple_of(GRANULARITY)
    } else {
        size
    };
    // SAFETY: a mapping request with a null fd, which `MAP_ANONYMOUS` allows.
    // With no address asked for, the base lands on the 64 KiB granularity the
    // console guarantees (see [`GRANULARITY`]).
    let mut mapped = unsafe {
        if address.is_null() {
            // Inside the range the attributes allow (below 2^40 by default),
            // else anywhere.
            range::mmap_in_range(size, attributes, protection_bits, flags)
                .unwrap_or_else(|| mmap_aligned(size, protection_bits, flags))
        } else {
            libc::mmap(address, size, protection_bits, flags, -1, 0)
        }
    };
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
            mapped = unsafe { mmap_aligned(try_size, protection_bits, flags) };
            if mapped != libc::MAP_FAILED {
                tracing::warn!(
                    asked = size,
                    granted = try_size,
                    "XMemVirtualAlloc: reservation smaller than asked (address space)"
                );
                victory_core::output::target_heap_missing(size as u64, try_size as u64);
                return record(
                    mapped,
                    try_size,
                    protection,
                    attributes,
                    protection_bits == libc::PROT_NONE,
                    state,
                );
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
        victory_core::output::target_heap_missing(size as u64, 0);
        return std::ptr::null_mut();
    }
    #[cfg(target_os = "linux")]
    let backed_by_memfd = want_anon_memfd
        && unsafe { anon_memfd::attach(mapped, size, protection_bits, commits) };
    #[cfg(not(target_os = "linux"))]
    let backed_by_memfd = false;
    if !backed_by_memfd {
        hugepages(mapped, size, commits);
    }
    if !commits && size >= (1 << 30) {
        tracing::info!(
            at = format_args!("{mapped:p}"),
            size,
            protection = format_args!("{protection:#x}"),
            attributes = format_args!("{attributes:#x}"),
            reserve_rw,
            "XMemVirtualAlloc: a large reservation"
        );
    }
    record(
        mapped,
        size,
        protection,
        attributes,
        protection_bits == libc::PROT_NONE,
        state,
    )
}

/// O5: advise THP on >= 2 MiB committed anonymous mappings.
fn hugepages(mapped: *mut c_void, size: usize, commits: bool) {
    #[cfg(target_os = "linux")]
    {
        static HUGEPAGES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if commits
            && !victory_core::thp::refused()
            && size >= (2 << 20)
            && *HUGEPAGES
                .get_or_init(|| !std::env::var_os("VICTORY_HUGEPAGES").is_some_and(|v| v == "0"))
        {
            // SAFETY: advice on a mapping this module just made.
            unsafe {
                libc::madvise(mapped, size, libc::MADV_HUGEPAGE);
            }
        }
    }
    let _ = (mapped, size, commits);
}

/// Records a mapping this module made, so a query about it answers.
fn record(
    mapped: *mut c_void,
    size: usize,
    protection: u32,
    attributes: u64,
    host_none: bool,
    state: State,
) -> *mut c_void {
    #[cfg(target_os = "linux")]
    {
        super::readable::register();
        // A new arena has no holes of an earlier one at its address.
        super::readable::backed(mapped as usize, size);
        if host_none {
            super::readable::none(mapped as usize, size);
        }
    }
    let _ = host_none;
    victory_gpu::counters::memory::reserved(mapped as u64, size as u64, protection, attributes);
    maps_write()
        .insert(mapped as usize, Mapping { size, protection, state });
    // The *result* is what a crash needs: a title that dereferences a null
    // answers "why was it null" with the call that returned one. The request is
    // already traced above; the answer is not, and the answer is the field an
    // assert on a pointer is asserting about.
    if hle_trace_enabled() {
        tracing::warn!(
            result = format_args!("{mapped:p}"),
            size,
            protection = format_args!("{protection:#x}"),
            "TRACE XMemVirtualAlloc -> result"
        );
    }
    mapped
}

const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;

/// `XMemVirtualFree`: release or decommit a mapping this module made.
///
/// - `MEM_DECOMMIT` (`0x4000`, without `MEM_RELEASE`): the pages the range
///   touches read zero from now on and the reservation stays
///   ([`decommit::decommit`]: physical views unmapped, pinned pages zeroed in
///   place, the rest given back), then a rate-limited host heap trim.
/// - `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` (`0x8002`): splits a placeholder, or turns a
///   replaced reservation back into one; `MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS` (`0x8001`)
///   merges placeholders ([`placeholder`]: the range stays mapped `PROT_NONE` throughout).
/// - `MEM_RELEASE` (`0x8000`) or unspecified: unmaps the reservation (a placeholder too).
pub unsafe extern "win64" fn XMemVirtualFree(
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    if address.is_null() {
        return 1;
    }
    victory_gpu::before_unmap();
    let addr = address as usize;
    if (free_type & MEM_DECOMMIT) != 0 && (free_type & MEM_RELEASE) == 0 {
        // `ca45c242` made this a no-op, blaming `MADV_DONTNEED` for crashes at
        // `+0x55ae14c` (seen before the decommit existed, `fix-deep-3`) and
        // `+0x4e53887`, `+0x500a15c`; the title never passes `MEM_DECOMMIT`
        // (see `decommit`), so they were not this.
        #[cfg(target_os = "linux")]
        {
            decommit::decommit(addr, size);
            victory_core::arena::trim_soon();
        }
        let _ = size;
        return 1;
    }
    #[cfg(target_os = "linux")]
    if free_type & MEM_RELEASE != 0
        && free_type & (placeholder::MEM_PRESERVE_PLACEHOLDER | placeholder::MEM_COALESCE_PLACEHOLDERS) != 0
        && placeholder::enabled()
    {
        let (what, freed) = if free_type & placeholder::MEM_PRESERVE_PLACEHOLDER != 0 {
            ("preserve", placeholder::preserve(addr, size))
        } else {
            ("coalesce", placeholder::coalesce(addr, size))
        };
        placeholder::note(what, addr, size, &freed);
        return match freed {
            placeholder::Freed::Done | placeholder::Freed::NotMine => 1,
            placeholder::Freed::Refused(why) => {
                tracing::warn!(
                    at = format_args!("{addr:#x}"),
                    size,
                    free_type = format_args!("{free_type:#x}"),
                    why,
                    "VirtualFree refused (placeholder)"
                );
                0
            }
        };
    }
    let removed = maps_write().remove(&addr);
    #[cfg(target_os = "linux")]
    if let Some(mapping) = &removed {
        super::readable::backed(addr, mapping.size);
        anon_memfd::on_release(addr, mapping.size);
    }
    victory_gpu::counters::memory::released(address as u64);
    match removed {
        Some(mapping) => {
            // SAFETY: this module mapped this range with this length.
            unsafe { libc::munmap(address, mapping.size) };
            #[cfg(target_os = "linux")]
            victory_core::arena::trim_soon();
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
    /// The base of the region this address is in.
    pub base_address: *mut c_void,
    /// The base of the allocation the region belongs to.
    pub allocation_base: *mut c_void,
    /// The allocation's protection.
    pub allocation_protect: u32,
    /// The partition, always zero here.
    pub partition_id: u16,
    /// Padding to the structure's natural layout.
    pub _pad: u16,
    /// How many bytes from `base_address` share this state and protection.
    pub region_size: usize,
    /// `MEM_COMMIT` or zero.
    pub state: u32,
    /// The region's protection.
    pub protect: u32,
    /// The page kind, always zero here.
    pub kind: u32,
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
    let mappings = MAPPINGS.read();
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
                    // A placeholder is reserved address space, nothing more.
                    state: if mapping.state == State::Placeholder { MEM_RESERVE } else { MEM_COMMIT },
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
