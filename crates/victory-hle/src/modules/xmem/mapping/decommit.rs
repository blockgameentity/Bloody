//! `MEM_DECOMMIT`, and a commit of pages inside a reservation this module mapped.
//!
//! The console's (and Windows') rules: a decommit takes back every page the range touches (4 KiB
//! pages; a view of physical pages in its 64 KiB pages), the reservation stays, and a page
//! committed again reads zero. Here a decommitted page stays mapped read-write (a reservation is
//! read-write so the GPU can import it, see `XMemVirtualAlloc`) and reads zero at once, so a
//! commit inside the reservation ([`commit_in_place`]) has nothing to clear:
//!
//! - **Physical pages shown there** (`XMemMapPhysicalPages`, a `MAP_SHARED` view of a memfd) are
//!   unmapped: fresh zero pages take the view's place and the books forget it. The pages belong to
//!   their `XMemAllocatePhysicalPages` until `XMemFreePhysicalPages` and keep their bytes (another
//!   alias and a physical-chunk import still show them), so the memfd is never punched here.
//! - **Pages an import pins** (a host-pointer import of the title range, `victory_gpu::remap`) are
//!   zeroed in place. `MADV_DONTNEED` or a new mapping would give the CPU fresh zero pages while
//!   the GPU kept the pinned old ones. They stay resident: pinned memory is not freed before the
//!   import is anyway.
//! - **Everything else** is replaced by fresh anonymous zero pages (`MAP_FIXED`, no commit
//!   charge): the memory goes back to the kernel whatever backed it (`MADV_DONTNEED` zeroes only a
//!   private mapping), then the GPU side is told (`memory_remapped`), which also retires an import
//!   made between the question and the swap.
//!
//! The title (`game_scarlett_master.exe` 1.0.2.1) never decommits: its 25 `VirtualFree` calls
//! pass `MEM_RELEASE` (0x8000) or `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` (0x8002), it does not
//! import `XMemVirtualFree`, and none of its DLLs imports either; it commits only with a null
//! address. `VICTORY_DECOMMIT=0` leaves decommitted pages as they were (`ca45c242` to here).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::{MAPPINGS, PAGE_NOACCESS, PAGE_READONLY, State, alias, host, readable};

/// The host page, the unit of a decommit outside physical views.
const HOST_PAGE: usize = 4096;

/// What one decommit did, in bytes.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    /// Views of physical pages unmapped.
    pub(crate) physical: usize,
    /// Pinned pages zeroed in place.
    pub(crate) zeroed: usize,
    /// Pages replaced by fresh zero pages (given back).
    pub(crate) dropped: usize,
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_DECOMMIT").is_some_and(|v| v == "0"))
}

/// `XMemVirtualFree(address, size, MEM_DECOMMIT)` / `VirtualFree`: the pages of
/// `[address, address + size)` (size 0: to the end of the allocation) inside the mapping that holds
/// `address` read zero from now on. An address this module did not map is left alone.
pub(crate) fn decommit(address: usize, size: usize) {
    if !enabled() {
        return;
    }
    let Some((start, end)) = span(address, size) else {
        return;
    };
    let pinned = |at: usize, len: usize| -> Vec<(usize, usize)> {
        victory_gpu::remap::pinned_for_decommit(at as u64, len as u64)
            .into_iter()
            .map(|(a, n)| (a as usize, n as usize))
            .collect()
    };
    note(&decommit_with(start, end, &pinned));
}

/// The host pages `[address, address + size)` touches, clipped to the mapping holding `address`.
fn span(address: usize, size: usize) -> Option<(usize, usize)> {
    let mappings = MAPPINGS.read();
    let (&base, mapping) = mappings.range(..=address).next_back()?;
    let limit = base + mapping.size;
    // A placeholder has no pages to take back (Windows refuses the decommit).
    if address >= limit || mapping.state == State::Placeholder {
        return None;
    }
    let start = address & !(HOST_PAGE - 1);
    let end = if size == 0 {
        limit
    } else {
        address.saturating_add(size).min(limit).next_multiple_of(HOST_PAGE).min(limit)
    };
    (end > start).then_some((start, end))
}

/// The decommit of page-aligned `[start, end)`, asking `pinned(at, len)` which parts of an
/// anonymous run an import holds (sorted `(address, len)` inside it).
pub(crate) fn decommit_with(
    start: usize,
    end: usize,
    pinned: &dyn Fn(usize, usize) -> Vec<(usize, usize)>,
) -> Tally {
    let mut tally = Tally::default();
    let shown = alias::shown_spans(start, end);
    for &(at, len) in &shown {
        host::map_zero(at, len);
        // After the swap: the books, the readable probe and the GPU side (imports retired).
        alias::forget(at, len);
        tally.physical += len;
    }
    for (at, len) in outside(start, end, &shown) {
        let run_end = at + len;
        let mut cursor = at;
        for (p, n) in pinned(at, len) {
            let (p, q) = (p.clamp(cursor, run_end), (p + n).clamp(cursor, run_end));
            if p > cursor {
                tally.dropped += give_back(cursor, p - cursor);
            }
            if q > p {
                if zero_in_place(p, q - p) {
                    tally.zeroed += q - p;
                } else {
                    tally.dropped += give_back(p, q - p);
                }
            }
            cursor = cursor.max(q);
        }
        if cursor < run_end {
            tally.dropped += give_back(cursor, run_end - cursor);
        }
    }
    tally
}

/// The parts of `[start, end)` none of the sorted `spans` covers.
fn outside(start: usize, end: usize, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut cursor = start;
    for &(at, len) in spans {
        if at > cursor {
            out.push((cursor, at.min(end) - cursor));
        }
        cursor = cursor.max(at + len);
        if cursor >= end {
            return out;
        }
    }
    if cursor < end {
        out.push((cursor, end - cursor));
    }
    out
}

/// Zeros pinned `[at, at + len)` where it is: false when a write there would fault (the title
/// protected it read-only or no-access), which the caller answers by giving the range back.
fn zero_in_place(at: usize, len: usize) -> bool {
    let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::XmemDecommit);
    // SAFETY: a range of a live mapping of ours. Populate-write only faults pages in for writing
    // (pinned ones are resident already) and fails where a write would fault.
    if unsafe { libc::madvise(at as *mut c_void, len, libc::MADV_POPULATE_WRITE) } != 0 {
        return false;
    }
    // SAFETY: `[at, at + len)` is mapped and writable (checked just above).
    unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
    victory_gpu::remap::memory_written(at as u64, len as u64);
    true
}

/// Fresh zero pages at `[at, at + len)` in place of whatever was there; answers `len`.
fn give_back(at: usize, len: usize) -> usize {
    if host::map_zero(at, len) {
        readable::backed(at, len);
    }
    victory_gpu::remap::memory_remapped(at as u64, len as u64);
    len
}

/// The first decommits and then every power of two, so a run says whether its title decommits.
fn note(tally: &Tally) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(
            calls = n,
            physical = tally.physical,
            zeroed_in_place = tally.zeroed,
            given_back = tally.dropped,
            "MEM_DECOMMIT: pages taken back"
        );
    }
}

/// `XMemVirtualAlloc(address, size, MEM_COMMIT)` with `address` inside a mapping of this module:
/// the reservation is already mapped, so the answer is the first page (as Windows rounds it) and
/// the protection asked for. Pages committed before keep their bytes; decommitted ones were zeroed
/// by [`decommit`]. `None` when the range is not wholly inside one mapping.
pub(crate) fn commit_in_place(address: usize, size: usize, protection: u32) -> Option<usize> {
    let start = address & !(HOST_PAGE - 1);
    let end = address.checked_add(size)?.checked_next_multiple_of(HOST_PAGE)?;
    let inside = MAPPINGS
        .read()
        .range(..=start)
        .next_back()
        .is_some_and(|(&base, mapping)| end <= base + mapping.size);
    if !inside {
        return None;
    }
    let bits = match protection {
        PAGE_NOACCESS => None,
        PAGE_READONLY => Some(libc::PROT_READ),
        _ => Some(libc::PROT_READ | libc::PROT_WRITE),
    };
    if let Some(bits) = bits {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::XmemDecommit);
        // SAFETY: page-aligned pages of a mapping this module made.
        if unsafe { libc::mprotect(start as *mut c_void, end - start, bits) } == 0 {
            readable::backed(start, end - start);
        }
    }
    Some(start)
}

#[cfg(test)]
#[path = "decommit_tests.rs"]
mod tests;
