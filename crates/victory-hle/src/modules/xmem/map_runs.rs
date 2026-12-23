//! One run of the title's physical-page maps, decided once and counted
//! (`docs/status/xmem-map-calls-2026-12-20.md`).
//!
//! `XMemMapPhysicalPages*` is about 1,900 calls a second in the loaded world (w216: 226,170
//! `map_shared` + 31,349 `map_zero` mmaps in 120 s, 1.9 pages each), and each `mmap(MAP_FIXED)` takes
//! the process' address-space lock for writing, which queues every page fault and `process_vm_readv`
//! of the other threads behind it. Per run of pages (consecutive addresses, consecutive pages of one
//! backing) this module answers:
//!
//! * **[`show`]**: the range already shows exactly these pages, read-write and shared (the kernel's
//!   answer, `vma_probe`): nothing to map, nothing for the books or the GPU side to hear
//!   (`VICTORY_XMEM_MAP_NOOP=0` = map as before). A range a VRAM pool, tile or shadow owns is mapped
//!   as before, so their bookkeeping hears every remap.
//! * **[`zero`]**: fresh zero pages. When the range is private anonymous read-write memory already,
//!   `MADV_DONTNEED` does the same under the read side of the lock (`VICTORY_XMEM_ZERO_MADVISE=0` = a
//!   new mapping as before).
//! * **[`scatter_order`]** (`VICTORY_XMEM_MAP_SORT=0` = list order): a scatter list whose addresses
//!   are distinct but not ascending is run in address order, so pages that continue each other are one
//!   run however the title listed them. Distinct addresses make the maps independent: the result is
//!   the same.
//!
//! `VICTORY_XMEM_MAP_CLASSES=0` leaves the classification counters (`xmem.map.*`) out.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::pages::{PAGE, PageSlice};
use super::alias::{self, Relation};
use super::host;

/// What [`show`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Applied {
    /// The range showed these pages already: no map, nothing to record.
    Noop,
    Mapped,
    Failed,
}

fn switch(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| !std::env::var(name).is_ok_and(|v| v.trim() == "0"))
}

fn noop_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_XMEM_MAP_NOOP")
}

fn madvise_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_XMEM_ZERO_MADVISE")
}

fn sort_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_XMEM_MAP_SORT")
}

fn classes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("VICTORY_XMEM_MAP_CLASSES").is_ok_and(|v| v.trim() == "0");
        if on {
            victory_gpu::counters::register_provider(fields);
        }
        on
    })
}

/// Calls and pages of one class.
struct Pair {
    calls: AtomicU64,
    pages: AtomicU64,
}

impl Pair {
    const fn new() -> Self {
        Pair { calls: AtomicU64::new(0), pages: AtomicU64::new(0) }
    }
    fn add(&self, pages: usize) {
        self.calls.fetch_add(1, Relaxed);
        self.pages.fetch_add(pages as u64, Relaxed);
    }
}

macro_rules! classes {
    ($($id:ident),* $(,)?) => {
        struct Classes { $($id: Pair,)* }
        static C: Classes = Classes { $($id: Pair::new(),)* };
        fn fields(out: &mut Vec<(String, u64)>) {
            $(
                out.push((format!("xmem.map.{}.calls", stringify!($id)), C.$id.calls.load(Relaxed)));
                out.push((format!("xmem.map.{}.pages", stringify!($id)), C.$id.pages.load(Relaxed)));
            )*
        }
    };
}

classes! {
    // Runs shown (one run = one `mmap` before this module), by what the range showed.
    shared_over_same,
    shared_over_other,
    shared_over_nothing,
    // A same-pages run that was skipped, and one that was not (and why).
    noop_skipped,
    noop_owned,
    noop_kernel_differs,
    noop_unknown,
    // A run that continues the previous run of the same thread (address and backing page).
    adjacent_prev,
    // Zero runs: what the books showed, and how each was done.
    zero_over_shown,
    zero_over_unshown,
    zero_in_place,
    zero_mapped_after_probe,
    // Pages unmapped (zero) after being mapped by `show`, by age.
    unmap_lt_10ms,
    unmap_lt_100ms,
    unmap_lt_1s,
    unmap_older,
    unmap_not_seen,
    // `CopyPageMappings`: ranges listed (calls) and their pages; entries that joined their neighbour.
    alias_listed,
    alias_joined,
    // Scatter calls: runs as listed against runs after sorting by address.
    scatter_listed_runs,
    scatter_sorted_runs,
    scatter_sorted_used,
}

thread_local! {
    /// The end of this thread's last run: `(address, backing, next page index)`.
    static LAST: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

const STAMPS: usize = 1 << 16;
/// Direct-mapped `(page address >> 16) << 32 | ms` of the pages `show` mapped, for the lifetime classes.
static STAMP: [AtomicU64; STAMPS] = [const { AtomicU64::new(0) }; STAMPS];
/// Pages of one run stamped or looked up, at most (a 100k-page map is one sample of its start).
const STAMP_CAP: usize = 256;

fn now_ms() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32
}

fn stamp_pages(addr: usize, pages: usize) {
    let ms = now_ms() as u64;
    for k in 0..pages.min(STAMP_CAP) {
        let p = ((addr >> 16) + k) as u64;
        STAMP[p as usize % STAMPS].store(p << 32 | ms, Relaxed);
    }
}

fn unstamp_pages(addr: usize, pages: usize) {
    let ms = now_ms();
    for k in 0..pages.min(STAMP_CAP) {
        let p = ((addr >> 16) + k) as u64;
        let slot = &STAMP[p as usize % STAMPS];
        let v = slot.load(Relaxed);
        if v >> 32 != p {
            C.unmap_not_seen.add(1);
            continue;
        }
        slot.store(0, Relaxed);
        match ms.wrapping_sub(v as u32) {
            0..10 => C.unmap_lt_10ms.add(1),
            10..100 => C.unmap_lt_100ms.add(1),
            100..1000 => C.unmap_lt_1s.add(1),
            _ => C.unmap_older.add(1),
        }
    }
}

/// Shows `run` pages from `first` at `addr`: maps them, unless the range shows exactly these pages
/// already. The caller records the run (books, GPU side) unless the answer is [`Applied::Noop`].
pub(super) fn show(addr: usize, first: &PageSlice, run: usize) -> Applied {
    let len = run * PAGE;
    let want_rel = noop_on() || classes_on();
    let rel = want_rel.then(|| alias::relation(addr, first, run));
    if classes_on() {
        match rel {
            Some(Relation::Same) => C.shared_over_same.add(run),
            Some(Relation::Other) => C.shared_over_other.add(run),
            _ => C.shared_over_nothing.add(run),
        }
        let key = Arc::as_ptr(&first.backing) as usize;
        let continues = LAST.with(|l| l.get() == (addr, key, first.index));
        if continues {
            C.adjacent_prev.add(run);
        }
        LAST.with(|l| l.set((addr + len, key, first.index + run)));
    }
    if noop_on() && rel == Some(Relation::Same) {
        if victory_gpu::remap::must_write_through_backing(addr as u64, len as u64) {
            if classes_on() {
                C.noop_owned.add(run);
            }
        } else {
            match host::kernel_shows(addr, len, &first.backing, first.index * PAGE) {
                Some(true) => {
                    if classes_on() {
                        C.noop_skipped.add(run);
                    }
                    return Applied::Noop;
                }
                Some(false) if classes_on() => C.noop_kernel_differs.add(run),
                None if classes_on() => C.noop_unknown.add(run),
                _ => {}
            }
        }
    }
    if classes_on() {
        stamp_pages(addr, run);
    }
    if host::map_shared(addr, len, &first.backing, first.index * PAGE) { Applied::Mapped } else { Applied::Failed }
}

/// Fresh zero pages at `[addr, addr + len)`. `was_shown`: the books showed physical pages there
/// before this call (`None`: ask now, the books are not updated yet).
pub(super) fn zero(addr: usize, len: usize, was_shown: Option<bool>) -> bool {
    let pages = len / PAGE;
    let shown = (classes_on() || madvise_on())
        && was_shown.unwrap_or_else(|| alias::shows_any(addr, len));
    if classes_on() {
        if shown {
            C.zero_over_shown.add(pages);
        } else {
            C.zero_over_unshown.add(pages);
        }
        unstamp_pages(addr, pages);
    }
    if madvise_on() && !shown && host::zero_in_place(addr, len) {
        if classes_on() {
            C.zero_in_place.add(pages);
        }
        return true;
    }
    if classes_on() {
        C.zero_mapped_after_probe.add(pages);
    }
    host::map_zero(addr, len)
}

/// Counts a `CopyPageMappings` list and how many of its entries joined another.
pub(super) fn note_alias(listed: &[(u64, u64, u64)], joined: usize) {
    if !classes_on() {
        return;
    }
    let pages = listed.iter().map(|r| r.2 as usize / PAGE).sum::<usize>();
    C.alias_listed.calls.fetch_add(listed.len() as u64, Relaxed);
    C.alias_listed.pages.fetch_add(pages as u64, Relaxed);
    C.alias_joined.calls.fetch_add((listed.len() - joined) as u64, Relaxed);
}

/// One run of a scatter list, over `order` positions `pos..pos + len` (list positions when no order).
pub(super) struct ScatterRun {
    pub(super) pos: usize,
    pub(super) len: usize,
    /// Pages of one backing (else `len` zero entries).
    pub(super) shared: bool,
}

/// The list positions of the non-null addresses in ascending order, when that differs from list
/// order and is safe: no address twice (the maps of distinct pages commute). `None` = list order.
pub(super) fn scatter_order(addrs: &[*mut c_void]) -> Option<Vec<usize>> {
    if !sort_on() || addrs.len() < 2 {
        return None;
    }
    let mut last = 0usize;
    let ascending = addrs.iter().all(|&a| {
        let a = a as usize;
        a == 0 || {
            let ok = a > last;
            last = a;
            ok
        }
    });
    if ascending {
        return None;
    }
    let mut order: Vec<usize> = (0..addrs.len()).filter(|&i| !addrs[i].is_null()).collect();
    order.sort_unstable_by_key(|&i| addrs[i] as usize);
    if order.windows(2).any(|w| addrs[w[0]] == addrs[w[1]]) {
        return None;
    }
    Some(order)
}

/// The runs of a scatter list: consecutive addresses with consecutive pages of one backing, or
/// consecutive addresses with no page. Null addresses are skipped.
pub(super) fn scatter_runs(addrs: &[*mut c_void], slices: &[Option<PageSlice>], order: Option<&[usize]>) -> Vec<ScatterRun> {
    let at = |pos: usize| order.map_or(pos, |o| o[pos]);
    let n = order.map_or(addrs.len(), <[usize]>::len);
    let mut runs = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        let i = at(pos);
        let base = addrs[i] as usize;
        if base == 0 {
            pos += 1;
            continue;
        }
        let first = slices[i].as_ref();
        let mut len = 1usize;
        while pos + len < n {
            let j = at(pos + len);
            if addrs[j] as usize != base + len * PAGE {
                break;
            }
            let continues = match (first, slices[j].as_ref()) {
                (Some(f), Some(next)) => Arc::ptr_eq(&f.backing, &next.backing) && next.index == f.index + len,
                (None, None) => true,
                _ => false,
            };
            if !continues {
                break;
            }
            len += 1;
        }
        runs.push(ScatterRun { pos, len, shared: first.is_some() });
        pos += len;
    }
    runs
}

/// Counts the scatter call's runs as listed and as sorted (what the sort is worth), when asked.
pub(super) fn note_scatter(addrs: &[*mut c_void], slices: &[Option<PageSlice>], used: Option<&[usize]>, runs: &[ScatterRun]) {
    if !classes_on() || addrs.len() < 2 {
        return;
    }
    let (list_n, sort_n) = match used {
        None => (runs.len(), runs.len()),
        Some(_) => (scatter_runs(addrs, slices, None).len(), runs.len()),
    };
    C.scatter_listed_runs.add(list_n);
    C.scatter_sorted_runs.add(sort_n);
    if used.is_some() {
        C.scatter_sorted_used.add(sort_n);
    }
}

#[cfg(test)]
#[path = "map_runs_tests.rs"]
mod tests;
