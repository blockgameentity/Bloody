//! Physical page pool (`XMemAllocatePhysicalPages`, `XMemFreePhysicalPages`,
//! `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter`) on every host.
//!
//! Backed by sparse `memfd_create` files on Linux (`mmap(MAP_FIXED | MAP_SHARED)`) and
//! by pagefile-backed sections and placeholders on Windows (`host_windows.rs`), so
//! multi-gigabyte console reservations cost zero resident RAM until touched
//! and multiple virtual mappings of the same physical page alias cleanly.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;

/// Console large page size (64 KiB).
pub const PAGE: usize = 64 * 1024;
/// 4 KiB frames per 64 KiB page (page numbers are multiples of 16, stored as 21-bit `num >> 4`).
const FRAMES: usize = PAGE >> 12;

pub(super) use super::host::Backing;

/// How many pages from the front of `slices` continue one another: consecutive
/// pages of one backing.
pub(super) fn run_len(slices: &[PageSlice]) -> usize {
    let Some(first) = slices.first() else { return 0 };
    let mut run = 1usize;
    while let Some(next) = slices.get(run) {
        if !Arc::ptr_eq(&first.backing, &next.backing) || next.index != first.index + run {
            break;
        }
        run += 1;
    }
    run
}

#[derive(Clone)]
pub(super) struct PageSlice {
    pub(super) backing: Arc<Backing>,
    pub(super) index: usize,
}

struct PageTable {
    next_number: usize,
    /// Dense table indexed by `page_number >> 4` (slot 0 is unused/reserved).
    pages: Vec<Option<PageSlice>>,
}

impl PageTable {
    fn new() -> Self {
        Self {
            // Start at 16 (page 0 is reserved as invalid/unmapped by the title).
            next_number: FRAMES,
            pages: vec![None],
        }
    }

    #[inline]
    fn get(&self, num: usize) -> Option<&PageSlice> {
        if num == 0 || (num & (FRAMES - 1)) != 0 {
            return None;
        }
        self.pages.get(num >> 4).and_then(|s| s.as_ref())
    }

    #[inline]
    fn remove(&mut self, num: usize) -> Option<PageSlice> {
        if num == 0 || (num & (FRAMES - 1)) != 0 {
            return None;
        }
        self.pages.get_mut(num >> 4).and_then(Option::take)
    }
}

fn table() -> &'static RwLock<PageTable> {
    static TABLE: OnceLock<RwLock<PageTable>> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(PageTable::new()))
}

/// `XMemAllocatePhysicalPages(flags, count, pages) -> BOOL`.
pub extern "win64" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> i32 {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let Some(backing) = Backing::create(size) else {
        unsafe { count.write(0) };
        return 0;
    };
    let mut t = table().write();
    let first = t.next_number;
    let Some(next) = first.checked_add(n.saturating_mul(FRAMES)) else {
        unsafe { count.write(0) };
        return 0;
    };
    t.next_number = next;
    t.pages.reserve(n);
    for index in 0..n {
        t.pages.push(Some(PageSlice {
            backing: Arc::clone(&backing),
            index,
        }));
    }
    drop(t);
    #[cfg(target_os = "linux")]
    if size >= (16 << 20) {
        let weak_backing = Arc::downgrade(&backing);
        let keep: std::sync::Weak<dyn std::any::Any + Send + Sync> = weak_backing;
        victory_gpu::prewarm_physical_backing(
            Arc::as_ptr(&backing) as u64,
            backing.id(),
            backing.size as u64,
            keep,
        );
    }
    victory_gpu::counters::memory::physical_allocated(flags, n as u64);
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        first,
        "XMemAllocatePhysicalPages"
    );
    for index in 0..n {
        // SAFETY: caller provides room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

#[cfg(target_os = "linux")]
#[inline]
fn memfd_punch_enabled() -> bool {
    // Opt-in only (`VICTORY_MEMFD_PUNCH=1`): Xbox `XMemFreePhysicalPages` can
    // be called while virtual aliases (`0xf3_XXXX_XXXX`) still map the pages;
    // punching holes in the shared memfd zeroes live title pointers (`world-rel-33..38`).
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(cell: &AtomicU8) -> bool {
        let on = std::env::var_os("VICTORY_MEMFD_PUNCH").is_some_and(|v| v == "1");
        cell.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(&ON),
    }
}

/// O6: Reclaims freed 64 KiB pages inside still-live `memfd` backings by
/// coalescing contiguous runs and issuing `FALLOC_FL_PUNCH_HOLE`.
#[cfg(target_os = "linux")]
fn punch_freed_pages(gone: &[PageSlice]) {
    if gone.is_empty() || !memfd_punch_enabled() {
        return;
    }
    let mut i = 0usize;
    while i < gone.len() {
        let first = &gone[i];
        let mut run = 1usize;
        while i + run < gone.len()
            && Arc::ptr_eq(&first.backing, &gone[i + run].backing)
            && gone[i + run].index == first.index + run
        {
            run += 1;
        }
        // If `first.backing` has other live references (otherwise dropping it
        // closes the fd and reclaims everything automatically), punch the hole.
        if Arc::strong_count(&first.backing) > run {
            super::host::punch(&first.backing, first.index, run);
        }
        i += run;
    }
}

/// `XMemFreePhysicalPages(n, pages) -> BOOL`.
pub extern "win64" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
    if pages.is_null() {
        return 0;
    }
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut t = table().write();
    let gone: Vec<PageSlice> = numbers.iter().filter_map(|&num| t.remove(num)).collect();
    drop(t);
    #[cfg(target_os = "linux")]
    punch_freed_pages(&gone);
    drop(gone);
    1
}
/// `XMemMapPhysicalPages(address, n, pages) -> *mut c_void`.
pub unsafe extern "win64" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    if address.is_null() || n == 0 {
        return std::ptr::null_mut();
    }
    if pages.is_null() {
        let _writer = super::dest_lock::range(address as usize, n * PAGE);
        super::alias::forget(address as usize, n * PAGE);
        super::readable::none(address as usize, n * PAGE);
        // Unmap back to reserved inaccessible pages so the reservation stays intact.
        super::host::map_none(address as usize, n * PAGE);
        return address;
    }
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    // Fast path for the common single-page map (65k+ calls at boot): zero heap allocation.
    if n == 1 {
        let single = [table().read().get(numbers[0]).cloned()];
        note_map("XMemMapPhysicalPages", address as usize, numbers, &single);
        map_contiguous_runs(address as usize, &single);
        return address;
    }
    let slices: smallvec::SmallVec<[Option<PageSlice>; 8]> = {
        let t = table().read();
        numbers.iter().map(|&num| t.get(num).cloned()).collect()
    };
    note_map("XMemMapPhysicalPages", address as usize, numbers, &slices);
    map_contiguous_runs(address as usize, &slices);
    address
}

/// `VICTORY_XMEM_SCATTER_RUNS` (on; `=0` = one `mmap` per page, the old way): the unmap form of
/// `XMemMapPhysicalPagesScatter` is applied to whole runs of consecutive addresses.
#[inline]
fn runs_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(cell: &AtomicU8) -> bool {
        let on = !std::env::var("VICTORY_XMEM_SCATTER_RUNS").is_ok_and(|v| v.trim() == "0");
        cell.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(&ON),
    }
}

/// The non-null `addrs` as `(start, length)` runs of consecutive pages, in call order (`merge` off:
/// one run per page). Each run is one `mmap` instead of `length / PAGE` of them, and each `mmap`
/// takes the process' address-space lock for writing, which queues every page fault and
/// `process_vm_readv` of the other threads behind it (`docs/status/mmap-lock-2026-12-20.md`).
pub(super) fn unmap_runs(addrs: &[*mut c_void], merge: bool) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &a in addrs {
        let a = a as usize;
        if a == 0 {
            continue;
        }
        match runs.last_mut() {
            Some((start, len)) if merge && *start + *len == a => *len += PAGE,
            _ => runs.push((a, PAGE)),
        }
    }
    runs
}

/// `XMemMapPhysicalPagesScatter(addresses, n, pages) -> BOOL`.
pub unsafe extern "win64" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> i32 {
    if addresses.is_null() || n == 0 {
        return 0;
    }
    let addrs = unsafe { std::slice::from_raw_parts(addresses, n) };
    if pages.is_null() {
        // One `mmap` per run of consecutive addresses instead of one per page: each is a write of the
        // process' address-space lock (`VICTORY_XMEM_SCATTER_RUNS=0` = one per page, as before).
        for (start, len) in unmap_runs(addrs, runs_enabled()) {
            let _writer = super::dest_lock::range(start, len);
            super::alias::forget(start, len);
            super::readable::none(start, len);
            super::host::map_none(start, len);
        }
        return 1;
    }
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let slices: smallvec::SmallVec<[Option<PageSlice>; 8]> = {
        let t = table().read();
        numbers.iter().map(|&num| t.get(num).cloned()).collect()
    };
    note_map(
        "XMemMapPhysicalPagesScatter",
        addrs.first().map_or(0, |a| *a as usize),
        numbers,
        &slices,
    );
    map_scattered(addrs, &slices);
    1
}

/// The map form of `XMemMapPhysicalPagesScatter`, its entries' pages already looked up.
pub(super) fn map_scattered(addrs: &[*mut c_void], slices: &[Option<PageSlice>]) {
    let touched = addrs.iter().filter(|a| !a.is_null()).fold(0, |set, &a| set | super::dest_lock::stripes(a as usize, PAGE));
    let _writer = super::dest_lock::lock(touched);
    let order = super::map_runs::scatter_order(addrs);
    let runs = super::map_runs::scatter_runs(addrs, slices, order.as_deref());
    super::map_runs::note_scatter(addrs, slices, order.as_deref(), &runs);
    // Entries whose map was skipped (the range showed that page already): not recorded again.
    let mut unchanged: smallvec::SmallVec<[bool; 16]> = smallvec::SmallVec::new();
    for r in &runs {
        let at = |j: usize| order.as_ref().map_or(r.pos + j, |o| o[r.pos + j]);
        let base = addrs[at(0)] as usize;
        if r.shared {
            let first = slices[at(0)].as_ref().expect("a shared run starts at a page");
            if super::map_runs::show(base, first, r.len) == super::map_runs::Applied::Noop {
                unchanged.resize(addrs.len(), false);
                (0..r.len).for_each(|j| unchanged[at(j)] = true);
            }
        } else {
            // Match `map_contiguous_runs`: a zero entry unmaps the previous
            // physical page and replaces it with a fresh zeroed page.
            super::map_runs::zero(base, r.len * PAGE, None);
        }
    }
    super::alias::record_scatter(addrs, slices, &unchanged);
}

pub(super) fn map_contiguous_runs(base: usize, slices: &[Option<PageSlice>]) {
    let _writer = super::dest_lock::range(base, slices.len() * PAGE);
    let mut i = 0usize;
    while i < slices.len() {
        let Some(first) = &slices[i] else {
            let mut run = 1usize;
            while i + run < slices.len() && slices[i + run].is_none() {
                run += 1;
            }
            let addr = base + i * PAGE;
            let len = run * PAGE;
            let was_shown = super::alias::forget(addr, len);
            super::map_runs::zero(addr, len, Some(was_shown));
            i += run;
            continue;
        };
        let mut run = 1usize;
        while i + run < slices.len() {
            let Some(next) = &slices[i + run] else {
                break;
            };
            if Arc::ptr_eq(&first.backing, &next.backing) && next.index == first.index + run {
                run += 1;
            } else {
                break;
            }
        }
        let addr = base + i * PAGE;
        if super::map_runs::show(addr, first, run) != super::map_runs::Applied::Noop {
            super::alias::record(addr, first, run);
        }
        i += run;
    }
}

fn physical_slices(pages: &[usize], offset: usize, len: usize) -> Option<Vec<PageSlice>> {
    let end = offset.checked_add(len)?;
    let numbers = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let t = table().read();
    numbers.iter().map(|&n| t.get(n).cloned()).collect()
}

/// A writable, contiguous view of physical pages, including a scatter list
/// where the host can make one (Linux; on Windows only a run of one section,
/// which needs no mapping at all). The window aliases the pages' backing:
/// decoding into [`Self::bytes`] writes the destination itself, not a staging
/// copy. The pages stay alive until the window is dropped, and its temporary
/// virtual mappings are then removed.
pub(crate) struct PageWindow {
    window: Option<super::host::Window>,
    within: usize,
    len: usize,
    pages: Vec<PageSlice>,
    /// Held until the window is finished or dropped (`VICTORY_VRAM_PUNCH`).
    _writing: Option<victory_gpu::remap::BackingWriteGuard>,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let Some(window) = &self.window else {
            return &mut [];
        };
        // SAFETY: the window is a live mapping of whole pages and
        // `within + len` does not exceed them.
        unsafe { std::slice::from_raw_parts_mut(window.ptr().add(self.within), self.len) }
    }

    /// Retains the usual DirectStorage accounting and mapped-alias refresh
    /// after a decoder has written `written` bytes through this window.
    pub(crate) fn finish(self, written: usize) {
        assert!(written <= self.len);
        note_write(&self.pages, self.within, written);
    }
}

/// Maps bytes `[offset, offset + len)` of `pages` as one sequential output
/// slice. Returns `None` for an unknown page or a host mapping failure, so a
/// caller can retain its buffered fallback. An empty output needs no pages.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let writing = victory_gpu::remap::backing_write_guard();
    let slices = physical_slices(pages, offset, len)?;
    let within = offset % PAGE;
    let window = if len == 0 {
        None
    } else {
        Some(super::host::Window::new(&slices)?)
    };
    Some(PageWindow {
        window,
        within,
        len,
        pages: slices,
        _writing: writing,
    })
}

fn note_write(slices: &[PageSlice], within: usize, len: usize) {
    if len == 0 {
        return;
    }
    let touched = &slices[..(within + len).div_ceil(PAGE)];
    // An image the GPU side made from these pages, wherever they are shown,
    // is made again from the new bytes (`victory_gpu::remap`).
    let ranges = super::alias::shown_ranges(touched);
    if let Some(&(first_at, _)) = ranges.first() {
        victory_gpu::counters::memory::wrote(
            victory_gpu::counters::memory::Writer::DStorage,
            first_at as u64,
            len as u64,
        );
    } else {
        victory_gpu::counters::memory::wrote(
            victory_gpu::counters::memory::Writer::DStorage,
            0,
            len as u64,
        );
    }
    for (at, span) in ranges {
        victory_gpu::remap::memory_written(at as u64, span as u64);
    }
    // A VRAM pool chunk over these backing bytes gets them, once whatever the number of views.
    for (backing, offset, n) in backing_ranges(touched, within, len) {
        victory_gpu::remap::backing_written(backing, offset, n);
    }
}

/// `(backing id, byte offset, len)` of `len` bytes from `within` into `slices`, one per run of
/// consecutive pages of one backing (the id is `PhysRun::backing`).
pub(super) fn backing_ranges(slices: &[PageSlice], within: usize, len: usize) -> Vec<(u64, u64, u64)> {
    let (mut out, mut at, mut left, mut i) = (Vec::new(), within, len, 0);
    while i < slices.len() && left > 0 {
        let run = run_len(&slices[i..]);
        let n = (run * PAGE - at).min(left);
        let b = &slices[i];
        out.push((Arc::as_ptr(&b.backing) as u64, (b.index * PAGE + at) as u64, n as u64));
        (at, left, i) = (0, left - n, i + run);
    }
    out
}

/// Copies `data` into physical pages `pages` (64 KiB page numbers, as
/// `XMemAllocatePhysicalPages` hands them out), from `offset` bytes into the
/// first, whether or not they are mapped anywhere: a DirectStorage
/// `PAGE_DESTINATION` read. The bytes go into the pages' backing, so every
/// view of them, now or later, sees them. False if a page is unknown, the
/// list is too short, or a write fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(slices) = physical_slices(pages, offset, data.len()) else {
        return false;
    };
    write_slices(&slices, offset % PAGE, data)
}

/// Writes `data` at title address `start` through the backing of the physical pages shown there,
/// never touching the title address itself: a protected view of a VRAM pool chunk
/// (`VICTORY_VRAM_POOL`) stays protected and its chunk gets the bytes. False if a page there is
/// not physical (the caller writes by address as before).
pub(crate) fn write_virtual(start: usize, data: &[u8]) -> bool {
    match super::alias::slices_for(start, data.len()) {
        Some(slices) if !data.is_empty() => write_slices(&slices, start % PAGE, data),
        _ => false,
    }
}

fn write_slices(slices: &[PageSlice], within: usize, data: &[u8]) -> bool {
    let _writing = victory_gpu::remap::backing_write_guard();
    let (start_within, mut done, mut i) = (within, 0usize, 0usize);
    let mut within = within;
    while i < slices.len() && done < data.len() {
        let first = &slices[i];
        let run = run_len(&slices[i..]);
        let max_bytes = run * PAGE - within;
        let k = max_bytes.min(data.len() - done);
        if !first
            .backing
            .write_at(first.index * PAGE + within, &data[done..done + k])
        {
            return false;
        }
        (within, done, i) = (0, done + k, i + run);
    }
    note_write(slices, start_within, data.len());
    true
}


/// Says (the first 24 calls, then at powers of two) where a title maps
/// physical pages and how many of its page numbers this table knows: a page
/// number it does not know is mapped as nothing, silently.
fn note_map(what: &'static str, address: usize, numbers: &[usize], slices: &[Option<PageSlice>]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 200 || n.is_power_of_two() {
        let unknown = slices.iter().filter(|s| s.is_none()).count();
        if n <= 24 || n.is_power_of_two() || unknown > 0 {
            tracing::info!(
                what,
                calls = n,
                address = format_args!("{address:#x}"),
                pages = numbers.len(),
                unknown,
                first = format_args!("{:#x?}", &numbers[..numbers.len().min(3)]),
                "physical pages mapped"
            );
        }
    }
}

/// A backing for tests of the page books.
#[cfg(test)]
pub(super) fn test_backing() -> Arc<Backing> {
    Backing::create(PAGE * 16).expect("a memfd")
}

#[cfg(all(test, target_os = "linux"))]
mod write_tests {
    use super::*;

    fn slice(index: usize, backing: &Arc<Backing>) -> PageSlice {
        PageSlice { backing: Arc::clone(backing), index }
    }

    /// A DirectStorage read into a protected VRAM pool view goes through the backing: the bytes land
    /// at the pages' backing offsets (across a run boundary), the title address is never touched (it
    /// is a made-up one here), and the pool is told one range per run of consecutive pages.
    #[test]
    fn a_write_by_title_address_lands_in_the_backing_pages() {
        let backing = test_backing();
        let at = 0x7f3c_5a00_0000usize;
        super::super::alias::record(at, &slice(3, &backing), 2);
        super::super::alias::record(at + 2 * PAGE, &slice(9, &backing), 1);
        let data: Vec<u8> = (0..2 * PAGE).map(|i| (i % 251) as u8).collect();
        assert!(write_virtual(at + 8, &data));
        let read = |off: usize, n: usize| {
            let mut out = vec![0u8; n];
            // SAFETY: a read of our own memfd into `out`.
            let got = unsafe { libc::pread(backing.id(), out.as_mut_ptr().cast(), n, off as libc::off_t) };
            assert_eq!(got, n as isize);
            out
        };
        assert_eq!(read(3 * PAGE + 8, 2 * PAGE - 8), data[..2 * PAGE - 8]);
        assert_eq!(read(9 * PAGE, 8), data[2 * PAGE - 8..]);
        assert_eq!(read(9 * PAGE + 8, 4), [0; 4], "nothing past the write");
        let slices = super::super::alias::slices_for(at + 8, data.len()).unwrap();
        let id = Arc::as_ptr(&backing) as u64;
        let ranges = backing_ranges(&slices, 8, data.len());
        assert_eq!(ranges, vec![(id, (3 * PAGE + 8) as u64, (2 * PAGE - 8) as u64), (id, 9 * PAGE as u64, 8)]);
        assert!(!write_virtual(at + 3 * PAGE, &[1]), "not a physical page");
        super::super::alias::forget(at, 3 * PAGE);
    }
}

#[cfg(test)]
mod unmap_run_tests {
    use super::*;

    fn at(page: usize) -> *mut c_void {
        (0x7f00_0000_0000usize + page * PAGE) as *mut c_void
    }

    #[test]
    fn consecutive_addresses_are_one_run_and_a_gap_or_a_null_starts_another() {
        let addrs = [at(4), at(5), at(6), at(9), std::ptr::null_mut(), at(10), at(2)];
        let base = 0x7f00_0000_0000usize;
        assert_eq!(
            unmap_runs(&addrs, true),
            vec![(base + 4 * PAGE, 3 * PAGE), (base + 9 * PAGE, 2 * PAGE), (base + 2 * PAGE, PAGE)],
            "a null is skipped (pages 9 and 10 still touch), a gap or a lower address starts a new run"
        );
    }

    #[test]
    fn with_merging_off_every_page_is_its_own_run() {
        let addrs = [at(1), at(2), at(3)];
        assert_eq!(unmap_runs(&addrs, false).len(), 3);
        assert_eq!(unmap_runs(&addrs, false).iter().map(|r| r.1).sum::<usize>(), 3 * PAGE);
    }
}
