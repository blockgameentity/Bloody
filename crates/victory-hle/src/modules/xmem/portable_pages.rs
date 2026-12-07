//! Physical page pool (`XMemAllocatePhysicalPages`, `XMemFreePhysicalPages`,
//! `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter`) on non-Windows hosts.
//!
//! Backed by sparse `memfd_create` files on Linux (`mmap(MAP_FIXED | MAP_SHARED)`),
//! so multi-gigabyte console reservations cost zero resident RAM until touched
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

#[cfg(target_os = "linux")]
pub(super) struct Backing {
    pub(super) fd: i32,
    /// The file's length in bytes (it never changes after creation).
    pub(super) size: usize,
    /// Lazy persistent `MAP_SHARED` mapping of this memfd so `dstorage`
    /// workers copy directly without contending on the kernel `tmpfs` inode
    /// `i_rwsem` lock in `pwrite` (which cost 74.8 s of `write_ms`).
    mapped: OnceLock<Option<usize>>,
}

#[cfg(target_os = "linux")]
impl Backing {
    fn mapped_base(&self) -> Option<*mut u8> {
        let ptr = *self.mapped.get_or_init(|| {
            if self.fd < 0 || self.size == 0 {
                return None;
            }
            // SAFETY: `self.fd` is a valid memfd of length `self.size`.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    self.size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    self.fd,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                None
            } else {
                Some(p as usize)
            }
        });
        ptr.map(|a| a as *mut u8)
    }
}

#[cfg(target_os = "linux")]
impl Drop for Backing {
    fn drop(&mut self) {
        if let Some(Some(base)) = self.mapped.get() {
            // SAFETY: mapped by `mapped_base` with length `self.size`.
            unsafe { libc::munmap(*base as *mut c_void, self.size) };
        }
        if self.fd >= 0 {
            // SAFETY: owned memfd descriptor.
            unsafe { libc::close(self.fd) };
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) struct Backing;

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

#[cfg(target_os = "linux")]
fn create_backing(size: usize) -> Option<Arc<Backing>> {
    let name = c"victory-xmem";
    // SAFETY: valid NUL-terminated name and flags.
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    // SAFETY: newly created memfd sized to `size` bytes (sparse until touched).
    if unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
        unsafe { libc::close(fd) };
        return None;
    }
    Some(Arc::new(Backing {
        fd,
        size,
        mapped: OnceLock::new(),
    }))
}

#[cfg(not(target_os = "linux"))]
fn create_backing(_size: usize) -> Option<Arc<Backing>> {
    Some(Arc::new(Backing))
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
    let Some(backing) = create_backing(size) else {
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
            backing.fd,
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
fn hugepages_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HUGEPAGES").is_some_and(|v| v == "0"))
}

#[cfg(target_os = "linux")]
fn memfd_punch_enabled() -> bool {
    // Opt-in only (`VICTORY_MEMFD_PUNCH=1`): Xbox `XMemFreePhysicalPages` can
    // be called while virtual aliases (`0xf3_XXXX_XXXX`) still map the pages;
    // punching holes in the shared memfd zeroes live title pointers (`world-rel-33..38`).
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMFD_PUNCH").is_some_and(|v| v == "1"))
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
            unsafe {
                libc::fallocate(
                    first.backing.fd,
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    (first.index * PAGE) as libc::off_t,
                    (run * PAGE) as libc::off_t,
                );
            }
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
        super::alias::forget(address as usize, n * PAGE);
        super::readable::none(address as usize, n * PAGE);
        // Unmap back to reserved PROT_NONE pages so the reservation stays intact.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::mmap(
                address,
                n * PAGE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            );
        }
        return address;
    }
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    // Fast path for the common single-page map (65k+ calls at boot): zero heap allocation.
    if n == 1 {
        let single = [table().read().get(numbers[0]).cloned()];
        note_map("XMemMapPhysicalPages", address as usize, numbers, &single);
        #[cfg(target_os = "linux")]
        map_contiguous_runs(address as usize, &single);
        return address;
    }
    let slices: Vec<Option<PageSlice>> = {
        let t = table().read();
        numbers.iter().map(|&num| t.get(num).cloned()).collect()
    };
    note_map("XMemMapPhysicalPages", address as usize, numbers, &slices);
    #[cfg(target_os = "linux")]
    map_contiguous_runs(address as usize, &slices);
    #[cfg(not(target_os = "linux"))]
    let _ = slices;
    address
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
        #[cfg(target_os = "linux")]
        for &addr in addrs {
            if !addr.is_null() {
                super::alias::forget(addr as usize, PAGE);
                super::readable::none(addr as usize, PAGE);
                unsafe {
                    libc::mmap(
                        addr,
                        PAGE,
                        libc::PROT_NONE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                        -1,
                        0,
                    );
                }
            }
        }
        return 1;
    }
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let slices: Vec<Option<PageSlice>> = {
        let t = table().read();
        numbers.iter().map(|&num| t.get(num).cloned()).collect()
    };
    note_map(
        "XMemMapPhysicalPagesScatter",
        addrs.first().map_or(0, |a| *a as usize),
        numbers,
        &slices,
    );
    #[cfg(target_os = "linux")]
    {
        let mut i = 0usize;
        while i < addrs.len() {
            let addr = addrs[i];
            if addr.is_null() {
                i += 1;
                continue;
            }
            let base = addr as usize;
            if let Some(first) = &slices[i] {
                let mut run = 1usize;
                while i + run < addrs.len() {
                    if addrs[i + run] as usize != base + run * PAGE {
                        break;
                    }
                    let Some(next) = &slices[i + run] else {
                        break;
                    };
                    if !Arc::ptr_eq(&first.backing, &next.backing)
                        || next.index != first.index + run
                    {
                        break;
                    }
                    run += 1;
                }
                unsafe {
                    libc::mmap(
                        addr,
                        run * PAGE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED | libc::MAP_FIXED,
                        first.backing.fd,
                        (first.index * PAGE) as libc::off_t,
                    );
                }
                i += run;
            } else {
                let mut run = 1usize;
                while i + run < addrs.len()
                    && addrs[i + run] as usize == base + run * PAGE
                    && slices[i + run].is_none()
                {
                    run += 1;
                }
                // Match `map_contiguous_runs`: a zero entry unmaps the previous
                // physical page and replaces it with a fresh zeroed page.
                unsafe {
                    libc::mmap(
                        addr,
                        run * PAGE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                        -1,
                        0,
                    );
                }
                i += run;
            }
        }
        super::alias::record_scatter(addrs, &slices);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = slices;
    1
}

#[cfg(target_os = "linux")]
fn map_contiguous_runs(base: usize, slices: &[Option<PageSlice>]) {
    let mut i = 0usize;
    while i < slices.len() {
        let Some(first) = &slices[i] else {
            let addr = (base + i * PAGE) as *mut c_void;
            super::alias::forget(addr as usize, PAGE);
            unsafe {
                libc::mmap(
                    addr,
                    PAGE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                );
            }
            i += 1;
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
        let addr = (base + i * PAGE) as *mut c_void;
        let bytes = run * PAGE;
        unsafe {
            libc::mmap(
                addr,
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                first.backing.fd,
                (first.index * PAGE) as libc::off_t,
            );
            if bytes >= 2 * 1024 * 1024 && hugepages_enabled() {
                libc::madvise(addr, bytes, libc::MADV_HUGEPAGE);
            }
        }
        super::alias::record(addr as usize, first, run);
        i += run;
    }
}

fn physical_slices(pages: &[usize], offset: usize, len: usize) -> Option<Vec<PageSlice>> {
    let end = offset.checked_add(len)?;
    let numbers = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let t = table().read();
    numbers.iter().map(|&n| t.get(n).cloned()).collect()
}

/// A writable, contiguous view of physical pages, including a scatter list.
/// The mappings alias the pages' memfds: decoding into [`Self::bytes`] writes
/// the destination itself, not a staging copy. The pages stay alive until the
/// window is dropped, and its temporary virtual mappings are then removed.
pub(crate) struct PageWindow {
    base: *mut u8,
    mapped: usize,
    within: usize,
    len: usize,
    pages: Vec<PageSlice>,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        #[cfg(target_os = "linux")]
        // SAFETY: `base` is a live mapping of `mapped` bytes and
        // `within + len` does not exceed it.
        unsafe {
            std::slice::from_raw_parts_mut(self.base.add(self.within), self.len)
        }
        #[cfg(not(target_os = "linux"))]
        unreachable!("non-empty physical windows are only available on Linux")
    }

    /// Retains the usual DirectStorage accounting and mapped-alias refresh
    /// after a decoder has written `written` bytes through this window.
    pub(crate) fn finish(self, written: usize) {
        assert!(written <= self.len);
        #[cfg(target_os = "linux")]
        note_write(&self.pages, self.within, written);
    }
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mapped != 0 {
            // SAFETY: this window's own reservation, still wholly mapped.
            unsafe {
                libc::munmap(self.base.cast(), self.mapped);
            }
        }
    }
}

/// Maps bytes `[offset, offset + len)` of `pages` as one sequential output
/// slice. Returns `None` for an unknown page or a host mapping failure, so a
/// caller can retain its buffered fallback. An empty output needs no pages.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let slices = physical_slices(pages, offset, len)?;
    let within = offset % PAGE;
    if len == 0 {
        return Some(PageWindow {
            base: std::ptr::null_mut(),
            mapped: 0,
            within,
            len,
            pages: slices,
        });
    }
    #[cfg(target_os = "linux")]
    {
        let mapped = (within + len).div_ceil(PAGE).checked_mul(PAGE)?;
        // Reserve every virtual page first. MAP_FIXED below can therefore only
        // replace this window's own reservation, never an unrelated mapping.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return None;
        }
        let window = PageWindow {
            base: base.cast(),
            mapped,
            within,
            len,
            pages: slices,
        };
        let mut i = 0usize;
        while i < window.pages.len() {
            let first = &window.pages[i];
            let mut run = 1usize;
            while i + run < window.pages.len() {
                let next = &window.pages[i + run];
                if !Arc::ptr_eq(&first.backing, &next.backing) || next.index != first.index + run {
                    break;
                }
                run += 1;
            }
            let at = unsafe { window.base.add(i * PAGE) };
            let mapped_run = unsafe {
                libc::mmap(
                    at.cast(),
                    run * PAGE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    first.backing.fd,
                    (first.index * PAGE) as libc::off_t,
                )
            };
            if mapped_run == libc::MAP_FAILED {
                // Dropping the window unmaps the reservation and earlier runs.
                return None;
            }
            i += run;
        }
        Some(window)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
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
}

/// Copies `data` into physical pages `pages` (64 KiB page numbers, as
/// `XMemAllocatePhysicalPages` hands them out), from `offset` bytes into the
/// first, whether or not they are mapped anywhere: a DirectStorage
/// `PAGE_DESTINATION` read. The bytes go into the pages' `memfd`, so every
/// `MAP_SHARED` view of them, now or later, sees them. False if a page is
/// unknown, the list is too short, or a write fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(slices) = physical_slices(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done, mut i) = (offset % PAGE, 0usize, 0usize);
    while i < slices.len() && done < data.len() {
        let first = &slices[i];
        let mut run = 1usize;
        while i + run < slices.len() {
            let next = &slices[i + run];
            if !Arc::ptr_eq(&first.backing, &next.backing) || next.index != first.index + run {
                break;
            }
            run += 1;
        }
        let max_bytes = run * PAGE - within;
        let k = max_bytes.min(data.len() - done);
        if !write_page(first, within, &data[done..done + k]) {
            return false;
        }
        (within, done, i) = (0, done + k, i + run);
    }
    #[cfg(target_os = "linux")]
    note_write(&slices, offset % PAGE, data.len());
    true
}

#[cfg(target_os = "linux")]
fn write_page(slice: &PageSlice, within: usize, bytes: &[u8]) -> bool {
    let start = slice.index * PAGE + within;
    if let Some(end) = start.checked_add(bytes.len())
        && end <= slice.backing.size
        && let Some(base) = slice.backing.mapped_base()
    {
        // SAFETY: `start..end` lies inside the persistent `MAP_SHARED` mapping
        // of `slice.backing` (which is pinned by the `Arc<Backing>` in `slice`).
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(start), bytes.len());
        }
        return true;
    }
    let mut at = 0usize;
    while at < bytes.len() {
        let position = (start + at) as libc::off_t;
        // SAFETY: an owned memfd, and a buffer that lives across the call.
        let n = unsafe {
            libc::pwrite(
                slice.backing.fd,
                bytes[at..].as_ptr().cast(),
                bytes.len() - at,
                position,
            )
        };
        if n <= 0 {
            return false;
        }
        at += n as usize;
    }
    true
}

#[cfg(not(target_os = "linux"))]
fn write_page(_: &PageSlice, _: usize, _: &[u8]) -> bool {
    false
}

/// Says (the first 24 calls, then at powers of two) where a title maps
/// physical pages and how many of its page numbers this table knows: a page
/// number it does not know is mapped as nothing, silently.
fn note_map(what: &'static str, address: usize, numbers: &[usize], slices: &[Option<PageSlice>]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let unknown = slices.iter().filter(|s| s.is_none()).count();
    if n <= 24 || n.is_power_of_two() || unknown > 0 && n <= 200 {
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

/// A backing for tests of the page books.
#[cfg(all(test, target_os = "linux"))]
pub(super) fn test_backing() -> Arc<Backing> {
    create_backing(PAGE * 16).expect("a memfd")
}
