//! Where mimalloc's memory really is (`VICTORY_MI_STATS=1` or `VICTORY_HEAP_SAMPLE`, every 10 s, off otherwise).
//!
//! mimalloc's own "rss" is its commit counter on Linux, and a purge (`MADV_DONTNEED`) never lowers that counter: w361
//! read 4,351 MiB where the kernel held 1,445. Here the kernel's page flags (`/proc/self/pagemap`) are joined with
//! mimalloc's page list, so every resident byte is one of: a live block, a free block inside a page still held
//! (fragmentation), or a slice outside every page (freed and not purged yet, or mimalloc's own metadata).
//!
//! The page list is read while other threads allocate: each figure is an estimate of a moving target, good to the pages
//! that changed during the few milliseconds of the walk. Nothing is written to mimalloc's structures.

use std::collections::BTreeMap;

/// One mimalloc page: blocks of one size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub start: u64,
    /// Bytes the page can hold.
    pub reserved: u64,
    /// Bytes of blocks in use (a block another thread has freed counts until its owner collects it).
    pub used: u64,
    pub block: u64,
    /// No thread owns it: left by a thread that filled it or that ended.
    pub abandoned: bool,
}

/// Kernel pages of one address range, one entry a 4 KiB page.
pub struct Range {
    pub start: u64,
    pub pages: Vec<Page>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Absent,
    Resident,
    Swapped,
}

/// Bytes; `*_res` are resident, the rest of a figure is swapped out or was never touched.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub resident: u64,
    pub swapped: u64,
    pub live: u64,
    /// Live blocks the kernel holds nowhere: allocated and never touched.
    pub live_untouched: u64,
    /// Resident or swapped bytes of pages beyond their live blocks.
    pub free_in_pages: u64,
    /// Resident or swapped bytes outside every page.
    pub outside_pages: u64,
    pub pages: u64,
    pub abandoned_pages: u64,
    pub abandoned_live: u64,
    pub abandoned_free: u64,
    /// Block size -> (pages, live bytes, held free bytes).
    pub by_block: BTreeMap<u64, (u64, u64, u64)>,
}

/// Resident and swapped bytes of `start..start + len`.
pub fn held(ranges: &[Range], start: u64, len: u64) -> (u64, u64) {
    let (mut res, mut swap) = (0, 0);
    let end = start.saturating_add(len);
    for r in ranges {
        let r_end = r.start + r.pages.len() as u64 * 4096;
        let (lo, hi) = (start.max(r.start), end.min(r_end));
        if lo >= hi {
            continue;
        }
        let first = (lo - r.start) / 4096;
        let last = (hi - r.start).div_ceil(4096);
        for i in first..last {
            let at = r.start + i * 4096;
            let n = (at + 4096).min(hi) - at.max(lo);
            match r.pages[i as usize] {
                Page::Absent => {}
                Page::Resident => res += n,
                Page::Swapped => swap += n,
            }
        }
    }
    (res, swap)
}

/// Joins mimalloc's pages with the kernel's.
pub fn split(areas: &[Area], ranges: &[Range]) -> Split {
    let mut s = Split::default();
    for r in ranges {
        for p in &r.pages {
            match p {
                Page::Absent => {}
                Page::Resident => s.resident += 4096,
                Page::Swapped => s.swapped += 4096,
            }
        }
    }
    let mut inside = 0;
    for a in areas {
        let (res, swap) = held(ranges, a.start, a.reserved);
        let kept = res + swap;
        inside += kept;
        let free = kept.saturating_sub(a.used);
        s.pages += 1;
        s.live += a.used;
        s.live_untouched += a.used.saturating_sub(kept);
        s.free_in_pages += free;
        if a.abandoned {
            s.abandoned_pages += 1;
            s.abandoned_live += a.used;
            s.abandoned_free += free;
        }
        let e = s.by_block.entry(a.block).or_default();
        e.0 += 1;
        e.1 += a.used;
        e.2 += free;
    }
    s.outside_pages = (s.resident + s.swapped).saturating_sub(inside);
    s
}

#[cfg(target_os = "linux")]
mod live {
    use super::{Area, Page, Range};
    use std::ffi::c_void;
    use std::os::unix::fs::FileExt;

    #[repr(C)]
    struct MiArea {
        blocks: *mut c_void,
        reserved: usize,
        committed: usize,
        /// Blocks, not bytes.
        used: usize,
        block_size: usize,
        full_block_size: usize,
        page: *mut c_void,
    }

    type Visit = unsafe extern "C" fn(*const c_void, *const MiArea, *mut c_void, usize, *mut c_void) -> bool;

    unsafe extern "C" {
        fn mi_heap_visit_blocks(heap: *mut c_void, blocks: bool, visit: Option<Visit>, arg: *mut c_void) -> bool;
    }

    unsafe extern "C" fn visit(_: *const c_void, area: *const MiArea, _: *mut c_void, _: usize, arg: *mut c_void) -> bool {
        // SAFETY: mimalloc passes its area; `arg` is the vector of `areas`.
        let (a, out) = unsafe { (&*area, &mut *arg.cast::<Vec<Area>>()) };
        if out.len() == out.capacity() {
            return false; // never allocates in here
        }
        if a.full_block_size == 0 || a.page.is_null() {
            return true; // freed under the walk
        }
        // SAFETY: the page header's first word is its atomic thread id (`mi_page_t::xthread_id`, two flag bits); page
        // headers lie in arenas, which mimalloc never unmaps. 0 and 4 name no thread: abandoned.
        let owner = unsafe { (*a.page.cast::<std::sync::atomic::AtomicUsize>()).load(std::sync::atomic::Ordering::Relaxed) };
        out.push(Area {
            start: a.blocks as u64,
            reserved: a.reserved as u64,
            used: ((a.used * a.full_block_size) as u64).min(a.reserved as u64),
            block: a.full_block_size as u64,
            abandoned: owner & !3 <= 4,
        });
        true
    }

    /// Every page of mimalloc's main heap (at most 64 Ki of them; w361 had 6.7 k).
    pub fn areas() -> Vec<Area> {
        let mut out: Vec<Area> = Vec::with_capacity(1 << 16);
        // SAFETY: a null heap is the main one. `visit_abandoned` is off, so the walk follows only the arenas' bitmaps
        // (mapped for the life of the process), not the list of OS pages, which another thread could unmap.
        unsafe { mi_heap_visit_blocks(std::ptr::null_mut(), false, Some(visit), (&raw mut out).cast()) };
        out
    }

    /// The kernel's page flags of every mapping named after mimalloc.
    pub fn ranges() -> Vec<Range> {
        let (Ok(maps), Ok(pagemap)) = (std::fs::read_to_string("/proc/self/maps"), std::fs::File::open("/proc/self/pagemap")) else {
            return Vec::new();
        };
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for line in maps.lines().filter(|l| l.contains("mimalloc")) {
            let Some((lo, hi)) = line.split_whitespace().next().and_then(|r| r.split_once('-')) else { continue };
            let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else { continue };
            match spans.last_mut() {
                Some(last) if last.1 == lo => last.1 = hi,
                _ => spans.push((lo, hi)),
            }
        }
        let mut buf = vec![0u8; 64 << 10];
        spans
            .into_iter()
            .map(|(lo, hi)| {
                let total = ((hi - lo) / 4096) as usize;
                let mut pages = Vec::with_capacity(total);
                while pages.len() < total {
                    let want = ((total - pages.len()) * 8).min(buf.len());
                    let at = (lo / 4096 + pages.len() as u64) * 8;
                    let got = pagemap.read_at(&mut buf[..want], at).unwrap_or(0) / 8 * 8;
                    if got == 0 {
                        pages.resize(total, Page::Absent);
                        break;
                    }
                    pages.extend(buf[..got].chunks_exact(8).map(|c| flags(u64::from_ne_bytes(c.try_into().unwrap_or_default()))));
                }
                Range { start: lo, pages }
            })
            .collect()
    }

    fn flags(entry: u64) -> Page {
        if entry >> 63 & 1 == 1 {
            Page::Resident
        } else if entry >> 62 & 1 == 1 {
            Page::Swapped
        } else {
            Page::Absent
        }
    }
}

#[cfg(target_os = "linux")]
pub use live::{areas, ranges};

#[cfg(not(target_os = "linux"))]
pub fn areas() -> Vec<Area> {
    Vec::new()
}
#[cfg(not(target_os = "linux"))]
pub fn ranges() -> Vec<Range> {
    Vec::new()
}

/// Logs the split, and the block sizes that hold the most free and the most live bytes.
pub fn log(t: u64, ranges: &[Range]) {
    if ranges.is_empty() {
        return;
    }
    let s = split(&areas(), ranges);
    let m = |b: u64| b >> 20;
    tracing::info!(
        t, resident_mib = m(s.resident), swapped_mib = m(s.swapped), live_mib = m(s.live), live_untouched_mib = m(s.live_untouched),
        free_in_pages_mib = m(s.free_in_pages), outside_pages_mib = m(s.outside_pages), pages = s.pages,
        abandoned_pages = s.abandoned_pages, abandoned_live_mib = m(s.abandoned_live), abandoned_free_mib = m(s.abandoned_free),
        "heap-walk split"
    );
    let mut by: Vec<_> = s.by_block.iter().collect();
    by.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.2));
    for (block, (pages, live, free)) in by.iter().take(12) {
        tracing::info!(t, block, pages, live_kib = live >> 10, free_kib = free >> 10, "heap-walk most free");
    }
    by.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.1));
    for (block, (pages, live, free)) in by.iter().take(12) {
        tracing::info!(t, block, pages, live_kib = live >> 10, free_kib = free >> 10, "heap-walk most live");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Page::{Absent as A, Resident as R, Swapped as W};

    #[test]
    fn every_held_byte_is_live_free_in_a_page_or_outside_the_pages() {
        // Ten kernel pages: 0..4 a half-used mimalloc page, 4..6 an untouched live block, 6..8 a live block half in swap,
        // 8..10 no mimalloc page (one resident page not purged yet).
        let ranges = [Range { start: 0x10000, pages: vec![R, R, R, A, A, A, R, W, R, A] }];
        let areas = [
            Area { start: 0x10000, reserved: 0x4000, used: 0x2000, block: 0x1000, abandoned: true },
            Area { start: 0x14000, reserved: 0x2000, used: 0x2000, block: 0x2000, abandoned: false },
            Area { start: 0x16000, reserved: 0x2000, used: 0x2000, block: 0x2000, abandoned: false },
        ];
        let s = split(&areas, &ranges);
        assert_eq!((s.resident, s.swapped), (5 * 4096, 4096));
        assert_eq!((s.live, s.live_untouched), (6 * 4096, 2 * 4096));
        assert_eq!((s.free_in_pages, s.outside_pages), (4096, 4096));
        assert_eq!((s.pages, s.abandoned_pages, s.abandoned_live, s.abandoned_free), (3, 1, 2 * 4096, 4096));
        assert_eq!(s.live - s.live_untouched + s.free_in_pages + s.outside_pages, s.resident + s.swapped);
        assert_eq!(s.by_block[&0x2000], (2, 4 * 4096, 0));
    }

    #[test]
    fn held_counts_parts_of_kernel_pages() {
        let ranges = [Range { start: 0x1000, pages: vec![R, A, W] }];
        assert_eq!(held(&ranges, 0x1800, 0x2000), (0x800, 0x800));
        assert_eq!(held(&ranges, 0x9000, 0x1000), (0, 0));
    }
}
