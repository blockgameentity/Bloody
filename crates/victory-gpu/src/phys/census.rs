//! Census of the imported chunks' host residency (the `smaps.t<N>.chunks.*` counters).
//!
//! A host import of a chunk pins the whole 256 MiB range, so the memfd pages behind it are resident
//! whether or not the title ever wrote them (`phys.chunk_forced_commit_bytes`: ~7.7 GB of 11.1 GB
//! pinned in w108). The memfd line of `footprint` (10.4 GiB at 60 s, flat from 40 s) is therefore the
//! chunk total, not the title's own working set. This reads that back at each smaps sample:
//!
//! * `resident`: bytes of the chunks the page cache holds (`mincore`), i.e. what the imports cost now;
//! * `zero` (`VICTORY_PHYS_ZERO_CENSUS=1`, off: it reads every resident page, ~1-2 s for 11 GB): resident
//!   4 KiB pages that are all zero, which nobody wrote after the import faulted them in (or wrote
//!   zeros), and `zero_granules`, the bytes of 64 KiB granules that are zero as a whole. Those pages are
//!   what a smaller or lazier import would not have had to make resident.
//!
//! Nothing here changes what a chunk holds; unresident pages are never read.

use std::sync::Arc;

use super::{CHUNKS, Chunk, Slot};

const PAGE: usize = 4096;
const GRANULE_PAGES: usize = 16;

/// The totals over every live chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub chunks: u64,
    pub bytes: u64,
    pub resident: u64,
    pub zero: u64,
    pub zero_granules: u64,
    /// Of the same chunks, what the books say no address shows (`census_unmapped`).
    pub split: super::census_unmapped::Split,
}

impl Census {
    fn add(&mut self, len: u64, (resident, zero, granules): (u64, u64, u64)) {
        self.chunks += 1;
        self.bytes += len;
        self.resident += resident;
        self.zero += zero;
        self.zero_granules += granules;
    }
}

/// `VICTORY_PHYS_ZERO_CENSUS=1`.
pub(crate) fn zero_scan_requested() -> bool {
    std::env::var("VICTORY_PHYS_ZERO_CENSUS").is_ok_and(|v| v.trim() == "1")
}

/// Totals over the live chunks; the zero scan only when asked for.
pub(crate) fn census(zero_scan: bool, uses: &mut super::census_use::Table) -> Census {
    let live: Vec<Arc<Chunk>> = CHUNKS
        .read()
        .as_ref()
        .map(|m| {
            m.values()
                .filter_map(|s| match s {
                    Slot::Ready(c) if c.keep.strong_count() > 0 => Some(c.clone()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut out = Census::default();
    for c in &live {
        // SAFETY: `host_ptr..+len` is the chunk's own mapping, alive while `c` is held.
        let (counts, zero) = unsafe { scan_pages(c.host_ptr as *const u8, c.len as usize, zero_scan) };
        if zero_scan {
            uses.add_chunk(c.backing, c.start, &granule_flags(&zero));
        }
        out.add(c.len, counts);
        if let Some(s) = super::census_unmapped::of_chunk(c, zero_scan) {
            out.split.add(s);
        }
    }
    out
}

/// `(resident bytes, zero resident bytes, zero 64 KiB granule bytes)` of `ptr..ptr+len`.
///
/// # Safety
/// `ptr` is page aligned and `ptr..ptr+len` is a live mapping of this process.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn scan(ptr: *const u8, len: usize, zero_scan: bool) -> (u64, u64, u64) {
    // SAFETY: the caller's promise.
    unsafe { scan_pages(ptr, len, zero_scan) }.0
}

/// [`scan`] and which pages are resident zero pages (empty without the zero scan).
///
/// # Safety
/// As [`scan`].
#[cfg(target_os = "linux")]
unsafe fn scan_pages(ptr: *const u8, len: usize, zero_scan: bool) -> ((u64, u64, u64), Vec<bool>) {
    let pages = len.div_ceil(PAGE);
    let mut present = vec![0u8; pages];
    // SAFETY: `present` has one byte per page of the mapping.
    if unsafe { libc::mincore(ptr as *mut _, len, present.as_mut_ptr()) } != 0 {
        return ((0, 0, 0), Vec::new());
    }
    let resident = present.iter().filter(|b| **b & 1 != 0).count() as u64 * PAGE as u64;
    if !zero_scan {
        return ((resident, 0, 0), Vec::new());
    }
    let zero: Vec<bool> = (0..pages)
        .map(|i| {
            present[i] & 1 != 0 && i * PAGE + PAGE <= len && {
                // SAFETY: a resident whole page of the mapping, page aligned: 512 words.
                let words = unsafe { std::slice::from_raw_parts(ptr.add(i * PAGE).cast::<u64>(), PAGE / 8) };
                words.iter().all(|w| *w == 0)
            }
        })
        .collect();
    ((resident, zero_bytes(&zero), granule_bytes(&zero)), zero)
}

#[cfg(not(target_os = "linux"))]
pub(crate) unsafe fn scan(ptr: *const u8, len: usize, _zero_scan: bool) -> (u64, u64, u64) {
    (super::clip::resident_bytes(ptr, len), 0, 0)
}

#[cfg(not(target_os = "linux"))]
unsafe fn scan_pages(ptr: *const u8, len: usize, zero_scan: bool) -> ((u64, u64, u64), Vec<bool>) {
    // SAFETY: the caller's promise.
    (unsafe { scan(ptr, len, zero_scan) }, Vec::new())
}

/// Per whole 64 KiB granule, whether each of its pages is a resident zero page.
fn granule_flags(zero: &[bool]) -> Vec<bool> {
    zero.chunks_exact(GRANULE_PAGES).map(|g| g.iter().all(|z| *z)).collect()
}

/// Bytes of the pages flagged zero.
pub(crate) fn zero_bytes(zero: &[bool]) -> u64 {
    zero.iter().filter(|z| **z).count() as u64 * PAGE as u64
}

/// Bytes of the 64 KiB granules (aligned groups of 16 pages) whose every page is zero.
pub(crate) fn granule_bytes(zero: &[bool]) -> u64 {
    zero.chunks_exact(GRANULE_PAGES).filter(|g| g.iter().all(|z| *z)).count() as u64 * (PAGE * GRANULE_PAGES) as u64
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// A shared memfd mapping of `pages` pages, every page in `written` filled non-zero, every page in
    /// `touched` (and `written`) made resident, the rest left unmade.
    struct Map {
        ptr: *mut u8,
        len: usize,
        fd: i32,
    }

    impl Map {
        fn new(pages: usize) -> Map {
            let len = pages * PAGE;
            // SAFETY: a private memfd of ours, sized and mapped shared.
            unsafe {
                let fd = libc::memfd_create(c"census-test".as_ptr(), 0);
                assert!(fd >= 0);
                assert_eq!(libc::ftruncate(fd, len as i64), 0);
                let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
                assert_ne!(ptr, libc::MAP_FAILED);
                Map { ptr: ptr.cast(), len, fd }
            }
        }

        fn fill(&self, page: usize, byte: u8) {
            // SAFETY: inside the mapping.
            unsafe { std::ptr::write_bytes(self.ptr.add(page * PAGE), byte, PAGE) };
        }
    }

    impl Drop for Map {
        fn drop(&mut self) {
            // SAFETY: ours.
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
                libc::close(self.fd);
            }
        }
    }

    #[test]
    fn untouched_pages_are_not_resident_and_never_read() {
        let m = Map::new(64);
        m.fill(3, 7);
        m.fill(4, 0);
        // SAFETY: the mapping above.
        let (resident, zero, granules) = unsafe { scan(m.ptr, m.len, true) };
        assert_eq!(resident, 2 * PAGE as u64, "only the two written pages are in the page cache");
        assert_eq!(zero, PAGE as u64, "page 4 was written with zeros, page 3 holds data");
        assert_eq!(granules, 0);
    }

    #[test]
    fn the_zero_scan_is_off_unless_asked_for() {
        let m = Map::new(16);
        m.fill(0, 0);
        // SAFETY: the mapping above.
        assert_eq!(unsafe { scan(m.ptr, m.len, false) }, (PAGE as u64, 0, 0));
    }

    #[test]
    fn a_granule_counts_only_when_all_sixteen_pages_are_resident_zero_pages() {
        let m = Map::new(48);
        for p in 0..16 {
            m.fill(p, 0); // granule 0: all resident zero
        }
        for p in 16..32 {
            m.fill(p, if p == 20 { 9 } else { 0 }); // granule 1: one data page
        }
        for p in 32..47 {
            m.fill(p, 0); // granule 2: page 47 never made
        }
        // SAFETY: the mapping above.
        let (resident, zero, granules) = unsafe { scan(m.ptr, m.len, true) };
        assert_eq!(resident, 47 * PAGE as u64);
        assert_eq!(zero, 46 * PAGE as u64);
        assert_eq!(granules, 16 * PAGE as u64);
    }

    #[test]
    fn the_pure_helpers_agree_with_hand_counts() {
        let mut z = vec![true; 32];
        z[17] = false;
        assert_eq!(zero_bytes(&z), 31 * PAGE as u64);
        assert_eq!(granule_bytes(&z), 16 * PAGE as u64);
        assert_eq!(granule_bytes(&z[..15]), 0, "a short tail is no granule");
    }

    #[test]
    fn no_chunk_means_an_empty_census() {
        let _serial = crate::test_serial::lock();
        let c = census(true, &mut Default::default());
        assert_eq!(c.chunks, 0);
        assert_eq!(c.bytes, 0);
    }
}
