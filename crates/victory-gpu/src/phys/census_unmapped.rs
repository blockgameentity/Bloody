//! The part of the chunk census that says *whose* the resident pages are: pages some title address
//! shows (mapped) against pages nobody maps (the books' `BACKING_VIEWS` say which), so a run reads how
//! much of `chunks.resident` / `chunks.zero` a trimmed import (`VICTORY_PHYS_TRIM`, `trim.rs`) would
//! not have made resident, before turning it on.
//!
//! `unmapped` = bytes of 64 KiB granules no address shows; `unmapped_resident` of them are in the page
//! cache; `unmapped_zero` (needs `VICTORY_PHYS_ZERO_CENSUS=1`) are resident all-zero 4 KiB pages.
//! A page counted in `unmapped_resident` was committed by nobody but the import (the title cannot
//! write what it cannot address), so it is exactly what a chunk clipped to the mapped part returns.

use super::trim::mapped_ranges;
use super::vram::BACKING_VIEWS;
use super::Chunk;

const GRANULE: u64 = 64 << 10;
const PAGE: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Split {
    pub mapped: u64,
    pub unmapped: u64,
    pub unmapped_resident: u64,
    pub unmapped_zero: u64,
}

impl Split {
    pub(super) fn add(&mut self, o: Split) {
        self.mapped += o.mapped;
        self.unmapped += o.unmapped;
        self.unmapped_resident += o.unmapped_resident;
        self.unmapped_zero += o.unmapped_zero;
    }
}

/// The split of one chunk; `None` without the books' hook.
pub(super) fn of_chunk(c: &Chunk, zero_scan: bool) -> Option<Split> {
    let views = BACKING_VIEWS.get()?(c.backing, c.start, c.len);
    let ranges: Vec<(u64, u64)> = mapped_ranges(&views, c.start, c.start + c.len, 0)
        .into_iter()
        .map(|(a, b)| (a - c.start, b - c.start))
        .collect();
    // SAFETY: `host_ptr..+len` is the chunk's own mapping, alive while `c` is held.
    Some(unsafe { split(c.host_ptr as *const u8, c.len as usize, &ranges, zero_scan) })
}

/// Granules of `ptr..ptr+len` that no range of `mapped` (offsets in the mapping) touches.
///
/// # Safety
/// `ptr` is page aligned and `ptr..ptr+len` is a live mapping of this process.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn split(ptr: *const u8, len: usize, mapped: &[(u64, u64)], zero_scan: bool) -> Split {
    let granules = (len as u64).div_ceil(GRANULE) as usize;
    let mut shown = vec![false; granules];
    for &(a, b) in mapped {
        for g in (a / GRANULE)..b.div_ceil(GRANULE).min(granules as u64) {
            shown[g as usize] = true;
        }
    }
    let pages = len.div_ceil(PAGE);
    let mut present = vec![0u8; pages];
    // SAFETY: `present` has one byte per page of the mapping.
    if unsafe { libc::mincore(ptr as *mut _, len, present.as_mut_ptr()) } != 0 {
        return Split::default();
    }
    let mut out = Split::default();
    for (g, &is_mapped) in shown.iter().enumerate() {
        let bytes = GRANULE.min(len as u64 - g as u64 * GRANULE);
        if is_mapped {
            out.mapped += bytes;
            continue;
        }
        out.unmapped += bytes;
        for p in (g * (GRANULE as usize / PAGE))..((g + 1) * (GRANULE as usize / PAGE)).min(pages) {
            if present[p] & 1 == 0 {
                continue;
            }
            out.unmapped_resident += PAGE as u64;
            if zero_scan && p * PAGE + PAGE <= len {
                // SAFETY: a resident whole page of the mapping, page aligned.
                let words = unsafe { std::slice::from_raw_parts(ptr.add(p * PAGE).cast::<u64>(), PAGE / 8) };
                if words.iter().all(|w| *w == 0) {
                    out.unmapped_zero += PAGE as u64;
                }
            }
        }
    }
    out
}

#[cfg(not(target_os = "linux"))]
pub(crate) unsafe fn split(_ptr: *const u8, _len: usize, _mapped: &[(u64, u64)], _zero_scan: bool) -> Split {
    Split::default()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn an_import_commits_unmapped_pages_and_the_split_names_them() {
        // SAFETY: a private memfd of ours, sized and mapped shared; every call is checked.
        unsafe {
            let len = 16 * MIB;
            let fd = libc::memfd_create(c"split".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) as *mut u8;
            assert_ne!(p as isize, -1);
            // The title maps and writes 0..2 MiB and 10..11 MiB (one page of it holds zeros).
            let mapped = [(0, 2 * MIB as u64), (10 * MIB as u64, 11 * MIB as u64)];
            std::ptr::write_bytes(p, 5, 2 * MIB);
            std::ptr::write_bytes(p.add(10 * MIB), 5, MIB);
            std::ptr::write_bytes(p.add(10 * MIB), 0, PAGE);
            let before = split(p, len, &mapped, true);
            assert_eq!(before, Split { mapped: 3 * MIB as u64, unmapped: 13 * MIB as u64, unmapped_resident: 0, unmapped_zero: 0 });
            // The import's pin faults everything in.
            assert_eq!(libc::madvise(p.cast(), len, libc::MADV_POPULATE_WRITE), 0);
            let after = split(p, len, &mapped, true);
            assert_eq!(after.unmapped_resident, 13 * MIB as u64, "all of it committed by the import alone");
            assert_eq!(after.unmapped_zero, 13 * MIB as u64);
            assert_eq!(split(p, len, &mapped, false).unmapped_zero, 0, "the zero scan is opt-in");
            libc::munmap(p.cast(), len);
            libc::close(fd);
        }
    }
}
