//! Finding the data pages of a memfd window without `SEEK_HOLE`.
//!
//! `lseek(fd, data, SEEK_HOLE)` walks the page cache from `data` to the next hole *whatever the
//! window asked for*: on a memfd whose pages are populated (the title's pools, imported in chunks, hold
//! every page) it visits every resident page to the end of the populated run. Measured on this
//! machine (`SEEK_DATA` + `SEEK_HOLE` from a start, memfd fully populated): 7.0 ms with 1 GiB after the
//! start, 17.0 ms with 2 GiB, 35.7 ms with 4 GiB, against 0.12-0.16 us for a lone `SEEK_DATA` of a
//! resident page. w116 (`vram_tiles.async.phase.upload_cpu_us` 45.2 s over 2,255 batches of ~8.7 tiles =
//! 20 ms a batch, for 1.58 GB copied) was this call, once per batch, not the copy: a fresh 512 KiB
//! `mmap` + fault + `munmap` is 23 us and the `memcpy` into staging ~50 us.
//!
//! A window of at most [`PROBE_MAX`] bytes is therefore walked page by page with `SEEK_DATA` alone
//! (`SEEK_DATA(p) == p` says page `p` is data, in O(1)): 16 probes a 64 KiB tile, ~2 us. Longer windows
//! (a whole 256 MiB chunk) keep the two-call walk.
//!
//! **Off by default** (`VICTORY_HOLE_PROBE=1` on), w122: with it on promotion ran 3.5x faster (78k tiles
//! promoted vs 22k, 39k demoted vs 8.7k) and the CPU texture maker then faulted on promoted pages: 4.5 fps
//! CPU-bound (`bind_placed`/`texture` 151-186 ms/frame, devmem fault service 43-58 s) against 8.0 fps
//! GPU-bound with it off. The slow walk had been throttling promotion. Turn it on once promotion skips
//! memory the CPU reads for textures.

const PAGE: u64 = 4096;
/// Longest window probed page by page (2,048 probes ~ 0.3 ms).
pub(super) const PROBE_MAX: u64 = 8 << 20;

/// Whether short windows are probed (default off; `VICTORY_HOLE_PROBE=1` on).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_HOLE_PROBE") {
        Ok(v) => v.trim() == "1",
        // Hot-first promotion orders and meters what it promotes: the slow walk is no longer its throttle.
        Err(_) => super::vram_tiles::hot::enabled(),
    })
}

/// The data ranges of `start..start+len` (backing offsets, sorted, disjoint, clipped to the window)
/// from `seek_data(at)` = `lseek(SEEK_DATA)` (the offset of the first data byte at or after `at`, or
/// a negative number when there is none).
pub(super) fn probe_ranges(start: u64, len: u64, mut seek_data: impl FnMut(u64) -> i64) -> Vec<(u64, u64)> {
    let end = start.saturating_add(len);
    let mut out = Vec::new();
    let mut next = seek_data(start);
    while next >= 0 && (next as u64) < end {
        let first = next as u64;
        // Data begins at `first`; it goes on while each following page boundary is data too.
        let mut run_end = (first | (PAGE - 1)) + 1;
        next = -1;
        while run_end < end {
            let d = seek_data(run_end);
            if d < 0 || d as u64 != run_end {
                next = d;
                break;
            }
            run_end += PAGE;
        }
        out.push((first, run_end.min(end) - first));
    }
    out
}

#[cfg(all(test, unix))]
#[path = "vram_hole_scan_tests.rs"]
mod tests;
