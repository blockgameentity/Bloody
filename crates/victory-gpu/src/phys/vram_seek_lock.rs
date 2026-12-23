//! `lseek(SEEK_HOLE)` holds the memfd's inode lock for the whole walk: the stamp stalls of w148/w149.
//!
//! **Found live** (`stamp_stall`, w149 `3-plain` 18 of 68 reports, w148 similar): heap stamp jobs in state D,
//! `wchan=fdget_pos syscall=8` (`lseek`, whence 3 = `SEEK_DATA`, 4 = `SEEK_HOLE`) on the title's memfds, 0.3-2.5 s.
//! The first reading (every thread lseeks the *same* `struct file`, so `f_pos_lock` serializes them) is
//! **refuted by measurement**: a file of its own per thread (`open("/proc/self/fd/N")`, a `dup` shares the file)
//! changes nothing (6 threads, 256 MiB populated, 30 `SEEK_HOLE` walks each: 1 thread 29.8 ms, 6 threads on one
//! file 207.6 ms (x7.0), 6 threads on own files 212.5 ms (x7.1)). `shmem_file_llseek` takes the **inode lock**
//! (`i_rwsem`, exclusive) around `SEEK_DATA`/`SEEK_HOLE`, and `mapping_seek_hole_data` from `SEEK_HOLE` visits
//! every resident page to the end of the populated run (7 ms a GiB, `vram_hole_scan`). A lone `SEEK_DATA` of a
//! resident page is 0.2 us, but beside one walker on the same inode it waits **~0.9 ms mean, 5-7 ms max** (a
//! probe on another inode: 0.2 us, `bench_probe_latency_beside_a_hole_walk`). `fdget_pos` is only where
//! the queue shows: the thread ahead holds `f_pos_lock` while it waits for the inode lock.
//!
//! Who walks: the promote worker (`upload_and_init_batch*`, ~24 ms a batch of 8-9 tiles, 59 s of 62.6 s of
//! its wall in w116: it holds the inode lock most of the time) and `Chunk::upload_data` (a 256 MiB window).
//! Who waits: every `SEEK_DATA`/`is_hole` on that memfd, among them a heap-scan stamp job that read a
//! promoted (`PROT_NONE`) view and takes the fault-service snapshot on its own thread.
//!
//! **`VICTORY_SEEK_NOWALK`** (default on, `=0` = old): `data_ranges` never calls `SEEK_HOLE`. It answers the
//! same ranges page by page with `SEEK_DATA` alone (`vram_hole_scan::probe_ranges`: each call takes the lock
//! for ~0.2 us), at any window length. The answer is byte-identical; only the lock hold and the speed change.
//!
//! Speed is a policy here: the slow walk was also the only throttle of promotion (`vram_hole_scan`: with the
//! probe on, 3.5x the tiles promoted, CPU texture maker faulting, 8.0 -> 4.5 fps). So when the probe is not
//! switched on (`VICTORY_HOLE_PROBE`, hot-first), the promote worker **sleeps outside the lock** what the walk
//! cost: `VICTORY_SEEK_PACE_US` per 64 KiB tile of the window (default 2000 ~ w116's 2.3 ms and the hot-first
//! cold meter's 512 tiles/s; `0` = unpaced, i.e. the probe's rate). Since 2026-12-24 that is the price of a tile the GPU was not seen
//! reading from host memory, and the most any tile costs (`vram_tiles_govern`: `VICTORY_PROMOTE_GOVERN`, `VICTORY_PROMOTE_ORDER`).

use std::sync::OnceLock;

const TILE: u64 = 64 << 10;

/// Whether `SEEK_HOLE` walks are replaced by `SEEK_DATA` probes (default on, `VICTORY_SEEK_NOWALK=0` off).
pub(super) fn nowalk() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_SEEK_NOWALK").as_deref(), Ok("0")))
}

/// Microseconds slept per 64 KiB tile of a promote window the old walk would have charged.
pub(super) fn pace_us_per_tile() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_SEEK_PACE_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2000))
}

/// How long [`super::vram_host::data_ranges_paced`] sleeps for a window of `len` bytes.
pub(super) fn pace_for(len: u64) -> std::time::Duration {
    std::time::Duration::from_micros(len.div_ceil(TILE) * pace_us_per_tile())
}

#[cfg(all(test, unix))]
#[path = "vram_seek_lock_tests.rs"]
mod tests;
