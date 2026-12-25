//! The host half of [`super::vram`]: a chunk's device memory, its zero fill and copies on the
//! transfer queue, the backing's holes (`SEEK_DATA`), protection of the title's views, and the
//! demotion steps (`victory_devmem::vram::Mover`).
//!
//! Rules (a violation deadlocks the fault service or shows wrong bytes): title memory is never
//! read or written by its title address here (the views are `PROT_NONE`): bytes go through a
//! fresh shared mapping of the backing memfd (`phys::map_view`); queue locks are taken with a
//! deadline (`Lane::Transfer`); the import table is never waited for (`devmem_retract` defers).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::vram::{blocks_to_write, upload_segments};
use victory_vulkan::device_heap::{DeviceHeap, Lane};

use crate::devmem::backing::Held;
use crate::phys::PhysRun;
use crate::record::QueueLane;

#[cfg(unix)]
#[path = "vram_host_guard.rs"]
mod guard;
/// No guard markers on this host.
#[cfg(not(unix))]
mod guard {
    type R = Result<(), String>;
    pub(super) fn on() -> bool { false }
    pub(super) fn close(_: &[(u64, u64)], _: bool) -> R { Ok(()) }
    pub(super) fn open(_: &[(u64, u64)]) -> R { Ok(()) }
    pub(super) fn forget(_: &[(u64, u64)]) {}
    pub(super) fn note_closed(_: &[(u64, u64)]) {}
    pub(super) fn lift(_: &[(u64, u64)]) {}
    pub(in crate::phys) fn counts(_: &mut Vec<(String, u64)>) {}
}
pub(super) use guard::counts as guard_counts;

#[cfg(unix)]
#[path = "vram_host_uffd.rs"]
mod uffd;
/// No userfaultfd write-protect on this host.
#[cfg(not(unix))]
mod uffd {
    pub(super) fn on() -> bool { false }
    pub(super) fn clear_marked(_: &[(u64, u64)]) {}
    pub(super) fn forget(_: &[(u64, u64)]) {}
    pub(super) fn forget_marked(_: &[(u64, u64)]) {}
    pub(super) fn close_none_safe(ranges: &[(u64, u64)], rearm: bool) -> Result<(), String> {
        super::guard::close(ranges, rearm)
    }
    pub(super) fn reprotect_read_mixed(_: &[(u64, u64)]) -> Result<(), String> { Err("unsupported".into()) }
    pub(in crate::phys) fn counts(_: &mut Vec<(String, u64)>) {}
}
pub(super) use uffd::counts as uffd_counts;

/// One chunk of a backing, in device-local memory in place of the host import.
pub(crate) struct Chunk {
    heap: DeviceHeap,
    pub(super) buffer: u64,
    pub(super) device: u64,
    pub(super) len: u64,
    /// The title's backing (dead once the title freed the pages).
    pub(super) keep: Weak<dyn Any + Send + Sync>,
    /// Our own grip on the memfd (readback, `SEEK_DATA`), independent of the books' lock.
    fd: Arc<Held>,
    /// Title windows published through this chunk: `va_lo -> va_hi` (retracted on demotion).
    windows: Mutex<BTreeMap<u64, u64>>,
    /// Made (data copied in) or still being made outside the book's lock (`vram_ready`).
    pub(super) ready: super::vram_ready::Ready,
    /// Set (under `gate`) once a demotion started: nobody may use the chunk's views or VRAM after.
    pub(super) dead: std::sync::atomic::AtomicBool,
    /// Held by a snapshot or an upload outside the book's lock; a demotion takes it first, so it
    /// never reads back (or unprotects) under one in flight.
    pub(super) gate: Mutex<()>,
    /// Frame of the last lock-free placement (the book's `last_use` catches up once a second).
    pub(super) used: std::sync::atomic::AtomicU64,
    /// Snapshots whose host pages `VICTORY_VRAM_PUNCH` may give back (`vram_punch`).
    pub(super) punch: Mutex<super::vram_punch::Ledger>,
}

// SAFETY: the heap is `Class::Device` (never mapped: no pointer inside); its Vulkan handles are
// plain ids, used under the transfer queue's lock for copies and destroyed once, in `Drop`, after
// `remap::retire_unlisted` saw the GPU past every submission that may name them.
unsafe impl Send for Chunk {}
// SAFETY: as above; every `&self` method only records copies under the queue's lock.
unsafe impl Sync for Chunk {}

fn device() -> Result<&'static victory_vulkan::device::Device, String> {
    crate::record::shared().map(|q| q.device()).ok_or_else(|| "no device".to_string())
}

impl Chunk {
    /// Device-local memory for `len` backing bytes of `run`'s backing, zeroed (an untouched memfd
    /// page reads zero; so must its VRAM copy). The data pages come with [`Chunk::upload_data`],
    /// once the views are protected.
    pub(super) fn make(run: &PhysRun, len: u64) -> Result<Chunk, String> {
        let dev = device()?;
        let heap = DeviceHeap::new_all_queues(dev, len)?;
        heap.fill_zero(dev, Lane::Transfer)?;
        let (buffer, device, _) = heap.placement();
        Ok(Chunk { heap, buffer, device, len, keep: Arc::downgrade(&run.keep), fd: Held::of(run)?,
            windows: Mutex::new(BTreeMap::new()),
            ready: super::vram_ready::Ready::pending(),
            dead: Default::default(),
            gate: Mutex::new(()),
            used: Default::default(),
            punch: Mutex::new(Default::default()),
        })
    }

    /// Copies the backing's data pages (`SEEK_DATA`) of the chunk at backing offset `start` into
    /// VRAM; holes stay zero. Answers the bytes copied (0 for a backing nobody wrote).
    pub(super) fn upload_data(&self, start: u64) -> Result<u64, String> {
        let segments = upload_segments(&data_ranges(self.fd.fd(), start, self.len), start, self.len);
        let mut copied = 0;
        for (off, n) in segments {
            self.upload_range(start, off, n)?;
            copied += n;
        }
        Ok(copied)
    }

    /// Backing bytes `start+off .. +n` (written by someone other than the GPU) into VRAM at `off`.
    pub(super) fn upload_range(&self, start: u64, off: u64, n: u64) -> Result<(), String> {
        let at = start + off;
        // `pread` into a buffer of this thread (no mapping, no address-space lock; `VICTORY_BACKING_IO=0` maps).
        crate::phys::backing_io::read_with(self.fd.fd(), at, n, |bytes| self.heap.upload_on(device()?, Lane::Transfer, off, bytes))
            .ok_or("map_view")?
    }

    /// The chunk's `VkDeviceMemory` and memory type (bound into the sparse window, `vram_sparse`).
    pub(super) fn memory(&self) -> (victory_vulkan::sparse_window::Memory, u32) {
        self.heap.memory()
    }

    pub(super) fn backing_fd(&self) -> i32 {
        self.fd.fd()
    }

    pub(super) fn note_window(&self, lo: u64, hi: u64) {
        let mut w = self.windows.lock();
        let e = w.entry(lo).or_insert(hi);
        *e = (*e).max(hi);
    }
}

impl crate::remap::Unlist for Arc<Chunk> {
    fn unlist(&self) -> bool {
        self.unlist_among(1)
    }

    fn owners(&self) -> (usize, usize) {
        (Arc::as_ptr(self) as usize, Arc::strong_count(self))
    }

    fn unlist_among(&self, retired: usize) -> bool {
        if Arc::strong_count(self) != retired {
            return false;
        }
        self.heap.unlist();
        true
    }
}

/// The data (non-hole) ranges of `fd` in `start..start+len`, as backing offsets. Windows: the
/// whole range (no `SEEK_DATA`; a section's untouched pages read zero either way).
pub(super) fn data_ranges(fd: i32, start: u64, len: u64) -> Vec<(u64, u64)> {
    #[cfg(unix)]
    {
        // No `SEEK_HOLE` (`vram_seek_lock`): it holds the inode lock for a walk of every populated page.
        if (len <= super::vram_hole_scan::PROBE_MAX && super::vram_hole_scan::enabled()) || super::vram_seek_lock::nowalk() {
            // SAFETY: plain `lseek` on our own descriptor. Page by page: `SEEK_HOLE` walks the whole
            // populated run after `data`, ~8.5 ms a GiB (`vram_hole_scan`).
            return super::vram_hole_scan::probe_ranges(start, len, |at| unsafe {
                libc::lseek(fd, at as i64, libc::SEEK_DATA)
            });
        }
        let end = start + len;
        let mut out = Vec::new();
        let mut at = start;
        while at < end {
            // SAFETY: plain `lseek` on our own descriptor (it does not move anyone's reads: memfd
            // I/O here goes through mappings).
            let data = unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
            if data < 0 || data as u64 >= end {
                break;
            }
            // SAFETY: as above.
            let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
            let hole = if hole < 0 { end } else { (hole as u64).min(end) };
            out.push((data as u64, hole - data as u64));
            at = hole;
        }
        out
    }
    #[cfg(not(unix))]
    {
        let _ = fd;
        vec![(start, len)]
    }
}

/// [`data_ranges`] for the promote worker: with the walk gone and the probe not switched on, sleeps what the
/// walk used to cost (outside any lock), so promotion keeps its rate (`vram_seek_lock`).
pub(super) fn data_ranges_paced(fd: i32, start: u64, len: u64) -> Vec<(u64, u64)> {
    let out = data_ranges(fd, start, len);
    let pace = pace_window(len);
    if !pace.is_zero() {
        std::thread::sleep(pace);
    }
    out
}

/// What [`data_ranges_paced`] sleeps for a window of `len` bytes: nothing when the probe is switched on or the pace is 0.
pub(super) fn pace_window(len: u64) -> std::time::Duration {
    if super::vram_seek_lock::nowalk() && !super::vram_hole_scan::enabled() && super::vram_seek_lock::pace_us_per_tile() > 0 {
        super::vram_seek_lock::pace_for(len)
    } else {
        std::time::Duration::ZERO
    }
}

/// [`data_ranges_paced`] for the upload of a tile batch: the sleep is the promote worker's alone, and it pays it after its batch
/// went to the pipe (`vram_tiles_kw`: `VICTORY_KEEP_WHOLE_NOPACE`, `VICTORY_SEEK_PACE_AFTER`; `=0` both = `data_ranges_paced`).
pub(super) fn data_ranges_tile_upload(fd: i32, start: u64, len: u64) -> Vec<(u64, u64)> {
    let out = data_ranges(fd, start, len);
    let now = super::vram_tiles::kw::paced_sleep_now(pace_window(len));
    if !now.is_zero() {
        std::thread::sleep(now);
    }
    out
}

/// Whether backing bytes `at..at+len` are all a hole (read zero, hold no page).
pub(super) fn is_hole(fd: i32, at: u64, len: u64) -> bool {
    #[cfg(unix)]
    {
        // SAFETY: plain `lseek` on our own descriptor.
        let data = unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
        data < 0 || data as u64 >= at + len
    }
    #[cfg(not(unix))]
    {
        let _ = (fd, at, len);
        false
    }
}

fn each_granule(ranges: &[(u64, u64)], mut f: impl FnMut(u64)) {
    for &(a, l) in ranges {
        for g in (a / GRANULE..(a + l).div_ceil(GRANULE)).map(|g| g * GRANULE) {
            f(g);
        }
    }
}

/// `PROT_NONE` on title ranges, the trap's counts first (a fault right after must find them).
pub(super) fn protect(ranges: &[(u64, u64)]) -> Result<(), String> {
    let trap = crate::devmem::trap::ensure().ok_or("no trap")?;
    each_granule(ranges, |g| trap.protected(g));
    let r = if guard::on() {
        uffd::close_none_safe(ranges, false)
    } else {
        crate::devmem::backing::protect(ranges, true)
    };
    if r.is_err() {
        let _ = open_pages(ranges);
        each_granule(ranges, |g| trap.unprotected(g));
    }
    r
}

/// `PROT_READ` on title ranges with trap counts armed (reads stay free; CPU writes still trap).
pub(super) fn protect_read(ranges: &[(u64, u64)]) -> Result<(), String> {
    let trap = crate::devmem::trap::ensure().ok_or("no trap")?;
    each_granule(ranges, |g| trap.protected(g));
    let r = reprotect(ranges, true);
    if r.is_err() {
        let _ = open_pages(ranges);
        each_granule(ranges, |g| trap.unprotected(g));
    }
    r
}

/// Title pages read-write again, however they were closed; the trap's counts stay.
pub(super) fn open_pages(ranges: &[(u64, u64)]) -> Result<(), String> {
    if guard::on() {
        guard::open(ranges)
    } else {
        crate::devmem::backing::protect(ranges, false)
    }
}

pub(super) fn unprotect(ranges: &[(u64, u64)]) {
    let _ = open_pages(ranges);
    forget(ranges);
}

/// The trap's counts down, no protection change (the mapping there is not ours any more).
pub(super) fn forget(ranges: &[(u64, u64)]) {
    if guard::on() {
        guard::forget(ranges);
    }
    if uffd::on() {
        uffd::forget(ranges);
    }
    if let Some(trap) = crate::devmem::host::TRAP.get() {
        each_granule(ranges, |g| trap.unprotected(g));
    }
}

/// Merges overlapping or adjacent `(addr, len)` ranges into sorted disjoint spans.
/// Returns `None` when the input is already sorted, non-empty, and disjoint (zero allocations).
fn coalesce_ranges(ranges: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    if ranges.len() <= 1 {
        return ranges.iter().any(|&(_, l)| l == 0).then(Vec::new);
    }
    let mut already_clean = true;
    let mut prev_end = 0u64;
    for (i, &(a, l)) in ranges.iter().enumerate() {
        if l == 0 || (i > 0 && a <= prev_end) {
            already_clean = false;
            break;
        }
        prev_end = a.saturating_add(l);
    }
    if already_clean {
        return None;
    }
    let mut sorted: Vec<(u64, u64)> = ranges.iter().copied().filter(|&(_, l)| l > 0).collect();
    sorted.sort_unstable_by_key(|&(a, _)| a);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (a, l) in sorted {
        let end = a.saturating_add(l);
        match out.last_mut() {
            Some(last) if a <= last.0.saturating_add(last.1) => {
                let last_end = last.0.saturating_add(last.1).max(end);
                last.1 = last_end - last.0;
            }
            _ => out.push((a, l)),
        }
    }
    Some(out)
}

/// `PROT_READ` (`read`) or `PROT_NONE` on title ranges whose trap counts stay as they are.
fn reprotect(ranges: &[(u64, u64)], read: bool) -> Result<(), String> {
    #[cfg(unix)]
    {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::TileProtect);
        let prot = if read { libc::PROT_READ } else { libc::PROT_NONE };
        let coalesced = coalesce_ranges(ranges);
        let target = coalesced.as_deref().unwrap_or(ranges);
        if !read {
            if guard::on() {
                return uffd::close_none_safe(target, true);
            }
            for &(a, l) in target {
                crate::devmem::orphan::note_range(a, l);
                // SAFETY: protected title views of a VRAM chunk (the book's lock is held: no remap
                // races it); a protection change only.
                if unsafe { libc::mprotect(a as *mut _, l as usize, prot) } != 0 {
                    return Err(format!("mprotect {a:#x}+{l:#x}: {}", std::io::Error::last_os_error()));
                }
            }
            if uffd::on() {
                uffd::clear_marked(target);
            }
            return Ok(());
        }
        // `read == true`: prefer `UFFDIO_WRITEPROTECT` on non-guarded pages (read-lock only, zero VMA splits).
        if uffd::on() {
            return uffd::reprotect_read_mixed(target);
        }
        if guard::on() {
            guard::note_closed(target);
        }
        for &(a, l) in target {
            crate::devmem::orphan::note_range(a, l);
            // SAFETY: protected title views of a VRAM chunk (the book's lock is held: no remap
            // races it); a protection change only.
            if unsafe { libc::mprotect(a as *mut _, l as usize, prot) } != 0 {
                return Err(format!("mprotect {a:#x}+{l:#x}: {}", std::io::Error::last_os_error()));
            }
        }
        if guard::on() {
            guard::lift(target);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (ranges, read);
        Err("no read-only snapshots on this host".into())
    }
}

/// Switches already-trapped `PROT_NONE` views to `PROT_READ` (keeps trap counts intact).
pub(super) fn reprotect_read(ranges: &[(u64, u64)]) -> Result<(), String> {
    reprotect(ranges, true)
}

/// Snapshots back to `PROT_NONE` (the next read takes a fresh copy).
pub(super) fn rearm(ranges: &[(u64, u64)]) -> Result<(), String> {
    reprotect(ranges, false)
}

impl Chunk {
    /// A read of `s` (a stretch of one protected view): the work issued so far is waited for, the
    /// stretch's VRAM bytes go into the backing (through our own mapping) and the view becomes
    /// `PROT_READ`. A write still faults and demotes. Answers the bytes written to the backing.
    pub(super) fn snapshot(&self, key_start: u64, s: &victory_devmem::vram::Snap) -> Result<u64, String> {
        use victory_devmem::vram::Mover as _;
        Mover.wait_gpu();
        let mut buf = vec![0u8; s.len as usize];
        self.heap.read_on(device()?, Lane::Transfer, s.off, &mut buf)?;
        let fd = self.fd.fd();
        let base = key_start + s.off;
        let mut written = 0;
        for (b, l) in blocks_to_write(&buf, s.off, GRANULE as usize, &|o, l| is_hole(fd, key_start + o, l)) {
            if !crate::phys::backing_io::write(fd, base + b as u64, &buf[b..b + l]) {
                return Err("map_view".into());
            }
            written += l as u64;
        }
        reprotect(&[(s.va, s.len)], true)?;
        if super::vram_punch::enabled() {
            self.punch.lock().snapshotted(s.off, s.len);
        }
        Ok(written)
    }
}

impl Chunk {
    /// [`Chunk::snapshot`] without the book's lock: under the chunk's gate, so a demotion waits for
    /// it (and re-protecting the view cannot land after the demotion unprotected it). `Ok(None)`:
    /// the chunk went home first, nothing was done.
    pub(super) fn snapshot_gated(&self, key_start: u64, s: &victory_devmem::vram::Snap) -> Result<Option<u64>, String> {
        let _gate = self.gate.lock();
        if self.dead.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(None);
        }
        self.snapshot(key_start, s).map(Some)
    }

    /// [`Chunk::upload_range`] without the book's lock, under the gate. `false`: the chunk is gone.
    pub(super) fn upload_range_gated(&self, start: u64, off: u64, n: u64) -> bool {
        let _gate = self.gate.lock();
        !self.dead.load(std::sync::atomic::Ordering::SeqCst) && self.upload_range(start, off, n).is_ok()
    }
}

/// Staged readback piece.
const PIECE: u64 = 64 << 20;

pub(super) struct Mover;

impl victory_devmem::vram::Mover<Arc<Chunk>> for Mover {
    fn retract(&self, chunk: &Arc<Chunk>, _held: bool) {
        {
            let _gate = chunk.gate.lock();
            chunk.dead.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        // Never waits for the import table (the parked thread may hold it): a busy table takes
        // the change at its next release (`resource::apply_deferred_retracts`).
        super::vram_sparse::retract(chunk);
        let windows = std::mem::take(&mut *chunk.windows.lock());
        for (lo, hi) in windows {
            crate::resource::devmem_retract(lo, hi - lo, false);
        }
    }

    fn wait_gpu(&self) {
        let lanes = crate::devmem::issued_after_backlog();
        if let Some(q) = crate::record::shared() {
            q.wait_lane_value(QueueLane::Graphics, lanes[0]);
            q.wait_lane_value(QueueLane::Compute, lanes[1]);
        }
    }

    fn readback(&self, chunk: &Arc<Chunk>, _backing: u64, start: u64, len: u64) -> Result<u64, String> {
        let dev = device()?;
        let fd = chunk.fd.fd();
        let mut written = 0;
        let mut buf = vec![0u8; PIECE.min(len) as usize];
        let mut off = 0;
        while off < len {
            let n = PIECE.min(len - off);
            let piece = &mut buf[..n as usize];
            chunk.heap.read_on(dev, Lane::Transfer, off, piece)?;
            for (b, l) in blocks_to_write(piece, off, GRANULE as usize, &|o, l| is_hole(fd, start + o, l)) {
                if !crate::phys::backing_io::write(fd, start + off + b as u64, &piece[b..b + l]) {
                    return Err("map_view".into());
                }
                written += l as u64;
            }
            off += n;
        }
        Ok(written)
    }

    fn unprotect(&self, ranges: &[(u64, u64)]) {
        unprotect(ranges);
    }

    fn forget(&self, ranges: &[(u64, u64)]) {
        forget(ranges);
    }

    fn retire(&self, chunk: Arc<Chunk>) {
        let len = chunk.len;
        crate::remap::retire_unlisted(chunk, len);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// The upload of a chunk's initial data reads only what the backing holds: a fresh memfd is all
    /// holes (zero fill, nothing copied, no page committed); written pages are found exactly.
    #[test]
    fn data_ranges_follow_the_memfds_pages() {
        // SAFETY: a fresh memfd of our own.
        let fd = unsafe { libc::memfd_create(c"vram-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        let mib = 1u64 << 20;
        // SAFETY: sizing our own memfd.
        assert_eq!(unsafe { libc::ftruncate(fd, (8 * mib) as i64) }, 0);
        assert!(data_ranges(fd, 0, 8 * mib).is_empty());
        assert!(is_hole(fd, 0, 8 * mib));
        let page = [7u8; 4096];
        for at in [mib, mib + 4096, 5 * mib] {
            // SAFETY: writing 4 KiB inside our own memfd.
            assert_eq!(unsafe { libc::pwrite(fd, page.as_ptr().cast(), 4096, at as i64) }, 4096);
        }
        let d = data_ranges(fd, 0, 8 * mib);
        let covered = |at: u64| d.iter().any(|&(s, l)| s <= at && at < s + l);
        assert!(covered(mib) && covered(mib + 4096) && covered(5 * mib));
        assert!(!covered(3 * mib), "untouched pages stay holes: {d:x?}");
        assert!(is_hole(fd, 2 * mib, mib) && !is_hole(fd, 5 * mib, 4096));
        assert_eq!(data_ranges(fd, 2 * mib, 2 * mib), vec![], "clipped to the asked range");
        // SAFETY: our own descriptor.
        unsafe { libc::close(fd) };
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_and_overlapping_and_skips_clean_input() {
        assert_eq!(coalesce_ranges(&[]), None);
        assert_eq!(coalesce_ranges(&[(0x1000, 0x1000)]), None);
        assert_eq!(coalesce_ranges(&[(0x1000, 0)]), Some(vec![]));
        assert_eq!(coalesce_ranges(&[(0x1000, 0x1000), (0x4000, 0x1000)]), None);
        assert_eq!(
            coalesce_ranges(&[(0x4000, 0x2000), (0x1000, 0x1000), (0x2000, 0x1000), (0x5000, 0x3000), (0x9000, 0)]),
            Some(vec![(0x1000, 0x2000), (0x4000, 0x4000)])
        );
    }
}
