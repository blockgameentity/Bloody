//! The title-memory [`Host`]: mprotect on every view, staged copies through
//! `victory_vulkan::device_heap::DeviceHeap`, import-table publish/retract.
//!
//! Rules this file keeps (a violation deadlocks the service thread or corrupts
//! data): it never reads or writes title memory by its title address (the pages
//! are PROT_NONE): bytes go through a fresh shared mapping of the backing memfd
//! (`phys::map_view`); GPU waits are timeline waits on the values issued before the retract (no queue lock, no idle).

use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::arena::Slot;
use victory_devmem::exec::{Host, Mark};
use crate::record::QueueLane;
use victory_devmem::park::Trap;
use victory_vulkan::device_heap::DeviceHeap;

/// One arena heap of device-local memory.
pub(crate) const HEAP_BYTES: u64 = 256 << 20;

static VIEWS: OnceLock<fn(u64, u64) -> Vec<(u64, u64)>> = OnceLock::new();
pub(crate) static TRAP: OnceLock<Trap> = OnceLock::new();

pub(crate) fn set_views(f: fn(u64, u64) -> Vec<(u64, u64)>) {
    let _ = VIEWS.set(f);
}

pub(crate) fn have_views() -> bool {
    VIEWS.get().is_some()
}

/// A heap made once and used under `heaps`' lock; its handles are plain ids and a mapping it never touches.
struct SendHeap(DeviceHeap);
// SAFETY: see above; every use is under the host's mutex.
unsafe impl Send for SendHeap {}

/// Where a promoted granule's bytes live in the backing memfd: taken from the title's books at upload and
/// used by the readback, so the fault path never asks the books (a faulting thread may hold their lock).
type Backing = (std::sync::Arc<super::backing::Held>, u64, u64);

pub(crate) struct TitleHost {
    heaps: Mutex<Vec<SendHeap>>,
    backing: Mutex<std::collections::BTreeMap<u64, Backing>>,
}

impl TitleHost {
    /// `(backing id, backing offset)` of each granule of `va..va+len` recorded at upload.
    fn pages(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        let b = self.backing.lock();
        (va..va + len).step_by(GRANULE as usize).filter_map(|g| b.get(&(g / GRANULE)).map(|&(_, at, id)| (id, at))).collect()
    }

    pub(crate) fn new() -> TitleHost {
        TitleHost { heaps: Mutex::new(Vec::new()), backing: Mutex::new(Default::default()) }
    }
}

fn device() -> Option<&'static victory_vulkan::device::Device> {
    crate::record::shared().map(|q| q.device())
}


fn each_granule(ranges: &[(u64, u64)], mut f: impl FnMut(u64)) {
    for &(a, l) in ranges {
        for g in (a..a + l).step_by(GRANULE as usize) {
            f(g);
        }
    }
}

impl TitleHost {
    /// Records the backing (fd, offset, id) of every granule of `va..va+len` from the books, as `upload` does.
    fn record_backing(&self, va: u64, len: u64) -> Result<(), String> {
        let mut done = 0;
        while done < len {
            let run = crate::phys::run_at(va + done).ok_or("not physical pages")?;
            let n = (run.va + run.len - (va + done)).min(len - done);
            let at = run.offset + (va + done - run.va);
            let owned = super::backing::Held::of(&run)?;
            let mut b = self.backing.lock();
            for g in (va + done..va + done + n).step_by(GRANULE as usize) {
                b.insert(g / GRANULE, (owned.clone(), at + (g - (va + done)), run.backing));
            }
            done += n;
        }
        Ok(())
    }

    /// Writes `bytes` into the backing pages of the granules starting at `va` (never by the title address).
    fn write_pages(&self, va: u64, bytes: &[u8]) -> Result<(), String> {
        for (i, chunk) in bytes.chunks(GRANULE as usize).enumerate() {
            let g = (va + i as u64 * GRANULE) / GRANULE;
            let (fd, at, _) = self.backing.lock().get(&g).cloned().ok_or("no backing recorded for the granule")?;
            let page = at & !4095;
            let view = crate::phys::map_view(fd.fd(), page, (at - page) + chunk.len() as u64, 4096).ok_or("map_view")?;
            // SAFETY: the view maps `(at - page) + len` bytes, shared and writable.
            let out = unsafe { std::slice::from_raw_parts_mut(view.ptr.add((at - page) as usize), chunk.len()) };
            out.copy_from_slice(chunk);
        }
        Ok(())
    }
}

impl Host for TitleHost {
    fn prepare_texture(&self, va: u64, len: u64) -> Result<(), String> {
        self.record_backing(va, len)
    }

    fn forget_texture(&self, id: u64) {
        super::texrel::forget(id);
    }

    fn restore_texture(&self, id: u64, va: u64, len: u64) -> Result<(), String> {
        super::texrel::restore(id, va, len, &|at, bytes| self.write_pages(at, bytes))
    }

    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        let mut v = VIEWS.get().map_or_else(Vec::new, |f| f(va, len));
        if !v.iter().any(|&(a, l)| a <= va && va + len <= a + l) {
            v.push((va, len));
        }
        v
    }

    fn protect_none(&self, r: &[(u64, u64)]) -> Result<(), String> {
        let trap = TRAP.get().ok_or("no trap")?;
        // The count goes up first: a fault right after the mprotect must find it.
        each_granule(r, |g| trap.protected(g));
        let res = super::backing::protect(r, true);
        if res.is_err() {
            // A partial failure closed the pages before the one that failed: open them again (the caller must not
            // unprotect after an `Err`: the counts are already given back here).
            let _ = super::backing::protect(r, false);
            each_granule(r, |g| trap.unprotected(g));
        }
        res
    }

    fn unprotect(&self, r: &[(u64, u64)]) -> Result<(), String> {
        let res = super::backing::protect(r, false);
        if let Some(trap) = TRAP.get() {
            each_granule(r, |g| trap.unprotected(g));
        }
        res
    }

    fn upload(&self, va: u64, len: u64, slot: Slot) -> Result<(), String> {
        let dev = device().ok_or("no device")?;
        let mut heaps = self.heaps.lock();
        while heaps.len() <= slot.heap as usize {
            heaps.push(SendHeap(DeviceHeap::new(dev, HEAP_BYTES)?));
        }
        let mut done = 0;
        while done < len {
            let run = crate::phys::run_at(va + done).ok_or("not physical pages")?;
            let n = (run.va + run.len - (va + done)).min(len - done);
            let at = run.offset + (va + done - run.va);
            let page = at & !4095;
            {
                let owned = super::backing::Held::of(&run)?;
                let mut b = self.backing.lock();
                for g in (va + done..va + done + n).step_by(GRANULE as usize) {
                    b.insert(g / GRANULE, (owned.clone(), at + (g - (va + done)), run.backing));
                }
            }
            let view = crate::phys::map_view(run.fd, page, (at - page) + n, 4096).ok_or("map_view")?;
            // SAFETY: the view maps `(at - page) + n` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(view.ptr.add((at - page) as usize), n as usize) };
            heaps[slot.heap as usize].0.upload(dev, slot.offset + done, bytes)?;
            done += n;
        }
        Ok(())
    }

    fn readback(&self, slot: Slot, va: u64, len: u64) -> Result<(), String> {
        let dev = device().ok_or("no device")?;
        let heaps = self.heaps.lock();
        let heap = &heaps.get(slot.heap as usize).ok_or("no such heap")?.0;
        // Never `phys::run_at` here: that takes the title memory books' lock, which the faulting
        // thread may hold. The backing was recorded at upload.
        let mut done = 0;
        while done < len {
            let g = (va + done) / GRANULE;
            let (fd, at, _) = self.backing.lock().remove(&g).ok_or("no backing recorded for the granule")?;
            let n = GRANULE.min(len - done);
            let page = at & !4095;
            let view = crate::phys::map_view(fd.fd(), page, (at - page) + n, 4096).ok_or("map_view")?;
            // SAFETY: the view maps `(at - page) + n` bytes, shared and writable.
            let out = unsafe { std::slice::from_raw_parts_mut(view.ptr.add((at - page) as usize), n as usize) };
            heap.read(dev, slot.offset + done, out)?;
            done += n;
        }
        Ok(())
    }

    fn publish(&self, va: u64, len: u64, slot: Slot) {
        let heaps = self.heaps.lock();
        let (buffer, address, _) = heaps[slot.heap as usize].0.placement();
        crate::resource::devmem_publish(va, len, buffer, address + slot.offset, slot.offset);
    }

    fn retract(&self, va: u64, len: u64, may_wait: bool) {
        crate::resource::devmem_retract(va, len, may_wait);
    }

    fn mark(&self) -> Mark {
        Mark { lanes: crate::devmem::issued(), epoch: crate::devmem::epochs().retract(), drained: false }
    }

    fn wait(&self, m: Mark) {
        if let Some(q) = crate::record::shared() {
            // What was queued but not issued when the mark was taken is not in `m.lanes`.
            let now = crate::devmem::issued_after_backlog();
            q.wait_lane_value(QueueLane::Graphics, m.lanes[0].max(now[0]));
            q.wait_lane_value(QueueLane::Compute, m.lanes[1].max(now[1]));
        }
    }

    fn exclude(&self, va: u64, len: u64) {
        for (id, at) in self.pages(va, len) {
            crate::phys::clip::exclude(id, at, GRANULE);
        }
    }

    fn include(&self, va: u64, len: u64) {
        for (id, at) in self.pages(va, len) {
            crate::phys::clip::include(id, at, GRANULE);
        }
    }

    fn unpin(&self, va: u64, len: u64) -> bool {
        // Retire the chunks that cover the pages (their windows leave the table, the buffer is freed
        // once the GPU is past it) and report true only when the driver really let go.
        let Some((size, align)) = crate::phys::chunk_geometry() else { return false };
        self.pages(va, len).into_iter().all(|(id, at)| crate::phys::clip::retire_over(id, at, GRANULE, size, align))
    }

    fn punch(&self, va: u64, len: u64) -> Result<(), String> {
        let b = self.backing.lock();
        for g in (va..va + len).step_by(GRANULE as usize) {
            let (fd, at, _) = b.get(&(g / GRANULE)).ok_or("no backing recorded")?;
            super::backing::punch(fd, *at, GRANULE)?;
        }
        Ok(())
    }

    fn reached(&self, m: &mut Mark) -> bool {
        let settled = super::settle::settle(
            m,
            |e| crate::devmem::epochs().drained(e),
            crate::record::xqueue::gate,
            crate::record::xqueue::passed,
            crate::devmem::issued,
        );
        if !settled {
            return false;
        }
        let Some(q) = crate::record::shared() else { return true };
        let ok = |lane, v: u64| v == 0 || q.completed_for(lane).is_none_or(|c| c >= v);
        ok(QueueLane::Graphics, m.lanes[0]) && ok(QueueLane::Compute, m.lanes[1])
    }
}
