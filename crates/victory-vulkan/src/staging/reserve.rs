//! Staging ring reservation, timeline-based retirement, and one-off overflow
//! allocation (split out of `mod.rs` for the line cap).

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

use super::memory::HostBuffer;
use super::plan::{self, Plan};
use super::{
    BIG_FRACTION, BYTES, Home, Job, MAY_WAIT, OVERFLOW_BYTES, OVERFLOW_LIVE_BYTES,
    OVERFLOW_PEAK_BYTES, OVERFLOW_RECLAIMED, OVERFLOW_RECLAIMED_BYTES, OVERFLOWS, Overflow,
    REFUSED, RING_HIGH, RING_WAIT, Staged, StagedBuffer, State, Uploads, WAITS,
};
use crate::device::Device;

pub(super) fn oldest_sealed_overflow(overflow: &[Overflow]) -> Option<u64> {
    overflow.iter().filter_map(|o| o.value).min()
}

pub(super) fn needs_retire(used: u64, capacity: u64, sealed_overflow: Option<u64>) -> bool {
    sealed_overflow.is_some() || used > capacity / 2
}

#[inline]
fn record_ring_high(used: u64) {
    if used > RING_HIGH.load(Relaxed) {
        RING_HIGH.fetch_max(used, Relaxed);
    }
}

impl Uploads {
    #[inline]
    pub(super) fn observed_done(&self) -> u64 {
        self.last_seen_done.load(Relaxed)
    }

    pub(super) fn poll_done(&self) -> Result<u64, String> {
        let fresh = self.timeline.value()?;
        let prev = self.last_seen_done.fetch_max(fresh, Relaxed);
        Ok(fresh.max(prev))
    }

    fn retire_locked(state: &mut State, done: u64) -> Vec<Arc<HostBuffer>> {
        state.ring.retire(done);
        let mut gone = Vec::new();
        let mut at = 0;
        while at < state.overflow.len() {
            let o = &state.overflow[at];
            // `strong_count == 1`: the writer that made it has let go.
            if o.value.is_some_and(|v| v <= done) && Arc::strong_count(&o.buffer) == 1 {
                let o = state.overflow.swap_remove(at);
                state.overflow_bytes -= o.buffer.size().min(state.overflow_bytes);
                gone.push(o.buffer);
            } else {
                at += 1;
            }
        }
        OVERFLOW_LIVE_BYTES.store(state.overflow_bytes, Relaxed);
        gone
    }

    fn destroy_overflow(&self, gone: Vec<Arc<HostBuffer>>) -> (u64, u64) {
        let mut freed_n = 0u64;
        let mut freed_bytes = 0u64;
        for buffer in gone {
            if let Some(buffer) = Arc::into_inner(buffer) {
                freed_n += 1;
                freed_bytes = freed_bytes.saturating_add(buffer.size());
                // SAFETY: timeline passed the copy that read it; list held the only handle.
                unsafe { buffer.destroy(&self.device) };
            }
        }
        if freed_n > 0 {
            OVERFLOW_RECLAIMED.fetch_add(freed_n, Relaxed);
            OVERFLOW_RECLAIMED_BYTES.fetch_add(freed_bytes, Relaxed);
        }
        (freed_n, freed_bytes)
    }

    /// Frees what the timeline has passed; returns `(freed_overflow_buffers, freed_bytes)`.
    pub fn reclaim_completed(&self) -> (u64, u64) {
        let Ok(done) = self.poll_done() else {
            return (0, 0);
        };
        let gone = {
            let mut state = self.state.lock();
            Self::retire_locked(&mut state, done)
        };
        if gone.is_empty() {
            return (0, 0);
        }
        self.destroy_overflow(gone)
    }

    /// Frees what the timeline has passed.
    fn retire(&self) {
        let _ = self.reclaim_completed();
    }

    /// A range of `plan.size` bytes: from the ring, or a one-off buffer.
    pub(super) fn reserve(&self, device: &Device, plan: &Plan) -> Result<Staged, String> {
        let size = plan.size;
        let big = size > self.ring.size() / BIG_FRACTION;
        if !big {
            let known_done = self.observed_done();
            let (fast_slot, used, gone, need_poll) = {
                let mut state = self.state.lock();
                let sealed_ov = oldest_sealed_overflow(&state.overflow);
                let mut gone = Vec::new();
                if sealed_ov.is_some_and(|v| v <= known_done)
                    || state.ring.oldest_value().is_some_and(|v| v <= known_done)
                {
                    gone = Self::retire_locked(&mut state, known_done);
                }
                let sealed_ov = oldest_sealed_overflow(&state.overflow);
                let need = needs_retire(state.ring.used(), self.ring.size(), sealed_ov);
                let slot = state.ring.alloc(size, plan.align);
                let used = state.ring.used();
                (slot, used, gone, slot.is_none() || need)
            };
            if !gone.is_empty() {
                self.destroy_overflow(gone);
            }
            if let Some(slot) = fast_slot {
                record_ring_high(used);
                if need_poll {
                    self.retire();
                }
                return Ok(Staged {
                    buffer: StagedBuffer::Ring,
                    offset: slot.offset,
                    home: Home::Ring { id: slot.id },
                });
            }
            self.retire();
            let started = Instant::now();
            let mut waited = false;
            loop {
                let (slot, used, oldest) = {
                    let mut state = self.state.lock();
                    let slot = state.ring.alloc(size, plan.align);
                    (slot, state.ring.used(), state.ring.oldest_value())
                };
                if let Some(slot) = slot {
                    record_ring_high(used);
                    return Ok(Staged {
                        buffer: StagedBuffer::Ring,
                        offset: slot.offset,
                        home: Home::Ring { id: slot.id },
                    });
                }
                if !MAY_WAIT.with(Cell::get) || started.elapsed() >= RING_WAIT {
                    break;
                }
                if !waited {
                    waited = true;
                    WAITS.fetch_add(1, Relaxed);
                }
                match oldest {
                    Some(v) => {
                        let _ = self.timeline.wait_up_to(v, Duration::from_millis(2));
                    }
                    None => std::thread::sleep(Duration::from_micros(200)),
                }
                self.retire();
            }
        } else {
            self.retire();
        }
        self.overflow(device, size)
    }

    /// A one-off host buffer of `size` bytes, if the cap allows.
    fn overflow(&self, device: &Device, size: u64) -> Result<Staged, String> {
        {
            let state = self.state.lock();
            if state.overflow_bytes + size > self.overflow_max {
                REFUSED.fetch_add(1, Relaxed);
                return Err(format!(
                    "staging ring full and {} MiB of one-off buffers in flight (VICTORY_STAGING_OVERFLOW_MIB)",
                    state.overflow_bytes >> 20
                ));
            }
        }
        // Allocated outside the lock (a vkAllocateMemory is milliseconds).
        let buffer = Arc::new(HostBuffer::new(device, size)?);
        let mut state: parking_lot::MutexGuard<'_, State> = self.state.lock();
        let id = state.next_overflow;
        state.next_overflow += 1;
        state.overflow_bytes += buffer.size();
        let live = state.overflow_bytes;
        state.overflow.push(Overflow {
            id,
            buffer: Arc::clone(&buffer),
            value: None,
        });
        OVERFLOW_LIVE_BYTES.store(live, Relaxed);
        OVERFLOW_PEAK_BYTES.fetch_max(live, Relaxed);
        OVERFLOWS.fetch_add(1, Relaxed);
        OVERFLOW_BYTES.fetch_add(size, Relaxed);
        Ok(Staged {
            buffer: StagedBuffer::Overflow(buffer),
            offset: 0,
            home: Home::Overflow { id },
        })
    }

    pub(super) fn seal(&self, home: &Home, value: u64) {
        let mut state = self.state.lock();
        match *home {
            Home::Ring { id } => state.ring.seal(id, value),
            Home::Overflow { id } => {
                if let Some(o) = state.overflow.iter_mut().find(|o| o.id == id) {
                    o.value = Some(value);
                }
            }
        }
    }

    /// Writes the rows, records the copy and puts it on the queue.
    pub(super) fn copy(&self, device: &Device, job: Job<'_>) -> Result<(), String> {
        let staged = self.reserve(device, &job.plan)?;
        let written = (|| {
            // SAFETY: the ring hands this range to this call alone, and the
            // GPU reads it only after the submission below.
            let dst = unsafe { staged.buffer(self).bytes_mut(staged.offset, job.plan.size) }
                .ok_or_else(|| "the staging range is outside its buffer".to_owned())?;
            plan::copy_rows(&job.plan, job.src, dst)
                .ok_or_else(|| "the source is shorter than its rows".to_owned())
        })();
        let sent = written.and_then(|()| self.submit_copy(device, &job, &staged));
        let is_overflow = matches!(staged.home, Home::Overflow { .. });
        let result = match sent {
            Ok(value) => {
                self.seal(&staged.home, value);
                BYTES.fetch_add(job.plan.size, Relaxed);
                Ok(())
            }
            Err(e) => {
                // Never submitted: free at once.
                self.seal(&staged.home, 0);
                Err(e)
            }
        };
        // Drop the local `Arc<HostBuffer>` handle before attempting prompt overflow reclaim.
        drop(staged);
        if is_overflow && (result.is_err() || crate::blocks::mem_slim_v3()) {
            let _ = self.reclaim_completed();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::needs_retire;

    #[test]
    fn needs_retire_skips_unsealed_overflow_and_low_ring_usage() {
        let cap = 128 << 20;
        assert!(!needs_retire(0, cap, None));
        assert!(!needs_retire(cap / 2, cap, None));
        assert!(needs_retire(cap / 2 + 1, cap, None));
        assert!(needs_retire(0, cap, Some(42)));
    }
}
