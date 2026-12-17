//! The second half of `ExecuteCommandLists`: a submission the cross-queue
//! model (`crate::record::xqueue`) let go, recorded and handed to its lane.
//!
//! The first half (`crate::queue::submit_to_vulkan`) runs at the title's call:
//! its lists' streams, the root arguments, the lane. This half runs then too,
//! unless the title queue is held behind a `Wait` whose `Signal` has not come:
//! then it runs later, on the `xqueue-release` thread, in the queue's order.
//! Everything that reads title memory for the GPU's sake at submission
//! (indirect arguments, the capture, the frame dump) is done here, so a held
//! submission sees what the title wrote before releasing it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_vulkan::stream::Stream;

use crate::record::QueueLane;
use crate::record::xqueue::model::{Point, Ticket};

mod failed;

/// A title submission between its call and its issue.
pub(crate) struct Pending {
    pub streams: Vec<Stream>,
    pub queue_kind: u32,
    pub lists: usize,
    /// Root-parameter slices its lists wrote: stamped with the carrier at issue.
    pub slices: Vec<(u32, u64)>,
    /// `ExecuteCommandLists` time (Unix us) when the queue timeline is kept.
    pub enter_us: Option<u64>,
    /// Title time since the previous `ExecuteCommandLists` returned (us), same condition.
    pub between_us: u64,
    /// Bottom-of-pipe writes of its lists, done once it is issued (`VICTORY_VALUE_WAIT_HOLD`).
    pub writes: Vec<(u64, crate::queue::Written, usize)>,
    /// What its lists do with the ped skinning output (`crate::skin_order`, diagnostics).
    pub skin: Vec<crate::skin_order::Event>,
}

/// The lane of index `l` (0 graphics, 1 compute).
fn lane_of(l: usize) -> QueueLane {
    if l == 0 { QueueLane::Graphics } else { QueueLane::Compute }
}

/// The release worker's entry: issues a ticket on the process's queue.
pub(crate) fn issue_released(t: Ticket<Pending>) {
    match crate::record::shared() {
        Some(shared) => issue(shared, t),
        None => tracing::warn!("xqueue: a released submission found no queue"),
    }
}

/// Per-lane FIFO submission turn: preserves strict `k -> k+1` order across
/// `slot_wait` and `vkQueueSubmit` without holding `SUBMITTING` during `slot_wait`.
struct LaneOrder {
    next: AtomicU64,
    active: parking_lot::Mutex<u64>,
    cv: parking_lot::Condvar,
}

impl LaneOrder {
    const fn new() -> Self {
        Self { next: AtomicU64::new(0), active: parking_lot::Mutex::new(0), cv: parking_lot::Condvar::new() }
    }

    fn acquire(&self) -> TurnGuard<'_> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        let mut active = self.active.lock();
        while *active != ticket {
            self.cv.wait(&mut active);
        }
        TurnGuard { order: self, ticket }
    }
}

struct TurnGuard<'a> {
    order: &'a LaneOrder,
    ticket: u64,
}

impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.order.active.lock();
        debug_assert_eq!(*active, self.ticket);
        *active = self.ticket + 1;
        self.order.cv.notify_all();
    }
}

static GRAPHICS_ORDER: LaneOrder = LaneOrder::new();
static COMPUTE_ORDER: LaneOrder = LaneOrder::new();

/// Records and submits `t` on its lane, after its cross-lane waits.
pub(crate) fn issue(shared: &'static crate::record::Shared, t: Ticket<Pending>) {
    let Ticket { queue, lane, waits, payload, epoch } = t;
    let Pending { streams, queue_kind, lists, slices, enter_us, between_us, writes, skin } = payload;
    let xq = shared.xq();
    let mut streams = crate::args_snap::inject(shared.device(), streams);
    let is_compute = lane == QueueLane::Compute;
    let dump_seq = crate::frame_dump::record_submission(&streams, if is_compute { "compute" } else { "direct" });
    crate::framecap::on_submission(queue_kind, is_compute, &streams);
    let table_watch = if is_compute { None } else { crate::table_watch::gather(&streams) };
    // Hold per-lane turn across slot_wait + submit so k+1 never overtakes k or
    // reads stale bank state, while keeping SUBMITTING free during slot_wait.
    let slot_wait = crate::counters::time(crate::counters::Stage::SlotWait);
    let _turn = if is_compute { COMPUTE_ORDER.acquire() } else { GRAPHICS_ORDER.acquire() };
    let pending = if is_compute {
        shared.lock_compute().and_then(|comp| comp.slot_wait(streams.len()))
    } else {
        shared.lock().slot_wait(streams.len())
    };
    // Our own work between the call and the wait for a ring slot (publish, streams, injection).
    let prep_us = enter_us.map_or(0, |e| crate::queue_timeline::unix_us().saturating_sub(e));
    let waited_at = std::time::Instant::now();
    let slot_result = pending.map(|p| p.wait());
    slot_wait.done();
    let wait_us = waited_at.elapsed().as_micros() as u64;
    if let Some(Err(e)) = slot_result {
        tracing::warn!(%e, ?lane, "a slot wait outside the queue lock failed; the submission waits under it");
    }
    // Per-lane submit lock acquired AFTER slot_wait so GPU waits never stall
    // shown_async / dump_async / framecap or other SUBMITTING waiters.
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let _submitting = if is_compute { crate::record::COMPUTE_SUBMITTING.lock() } else { crate::record::SUBMITTING.lock() };
    locking.done();
    // The graphics submission lock orders scene mutations, including lists
    // held by a cross-queue wait. Imports may need the recorder lock themselves.
    #[cfg(target_arch = "x86_64")]
    let scene = if !is_compute && crate::dxr_host::enabled() && !crate::isolator::active() {
        crate::dxr_record::submit::prepare(shared.device(), &mut streams)
    } else { None };
    let mut sems = smallvec::SmallVec::<[victory_vulkan::command::Sem; 1]>::new();
    for (l, &v) in waits.iter().enumerate() {
        if let Some(sem) = shared.wait_sem(lane_of(l), v) {
            sems.push(sem);
        }
    }
    let locking = crate::counters::time(crate::counters::Stage::SubmitLock);
    let mut recorder = if is_compute {
        match shared.lock_compute() {
            Some(g) => g,
            None => shared.lock(),
        }
    } else {
        shared.lock()
    };
    locking.done();
    victory_vulkan::sanitize::flush_if_dirty();
    // The queue value the card has completed, for what waits on it after the
    // locks are let go (`crate::texcopy`).
    let mut completed = None;
    let mut issued_at = None;
    let exec_at = std::time::Instant::now();
    let executing = crate::counters::time(crate::counters::Stage::Execute);
    let executed = recorder.execute_streams_with_waits(&streams, &sems);
    executing.done();
    let exec_us = exec_at.elapsed().as_micros() as u64;
    match executed {
        Ok(value) => {
            // What a remap retired is freed once both queues are past it
            // (`crate::remap`); noted before the model lets a remap gate pass.
            if is_compute {
                crate::remap::note_compute_issued(value);
            } else {
                crate::remap::note_issued(value);
            }
            victory_vulkan::slice_carry::carried(&slices, lane.index(), value);
            xq.issued(queue, lane, epoch, waits, Some(value));
            crate::skin_order::issued(skin, value);
            issued_at = Some(value);
            if let Some(w) = table_watch {
                crate::table_watch::issued(w, value);
            }
            crate::texcopy::issued_on(is_compute, value, &streams);
            crate::frame_dump::dispatches::note_value(dump_seq, value);
            crate::args_snap::issued_on(is_compute, value, &streams);
            crate::img_dump::issued_on(is_compute, value, &streams);
            if let Ok(done) = recorder.completed() {
                let other = if is_compute { QueueLane::Graphics } else { QueueLane::Compute };
                let other_done = shared.completed_for(other).unwrap_or(if is_compute { 0 } else { u64::MAX });
                let (gfx_done, comp_done) = if is_compute { (other_done, done) } else { (done, other_done) };
                crate::remap::release_with_compute(gfx_done, comp_done);
                completed = Some(done);
                if let Some(enter_us) = enter_us {
                    let behind = value.saturating_sub(1).saturating_sub(done);
                    crate::queue_timeline::submitted(is_compute, value, enter_us, wait_us, exec_us, streams.len(), behind, prep_us, between_us);
                    crate::queue_timeline::waited(is_compute, value, waits);
                }
            }
            say_submitted(&streams, lists, value, lane);
        }
        Err(e) => {
            xq.issued(queue, lane, epoch, waits, None);
            failed::log_failure(&streams, lists, &e);
        }
    }
    // Levels the card finished writing are read into their images with the
    // queue and the submission lock let go: a walk of a texture's memory.
    drop(recorder);
    #[cfg(target_arch = "x86_64")]
    if let (Some(batch), Some(value)) = (scene, issued_at) {
        batch.finish(value);
    }
    #[cfg(target_arch = "x86_64")]
    if !is_compute && crate::dxr_host::enabled() && let Some(done) = completed {
        crate::dxr_record::submit::retire(done);
    }
    drop(_submitting);
    // Its lists' values, now that what precedes them on the lane is issued: a queue held for
    // one of them runs on (`VICTORY_VALUE_WAIT_HOLD`).
    // The title sees them in memory then too, or, with fences told after the GPU
    // (`VICTORY_FENCE_ASYNC`), when the card has passed this submission: it recycles memory by them.
    let later = issued_at.filter(|_| !writes.is_empty() && crate::fence_async::wanted());
    if let Some(value) = later {
        crate::fence_async::note_in_flight(&writes);
        crate::fence_async::write_after(if is_compute { [0, value] } else { [value, 0] }, writes.clone());
    }
    for (at, what, bytes) in writes {
        if later.is_none() {
            what.write(at as *mut u8, bytes);
        }
        if let crate::queue::Written::Value(v) = what {
            crate::list::value_wait_diag::wrote(at, v);
            let mask = if bytes == 8 { u64::MAX } else { 0xFFFF_FFFF };
            xq.cpu_reached(crate::list::label_fence(at, bytes == 8), v & mask);
        }
    }
    if let Some(done) = completed {
        crate::texcopy::completed_on(is_compute, done);
        crate::args_snap::completed_on(is_compute, done);
        crate::img_dump::completed_on(is_compute, done);
    }
}

/// The first few submissions and every 4096th, with what they are made of.
fn say_submitted(streams: &[Stream], lists: usize, value: u64, lane: QueueLane) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 4 && !n.is_multiple_of(4096) {
        return;
    }
    let commands: usize = streams.iter().map(|s| s.len()).sum();
    // What the frame is *made of*, not only how long it is: a submission of
    // 630 draws with no pipeline bound and no render pass open records 630
    // draws and shows nothing, and the count alone cannot tell that apart from
    // a frame that works.
    let mut kinds: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
    for stream in streams {
        for (kind, n) in stream.counts() {
            *kinds.entry(kind).or_insert(0) += n;
        }
    }
    let kinds: Vec<String> = kinds.into_iter().map(|(kind, n)| format!("{kind}={n}")).collect();
    tracing::info!(lists, commands, value, ?lane, composition = %kinds.join(","), "frame submitted on Vulkan");
}

/// Tells `fence := value` for a queue `Signal` whose work is `point`: at once,
/// or once the GPU has passed `point` (`crate::fence_async`), or after a drain
/// (`VICTORY_FENCE_SERIALIZE`).
pub(crate) fn tell_fence(fence: usize, value: u64, point: Point) {
    if crate::fence_serial::on() {
        crate::fence_serial::drain();
    } else if crate::fence_async::wanted() && crate::fence_async::defer_point(fence, value, point) {
        return;
    }
    crate::fence::set_if_live(fence, value);
}

#[cfg(test)]
mod tests {
    use super::LaneOrder;

    #[test]
    fn lane_order_enforces_strict_fifo_without_blocking_submitting() {
        static ORDER: LaneOrder = LaneOrder::new();
        static SUBMITTING: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let entered = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
        let (tx0, rx0) = std::sync::mpsc::channel();
        let (tx1, rx1) = std::sync::mpsc::channel();
        let e0 = entered.clone();
        let h0 = std::thread::spawn(move || {
            let _turn = ORDER.acquire();
            tx0.send(()).unwrap();
            // Simulate slot_wait without holding SUBMITTING.
            rx1.recv().unwrap();
            let _sub = SUBMITTING.lock();
            e0.lock().push(0u32);
        });
        rx0.recv().unwrap();
        // While h0 is waiting in slot_wait, SUBMITTING must remain immediately acquirable.
        assert!(SUBMITTING.try_lock().is_some());
        let e1 = entered.clone();
        let h1 = std::thread::spawn(move || {
            let _turn = ORDER.acquire();
            let _sub = SUBMITTING.lock();
            e1.lock().push(1u32);
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        // h1 cannot overtake h0 even though SUBMITTING is uncontended.
        assert!(entered.lock().is_empty());
        tx1.send(()).unwrap();
        h0.join().unwrap();
        h1.join().unwrap();
        assert_eq!(*entered.lock(), vec![0, 1]);
    }

    #[test]
    fn lane_order_preserves_multi_thread_fifo_across_turns() {
        static ORDER: LaneOrder = LaneOrder::new();
        let finished = std::sync::Arc::new(parking_lot::Mutex::new(Vec::new()));
        let (first_tx, first_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let f0 = finished.clone();
        let h0 = std::thread::spawn(move || {
            let _turn = ORDER.acquire();
            first_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            f0.lock().push(0u32);
        });
        first_rx.recv().unwrap();

        let mut queued = Vec::new();
        for id in 1..=4u32 {
            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
            let f = finished.clone();
            let h = std::thread::spawn(move || {
                ack_tx.send(()).unwrap();
                let _turn = ORDER.acquire();
                f.lock().push(id);
            });
            ack_rx.recv().unwrap();
            // Give each thread a moment to acquire its ticket sequentially in test order.
            std::thread::sleep(std::time::Duration::from_millis(5));
            queued.push(h);
        }

        release_tx.send(()).unwrap();
        h0.join().unwrap();
        for h in queued {
            h.join().unwrap();
        }
        assert_eq!(*finished.lock(), vec![0, 1, 2, 3, 4]);
    }
}
