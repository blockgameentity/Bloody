//! Submission admission and batching on the title thread.

use super::*;
use super::super::batch;

/// `VICTORY_SUBMIT_ASYNC` (default ON; `=0|off|false` opts out): the title's `ExecuteCommandLists`
/// queues the submission and returns; the release worker issues it, in order, so the title's own
/// work overlaps the slot wait instead of standing in it. Off whenever a diagnostic reads state at
/// the call (frame capture and dump, the isolator, serial fences).
#[inline]
pub fn async_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let enabled = match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_async_on(&ON),
    };
    enabled
        && !crate::framecap::armed()
        && !crate::frame_dump::enabled()
        && !crate::isolator::active()
        && !crate::fence_serial::on()
}

#[cold]
fn init_async_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_SUBMIT_ASYNC").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_SUBMIT_ASYNC_PRESENT=0` keeps a present synchronous with `VICTORY_SUBMIT_ASYNC`: it then
/// waits for its queue's backlog to be issued (at the GPU's pace), which puts the presenting thread back
/// in the wait the async submit removed. Default on with the async submit.
#[inline]
pub fn async_present_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let enabled = match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_async_present_on(&ON),
    };
    enabled && async_on()
}

#[cold]
fn init_async_present_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_SUBMIT_ASYNC_PRESENT").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

// The default leaves 32 generations spare even under the older backlog budget.
// A deferred ticket does not publish: queue_issue flushes the table after slot_wait.
// An explicit larger backlog is bounded by the sparse unbind margin, not slot reuse.
const DEFAULT_SUBS: u64 = 96;
const MAX_SUBS_LIMIT: u64 = 160;
const _: () = {
    assert!(DEFAULT_SUBS + 2 * crate::overlap::MAX_DEPTH as u64 <= victory_vulkan::sanitize_publish::GENERATIONS as u64);
    assert!(DEFAULT_SUBS <= MAX_SUBS_LIMIT);
    assert!(MAX_SUBS_LIMIT < crate::remap::MARGIN / 2);
};

/// Caps on what the title may run ahead by: `(unissued submissions, their root-parameter slices)`.
/// Slices are a quarter of the 65,536-slice ring by default; submissions stay under the
/// `remap` margin for unbinds (`MARGIN / 2`).
#[inline]
pub(super) fn async_caps() -> (u64, u64) {
    static CAPS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *CAPS.get_or_init(|| {
        let read = |name| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        caps(read("VICTORY_SUBMIT_ASYNC_MAX_SUBS"), read("VICTORY_SUBMIT_ASYNC_MAX_SLICES"))
    })
}

fn caps(subs: Option<u64>, slices: Option<u64>) -> (u64, u64) {
    (
        subs.filter(|&n| n > 0).unwrap_or(DEFAULT_SUBS).min(MAX_SUBS_LIMIT),
        slices.filter(|&n| n > 0).unwrap_or(16384),
    )
}

#[test]
fn async_caps_bound_submissions_and_preserve_slice_overrides() {
    assert_eq!(caps(None, None), (96, 16384));
    assert_eq!(caps(Some(0), Some(0)), (96, 16384));
    assert_eq!(caps(Some(64), Some(8192)), (64, 8192));
    assert_eq!(caps(Some(161), None), (160, 16384));
}

impl<P: Send + 'static> Live<P> {
    /// Waits (bounded) until an async submission of `weight` slices fits under the caps, so the
    /// title cannot run so far ahead of the issue that it laps the root-parameter ring.
    fn admit(&self, st: &mut MutexGuard<'_, State<P>>, weight: u64) {
        let (max_subs, max_weight) = async_caps();
        let (n, w) = st.model.unissued();
        ASYNC_MAX_UNISSUED.fetch_max(n + 1, Relaxed);
        ASYNC_MAX_WEIGHT.fetch_max(w.saturating_add(weight), Relaxed);
        if !st.model.over_cap(weight, max_subs, max_weight) {
            return;
        }
        ASYNC_BLOCKS.fetch_add(1, Relaxed);
        let began = Instant::now();
        // A held queue's backlog is what is in the way when a *later* submission of this very thread
        // would lift the hold (a label it writes): wait only briefly then, and go over the cap.
        let limit = if !st.model.has_holds() { Duration::from_millis(2000) } else { Duration::from_millis(20) };
        let deadline = began + limit;
        st.space_waiters += 1;
        while st.model.over_cap(weight, max_subs, max_weight) {
            if self.space.wait_until(st, deadline).timed_out() {
                ASYNC_TIMEOUTS.fetch_add(1, Relaxed);
                break;
            }
        }
        st.space_waiters -= 1;
        ASYNC_BLOCK_US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// `VICTORY_SUBMIT_MERGE_VALUE_WAIT=0|off|false` reverts to refusing to merge
/// submissions tagged `value_wait` even when `VICTORY_LABEL_JOIN` (`precise`) is on.
#[inline]
pub(in crate::record::xqueue) fn merge_value_wait_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_merge_value_wait_on(&ON),
    }
}

#[cold]
fn init_merge_value_wait_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = merge_value_wait_setting(std::env::var("VICTORY_SUBMIT_MERGE_VALUE_WAIT").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

fn merge_value_wait_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false"))
}

/// What `submit_pending` may do with a new submission besides issuing it: the process's switches,
/// or a test's.
#[derive(Clone, Copy, Debug)]
pub(in crate::record::xqueue) struct Mode {
    /// `VICTORY_SUBMIT_ASYNC`: queue every submission for the release worker.
    pub asynchronous: bool,
    /// `VICTORY_SUBMIT_COALESCE`: pair adjacent copy-only submissions.
    pub copy_coalesce: bool,
    /// `VICTORY_SUBMIT_MERGE`: join adjacent unissued submissions of a queue.
    pub merge: bool,
    /// `VICTORY_SUBMIT_MERGE_VALUE_WAIT`: permit merging `value_wait` submissions when `precise`.
    pub merge_value_wait: bool,
    /// The most lists a merged submission holds.
    pub max_lists: usize,
}

impl Mode {
    fn process() -> Mode {
        Mode {
            asynchronous: async_on(),
            copy_coalesce: batch::enabled(),
            merge: batch::merge_enabled(),
            merge_value_wait: merge_value_wait_on(),
            max_lists: batch::merge_max_lists(),
        }
    }
}

impl Live<crate::queue_issue::Pending> {
    /// `Some` = issue it now on this thread; `None` = queued (behind a hold, a backlog, merged into
    /// the tail's ticket, or, with [`async_on`], always).
    pub(crate) fn submit_pending(
        &'static self,
        queue: QueueId,
        lane: QueueLane,
        value_wait: bool,
        payload: crate::queue_issue::Pending,
    ) -> Option<Ticket<crate::queue_issue::Pending>> {
        self.submit_pending_in(Mode::process(), queue, lane, value_wait, payload)
    }

    /// [`submit_pending`](Self::submit_pending) under an explicit `mode` (the process's, or a test's).
    pub(in crate::record::xqueue) fn submit_pending_in(
        &'static self,
        mode: Mode,
        queue: QueueId,
        lane: QueueLane,
        value_wait: bool,
        payload: crate::queue_issue::Pending,
    ) -> Option<Ticket<crate::queue_issue::Pending>> {
        let Mode { asynchronous, copy_coalesce, merge, merge_value_wait, max_lists } = mode;
        let copies = copy_coalesce && !value_wait && batch::eligible(&payload);
        let allow_vw = self.precise && merge_value_wait;
        let merging = merge && (!value_wait || allow_vw);
        let mergeable = copies || merging;
        if !asynchronous && !mergeable {
            return self.submit(queue, lane, value_wait, payload);
        }
        let weight = payload.slices.len() as u64 + 1;
        let mut st = self.st();
        if asynchronous {
            self.admit(&mut st, weight);
        }
        if mergeable
            && let Some((prev, prev_vw, epoch)) = st.model.merge_tail(queue, lane, value_wait, allow_vw)
        {
            // Every adjacent pair is checked here under the model lock. At pop time
            // the same pair can only be wider or have additional writes. Popping
            // through a Wait, Signal or callback would lose its ordering boundary.
            // Already queued and kicked. No new epoch is needed: the old one
            // remains outstanding until the single combined ticket issues.
            if copies && batch::eligible(prev) && prev.queue_kind == payload.queue_kind {
                batch::append(prev, payload);
                st.model.charge_merge(epoch, weight);
                COALESCED.fetch_add(1, Relaxed);
                return None;
            }
            if merging && batch::mergeable(prev, &payload, max_lists) {
                MERGED.fetch_add(1, Relaxed);
                MERGED_LISTS.fetch_add(payload.streams.len() as u64, Relaxed);
                batch::append_merged(prev, payload);
                *prev_vw |= value_wait;
                st.model.charge_merge(epoch, weight);
                return None;
            }
        }
        if asynchronous {
            ASYNC_SUBMITS.fetch_add(1, Relaxed);
            st.model.submit_deferred(queue, lane, value_wait, payload, weight);
            self.kick(&mut st);
            return None;
        }
        let admit = st.model.submit_weighted(queue, lane, value_wait, payload, if present::defer_wanted() { weight } else { 0 });
        self.kick(&mut st);
        match admit {
            Admit::Now(t) => Some(t),
            Admit::Held => None,
        }
    }
}

#[cfg(test)]
impl<P: Send + 'static> Live<P> {
    pub(in crate::record::xqueue) fn unissued(&self) -> (u64, u64) {
        self.st().model.unissued()
    }

    /// The tail submission of `queue`'s backlog, read through `f` (tests).
    pub(in crate::record::xqueue) fn with_tail<R>(&self, queue: QueueId, lane: QueueLane, f: impl FnOnce(&mut P) -> R) -> Option<R> {
        let mut st = self.st();
        st.model.merge_tail(queue, lane, false, false).map(|(p, _, _)| f(p))
    }

    /// [`Self::with_tail`], allowing a `value_wait` tail when `self.precise` is on (tests).
    pub(in crate::record::xqueue) fn with_tail_vw<R>(&self, queue: QueueId, lane: QueueLane, allow_vw: bool, f: impl FnOnce(&mut P) -> R) -> Option<R> {
        let mut st = self.st();
        st.model.merge_tail(queue, lane, false, allow_vw).map(|(p, _, _)| f(p))
    }
}

#[test]
fn merge_value_wait_defaults_on_with_zero_rollback() {
    assert!(merge_value_wait_setting(None));
    assert!(merge_value_wait_setting(Some("1")));
    for off in ["0", " off ", "false"] {
        assert!(!merge_value_wait_setting(Some(off)));
    }
}
