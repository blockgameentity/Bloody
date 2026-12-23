//! The label path of the process's queue (`VICTORY_LABEL_JOIN`, see `model::labels`): the title's in-list
//! value waits ordered against the submissions that write their labels.
//!
//! A hold on a label ends when the writer's submission is *issued* (handed to Vulkan with its timeline
//! value), not when the GPU has run it and not when a poll sees memory: [`Live::label_written`] is
//! called from `crate::queue_issue::issue` for every label write of the issued submission, and the
//! waiter then carries a GPU wait on the writer's point. The poll stays for labels no recorded
//! write reaches (a CPU write, or a list the title has not submitted yet); `xqueue.label_hold_*` say
//! how many holds still fall to it and why.
//!
//! Writer and waiter name the label by address *and width* (`crate::list::label_fence`): a 32-bit
//! write and a 64-bit wait of the same address were two fences, so no write ever ended that hold but
//! the poll (w198: every wait is 64-bit, `write32` is the title's usual label write). A write now
//! also tells the other width's fence, with the value a wait of that width would read.

use std::sync::atomic::Ordering::SeqCst;

use super::*;
use crate::list::{label_fence, label_value};

/// `VICTORY_LABEL_JOIN` (default on, `=0` = the old CPU-poll release; the older `VICTORY_LABEL_POINTS=0`
/// does the same): label writes record the point of the submission that carried them, and waits on a
/// label join it instead of following everything the other lane issued.
#[inline]
pub fn label_join_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_label_join_on(&ON),
    }
}

#[cold]
fn init_label_join_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let flag = |name: &str| std::env::var(name).ok().map(|v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = flag("VICTORY_LABEL_JOIN").or_else(|| flag("VICTORY_LABEL_POINTS")).unwrap_or(true);
    if !on {
        tracing::info!("VICTORY_LABEL_JOIN=0: a hold on a label ends by the CPU (issue of the writer or the poll), with no GPU wait on the writer");
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_LABEL_JOIN_WAIT` (default on, `=0` off): a label wait whose writer ran on the waiter's own
/// lane carries a GPU timeline wait on the writer's value too.
#[inline]
pub fn label_wait_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_label_wait_on(&ON),
    }
}

#[cold]
fn init_label_wait_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_LABEL_JOIN_WAIT").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(super) static LABEL_WRITES: AtomicU64 = AtomicU64::new(0);
pub(super) static LABEL_WRITES_W32: AtomicU64 = AtomicU64::new(0);
pub(super) static LABEL_CROSS_RELEASED: AtomicU64 = AtomicU64::new(0);
pub(super) static LABEL_CROSS_POINTS: AtomicU64 = AtomicU64::new(0);
pub(super) struct AtomicLabelStats {
    gpu_waits: AtomicU64,
    holds_wide: AtomicU64,
    holds_fence: AtomicU64,
    holds_off: AtomicU64,
    holds_no_writer: AtomicU64,
    holds_value_pending: AtomicU64,
    resolved_at_wait: AtomicU64,
    evicted: AtomicU64,
}

impl AtomicLabelStats {
    pub(super) const fn new() -> Self {
        Self {
            gpu_waits: AtomicU64::new(0),
            holds_wide: AtomicU64::new(0),
            holds_fence: AtomicU64::new(0),
            holds_off: AtomicU64::new(0),
            holds_no_writer: AtomicU64::new(0),
            holds_value_pending: AtomicU64::new(0),
            resolved_at_wait: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
        }
    }

    pub(super) fn store(&self, s: super::super::model::LabelStats) {
        self.gpu_waits.store(s.gpu_waits, Relaxed);
        self.holds_wide.store(s.holds_wide, Relaxed);
        self.holds_fence.store(s.holds_fence, Relaxed);
        self.holds_off.store(s.holds_off, Relaxed);
        self.holds_no_writer.store(s.holds_no_writer, Relaxed);
        self.holds_value_pending.store(s.holds_value_pending, Relaxed);
        self.resolved_at_wait.store(s.resolved_at_wait, Relaxed);
        self.evicted.store(s.evicted, Relaxed);
    }

    pub(super) fn load(&self) -> super::super::model::LabelStats {
        super::super::model::LabelStats {
            gpu_waits: self.gpu_waits.load(Relaxed),
            holds_wide: self.holds_wide.load(Relaxed),
            holds_fence: self.holds_fence.load(Relaxed),
            holds_off: self.holds_off.load(Relaxed),
            holds_no_writer: self.holds_no_writer.load(Relaxed),
            holds_value_pending: self.holds_value_pending.load(Relaxed),
            resolved_at_wait: self.resolved_at_wait.load(Relaxed),
            evicted: self.evicted.load(Relaxed),
        }
    }
}

pub(super) static LSTATS: AtomicLabelStats = AtomicLabelStats::new();

/// Submissions between making their label values visible (memory, or `fence_async::note_in_flight`)
/// and [`Live::label_written`] recording the point that carried them.
static PUBLISHING: AtomicU64 = AtomicU64::new(0);

/// Held by an issue from before its label values can be read until [`Live::label_written`] was told of
/// all of them. A reader that sees such a value meanwhile knows no writer for it: the poll would end the
/// hold, and a new wait would be met, with no GPU wait on the writer's point. While one is alive neither
/// takes a label's visible value; `label_written` ends the hold, or the next poll does. (Telling the point
/// first is no way out: the waiter could then issue a newer write of the label, which this one overwrites.)
pub struct Publishing(());

impl Publishing {
    pub fn begin() -> Self {
        PUBLISHING.fetch_add(1, SeqCst);
        Publishing(())
    }
}

impl Drop for Publishing {
    fn drop(&mut self) {
        PUBLISHING.fetch_sub(1, SeqCst);
    }
}

/// Whether the value read of `fence` may be one whose writer is not recorded yet. Ask with the model
/// locked, after the read: a write published before that has its point in the model.
pub(super) fn unattributed(fence: FenceId) -> bool {
    fence as u64 >> 63 == 1 && PUBLISHING.load(SeqCst) > 0
}

impl<P: Send + 'static> Live<P> {
    /// A label write of `bytes` (4 or 8) of `value` at `at` was done by a submission just issued at
    /// `point` (`None`: it failed). Ends the holds it meets, for a waiter of either width, with the
    /// writer's point.
    pub fn label_written(&'static self, at: u64, bytes: usize, value: u64, point: Option<Point>) {
        if !self.precise && HOLDING.load(Relaxed) == 0 {
            return;
        }
        let wide = bytes == 8;
        let mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
        let own = label_fence(at, wide);
        // A waiter of the other width reads what the label holds now: the low half of a 64-bit write for
        // a 32-bit wait, memory's high half beside a 32-bit write for a 64-bit one.
        let other = label_fence(at, !wide);
        let cross = label_value(other);
        let mut st = self.st();
        let mut ended = 0;
        for (n, (fence, v)) in [Some((own, value & mask)), cross.map(|v| (other, v))].into_iter().flatten().enumerate() {
            let mut now = 0;
            if let Some(p) = point {
                now += st.model.label_issued(fence, v, p);
                if n == 0 {
                    LABEL_POINTS.fetch_add(1, Relaxed);
                } else {
                    LABEL_CROSS_POINTS.fetch_add(1, Relaxed);
                }
            }
            if HOLDING.load(Relaxed) > 0 {
                now += st.model.cpu_reached(fence, v);
            }
            if n == 0 {
                LABEL_RELEASED.fetch_add(now, Relaxed);
            } else {
                LABEL_CROSS_RELEASED.fetch_add(now, Relaxed);
            }
            ended += now;
        }
        LABEL_WRITES.fetch_add(1, Relaxed);
        if !wide {
            LABEL_WRITES_W32.fetch_add(1, Relaxed);
        }
        if ended > 0 {
            released_now();
            self.kick(&st);
        }
    }

    /// Whether a recorded write already reaches `fence >= value` (a wait on it resolves without a hold).
    pub fn label_known(&self, fence: FenceId, value: u64) -> bool {
        self.precise && self.st().model.label_known(fence, value)
    }
}

/// `xqueue.label_*`.
pub(super) fn counts() -> Vec<(&'static str, u64)> {
    let s = LSTATS.load();
    vec![
        ("label_writes", LABEL_WRITES.load(Relaxed)),
        ("label_writes_w32", LABEL_WRITES_W32.load(Relaxed)),
        ("label_holds_w64", s.holds_wide),
        ("label_cross_points", LABEL_CROSS_POINTS.load(Relaxed)),
        ("label_cross_released", LABEL_CROSS_RELEASED.load(Relaxed)),
        ("label_gpu_waits", s.gpu_waits),
        ("label_resolved_at_wait", s.resolved_at_wait),
        ("label_hold_no_writer", s.holds_no_writer),
        ("label_hold_value_pending", s.holds_value_pending),
        ("label_hold_label_off", s.holds_off),
        ("label_hold_fence", s.holds_fence),
        ("label_evicted", s.evicted),
    ]
}
