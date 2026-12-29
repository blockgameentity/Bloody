//! Release-worker submission fusion (`VICTORY_SUBMIT_FUSE=1`, default OFF).
//!
//! Live RTX 4090 reports (`s60-emit-slim-v2`, `queue-timeline-1-1.txt`) show:
//! - 35.3 graphics submits/frame with 65.2% having 0–1 command lists (8.1% empty, 57.1% 1 list),
//!   59.5% entering within 50 µs of the previous submit, and 90.8% of `slot_wait` occurring at
//!   ring depth >= 31/32 because every submit burns a ring bank regardless of list count.
//! - Existing `VICTORY_SUBMIT_MERGE` / `VICTORY_XQUEUE_DRAIN_COALESCE` fuse only ~2.5% of submits
//!   because the title emits ~0.87 `Item::Signal`s and ~2.73 bottom-of-pipe `writes` per submit,
//!   and both passes stop on every `Signal` and every non-empty `writes` list.
//!
//! When `VICTORY_SUBMIT_FUSE=1|on|true` is set (no warm needed), this pass replaces drain
//! coalescing on `xqueue-release` and peeks forward along the popped ticket's queue backlog
//! under the same `STATE_LOCK` (zero extra locks):
//! - Crosses `Item::Signal { fence, value }` only when a mergeable `Item::Submit` follows it
//!   (deferred via `Model::attach_fused_signal` and recorded/told in `Live::issued` with the
//!   merged submission's exact issued timeline point — never early, never dropped on failure).
//! - Carries bottom-of-pipe `writes` from both sides in exact order (`prev.writes.append`),
//!   instead of stopping on non-empty `writes`.
//! - Crosses already-covered `Item::Wait` (requiring no extra GPU timeline wait beyond the
//!   ticket's `waits`) and non-label `Item::Wait` self-satisfied by an earlier pending
//!   `Item::Signal` in the same fusion window.
//! - Folds empty `streams` submissions even at `max_lists` (and `queue_issue` skips standalone
//!   empty graphics submits with no waits under the same switch).
//! - Always stops at `Item::Run` (present/callback boundary), unresolved or extra-GPU waits,
//!   lane/queue_kind mismatch, `ahead`, `skin`, `tile_writes`, `max_lists`, and `max_submits`.

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

use smallvec::SmallVec;

use super::batch;
use super::live;
use super::model::{FenceId, Item, Model, Point, Ticket, is_label};
use crate::queue_issue::Pending;

const DEFAULT_MAX_SUBMITS: usize = 16;
const MAX_EMPTY_FOLDS: usize = 64;

static PASSES: AtomicU64 = AtomicU64::new(0);
static FUSED_SUBMITS: AtomicU64 = AtomicU64::new(0);
static FUSED_LISTS: AtomicU64 = AtomicU64::new(0);
static FUSED_EMPTY: AtomicU64 = AtomicU64::new(0);
static FUSED_SIGNALS: AtomicU64 = AtomicU64::new(0);
static FUSED_WAITS: AtomicU64 = AtomicU64::new(0);
static FUSED_WRITES: AtomicU64 = AtomicU64::new(0);
static EMPTY_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STOP_MAX_LISTS: AtomicU64 = AtomicU64::new(0);
static STOP_MAX_SUBMITS: AtomicU64 = AtomicU64::new(0);
static STOP_WAIT: AtomicU64 = AtomicU64::new(0);
static STOP_RUN: AtomicU64 = AtomicU64::new(0);
static STOP_OTHER: AtomicU64 = AtomicU64::new(0);

/// Parses `VICTORY_SUBMIT_FUSE`: default ON (live-proven in `r200-w1-rt-clean`: submits 34.3->21.9/f,
/// `slot_wait` 8.1->0.0 ms/f); `0|off|false` (case-insensitive) disables.
pub(super) fn setting(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether `VICTORY_SUBMIT_FUSE` is requested by the environment (cached).
#[inline]
pub(crate) fn wanted() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_wanted(&ON),
    }
}

#[cold]
fn init_wanted(slot: &AtomicU8) -> bool {
    let on = setting(std::env::var("VICTORY_SUBMIT_FUSE").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Active only when opted in and no call-time diagnostic is enabled.
#[inline]
pub(crate) fn enabled() -> bool {
    wanted()
        && !crate::framecap::armed()
        && !super::dump_gate::blocks_async()
        && !crate::isolator::active()
        && !crate::fence_serial::on()
}

/// Max command lists per fused submission (`VICTORY_SUBMIT_FUSE_MAX_LISTS`, else `merge_max_lists()`).
#[inline]
pub(super) fn max_lists() -> usize {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.load(Relaxed);
    if n != 0 { n } else { init_max_lists(&N) }
}

#[cold]
fn init_max_lists(slot: &AtomicUsize) -> usize {
    let n = std::env::var("VICTORY_SUBMIT_FUSE_MAX_LISTS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(batch::merge_max_lists);
    slot.store(n, Relaxed);
    n
}

/// Max non-empty submissions fused into one ticket (`VICTORY_SUBMIT_FUSE_MAX_SUBMITS`, default 16).
#[inline]
pub(super) fn max_submits() -> usize {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.load(Relaxed);
    if n != 0 { n } else { init_max_submits(&N) }
}

#[cold]
fn init_max_submits(slot: &AtomicUsize) -> usize {
    let n = std::env::var("VICTORY_SUBMIT_FUSE_MAX_SUBMITS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_SUBMITS);
    slot.store(n, Relaxed);
    n
}

/// Records one standalone empty submission skipped in `queue_issue::issue`.
pub(crate) fn note_empty_skipped() {
    EMPTY_SKIPPED.fetch_add(1, Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum StopReason {
    #[default]
    None,
    MaxLists,
    MaxSubmits,
    Wait,
    Run,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FuseStats {
    pub submits: u64,
    pub lists: u64,
    pub empty: u64,
    pub signals: u64,
    pub waits: u64,
    pub writes: u64,
    pub stop: StopReason,
}

/// Process hook wired via `Live::drain_coalesce_with` when `VICTORY_SUBMIT_FUSE=1`.
pub(crate) fn coalesce_live(model: &mut Model<Pending>, ticket: &mut Ticket<Pending>) {
    if !enabled() {
        return;
    }
    let stats = fuse_pending(
        model,
        ticket,
        max_lists(),
        max_submits(),
        live::merge_value_wait_on(),
    );
    if stats.submits > 0 {
        PASSES.fetch_add(1, Relaxed);
        FUSED_SUBMITS.fetch_add(stats.submits, Relaxed);
    }
    if stats.lists > 0 {
        FUSED_LISTS.fetch_add(stats.lists, Relaxed);
    }
    if stats.empty > 0 {
        FUSED_EMPTY.fetch_add(stats.empty, Relaxed);
    }
    if stats.signals > 0 {
        FUSED_SIGNALS.fetch_add(stats.signals, Relaxed);
    }
    if stats.waits > 0 {
        FUSED_WAITS.fetch_add(stats.waits, Relaxed);
    }
    if stats.writes > 0 {
        FUSED_WRITES.fetch_add(stats.writes, Relaxed);
    }
    match stats.stop {
        StopReason::None => {}
        StopReason::MaxLists => {
            STOP_MAX_LISTS.fetch_add(1, Relaxed);
        }
        StopReason::MaxSubmits => {
            STOP_MAX_SUBMITS.fetch_add(1, Relaxed);
        }
        StopReason::Wait => {
            STOP_WAIT.fetch_add(1, Relaxed);
        }
        StopReason::Run => {
            STOP_RUN.fetch_add(1, Relaxed);
        }
        StopReason::Other => {
            STOP_OTHER.fetch_add(1, Relaxed);
        }
    }
}

/// Exported as `submit_fuse.*` in `counters-*.json`.
pub(crate) fn counts() -> [(&'static str, u64); 14] {
    [
        ("enabled", u64::from(wanted())),
        ("passes", PASSES.load(Relaxed)),
        ("submits", FUSED_SUBMITS.load(Relaxed)),
        ("lists", FUSED_LISTS.load(Relaxed)),
        ("empty", FUSED_EMPTY.load(Relaxed)),
        ("signals", FUSED_SIGNALS.load(Relaxed)),
        ("waits", FUSED_WAITS.load(Relaxed)),
        ("writes", FUSED_WRITES.load(Relaxed)),
        ("empty_skipped", EMPTY_SKIPPED.load(Relaxed)),
        ("stopped_max_lists", STOP_MAX_LISTS.load(Relaxed)),
        ("stopped_max_submits", STOP_MAX_SUBMITS.load(Relaxed)),
        ("stopped_wait", STOP_WAIT.load(Relaxed)),
        ("stopped_run", STOP_RUN.load(Relaxed)),
        ("stopped_other", STOP_OTHER.load(Relaxed)),
    ]
}

fn can_fuse_base(prev: &Pending, next: &Pending) -> bool {
    prev.queue_kind == next.queue_kind
        && prev.ahead.is_none()
        && next.ahead.is_none()
        && prev.skin.is_empty()
        && next.skin.is_empty()
        && prev.tile_writes.is_none()
        && next.tile_writes.is_none()
}

/// Appends `next` to `prev`, keeping exact order of command streams, slices, and bottom-of-pipe writes.
fn append_fused(prev: &mut Pending, mut next: Pending) {
    prev.streams.append(&mut next.streams);
    prev.join_slices(&mut next);
    prev.lists += next.lists;
    prev.stamp_ticket = prev.stamp_ticket.max(next.stamp_ticket);
    prev.writes.append(&mut next.writes);
}

#[derive(Clone, Copy)]
enum PendingItem {
    Signal { fence: FenceId, value: u64 },
    Wait { fence: FenceId, value: u64, self_satisfied: bool },
}

/// Fuses eligible backlog items on `ticket.queue` into `ticket`, deferring crossed
/// `Item::Signal`s until `Model::issued_with_tells` runs with the merged ticket's GPU value.
pub(super) fn fuse_pending(
    model: &mut Model<Pending>,
    ticket: &mut Ticket<Pending>,
    max_lists: usize,
    max_submits: usize,
    allow_vw: bool,
) -> FuseStats {
    let mut stats = FuseStats::default();
    if ticket.epoch == 0
        || ticket.payload.ahead.is_some()
        || !ticket.payload.skin.is_empty()
        || ticket.payload.tile_writes.is_some()
    {
        stats.stop = StopReason::Other;
        return stats;
    }
    let ignore_vw = model.precise() && allow_vw;
    if model.last_popped_vw() && !ignore_vw {
        stats.stop = StopReason::Other;
        return stats;
    }
    let queue = ticket.queue;
    let lane = ticket.lane;
    let waits: Point = ticket.waits;
    let first_epoch = ticket.epoch;

    let mut pending_items = SmallVec::<[PendingItem; 8]>::new();
    let mut pending_signals = SmallVec::<[(FenceId, u64); 4]>::new();
    let mut fused_non_empty = 0usize;
    let mut fused_empty = 0usize;
    let mut idx = 0usize;

    loop {
        enum Step {
            Signal { fence: FenceId, value: u64 },
            Wait { fence: FenceId, value: u64, self_satisfied: bool },
            Merge,
        }
        let step = match model.peek_at(queue, idx) {
            None => Err(StopReason::None),
            Some(Item::Run(_)) => Err(StopReason::Run),
            Some(&Item::Signal { fence, value }) => Ok(Step::Signal { fence, value }),
            Some(&Item::Wait { fence, value }) => {
                let self_sat = !is_label(fence)
                    && pending_signals.iter().any(|&(f, v)| f == fence && v >= value);
                if self_sat || model.wait_covered_by_ticket(lane, waits, fence, value).is_some() {
                    Ok(Step::Wait {
                        fence,
                        value,
                        self_satisfied: self_sat,
                    })
                } else {
                    Err(StopReason::Wait)
                }
            }
            Some(Item::Submit {
                lane: next_lane,
                value_wait,
                payload,
                ..
            }) => {
                let vw_ok = ignore_vw || !*value_wait;
                if *next_lane != lane || !vw_ok || !can_fuse_base(&ticket.payload, payload) {
                    Err(StopReason::Other)
                } else if payload.streams.is_empty() {
                    if fused_empty >= MAX_EMPTY_FOLDS {
                        Err(StopReason::MaxSubmits)
                    } else {
                        Ok(Step::Merge)
                    }
                } else if fused_non_empty >= max_submits {
                    Err(StopReason::MaxSubmits)
                } else if ticket.payload.streams.len() + payload.streams.len() > max_lists {
                    Err(StopReason::MaxLists)
                } else {
                    Ok(Step::Merge)
                }
            }
        };

        let item = match step {
            Ok(it) => it,
            Err(reason) => {
                stats.stop = reason;
                break;
            }
        };

        match item {
            Step::Merge => {
                for pi in pending_items.drain(..) {
                    match pi {
                        PendingItem::Signal { fence, value } => {
                            let _ = model.pop_front(queue);
                            model.attach_fused_signal(first_epoch, fence, value);
                            stats.signals += 1;
                        }
                        PendingItem::Wait {
                            fence,
                            value,
                            self_satisfied,
                        } => {
                            let _ = model.pop_front(queue);
                            if !self_satisfied {
                                model.apply_covered_wait(queue, fence, value);
                            }
                            stats.waits += 1;
                        }
                    }
                }
                let Some(Item::Submit { payload, epoch, .. }) = model.pop_front(queue) else {
                    break;
                };
                let added_lists = payload.streams.len() as u64;
                if added_lists == 0 {
                    stats.empty += 1;
                    fused_empty += 1;
                } else {
                    stats.lists += added_lists;
                    fused_non_empty += 1;
                }
                stats.writes += payload.writes.len() as u64;
                stats.submits += 1;
                append_fused(&mut ticket.payload, payload);
                model.attach_coalesced_epoch(first_epoch, epoch);
                idx = 0;
            }
            Step::Signal { fence, value } => {
                pending_signals.push((fence, value));
                pending_items.push(PendingItem::Signal { fence, value });
                idx += 1;
            }
            Step::Wait {
                fence,
                value,
                self_satisfied,
            } => {
                pending_items.push(PendingItem::Wait {
                    fence,
                    value,
                    self_satisfied,
                });
                idx += 1;
            }
        }
    }
    stats
}
