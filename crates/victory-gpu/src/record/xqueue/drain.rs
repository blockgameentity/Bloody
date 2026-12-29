//! Release-worker drain coalescing (`VICTORY_XQUEUE_DRAIN_COALESCE=1`, default OFF).
//!
//! When `xqueue-release` pops an `Issue` ticket from a queue's backlog, this pass
//! peeks at the remaining front of that same queue's backlog (under the same model
//! lock, zero extra lock acquisitions) and folds adjacent non-signaling,
//! non-waiting submissions on the same queue and lane into the outgoing ticket so
//! they share one `vkQueueSubmit2` and one ring bank.
//!
//! Soundness invariants (preserving exact order, fences, and value waits):
//! - Never crosses `Item::Signal` or `Item::Run` (fence and callback boundaries).
//! - Stops at any unresolved `Item::Wait`, or any resolved `Item::Wait` whose
//!   point would require an additional GPU timeline wait beyond the ticket's waits.
//! - Stops as soon as the merged ticket carries pending `writes` (never delays
//!   bottom-of-pipe label writes behind later submissions).
//! - Respects `batch::mergeable` (`queue_kind`, no `ahead`/`skin`/`tile_writes`,
//!   `merge_max_lists` cap), except empty `streams` submissions with no writes,
//!   skin events, tile ledgers, or `ahead` may always fold to eliminate empty
//!   signal-only submits.
//! - Respects `value_wait`: merges when neither side waits on a value, or when
//!   `model.precise()` (`VICTORY_LABEL_JOIN`) and `merge_value_wait_on()` are both on.
//! - Keeps every coalesced submission's epoch in `Model`'s outstanding map until
//!   the merged ticket finishes issuing, so `unissued()`, `gate()`, and `passed()`
//!   stay exact.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::batch;
use super::live;
use super::model::{Item, Model, Ticket};
use crate::queue_issue::Pending;

static COALESCED_SUBMITS: AtomicU64 = AtomicU64::new(0);
static COALESCED_LISTS: AtomicU64 = AtomicU64::new(0);
static COALESCED_EMPTY: AtomicU64 = AtomicU64::new(0);
static COALESCED_WAITS: AtomicU64 = AtomicU64::new(0);

/// Whether `VICTORY_XQUEUE_DRAIN_COALESCE` is enabled (default ON; `0|off|false` disables).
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
    let on = setting(std::env::var("VICTORY_XQUEUE_DRAIN_COALESCE").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(super) fn setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false"))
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

/// What a single drain-coalesce pass folded into the outgoing ticket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DrainStats {
    pub submits: u64,
    pub lists: u64,
    pub empty: u64,
    pub waits: u64,
}

/// Process hook wired via `Live::drain_coalesce_with`.
pub(crate) fn coalesce_live(model: &mut Model<Pending>, ticket: &mut Ticket<Pending>) {
    if !enabled() {
        return;
    }
    let stats = coalesce_pending(
        model,
        ticket,
        batch::merge_max_lists(),
        live::merge_value_wait_on(),
    );
    if stats.submits > 0 {
        COALESCED_SUBMITS.fetch_add(stats.submits, Relaxed);
    }
    if stats.lists > 0 {
        COALESCED_LISTS.fetch_add(stats.lists, Relaxed);
    }
    if stats.empty > 0 {
        COALESCED_EMPTY.fetch_add(stats.empty, Relaxed);
    }
    if stats.waits > 0 {
        COALESCED_WAITS.fetch_add(stats.waits, Relaxed);
    }
}

pub(super) fn counts() -> [(&'static str, u64); 4] {
    [
        ("drain_coalesced_submits", COALESCED_SUBMITS.load(Relaxed)),
        ("drain_coalesced_lists", COALESCED_LISTS.load(Relaxed)),
        ("drain_coalesced_empty", COALESCED_EMPTY.load(Relaxed)),
        ("drain_coalesced_waits", COALESCED_WAITS.load(Relaxed)),
    ]
}

fn can_coalesce_pending(prev: &Pending, next: &Pending, max_lists: usize) -> bool {
    if batch::mergeable(prev, next, max_lists) {
        return true;
    }
    // An empty submission adds zero command buffers and zero ring slots, so it
    // can fold even when `prev` is already at `max_lists`.
    prev.queue_kind == next.queue_kind
        && prev.ahead.is_none()
        && next.ahead.is_none()
        && prev.writes.is_empty()
        && next.writes.is_empty()
        && prev.skin.is_empty()
        && next.skin.is_empty()
        && prev.tile_writes.is_none()
        && next.tile_writes.is_none()
        && next.streams.is_empty()
}

/// Folds eligible adjacent backlog items on `ticket.queue` into `ticket`.
/// Called with `model` locked immediately after `Model::next_with_vw` popped `ticket`.
pub(super) fn coalesce_pending(
    model: &mut Model<Pending>,
    ticket: &mut Ticket<Pending>,
    max_lists: usize,
    allow_vw: bool,
) -> DrainStats {
    let mut stats = DrainStats::default();
    if ticket.payload.ahead.is_some()
        || !ticket.payload.writes.is_empty()
        || !ticket.payload.skin.is_empty()
        || ticket.payload.tile_writes.is_some()
    {
        return stats;
    }
    let ignore_vw = model.precise() && allow_vw;
    if model.last_popped_vw() && !ignore_vw {
        return stats;
    }
    let queue = ticket.queue;
    let lane = ticket.lane;
    let waits = ticket.waits;
    let first_epoch = ticket.epoch;
    loop {
        enum Step {
            Stop,
            MergeSubmit,
            FoldWait(super::model::Point),
        }
        let step = match model.peek_front(queue) {
            None => Step::Stop,
            Some(Item::Signal { .. } | Item::Run(_)) => Step::Stop,
            Some(Item::Wait { fence, value }) => {
                match model.wait_covered_by_ticket(lane, waits, *fence, *value) {
                    Some(point) => Step::FoldWait(point),
                    None => Step::Stop,
                }
            }
            Some(Item::Submit {
                lane: next_lane,
                value_wait,
                payload,
                ..
            }) => {
                let vw_ok = ignore_vw || !*value_wait;
                if *next_lane == lane
                    && vw_ok
                    && can_coalesce_pending(&ticket.payload, payload, max_lists)
                {
                    Step::MergeSubmit
                } else {
                    Step::Stop
                }
            }
        };
        match step {
            Step::Stop => break,
            Step::FoldWait(_) => {
                if let Some(Item::Wait { fence, value }) = model.pop_front(queue) {
                    model.apply_covered_wait(queue, fence, value);
                    stats.waits += 1;
                }
            }
            Step::MergeSubmit => {
                let Some(Item::Submit {
                    payload,
                    epoch,
                    ..
                }) = model.pop_front(queue)
                else {
                    break;
                };
                let added_lists = payload.streams.len() as u64;
                if added_lists == 0 {
                    stats.empty += 1;
                } else {
                    stats.lists += added_lists;
                }
                stats.submits += 1;
                let has_writes = !payload.writes.is_empty();
                batch::append_merged(&mut ticket.payload, payload);
                model.attach_coalesced_epoch(first_epoch, epoch);
                if has_writes {
                    // Never fold past pending bottom-of-pipe writes.
                    break;
                }
            }
        }
    }
    stats
}
