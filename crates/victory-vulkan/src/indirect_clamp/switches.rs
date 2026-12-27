//! The switches of the clamp's coalescing, each on by default and undone by `=0|off|false`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

fn read(slot: &AtomicU8, name: &str) -> bool {
    match slot.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = !std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
            slot.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// `VICTORY_CLAMP_JOIN`: a span of indirect dispatches goes on over the title's barriers, clears and
/// pass edges (`precise` only); only a writer of a later record ends it.
pub(crate) fn join() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_JOIN")
}

/// `VICTORY_CLAMP_PRE_ONCE`: the drain in front of a batch orders what it names, so the next batch
/// does not wait for the same work again.
pub(crate) fn pre_once() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_PRE_ONCE")
}

/// `VICTORY_CLAMP_PRE_RANGES`: a dispatch whose write set is known is waited for only when it may
/// have written one of the batch's records, and one dropped for its null pipeline not at all.
pub(crate) fn pre_ranges() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_PRE_RANGES")
}

/// `VICTORY_CLAMP_SHARE`: the batches in front of one command share a barrier on either side, and
/// both go to the driver with whatever else is pending there.
pub(crate) fn share() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_SHARE")
}

/// `VICTORY_BARRIER_NULL_WORK`: a dispatch or draw the recorder drops for its null pipeline parts
/// nothing: no pass is ended for it, the barriers on its two sides are one batch, a run of indirect
/// draws and a span of indirect dispatches go on over it.
pub fn through_null() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_BARRIER_NULL_WORK")
}

/// `VICTORY_CLAMP_MERGE`: later clamp batches (mesh, vertex draw, or dispatch) move back onto an
/// earlier batch anchor when nothing in between can write any of their records, sharing one pre
/// barrier, one pipeline bind, and one post barrier.
pub(crate) fn merge() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_MERGE")
}

/// `VICTORY_CLAMP_BIG_TABLE`: passes with more than 13 slots or multiple batches sharing an anchor
/// run as one compute dispatch reading a device-buffer table from an upload ring (default on,
/// `=0` keeps the 13-slot push-constant table per batch).
pub(crate) fn big_table() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_BIG_TABLE")
}

/// `VICTORY_CLAMP_DEDUP`: reuse an already-clamped ring copy when an indirect command reads the
/// same source range and nothing in between may have written it (default on, `=0` clamps again).
pub(crate) fn dedup() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read(&ON, "VICTORY_CLAMP_DEDUP")
}

fn read_off(slot: &AtomicU8, name: &str) -> bool {
    match slot.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = std::env::var(name).is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
            slot.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// `VICTORY_CLAMP_PRE_TIGHT`: tighten clamp tracking by ignoring commands that write no buffer
/// memory, feeding `CopyMemory`'s post-run barrier back to `Ahead`, and allowing `hoist::merge`
/// and `dedup` across image-only copies/clears and `BeginRendering` (default off, `=1` enables).
pub(crate) fn pre_tight() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read_off(&ON, "VICTORY_CLAMP_PRE_TIGHT")
}

/// `VICTORY_CLAMP_LAZY_POST`: defer the clamp's `POST` barrier (`COMPUTE -> DRAW_INDIRECT`)
/// until a redirected indirect consumer or render-pass open, coalescing consecutive clamp passes,
/// eliding `POST` when subsumed by a title barrier, and merging it into pass-open barriers
/// (default off, `=1` enables).
pub(crate) fn lazy_post() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    read_off(&ON, "VICTORY_CLAMP_LAZY_POST")
}


