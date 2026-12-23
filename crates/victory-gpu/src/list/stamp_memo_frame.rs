//! One whole stamp per texture record and frame, not one per thread (`VICTORY_STAMP_MEMO_FRAME_SHARE`, on; `=0` =
//! every thread its own).
//!
//! A texture the CPU may rewrite in place, and every sampled texture of a resource object, goes the whole way at the
//! first stamp of a frame: the residency touch, the stale mark, the rewritten check. Those checks are the process's,
//! not the thread's (`placed_volatile::rewritten` answers once a frame whoever asks), and the thread that ran them has
//! put its answer, with the frame, in the shared level. w238: `stamp_memo.miss_frame` 2.03M, ~2.6 us each, on five
//! job threads that bind the same materials.
//!
//! An answer of this frame is taken only for the same table entry (free count) and the same images (keys and their
//! retire counts, which the caller has just compared with the global ones, as the dirty marks): what the thread's own
//! entry would be held to after a whole stamp of its own.

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

use super::{Memo, shared};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_FRAME_SHARE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cold]
fn init(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO_FRAME_SHARE").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FRAME_SHARE.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(&ON),
    }
}

/// The answer another thread's stamp of `m`'s record left in frame `now`. `m` is this thread's entry of an earlier
/// frame, its free count and retire counts found current.
pub(super) fn adopt(m: &Memo, now: u64) -> Option<Memo> {
    if !enabled() || !shared::enabled() {
        return None;
    }
    let mut theirs = shared::get(m.words)?;
    if theirs.frame != now || theirs.frees != m.frees || theirs.keys != m.keys || theirs.epochs != m.epochs {
        return None;
    }
    // The same address: this thread's proof of it (a tile, a generation) is as good as it was.
    if theirs.target == m.target && theirs.dev == m.dev && theirs.size == m.size {
        theirs.tile = m.tile;
        if theirs.gens == u64::MAX {
            theirs.gens = m.gens;
        }
    }
    Some(theirs)
}
