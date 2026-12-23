//! Whether storage textures are remembered (`VICTORY_STAMP_MEMO_STORAGE`, on; `=0` = every stamp of one the whole way).
//!
//! w238: `stamp_memo.refused` 1.41M, nearly all of them storage views, each a whole stamp of ~2.6 us (the view decode, the
//! map of storage slots behind one mutex) though the title binds the same few views to many dispatches of a frame.

#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_STORAGE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cold]
fn init(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_MEMO_STORAGE").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STORAGE.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(&ON),
    }
}

/// A placed storage texture whose memory lost its device address since: the whole stamp may tag its word (`texbuf`).
/// (A sampled one notes its address as the owner; a buffer has no key.)
#[inline]
pub(super) fn lost_address(m: &super::Memo, dev: u64) -> bool {
    dev == 0 && m.target >= 0x10000 && m.keys[0] != 0 && m.owner_note == 0
}
