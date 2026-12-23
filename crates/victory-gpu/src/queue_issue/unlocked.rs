//! `VICTORY_ISSUE_UNLOCKED` (default on, `=0` restores the old order): work an issue did while it held the queue
//! lock and the lane's submit lock that does not need them.
//!
//! Every thread that touches the device takes the queue lock (texture uploads, pipeline builds, screenshots), and
//! the submit lock orders the title's scene changes against a submission. The issue path held both across:
//!
//! - **freeing the retired imports and buffers the GPU had passed** (`remap::release_with_compute`): dropping an
//!   import is a driver call (`vkFreeMemory`, a `vkDestroyBuffer`, an unmap), so a frame that retires a few
//!   hundred of them stood the thread asking for the queue lock behind all of them. What is due is still decided
//!   under the locks (the guard-table unlisting and the gates are ordered against this submission); only the
//!   drop moves behind them, and off the submitting thread (`remap_free`, `VICTORY_RETIRE_FREE_THREAD`);
//! - **the full scan of every stream for tagged copies** (`texcopy::issued_on`) in a run that never registered one
//!   (`VICTORY_COPY_MEMORY` is off by default): the scan can find nothing then.

/// Whether the issue path does the above.
#[inline]
pub(super) fn on() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_on(&ON),
    }
}

#[cold]
fn init_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = !std::env::var("VICTORY_ISSUE_UNLOCKED").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}
