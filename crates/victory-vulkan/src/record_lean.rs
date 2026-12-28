//! `VICTORY_RECORD_LEAN=1` (off; runtime, no warm): the same `vkCmd*` calls for less of our own time a command.
//!
//! Three things the recorder did for every command or every list:
//! - the indirect clamp's plan was asked up to three times a command through a hash map
//!   (`crate::indirect_clamp::index` answers from a flat table);
//! - the barrier ledger built its starting state entry by entry for each list, a few commands long or not, and
//!   tried every stage column where the first that fits decides (`crate::title_barrier`'s ledger);
//! - a dispatch hint was cloned twice (four locked adds) to be looked at once
//!   (`crate::indirect_clamp::replay`).
//!
//! `record_lean/tests.rs` compares every call of random lists with the switch on and off.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static ON: AtomicU8 = AtomicU8::new(0);

/// The switch.
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = std::env::var("VICTORY_RECORD_LEAN")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the switch as given on this thread.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(on));
    let out = f();
    FORCED.set(before);
    out
}

#[cfg(test)]
mod tests;
