//! `quiet`: for timings, the calls of this thread are not written down (formatting a call costs far more
//! than recording it). The stubs look before they format.

use std::cell::Cell;

thread_local! {
    static QUIET: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn on() -> bool {
    QUIET.get()
}

/// Whether the calls this thread makes from here on go nowhere.
pub(crate) fn quiet(on: bool) {
    QUIET.set(on);
}
