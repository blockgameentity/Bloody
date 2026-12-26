//! What a command list runs under, fixed for as long as it is recorded.
//!
//! A list takes its variant arm from the frame of its first bind and keeps it until it is reset, so
//! binds of one list never mix arms however long it is recorded across. Runtime switches are latched on the
//! recording thread at the same place (`victory_core::ab::live::latch`).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::LazyLock;

use parking_lot::Mutex;
use victory_core::ab::live;

static FRAMES: LazyLock<Mutex<HashMap<usize, u64>>> = LazyLock::new(Default::default);

thread_local! {
    static SCOPE: Cell<Option<u64>> = const { Cell::new(None) };
}

/// List `list` was made or reset: what it records next is a new recording.
pub(crate) fn list_reset(list: usize) {
    live::latch();
    if super::variants::on() {
        FRAMES.lock().remove(&list);
    }
}

/// While held, this thread's variant binds are those of list `list`.
pub(crate) struct Scope(Option<u64>);

impl Drop for Scope {
    fn drop(&mut self) {
        SCOPE.set(self.0);
    }
}

pub(crate) fn list_scope(list: usize) -> Option<Scope> {
    super::variants::on().then(|| scope_at(list, crate::frame::current()))
}

fn scope_at(list: usize, now: u64) -> Scope {
    Scope(SCOPE.replace(Some(*FRAMES.lock().entry(list).or_insert(now))))
}

/// [`list_scope`] for a list's state on a thread that does not record it: `frame` is what
/// [`scoped_frame`] answered at its bind.
pub(crate) fn frame_scope(frame: Option<u64>) -> Option<Scope> {
    let frame = frame?;
    Some(Scope(SCOPE.replace(Some(frame))))
}

/// The frame of the scope in force (`None` with no A/B).
pub(crate) fn scoped_frame() -> Option<u64> {
    SCOPE.get()
}

/// The frame the variant arm of a bind is chosen by.
pub(crate) fn frame_now() -> u64 {
    SCOPE.get().unwrap_or_else(crate::frame::current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_keeps_the_frame_of_its_first_bind_until_reset() {
        let list = 0x1234;
        for (now, want) in [(7, 7), (8, 7), (30, 7)] {
            let _s = scope_at(list, now);
            assert_eq!(frame_now(), want);
        }
        FRAMES.lock().remove(&list);
        let _s = scope_at(list, 31);
        assert_eq!(frame_now(), 31);
        assert!(frame_scope(None).is_none());
        {
            let _submitted = frame_scope(Some(29));
            assert_eq!(scoped_frame(), Some(29));
        }
        assert_eq!(scoped_frame(), Some(31), "the scope around it is back");
    }
}
