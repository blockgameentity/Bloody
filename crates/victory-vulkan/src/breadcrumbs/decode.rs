//! What a list's four marker words say about its tracked commands (no device).

use super::{BOTTOM, ENTERED, TAG, TOP, WORDS};

/// One ring slot's words as read from the marker buffer.
pub type Slot = [u32; WORDS];

/// Where one list of a stuck submission is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListState {
    /// The slot was armed for this submission (else its words are another's: nothing known).
    pub armed: bool,
    /// The GPU reached the list.
    pub entered: bool,
    /// Tracked commands that finished (with everything before them).
    pub finished: usize,
    /// The last of those, by command index.
    pub last_finished: Option<u32>,
    /// Started (reached `TOP_OF_PIPE`) and not finished, by command index, in order.
    pub in_flight: Vec<u32>,
    /// Tracked commands never reached.
    pub never: usize,
    /// The first of those, by command index.
    pub first_never: Option<u32>,
}

/// Classifies `tracked` (the list's tracked command indices, ascending) by `slot`'s words,
/// for the submission at timeline `value`.
pub fn decode(value: u64, slot: Slot, tracked: &[u32]) -> ListState {
    let tag = value as u32;
    let mut s = ListState { armed: slot[TAG] == tag, ..ListState::default() };
    if !s.armed {
        return s;
    }
    s.entered = slot[ENTERED] == tag;
    // Markers are `index + 1`; 0 = none written. Without `entered` nothing ran.
    let (top, bottom) = if s.entered { (slot[TOP], slot[BOTTOM]) } else { (0, 0) };
    for &index in tracked {
        let mark = index.wrapping_add(1);
        if mark <= bottom {
            s.finished += 1;
            s.last_finished = Some(index);
        } else if mark <= top {
            s.in_flight.push(index);
        } else {
            s.never += 1;
            s.first_never.get_or_insert(index);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: u64 = 0x1_0000_2433;

    fn slot(entered: bool, top: u32, bottom: u32) -> Slot {
        [V as u32, if entered { V as u32 } else { 0 }, top, bottom]
    }

    #[test]
    fn finished_in_flight_and_never_are_split_at_the_two_markers() {
        // Tracked commands 2, 5, 9, 12, 20; 5 finished, 9 and 12 started.
        let s = decode(V, slot(true, 13, 6), &[2, 5, 9, 12, 20]);
        assert!(s.armed && s.entered);
        assert_eq!((s.finished, s.last_finished), (2, Some(5)));
        assert_eq!(s.in_flight, vec![9, 12]);
        assert_eq!((s.never, s.first_never), (1, Some(20)));
    }

    #[test]
    fn a_list_the_gpu_never_reached_has_every_command_never_started() {
        let s = decode(V, slot(false, 0, 0), &[1, 2, 3]);
        assert!(s.armed && !s.entered);
        assert_eq!((s.finished, s.in_flight.len(), s.never), (0, 0, 3));
        // Stale words of an earlier submission of the slot do not count without `entered`.
        let s = decode(V, [V as u32, 7, 99, 99], &[1, 2, 3]);
        assert_eq!((s.finished, s.never), (0, 3));
    }

    #[test]
    fn a_slot_armed_for_another_submission_says_nothing() {
        let s = decode(V + 1, slot(true, 13, 6), &[2, 5]);
        assert!(!s.armed);
        assert_eq!(s, ListState::default());
    }

    #[test]
    fn entered_but_nothing_started_is_all_never() {
        let s = decode(V, slot(true, 0, 0), &[0, 4]);
        assert_eq!((s.never, s.first_never, s.in_flight.len()), (2, Some(0), 0));
    }

    #[test]
    fn a_finished_list_has_nothing_in_flight() {
        let s = decode(V, slot(true, 41, 41), &[0, 10, 40]);
        assert_eq!((s.finished, s.last_finished, s.never), (3, Some(40), 0));
        assert!(s.in_flight.is_empty());
    }
}
