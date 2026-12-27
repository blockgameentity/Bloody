use super::*;

const WORDS: &[(u32, u64)] = &[(0, 0x1000), (64, 7)];

fn held() -> Last {
    let mut last = Last::empty();
    last.set((0x10, 3), 9, WORDS, 2048, (2, 5));
    last
}

#[test]
fn the_same_words_of_the_same_recording_keep_the_slice() {
    assert_eq!(held().find((0x10, 3), 9, WORDS, |_| 5), Some(2048));
}

#[test]
fn anything_that_differs_writes_a_slice() {
    let last = held();
    // Another list, a list reset since, another guard table.
    assert_eq!(last.find((0x20, 3), 9, WORDS, |_| 5), None);
    assert_eq!(last.find((0x10, 4), 9, WORDS, |_| 5), None);
    assert_eq!(last.find((0x10, 3), 8, WORDS, |_| 5), None);
    // A changed word, a word less, a word more.
    assert_eq!(last.find((0x10, 3), 9, &[(0, 0x1000), (64, 8)], |_| 5), None);
    assert_eq!(last.find((0x10, 3), 9, &WORDS[..1], |_| 5), None);
    assert_eq!(last.find((0x10, 3), 9, &[WORDS[0], WORDS[1], (65, 0)], |_| 5), None);
    // The ring came round to the slot.
    assert_eq!(last.find((0x10, 3), 9, WORDS, |_| 6), None);
}

#[test]
fn nothing_written_keeps_nothing() {
    assert_eq!(Last::empty().find((0x10, 3), 0, &[], |_| 0), None);
}

#[test]
fn a_later_write_replaces_the_held_one() {
    let mut last = held();
    last.set((0x10, 3), 9, &WORDS[..1], 3072, (3, 5));
    assert_eq!(last.find((0x10, 3), 9, WORDS, |_| 5), None);
    assert_eq!(last.find((0x10, 3), 9, &WORDS[..1], |_| 5), Some(3072));
}
