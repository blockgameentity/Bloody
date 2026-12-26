//! Device-address relocation: a capture's memory and parameter slices hold the
//! device addresses the capturing process's imports had. A replay's imports get
//! their own, so every 8-byte-aligned word that falls inside an old import's
//! device range is moved to the same place in the new one.
//!
//! This is a heuristic with a known false-positive shape (a data word that
//! happens to equal an address); it is counted and printed, and `--no-relocate`
//! turns it off.

/// `(old device base, length, new device base)`, sorted by old base.
pub(crate) type Moves = Vec<(u64, u64, u64)>;

/// Keeps only the ranges that moved, sorted for lookup.
pub(crate) fn moved(mut all: Moves) -> Moves {
    all.retain(|(old, _, new)| old != new);
    all.sort_unstable();
    all
}

/// Where `word` went, when it lies in a moved range.
pub(crate) fn lookup(moves: &Moves, word: u64) -> Option<u64> {
    let i = moves.partition_point(|(old, _, _)| *old <= word).checked_sub(1)?;
    let (old, len, new) = moves[i];
    (word < old + len).then(|| new + (word - old))
}

/// Rewrites the words of `bytes` (taken as aligned `u64`s, little-endian) that
/// lie inside a moved range. Answers how many were rewritten.
pub(crate) fn words(bytes: &mut [u8], moves: &Moves) -> usize {
    let (Some(first), Some(last)) = (moves.first(), moves.last()) else { return 0 };
    let lo = first.0;
    let hi = moves.iter().map(|(o, l, _)| o + l).max().unwrap_or(last.0);
    let mut n = 0;
    for chunk in bytes.chunks_exact_mut(8) {
        let w = u64::from_le_bytes((&*chunk).try_into().unwrap());
        if w < lo || w >= hi {
            continue;
        }
        if let Some(to) = lookup(moves, w) {
            chunk.copy_from_slice(&to.to_le_bytes());
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_in_a_moved_range_follow_it_and_others_stay() {
        let _serial = crate::test_serial::lock();
        let moves = moved(vec![(0x1000, 0x100, 0x9000), (0x5000, 0x10, 0x5000), (0x2000, 0x20, 0x7000)]);
        assert_eq!(moves.len(), 2, "a range that did not move is dropped");
        let mut data = Vec::new();
        for w in [0x1000u64, 0x10ff, 0x1100, 0x2008, 0x5000, 7, 0x2020, u64::MAX] {
            data.extend_from_slice(&w.to_le_bytes());
        }
        data.extend_from_slice(&[1, 2, 3]); // a ragged tail is left alone
        assert_eq!(words(&mut data, &moves), 3);
        let got: Vec<u64> = data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, [0x9000, 0x90ff, 0x1100, 0x7008, 0x5000, 7, 0x2020, u64::MAX]);
        assert_eq!(&data[64..], &[1, 2, 3]);
    }

    #[test]
    fn no_moves_is_a_no_op() {
        let _serial = crate::test_serial::lock();
        let mut d = vec![1u8; 16];
        assert_eq!(words(&mut d, &Vec::new()), 0);
    }
}
