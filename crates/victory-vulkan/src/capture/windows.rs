//! Windows of title memory inside one import buffer can overlap: two title
//! address ranges that show the same physical pages (an aliased view) are two
//! windows over the same bytes of the same chunk. Capture keeps those bytes
//! once and replay places them once: [`disjoint`] trims each window to the
//! part no earlier window (in buffer-offset order) already covers.

use std::collections::HashMap;

/// A window: `len` bytes of title memory at `base`, at `offset` in `buffer`,
/// with the device address `device` had (when known).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Win {
    pub base: u64,
    pub len: u64,
    pub device: Option<u64>,
    pub buffer: u64,
    pub offset: u64,
}

/// What is left of window `index` after trimming: the window moved on by
/// `skip` bytes (all fields already moved).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub index: usize,
    pub skip: u64,
    pub win: Win,
}

/// The parts of `wins` no other window covers first, ordered by (buffer, offset).
pub fn disjoint(wins: &[Win]) -> Vec<Piece> {
    let mut order: Vec<usize> = (0..wins.len()).collect();
    order.sort_by_key(|&i| (wins[i].buffer, wins[i].offset, std::cmp::Reverse(wins[i].len)));
    let mut covered: HashMap<u64, u64> = HashMap::new();
    let mut out = Vec::new();
    for index in order {
        let w = wins[index];
        let end = w.offset + w.len;
        let from = covered.get(&w.buffer).copied().unwrap_or(0).max(w.offset);
        if from >= end {
            continue;
        }
        let skip = from - w.offset;
        covered.insert(w.buffer, end);
        out.push(Piece {
            index,
            skip,
            win: Win {
                base: w.base + skip,
                len: w.len - skip,
                device: w.device.map(|d| d + skip),
                buffer: w.buffer,
                offset: from,
            },
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(buffer: u64, offset: u64, len: u64) -> Win {
        Win { base: 0x7000_0000 + offset, len, device: Some(0x9000_0000 + offset), buffer, offset }
    }

    #[test]
    fn a_window_over_bytes_already_covered_is_trimmed_or_dropped() {
        let wins = [w(1, 0x2000, 0x1000), w(1, 0, 0x3000), w(1, 0x1000, 0x1000), w(1, 0x2800, 0x2000), w(2, 0, 0x100)];
        let p = disjoint(&wins);
        let got: Vec<(usize, u64, u64, u64)> = p.iter().map(|p| (p.index, p.skip, p.win.offset, p.win.len)).collect();
        // The 0..0x3000 window covers #0 and #2; #3 keeps 0x3000..0x4800.
        assert_eq!(got, [(1, 0, 0, 0x3000), (3, 0x800, 0x3000, 0x1800), (4, 0, 0, 0x100)]);
        let t = p[1].win;
        assert_eq!((t.base, t.device), (0x7000_0000 + 0x2800 + 0x800, Some(0x9000_0000 + 0x2800 + 0x800)));
    }

    #[test]
    fn disjoint_windows_pass_through_unchanged() {
        let wins = [w(1, 0x8000, 0x1000), w(1, 0x1000, 0x1000)];
        let p = disjoint(&wins);
        assert_eq!(p.iter().map(|p| (p.index, p.skip)).collect::<Vec<_>>(), [(1, 0), (0, 0)]);
        assert_eq!(p[0].win, wins[1]);
    }
}
