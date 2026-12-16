//! Submission snapshots shared by the compute simulator and ISA reference.
//! Captures can contain hundreds of MiB. Index spans by page, not by byte.
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct KeptPages {
    spans: Vec<(u64, Vec<u8>)>,
    pages: HashMap<u64, Vec<usize>>,
}

impl KeptPages {
    pub(super) fn keep(&mut self, at: u64, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let last = at.saturating_add(bytes.len() as u64 - 1);
        for page in (at >> 12)..=(last >> 12) {
            self.pages.entry(page).or_default().push(self.spans.len());
        }
        self.spans.push((at, bytes));
    }

    pub(super) fn byte(&self, at: u64) -> Option<u8> {
        self.pages.get(&(at >> 12))?.iter().rev().find_map(|&i| {
            let (start, bytes) = &self.spans[i];
            bytes.get(usize::try_from(at.checked_sub(*start)?).ok()?).copied()
        })
    }
}

#[test]
fn latest_covering_span_wins_across_pages() {
    let mut pages = KeptPages::default();
    pages.keep(4094, vec![1, 2, 3, 4]);
    pages.keep(4095, vec![5, 6]);
    pages.keep(4096, vec![]);
    assert_eq!([4093, 4094, 4095, 4096, 4097, 4098].map(|a| pages.byte(a)),
        [None, Some(1), Some(5), Some(6), Some(4), None]);
}
