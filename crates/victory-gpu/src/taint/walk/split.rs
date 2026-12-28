//! A root table's walk, its constant buffer views apart from the rest (`VICTORY_LIST_HOOKS_V2=1`).
//!
//! `walk_memo` answers a table by the exact words of its records. A table of the title mixes views it uses again (buffers, textures) with
//! constant buffer views it makes new for each dispatch, so one new constant record made the whole table another key: resolved record by
//! record, then learned in vain. A constant record says its range itself (`batch_memo::constant_range`), whatever else happens to the
//! views' table. So here only the other records are the key, and the constant ranges are read off their words.
//!
//! The answer is the one of the plain walk but for the order inside [`Roots::tables`]: a table's constant ranges come after its other
//! ones. That list is read as a set (tests: `walk_split_tests`).

use super::*;
use crate::taint::walk_memo::{self, Marks, Walked};

/// Walks the table at `addr`, whose view records are `words`, into `out`. `false`, and nothing added: it has no constant record (the
/// plain path keys it by the same words). `whole` resolves the table in one call where that can be done.
#[inline]
pub(super) fn table(addr: u64, words: &[[u32; 3]], out: &mut Roots, whole: impl FnOnce(&mut Roots) -> bool) -> bool {
    let mut rest = [[0u32; 3]; 16];
    let mut constants = [(0u64, 0u64); 16];
    let (mut n_rest, mut n_constants, mut any) = (0, 0, false);
    for w in words {
        match crate::descriptor::batch_memo::constant_range(w) {
            Some((at, len)) => {
                any = true;
                if at >= 0x10000 {
                    constants[n_constants] = (at, u64::from(len));
                    n_constants += 1;
                }
            }
            None => {
                rest[n_rest] = *w;
                n_rest += 1;
            }
        }
    }
    if !any {
        return false;
    }
    let rest = &rest[..n_rest];
    if !rest.is_empty() {
        let learn = match walk_memo::apply_at(addr, rest, out) {
            Walked::Hit => None,
            Walked::Learn(h) => Some(Some(h)),
            Walked::Skip if whole(out) => return true,
            Walked::Skip => Some(None),
        };
        if let Some(learn) = learn {
            // Before the records are resolved: a release in between leaves an answer that no longer matches.
            let frees = learn.map(|_| walk_memo::frees_of(rest));
            let marks = Marks::of(out);
            let mut seen = Seen::default();
            resolve_records_each(rest, bufs_of, |item| seen.add(item, out));
            if let (Some(h), Some(frees), true) = (learn, frees, seen.any_view) {
                walk_memo::store_if_valid_at(addr, rest, h, frees, out, marks, seen.all_valid);
            }
        }
    }
    out.tables.extend_from_slice(&constants[..n_constants]);
    true
}
