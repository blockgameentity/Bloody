//! A per-thread memo of table-entry record words for views of resources (`VICTORY_ENTRY_CACHE`, default on,
//! `=0` = the table lookup every time).
//!
//! A shader or unordered-access view of a resource is a table entry: each create call looks its view up in
//! a `BTreeMap` of 100+ byte keys behind the `VIEWS` read lock (~230 ns a call on five threads). The
//! title writes the same views over and over, so a thread keeps `view -> (entry, generation)` and the
//! count of frees of that entry at the time ([`super::entry_frees`]). An entry's words only change when it
//! is freed, which bumps that count under the table's write lock, so an unchanged count means the table
//! would answer the same words.

use super::View;
use std::cell::RefCell;

const SLOTS: usize = 512;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ENTRY_CACHE").is_none_or(|v| v != "0"))
}

/// Whether `view` is one this memo holds (a view of a resource: the table's entries).
pub(super) fn eligible(view: &View) -> bool {
    matches!(view, View::Shader(r, _) | View::Unordered(r, _, _) if *r != 0)
}

struct Slot {
    view: View,
    words: [u32; 2],
    frees: u32,
}

thread_local! {
    static MEMO: RefCell<Vec<Option<Slot>>> = const { RefCell::new(Vec::new()) };
}

fn mix(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
}

fn slot_of(view: &View) -> usize {
    let mut h = 0x243f_6a88_85a3_08d3;
    let desc = |mut h: u64, d: &Option<[u32; 10]>| match d {
        Some(d) => d.iter().fold(mix(h, 1), |h, &w| mix(h, u64::from(w))),
        None => {
            h = mix(h, 0);
            h
        }
    };
    match view {
        View::Shader(r, d) => h = desc(mix(mix(h, 2), *r as u64), d),
        View::Unordered(r, c, d) => h = desc(mix(mix(mix(h, 3), *r as u64), *c as u64), d),
        _ => {}
    }
    (h ^ h >> 31) as usize % SLOTS
}

/// The words of `view` if this thread has them and the entry was not freed since.
pub(super) fn get(view: &View) -> Option<[u32; 2]> {
    MEMO.with(|m| {
        let m = m.borrow();
        let s = m.get(slot_of(view))?.as_ref()?;
        (s.view == *view && super::entry_frees(s.words[0]) == s.frees).then_some(s.words)
    })
}

/// Remember `view` as `words`, read while `frees` was the entry's count (under the table lock).
pub(super) fn put(view: View, words: [u32; 2], frees: u32) {
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        if m.is_empty() {
            m.resize_with(SLOTS, || None);
        }
        let at = slot_of(&view);
        m[at] = Some(Slot { view, words, frees });
    });
}
