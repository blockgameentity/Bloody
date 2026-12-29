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
use std::cell::UnsafeCell;

const SLOTS: usize = 512;
const SLOTS_V2: usize = 2048;

#[inline]
pub(super) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(on_cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_ENTRY_CACHE").is_none_or(|v| v != "0");
    on_cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether `view` is one this memo holds (a view of a resource: the table's entries).
#[inline]
pub(super) fn eligible(view: &View) -> bool {
    matches!(view, View::Shader(r, _) | View::Unordered(r, _, _) if *r != 0)
}

struct Slot {
    tag: u64,
    view: View,
    words: [u32; 2],
    frees: u32,
}

type Table = [Option<Slot>; SLOTS];
type TableV2 = [Option<Slot>; SLOTS_V2];

thread_local! {
    // Only accessed inside `get` and `put`, which perform pure POD reads/writes and an atomic load
    // with no callbacks or re-entrancy.
    static MEMO: UnsafeCell<Option<Box<Table>>> = const { UnsafeCell::new(None) };
    static MEMO_V2: UnsafeCell<Option<Box<TableV2>>> = const { UnsafeCell::new(None) };
}

#[cold]
fn alloc_table() -> Box<Table> {
    Box::new([const { None }; SLOTS])
}

#[cold]
fn alloc_table_v2() -> Box<TableV2> {
    Box::new([const { None }; SLOTS_V2])
}

#[inline]
fn mix(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
}

#[inline]
fn hash_of_raw(view: &View) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3;
    let desc = |h: u64, d: &Option<[u32; 10]>| match d {
        Some(d) => {
            let mut h = mix(h, 1);
            let mut i = 0;
            while i < 10 {
                h = mix(h, u64::from(d[i]) | (u64::from(d[i + 1]) << 32));
                i += 2;
            }
            h
        }
        None => mix(h, 0),
    };
    match view {
        View::Shader(r, d) => h = desc(mix(mix(h, 2), *r as u64), d),
        View::Unordered(r, c, d) => h = desc(mix(mix(mix(h, 3), *r as u64), *c as u64), d),
        _ => {}
    }
    h
}

#[inline]
fn hash_of(view: &View) -> (usize, u64) {
    let h = hash_of_raw(view);
    let idx = ((h ^ (h >> 31)) as usize) & (SLOTS - 1);
    (idx, h)
}

#[inline]
fn hash_of_v2(view: &View) -> (usize, u64) {
    let h = hash_of_raw(view);
    let idx = ((h ^ (h >> 31)) as usize) & (SLOTS_V2 - 1);
    (idx, h)
}

/// The words of `view` if this thread has them and the entry was not freed since.
#[inline]
pub(super) fn get(view: &View) -> Option<[u32; 2]> {
    if victory_vulkan::command::record_slim_v2::enabled() {
        return MEMO_V2.with(|m| {
            // SAFETY: thread-local, non-reentrant pure POD comparison and atomic load.
            let table = unsafe { (*m.get()).as_deref() }?;
            let (idx, tag) = hash_of_v2(view);
            let s = table[idx].as_ref()?;
            (s.tag == tag && s.view == *view && super::entry_frees(s.words[0]) == s.frees).then_some(s.words)
        });
    }
    MEMO.with(|m| {
        // SAFETY: thread-local, non-reentrant pure POD comparison and atomic load.
        let table = unsafe { (*m.get()).as_deref() }?;
        let (idx, tag) = hash_of(view);
        let s = table[idx].as_ref()?;
        (s.tag == tag && s.view == *view && super::entry_frees(s.words[0]) == s.frees).then_some(s.words)
    })
}

/// Remember `view` as `words`, read while `frees` was the entry's count (under the table lock).
#[inline]
pub(super) fn put(view: View, words: [u32; 2], frees: u32) {
    if victory_vulkan::command::record_slim_v2::enabled() {
        let (at, tag) = hash_of_v2(&view);
        MEMO_V2.with(|m| {
            // SAFETY: thread-local, non-reentrant write; `alloc_table_v2` completes before mutating the slot.
            let slot = unsafe { &mut *m.get() };
            let table = slot.get_or_insert_with(alloc_table_v2);
            table[at] = Some(Slot { tag, view, words, frees });
        });
        return;
    }
    let (at, tag) = hash_of(&view);
    MEMO.with(|m| {
        // SAFETY: thread-local, non-reentrant write; `alloc_table` completes before mutating the slot.
        let slot = unsafe { &mut *m.get() };
        let table = slot.get_or_insert_with(alloc_table);
        table[at] = Some(Slot { tag, view, words, frees });
    });
}
