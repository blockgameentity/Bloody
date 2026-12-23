//! The stale-cause split of `peek` (`stamp_witness.stale_*`) and the tile revalidation's guards.
use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::{hold_import, retire_imports};

/// A stamped constant view of an import at `base`; returns (slot buffer, its words).
fn stamped(base: u64, dev: u64) -> (Box<[[u64; 4]; 2]>, u64, [u32; 3]) {
    hold_import(base, 1 << 20, 3, dev);
    let buf = Box::new([[0u64; 4]; 2]);
    let slot = (buf.as_ptr() as u64 + 31) & !31;
    crate::descriptor::test_record(slot, View::Constant(base + 0x100, 0x40));
    assert_eq!(stamp_slot(slot), Stamp::Done);
    let words = crate::descriptor::record_at(slot).expect("a record");
    (buf, slot, words)
}

fn entry(words: [u32; 3]) -> (usize, Memo) {
    let key = [words[1], words[2]];
    let s = set(words);
    let m = if blood::enabled() {
        blood::lookup(key).map(|(_, m)| m)
    } else {
        MEMO.with(|t| t.borrow().as_ref().and_then(|t| t[s].iter().find(|m| m.words == key).copied()))
    };
    (s, m.expect("a memo entry"))
}

#[test]
fn peek_names_why_a_memo_entry_is_not_usable() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|t| t.set(Some(true)));
    clear();
    let base = 0x6500_0000_0000;
    let (_buf, _slot, words) = stamped(base, 0xd400_0000_0000);
    let frame = crate::frame::current();
    assert!(peek(words, frame, gens_now()).is_ok());
    // An unknown record has no entry at all.
    assert!(matches!(peek([1, 2, 3], frame, gens_now()), Err(NoPeek::NoMemo)));
    // The world moved: the entry is fixed, but at an older generation.
    retire_imports(base, base + (1 << 20));
    hold_import(base, 1 << 20, 4, 0xd500_0000_0000);
    assert!(matches!(peek(words, frame, gens_now()), Err(NoPeek::Stale(Stale::World))));
    // Never kept as fixed (a tile-window address): named so.
    let (s, m) = entry(words);
    l1_put(s, Memo { gens: u64::MAX, ..m });
    assert!(matches!(peek(words, frame, gens_now()), Err(NoPeek::Stale(Stale::Unfixed))));
    retire_imports(base, base + (1 << 20));
    clear();
    TEST_ON.with(|t| t.set(None));
}

/// With no tile map (a unit test has no device) nothing may be renewed, whatever the entry holds.
#[test]
fn a_tile_proof_is_never_renewed_without_a_tile_map() {
    let _serial = crate::test_serial::lock();
    TEST_ON.with(|t| t.set(Some(true)));
    clear();
    let base = 0x6510_0000_0000;
    let (_buf, _slot, words) = stamped(base, 0xd600_0000_0000);
    let (s, m) = entry(words);
    let expired = Memo { tile: Some(address::Tile::for_test()), ..m };
    assert!(!address::revalidate(s, 0, &expired));
    assert!(!address::revalidate(s, 0, &Memo { tile: None, ..m }));
    retire_imports(base, base + (1 << 20));
    clear();
    TEST_ON.with(|t| t.set(None));
}
