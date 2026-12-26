use super::*;
use crate::resource::{
    device_address_of, devmem_publish, devmem_retract, devmem_retract_for, hold_chunk,
    retire_imports,
};
use std::collections::HashMap;

const HOST: u64 = 0x10_0000_0000;
const NEW: u64 = 0x20_0000_0000;
const SHADOW: u64 = 0x90_0000_0050;
/// The shape of `993228c8`'s range: 1,536,000 bytes, 0x1550 into its page run, inside a 29 MB import.
const LO: u64 = 0x65_1550;
const HI: u64 = LO + 1_536_000;

fn dev(all: &Map, at: u64) -> Option<u64> {
    all.get_key_value(&at)
        .map(|(r, &(_, d, _))| d + (at - r.start))
}

/// An old import with the window cut into it, and the book that knows the window.
fn scene() -> (Map, HashMap<u64, u32>, Book) {
    let (mut all, mut held, mut book) = (Map::new(), HashMap::new(), Book::default());
    all.insert(0x10_0000..0x100_0000, (1, HOST, 0));
    held.insert(0x10_0000, 1);
    let (_, orphans) = overlay::insert(&mut all, Some(&mut held), LO, HI, (9, SHADOW, 0x50));
    assert!(orphans.is_empty());
    book.enter(LO, HI, (9, SHADOW, 0x50));
    (all, held, book)
}

/// What `register_import` does to the table, with the windows held.
fn import(
    all: &mut Map,
    held: &mut HashMap<u64, u32>,
    book: &mut Book,
    lo: u64,
    hi: u64,
    max: u32,
) -> (Vec<Moved>, Vec<u32>) {
    let (kept, _) = book.over(all, lo, hi, max);
    let (moved, mut orphans) = overlay::insert(all, Some(&mut *held), lo, hi, (2, NEW, 0));
    held.insert(lo, 2);
    let (again, more) = reenter(all, held, &kept);
    orphans.extend(more);
    let mut moved = spared(moved, &kept);
    moved.extend(again);
    (moved, orphans)
}

#[test]
fn an_import_over_a_live_window_leaves_every_byte_of_it_in_the_shadow() {
    let (mut all, mut held, mut book) = scene();
    let (moved, orphans) = import(&mut all, &mut held, &mut book, 0, 0x200_0000, 64);
    assert_eq!(state_in(&all, LO, HI - LO, 9, SHADOW), Window::Whole);
    assert_eq!(
        dev(&all, LO - 1),
        Some(NEW + LO - 1),
        "before it: the new import"
    );
    assert_eq!(
        dev(&all, HI),
        Some(NEW + HI),
        "after it: the new import, at its own offset"
    );
    assert_eq!(
        moved,
        vec![
            (0, 0x10_0000, true),
            (0x10_0000, LO, false),
            (HI, 0x100_0000, false),
            (0x100_0000, 0x200_0000, true)
        ],
        "nothing inside the window is reported"
    );
    assert_eq!(
        (held.get(&0), held.get(&HI), held.len()),
        (Some(&2), Some(&2), 2),
        "both parts keep the new memory"
    );
    assert_eq!(orphans, vec![1, 1], "the old import is named by nothing");
}

#[test]
fn an_import_over_one_edge_keeps_the_window_and_the_old_import_on_the_other_side() {
    let (mut all, mut held, mut book) = scene();
    let page = HI & !0xfff;
    import(&mut all, &mut held, &mut book, page, 0x200_0000, 64);
    assert_eq!(state_in(&all, LO, HI - LO, 9, SHADOW), Window::Whole);
    assert_eq!(dev(&all, LO - 1), Some(HOST + LO - 1 - 0x10_0000));
    assert_eq!(dev(&all, HI), Some(NEW + HI - page));
    assert_eq!(
        (held.get(&0x10_0000), held.get(&HI), held.len()),
        (Some(&1), Some(&2), 2)
    );
}

#[test]
fn a_window_displaced_before_the_import_is_reported_as_moved() {
    let (mut all, mut held, mut book) = scene();
    overlay::insert(
        &mut all,
        Some(&mut held),
        LO,
        LO + 0x1000,
        (3, 0x30_0000_0000, 0),
    );
    let (moved, _) = import(&mut all, &mut held, &mut book, 0, 0x200_0000, 64);
    assert_eq!(state_in(&all, LO, HI - LO, 9, SHADOW), Window::Whole);
    assert!(
        moved.iter().any(|m| m.0 <= LO && m.1 >= HI),
        "slots stamped from the host are stamped again: {moved:x?}"
    );
}

#[test]
fn a_window_on_its_way_out_is_not_entered_again() {
    let (mut all, mut held, mut book) = scene();
    book.gone(HI - 1, HI);
    import(&mut all, &mut held, &mut book, 0, 0x200_0000, 64);
    assert_eq!(dev(&all, LO), Some(NEW + LO));
}

#[test]
fn an_import_wholly_under_windows_is_left_alone() {
    let (mut all, mut held, mut book) = scene();
    book.enter(HI, HI + 0x1000, (8, 0x80_0000_0000, 0));
    let (_, orphans) = import(&mut all, &mut held, &mut book, LO + 0x1000, HI + 0x800, 64);
    assert!(!orphans.contains(&2), "its caller binds its buffer");
    assert_eq!(dev(&all, LO + 0x1000), Some(NEW));
}

#[test]
fn a_window_is_held_a_bounded_number_of_times() {
    let (mut all, mut held, mut book) = scene();
    for _ in 0..3 {
        import(&mut all, &mut held, &mut book, 0, 0x200_0000, 3);
        assert_eq!(state_in(&all, LO, HI - LO, 9, SHADOW), Window::Whole);
        // The tick's repair enters the same window: the count goes on.
        book.enter(LO, HI, (9, SHADOW, 0x50));
    }
    assert_eq!(book.over(&all, 0, 0x200_0000, 3), (Vec::new(), 1));
    import(&mut all, &mut held, &mut book, 0, 0x200_0000, 3);
    assert_eq!(
        dev(&all, LO),
        Some(NEW + LO),
        "past the bound: as without the rule"
    );
    // Another shadow over the same range starts again.
    book.enter(LO, HI, (10, SHADOW + 0x100_0000, 0x50));
    assert_eq!(book.over(&all, 0, 0x200_0000, 3).0.len(), 1);
}

struct On;
impl On {
    fn new() -> On {
        On::set(true)
    }
    fn set(on: bool) -> On {
        TEST_ON.with(|c| c.set(Some(on)));
        On
    }
}
impl Drop for On {
    fn drop(&mut self) {
        TEST_ON.with(|c| c.set(None));
    }
}

fn chunk(va: u64, len: u64) {
    hold_chunk(&crate::phys::Place {
        va_lo: va,
        va_hi: va + len,
        buffer: 0x77,
        device: 0xd500_0000_0000,
        into: 0,
    });
}

/// The run's own table: with the switch the window stays, without it the import displaces it (the tick repairs it later).
#[test]
fn the_run_table_keeps_a_published_window_only_with_the_switch() {
    let _serial = crate::test_serial::lock();
    let (va, w, len) = (0x7a40_0000_0000u64, 0x7a40_0010_0550u64, 0x2_0000u64);
    let off = On::set(false);
    devmem_publish(w, len, 5, 0xe500_0000_0050, 0x50);
    chunk(va, 1 << 21);
    assert_eq!(
        device_address_of(w),
        0xd500_0000_0000 + (w - va),
        "off: the host copy"
    );
    devmem_retract(w, len, true);
    retire_imports(va, va + (1 << 21));

    drop(off);
    let _on = On::new();
    devmem_publish(w, len, 5, 0xe500_0000_0050, 0x50);
    chunk(va, 1 << 21);
    assert_eq!(device_address_of(w), 0xe500_0000_0050);
    assert_eq!(device_address_of(w + len - 1), 0xe500_0000_0050 + len - 1);
    assert_eq!(
        device_address_of(w + len),
        0xd500_0000_0000 + (w + len - va)
    );
    devmem_retract(w, len, true);
    chunk(va, 1 << 21);
    assert_eq!(
        device_address_of(w),
        0xd500_0000_0000 + (w - va),
        "retracted: the host copy again"
    );
    retire_imports(va, va + (1 << 21));
}

#[test]
fn a_remap_takes_the_window_out_of_the_book() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let (va, w, len) = (0x7a50_0000_0000u64, 0x7a50_0010_0550u64, 0x2_0000u64);
    chunk(va, 1 << 21);
    devmem_publish(w, len, 5, 0xe600_0000_0050, 0x50);
    retire_imports(w & !0xfff, (w & !0xfff) + 0x1000);
    chunk(va, 1 << 21);
    assert_eq!(
        device_address_of(w),
        0xd500_0000_0000 + (w - va),
        "other pages now: not the shadow's bytes"
    );
    retire_imports(va, va + (1 << 21));
}

/// A retract deferred behind a reader has left the book already, so an import made before it lands does not undo it.
#[test]
fn an_import_before_a_deferred_retract_lands_does_not_bring_the_window_back() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let (va, w, len) = (0x7a60_0000_0000u64, 0x7a60_0010_0550u64, 0x2_0000u64);
    devmem_publish(w, len, 5, 0xe700_0000_0050, 0x50);
    let asked = |w, len| {
        let _on = On::new();
        devmem_retract_for(w, len, std::time::Duration::from_millis(10))
    };
    let reader = super::super::IMPORTS.read();
    assert!(
        !std::thread::spawn(move || asked(w, len)).join().unwrap(),
        "deferred"
    );
    assert!(over(&reader, va, va + (1 << 21)).is_empty());
    drop(reader);
    chunk(va, 1 << 21);
    assert_eq!(device_address_of(w), 0xd500_0000_0000 + (w - va));
    retire_imports(va, va + (1 << 21));
}
