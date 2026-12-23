use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

struct Fake {
    pending: AtomicBool,
}

fn keys(n: u64) -> Vec<PageKey> {
    (0..n).map(|i| (7, i)).collect()
}

fn fake(pending: bool) -> Arc<Fake> {
    Arc::new(Fake { pending: AtomicBool::new(pending) })
}

#[test]
fn coalesce_aliases_small_sorts_dedups_and_merges_runs() {
    let mut aliases = vec![
        0x3000_0000 + 2 * GRANULE,
        0x1000_0000,
        0x3000_0000 + GRANULE,
        0x1000_0000,
        0x3000_0000,
        0x5000_0000,
    ];
    let mut out = SmallVec::new();
    coalesce_aliases_small(&mut aliases, &mut out);
    assert_eq!(out.as_slice(), &[(0x1000_0000, GRANULE), (0x3000_0000, 3 * GRANULE), (0x5000_0000, GRANULE)]);
    aliases.clear();
    coalesce_aliases_small(&mut aliases, &mut out);
    assert!(out.is_empty());
}

#[test]
fn scratch_guard_reuses_capacity_and_is_reentrant() {
    let mut outer = ScratchGuard::take();
    outer.aliases_all.reserve(64);
    let ptr = outer.aliases_all.as_ptr();
    {
        let mut inner = ScratchGuard::take();
        inner.aliases_all.push(0x1000);
    }
    drop(outer);
    let again = ScratchGuard::take();
    assert_eq!(again.aliases_all.as_ptr(), ptr);
}

#[test]
fn one_lookup_answers_every_ready_key_and_none_goes_alone() {
    let ks = keys(5);
    let tiles: Vec<Option<Arc<Fake>>> = vec![Some(fake(false)), None, Some(fake(false)), Some(fake(false)), None];
    let lookups = Cell::new(0);
    let singles = Cell::new(0);
    let out = ready_many(
        &ks,
        |_| {
            lookups.set(lookups.get() + 1);
            tiles.clone()
        },
        |t| t.pending.load(Ordering::Relaxed),
        |_| {
            singles.set(singles.get() + 1);
            None
        },
    );
    assert_eq!(lookups.get(), 1);
    assert_eq!(singles.get(), 0, "a ready or gone key needs no second look");
    let shape: Vec<bool> = out.iter().map(Option::is_some).collect();
    assert_eq!(shape, [true, false, true, true, false]);
    assert!(Arc::ptr_eq(out[0].as_ref().unwrap(), tiles[0].as_ref().unwrap()));
}

#[test]
fn a_pending_tile_is_looked_up_again_alone_as_the_per_key_path_does() {
    let ks = keys(3);
    let ready_later = fake(false);
    let tiles = vec![Some(fake(false)), Some(fake(true)), Some(fake(true))];
    let asked = std::cell::RefCell::new(Vec::new());
    let out = ready_many(
        &ks,
        |_| tiles.clone(),
        |t| t.pending.load(Ordering::Relaxed),
        |k| {
            asked.borrow_mut().push(k);
            // Key 1 became ready, key 2 vanished while it was waited for.
            (k == ks[1]).then(|| ready_later.clone())
        },
    );
    assert_eq!(*asked.borrow(), vec![ks[1], ks[2]]);
    assert!(Arc::ptr_eq(out[0].as_ref().unwrap(), tiles[0].as_ref().unwrap()));
    assert!(Arc::ptr_eq(out[1].as_ref().unwrap(), &ready_later));
    assert!(out[2].is_none());
}

#[test]
fn the_answer_has_one_entry_per_key_in_order() {
    let ks = keys(64);
    let tiles: Vec<Option<Arc<Fake>>> = ks.iter().map(|k| (k.1 % 3 != 0).then(|| fake(false))).collect();
    let out = ready_many(&ks, |_| tiles.clone(), |t| t.pending.load(Ordering::Relaxed), |_| unreachable!());
    assert_eq!(out.len(), ks.len());
    for (a, b) in out.iter().zip(&tiles) {
        assert_eq!(a.is_some(), b.is_some());
    }
}
