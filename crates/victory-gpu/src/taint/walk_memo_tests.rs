//! The table walk memo answers what the walk without it answers.

use super::*;
use crate::descriptor::{View, test_record};

/// A table of kind-0 (unordered, shader), constant and placed records in real memory, named by `list`'s compute root.
struct Table {
    mem: Vec<u8>,
    list: usize,
    base: u64,
    buffers: Vec<usize>,
}

fn table(list: usize, slots: usize, seed: u64) -> Table {
    let mut mem = vec![0u8; (slots + 2) * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    let buffers: Vec<_> = (0..4).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let mut placed = [0u32; 16];
    let mut shape = [0u32; 14];
    shape[0] = 1;
    shape[4] = 0x800;
    for i in 0..slots {
        let at = base + i as u64 * 32;
        placed[10] = 0x5000_0000 + (i as u32 + seed as u32) * 0x1000;
        match i % 4 {
            0 => test_record(at, View::Unordered(buffers[i % 4], buffers[(i + 1) % 4], None)),
            1 => test_record(at, View::Shader(buffers[(i + 1) % 4], None)),
            2 => test_record(at, View::Constant(0x6000_0000 + i as u64 + seed, 256)),
            _ => test_record(at, View::Placed(true, shape, placed)),
        }
    }
    crate::list::roots::set_for(list as crate::object::This, true, 0, base, true);
    Table { mem, list, base, buffers }
}

fn same(a: &Roots, b: &Roots) -> bool {
    (&a.uav, &a.raw, &a.raw_inputs, &a.raw_full, &a.uav_placed, &a.uav_other, &a.tables)
        == (&b.uav, &b.raw, &b.raw_inputs, &b.raw_full, &b.uav_placed, &b.uav_other, &b.tables)
}

#[test]
fn a_table_is_learned_the_second_time_and_answered_the_third() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    let t = table(0x7300, 12, 0);
    let each = roots_of_each(t.list, true);
    assert!(!each.tables.is_empty());
    let before = walk_memo::thread_counts();
    for _ in 0..3 {
        assert!(same(&walk::roots_of(t.list, true), &each));
    }
    let after = walk_memo::thread_counts();
    assert_eq!(after[0] - before[0], 1, "hit: only the third walk");
    assert_eq!(after[1] - before[1], 2, "miss: the first two");
    crate::list::roots::clear_list(t.list as crate::object::This);
    let _ = (&t.mem, &t.buffers);
}

#[test]
fn off_is_the_old_walk_and_counts_nothing() {
    let _serial = crate::test_serial::lock();
    let t = table(0x7310, 12, 1);
    let each = roots_of_each(t.list, true);
    walk_memo::FORCE.store(2, Relaxed);
    let before = walk_memo::thread_counts();
    for _ in 0..4 {
        assert!(same(&walk::roots_of(t.list, true), &each));
    }
    assert_eq!(walk_memo::thread_counts(), before);
    walk_memo::FORCE.store(0, Relaxed);
    crate::list::roots::clear_list(t.list as crate::object::This);
}

#[test]
fn a_released_resource_makes_the_answer_stale_and_the_walk_follows_it() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    let t = table(0x7320, 12, 2);
    for _ in 0..4 {
        let _ = walk::roots_of(t.list, true);
    }
    let hot = walk_memo::thread_counts();
    assert!(walk::roots_of(t.list, true).uav.len() > 0);
    assert_eq!(walk_memo::thread_counts()[0], hot[0] + 1, "answered from the memo");
    crate::descriptor::forget(t.buffers[0]);
    let each = roots_of_each(t.list, true);
    let before = walk_memo::thread_counts();
    assert!(same(&walk::roots_of(t.list, true), &each), "the walk after a release equals the plain walk");
    let after = walk_memo::thread_counts();
    assert_eq!(after[0], before[0], "not answered from the stale part");
    assert_eq!(after[2], before[2] + 1, "counted stale");
    // Learned again afterwards (the stale part was replaced by the walks that follow).
    for _ in 0..3 {
        assert!(same(&walk::roots_of(t.list, true), &each));
    }
    crate::list::roots::clear_list(t.list as crate::object::This);
}

#[test]
fn a_table_with_a_stale_record_is_never_learned() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    let t = table(0x7330, 12, 3);
    // Free every buffer: the kind-0 records resolve to nothing.
    for b in &t.buffers {
        crate::descriptor::forget(*b);
    }
    let each = roots_of_each(t.list, true);
    let before = walk_memo::thread_counts();
    for _ in 0..4 {
        assert!(same(&walk::roots_of(t.list, true), &each));
    }
    assert_eq!(walk_memo::thread_counts()[0], before[0], "no hit");
    crate::list::roots::clear_list(t.list as crate::object::This);
}

#[test]
fn different_contents_never_answer_for_each_other() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    let a = table(0x7340, 12, 10);
    let b = table(0x7341, 12, 20);
    let (ea, eb) = (roots_of_each(a.list, true), roots_of_each(b.list, true));
    assert!(!same(&ea, &eb), "the two tables differ");
    for _ in 0..5 {
        assert!(same(&walk::roots_of(a.list, true), &ea));
        assert!(same(&walk::roots_of(b.list, true), &eb));
    }
    crate::list::roots::clear_list(a.list as crate::object::This);
    crate::list::roots::clear_list(b.list as crate::object::This);
    let _ = a.base + b.base;
}

#[test]
fn blood_and_rust_walk_memo_backends_match() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    for (mode, seed) in [(1u8, 40u64), (2u8, 60u64)] {
        walk_memo::BLOOD_FORCE.store(mode, Relaxed);
        let t = table(0x7350 + usize::from(mode), 12, seed);
        let each = roots_of_each(t.list, true);
        let before = walk_memo::thread_counts();
        for _ in 0..4 {
            assert!(same(&walk::roots_of(t.list, true), &each), "mode {mode}");
        }
        let after = walk_memo::thread_counts();
        assert_eq!(after[0] - before[0], 2, "mode {mode}: 2 hits on 3rd and 4th walks");
        assert_eq!(after[1] - before[1], 2, "mode {mode}: 2 misses on 1st and 2nd walks");
        crate::descriptor::forget(t.buffers[0]);
        let after_forget = roots_of_each(t.list, true);
        let b2 = walk_memo::thread_counts();
        assert!(same(&walk::roots_of(t.list, true), &after_forget), "mode {mode}: stale");
        assert_eq!(walk_memo::thread_counts()[2], b2[2] + 1, "mode {mode}: counted stale");
        crate::list::roots::clear_list(t.list as crate::object::This);
    }
    walk_memo::BLOOD_FORCE.store(0, Relaxed);
    walk_memo::FORCE.store(0, Relaxed);
}
