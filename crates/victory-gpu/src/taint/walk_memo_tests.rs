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
    let mut at = a.tables.clone();
    let mut bt = b.tables.clone();
    at.sort_unstable();
    bt.sort_unstable();
    (&a.uav, &a.raw, &a.raw_inputs, &a.raw_full, &a.uav_placed, &a.uav_other, &at)
        == (&b.uav, &b.raw, &b.raw_inputs, &b.raw_full, &b.uav_placed, &b.uav_other, &bt)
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

#[test]
fn blood_hit_backfills_l0_and_invalidates_on_forget() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    walk_memo::BLOOD_FORCE.store(1, Relaxed);
    walk_memo::OPT_FORCE.store(1, Relaxed);
    let t1 = table(0x7360, 8, 70);
    // Copy exact words to a second table address (different host addr, same words).
    let mut mem2 = t1.mem.clone();
    let base2 = (mem2.as_mut_ptr() as u64 + 31) & !31;
    let src_off = (t1.base - t1.mem.as_ptr() as u64) as usize;
    let dst_off = (base2 - mem2.as_ptr() as u64) as usize;
    mem2[dst_off..dst_off + 8 * 32].copy_from_slice(&t1.mem[src_off..src_off + 8 * 32]);
    crate::list::roots::set_for(0x7361 as crate::object::This, true, 0, base2, true);
    let each = roots_of_each(t1.list, true);
    for _ in 0..3 {
        assert!(same(&walk::roots_of(t1.list, true), &each));
    }
    // Second address misses L0, hits Blood, backfills L0; subsequent walk hits L0.
    let before = walk_memo::thread_counts();
    assert!(same(&walk::roots_of(0x7361, true), &each));
    assert!(same(&walk::roots_of(0x7361, true), &each));
    let after = walk_memo::thread_counts();
    assert_eq!(after[0] - before[0], 2);
    // Releasing a resource must invalidate the backfilled L0 slot.
    crate::descriptor::forget(t1.buffers[0]);
    let after_forget = roots_of_each(0x7361, true);
    assert!(same(&walk::roots_of(0x7361, true), &after_forget));
    crate::list::roots::clear_list(t1.list as crate::object::This);
    crate::list::roots::clear_list(0x7361 as crate::object::This);
    walk_memo::OPT_FORCE.store(0, Relaxed);
    walk_memo::BLOOD_FORCE.store(0, Relaxed);
    walk_memo::FORCE.store(0, Relaxed);
}

#[test]
fn l0_never_answers_from_freed_evicted_or_cleared_entries() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    walk_memo::BLOOD_FORCE.store(1, Relaxed);
    walk_memo::OPT_FORCE.store(1, Relaxed);

    // 1. Backfill L0 at a second table address (different addr, same words).
    let t1 = table(0x7400, 8, 101);
    let mut mem2 = t1.mem.clone();
    let base2 = (mem2.as_mut_ptr() as u64 + 31) & !31;
    let src_off = (t1.base - t1.mem.as_ptr() as u64) as usize;
    let dst_off = (base2 - mem2.as_ptr() as u64) as usize;
    mem2[dst_off..dst_off + 8 * 32].copy_from_slice(&t1.mem[src_off..src_off + 8 * 32]);
    crate::list::roots::set_for(0x7401 as crate::object::This, true, 0, base2, true);
    let each1 = roots_of_each(t1.list, true);
    for _ in 0..3 {
        assert!(same(&walk::roots_of(t1.list, true), &each1));
    }
    assert!(same(&walk::roots_of(0x7401, true), &each1)); // Blood hit -> L0 backfill

    // 2. Evict base2's L0 slot by finding another table whose address maps to the exact same l0_idx.
    let target_idx = ((base2 >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
    let t_evict = table(0x7402, 8, 202);
    let mut arena = vec![0u8; 4096 * 32];
    let arena_base = (arena.as_mut_ptr() as u64 + 31) & !31;
    let mut evict_addr = 0u64;
    for k in 0..2048u64 {
        let cand = arena_base + k * 32;
        if cand != base2 && (((cand >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize) == target_idx {
            evict_addr = cand;
            break;
        }
    }
    assert_ne!(evict_addr, 0, "expected a colliding L0 address within 2048 slots");
    let ev_src = (t_evict.base - t_evict.mem.as_ptr() as u64) as usize;
    let ev_dst = (evict_addr - arena.as_ptr() as u64) as usize;
    arena[ev_dst..ev_dst + 8 * 32].copy_from_slice(&t_evict.mem[ev_src..ev_src + 8 * 32]);
    crate::list::roots::set_for(0x7403 as crate::object::This, true, 0, evict_addr, true);
    let each_evict = roots_of_each(0x7403, true);
    assert!(!same(&each1, &each_evict));
    for _ in 0..3 {
        assert!(same(&walk::roots_of(0x7403, true), &each_evict), "evicting entry must return its own roots");
    }
    // Original table must never receive the evicting table's roots.
    assert!(same(&walk::roots_of(0x7401, true), &each1));

    // 3. Force Blood slab clear (past max_load) while base2 sits in L0.
    let mut dummy_seed = Roots::default();
    dummy_seed.uav.push((0x3000_0000, 4096));
    let marks = walk_memo::Marks::of(&Roots::default());
    for i in 0..9000u64 {
        let w = [[1, (i + 1) as u32, (0x8000_0000u32).wrapping_add(i as u32)]];
        walk_memo::store_if_valid_at(0, &w, (i << 1) | 1, smallvec::SmallVec::new(), &dummy_seed, marks, true);
    }
    // L0 owns its Vec and still validates cleanly; no dangling slice into Blood's cleared slab.
    assert!(same(&walk::roots_of(0x7401, true), &each1));

    // 4. Freed descriptor invalidates L0 even after Blood slab clear.
    crate::descriptor::forget(t1.buffers[0]);
    let after_forget = roots_of_each(0x7401, true);
    assert!(!same(&each1, &after_forget));
    assert!(same(&walk::roots_of(0x7401, true), &after_forget));

    for l in [t1.list, 0x7401, t_evict.list, 0x7403] {
        crate::list::roots::clear_list(l as crate::object::This);
    }
    let _ = (&arena, &mem2);
    walk_memo::OPT_FORCE.store(0, Relaxed);
    walk_memo::BLOOD_FORCE.store(0, Relaxed);
    walk_memo::FORCE.store(0, Relaxed);
}

#[test]
#[ignore = "bench: cargo nextest run --release -p victory-gpu walk_memo_opt_bench --run-ignored all --no-capture"]
fn walk_memo_opt_bench() {
    let _serial = crate::test_serial::lock();
    walk_memo::FORCE.store(1, Relaxed);
    walk_memo::BLOOD_FORCE.store(1, Relaxed);
    let mut out = Roots::default();
    const ITERS: usize = 400_000;
    for round in 0..4u32 {
        let order = if round % 2 == 0 { [2u8, 1u8] } else { [1u8, 2u8] };
        for opt in order {
            walk_memo::OPT_FORCE.store(opt, Relaxed);
            // Obtain the real Blood hash via the 2-step admission filter, then seed addr1 so addr2 starts cold in L0 and warm in Blood.
            let mut seed = Roots::default();
            seed.uav.push((0x1000_0000, 4096));
            seed.tables.push((0x2000_0000, 8192));
            let marks = walk_memo::Marks::of(&Roots::default());
            let mut h = 0u64;
            let addr1 = 0x4000_0000u64;
            let addr2 = 0x5000_0020u64;
            let idx1 = ((addr1 >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
            let idx2 = ((addr2 >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
            assert_ne!(idx1, idx2);
            // Force a fresh table key per round/opt pair so addr2 starts cold in L0.
            let w_round: [[u32; 3]; 8] = std::array::from_fn(|i| [1, i as u32 + 1 + round * 16 + u32::from(opt) * 256, 0x100 + i as u32]);
            for _ in 0..3 {
                if let walk_memo::Walked::Learn(hh) = walk_memo::apply_at(addr1, &w_round, &mut out) {
                    h = hh;
                    break;
                }
            }
            assert_ne!(h, 0, "expected Learn(hash) from Blood admission");
            walk_memo::store_if_valid_at(addr1, &w_round, h, smallvec::SmallVec::new(), &seed, marks, true);
            // Benchmark repeated lookup at addr2 (misses L0 initially; hits Blood on every call if backfill is off, L0 after 1st if on).
            let mut hits = 0usize;
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                out.uav.clear();
                out.tables.clear();
                out.uav_placed.clear();
                out.uav_other = 0;
                if matches!(walk_memo::apply_at(addr2, &w_round, &mut out), walk_memo::Walked::Hit) {
                    hits += 1;
                }
            }
            let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
            assert_eq!(hits, ITERS, "expected Blood/L0 hit every iteration");
            println!("walk_memo_backfill round={round} opt={}: {ns:.1} ns/call (hits={hits})", opt == 1);
            // Benchmark repeated store_if_valid_at (Vec reuse vs Box realloc).
            let t1 = std::time::Instant::now();
            for i in 0..ITERS as u64 {
                walk_memo::store_if_valid_at(addr1, &w_round, h.wrapping_add(i * 2), smallvec::SmallVec::new(), &seed, marks, true);
            }
            let ns_s = t1.elapsed().as_nanos() as f64 / ITERS as f64;
            println!("walk_memo_store round={round} opt={}: {ns_s:.1} ns/call", opt == 1);
        }
    }
    walk_memo::OPT_FORCE.store(0, Relaxed);
    walk_memo::BLOOD_FORCE.store(0, Relaxed);
    walk_memo::FORCE.store(0, Relaxed);
}
