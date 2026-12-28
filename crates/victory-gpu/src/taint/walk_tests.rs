//! The batched table walks answer what the per-slot walks answer.

use super::*;
use crate::descriptor::{View, test_record};

/// A table of `slots` descriptor slots in real memory, filled with every kind of view, zero slots
/// between them and a foreign record at `foreign`, named by `list`'s compute root `slot`.
struct Table {
    _mem: Vec<u8>,
    list: usize,
    base: u64,
}

fn table(list: usize, slots: usize, foreign: Option<usize>) -> Table {
    let mut mem = vec![0u8; (slots + 2) * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    let buffers: Vec<_> = (0..6).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let mut placed = [0u32; 16];
    let mut shape = [0u32; 14];
    shape[0] = 1;
    shape[4] = 0x800;
    for i in 0..slots {
        let at = base + i as u64 * 32;
        let b = buffers[i % buffers.len()];
        placed[10] = 0x5000_0000 + i as u32 * 0x1000;
        match i % 9 {
            0 => test_record(at, View::Unordered(b, buffers[(i + 1) % 6], None)),
            1 => test_record(at, View::Shader(b, None)),
            2 => test_record(at, View::Constant(0x6000_0000 + i as u64, 256)),
            3 => test_record(at, View::Placed(true, shape, placed)),
            4 => test_record(at, View::Placed(true, [0; 14], placed)),
            5 => test_record(at, View::Placed(false, shape, placed)),
            6 => test_record(at, View::Unordered(0, 0, None)),
            7 => {} // a zero slot
            _ => test_record(at, View::Sampler([i as u32; 13])),
        }
        if foreign == Some(i) {
            // SAFETY: inside `mem`.
            unsafe { (at as *mut [u32; 3]).write_unaligned([0xdead_beef, 1, 2]) };
        }
    }
    crate::list::roots::set_for(list as crate::object::This, true, 0, base, true);
    Table { _mem: mem, list, base }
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
fn the_batched_walks_answer_what_the_per_slot_walks_answer() {
    let _serial = crate::test_serial::lock();
    for (n, slots, foreign) in [(0x7100, 12, None), (0x7110, 80, None), (0x7120, 120, Some(70)), (0x7130, 300, None)] {
        let t = table(n, slots, foreign);
        assert!(crate::resource::readable_end(t.base).is_some(), "the table is readable");
        let each = roots_of_each(t.list, true);
        assert!(same(&walk::roots_of(t.list, true), &each), "roots_of, {slots} slots");
        assert!(!each.tables.is_empty(), "the table is walked");
        assert_eq!(walk::extra_compute_uavs(t.list), extra_compute_uavs_each(t.list), "extra, {slots} slots");
        if slots > 80 {
            assert!(!extra_compute_uavs_each(t.list).is_empty(), "slots past 16 are walked");
        }
        crate::list::roots::clear_list(t.list as crate::object::This);
    }
}

#[test]
fn a_cache_answers_once_and_forgets_on_request() {
    let _serial = crate::test_serial::lock();
    let t = table(0x7200, 60, None);
    let mut c = walk::Cache::new(t.list);
    let first = c.roots().uav.clone();
    let (r, extra) = c.both();
    assert_eq!(r.uav, first);
    assert_eq!(extra, extra_compute_uavs_each(t.list).as_slice());
    c.forget();
    assert_eq!(c.roots().uav, first);
    crate::list::roots::clear_list(t.list as crate::object::This);
}

/// A list with `sizes.len()` compute root tables of those slot counts, each in memory of its own.
fn tables_of(list: usize, sizes: &[usize]) -> (Vec<Vec<u8>>, usize) {
    let mut keep = Vec::new();
    let buffers: Vec<_> = (0..8).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let mut shape = [0u32; 14];
    shape[0] = 1;
    shape[4] = 0x800;
    let mut placed = [0u32; 16];
    for (root, &slots) in sizes.iter().enumerate() {
        let mut mem = vec![0u8; (slots + 2) * 32];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        for i in 0..slots {
            let at = base + i as u64 * 32;
            let b = buffers[(i + root) % buffers.len()];
            placed[10] = 0x5000_0000 + (i + root * 1000) as u32 * 0x1000;
            match i % 4 {
                0 => test_record(at, View::Unordered(b, 0, None)),
                1 => test_record(at, View::Shader(b, None)),
                2 => test_record(at, View::Placed(true, shape, placed)),
                _ => test_record(at, View::Constant(0x6000_0000 + i as u64, 256)),
            }
        }
        crate::list::roots::set_for(list as crate::object::This, true, root as u32, base, true);
        keep.push(mem);
    }
    (keep, list)
}

/// ns per hook of the table walks of a dispatch, five threads at once: the old shape (roots twice,
/// the extra walk twice, a per-slot lookup each) against the batched one (each once).
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_dispatch_walks --no-capture`
#[test]
#[ignore = "timing: prints ns per dispatch hook, five threads"]
fn bench_dispatch_walks() {
    let _serial = crate::test_serial::lock();
    const N: u32 = 20_000;
    let threads: u64 = std::env::var("BENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let run = |name: &str, f: fn(usize)| {
        let handles: Vec<_> = (0..threads as usize)
            .map(|i| {
                std::thread::spawn(move || {
                    let list = 0x7300 + i * 0x10;
                    let (_keep, list) = tables_of(list, &[20, 40, 120, 12]);
                    for _ in 0..500 {
                        f(list);
                    }
                    let t = std::time::Instant::now();
                    for _ in 0..N {
                        f(list);
                    }
                    let d = t.elapsed();
                    crate::list::roots::clear_list(list as crate::object::This);
                    d
                })
            })
            .collect();
        let worst = handles.into_iter().map(|t| t.join().unwrap()).max().unwrap();
        println!("{name:34} {:8.0} ns/hook", worst.as_nanos() as f64 / f64::from(N));
    };
    run("roots_of, per slot", |l| drop(std::hint::black_box(roots_of_each(l, true))));
    run("roots_of, batched", |l| drop(std::hint::black_box(walk::roots_of(l, true))));
    run("extra walk, per slot", |l| drop(std::hint::black_box(extra_compute_uavs_each(l))));
    run("extra walk, batched", |l| drop(std::hint::black_box(walk::extra_compute_uavs(l))));
    run("on_dispatch shape, old (2+2 walks)", |l| {
        for _ in 0..2 {
            drop(std::hint::black_box(roots_of_each(l, true)));
            drop(std::hint::black_box(extra_compute_uavs_each(l)));
        }
    });
    run("on_dispatch shape, new (1+1 walks)", |l| {
        drop(std::hint::black_box(walk::roots_of(l, true)));
        drop(std::hint::black_box(walk::extra_compute_uavs(l)));
    });
}

#[test]
fn a_hint_gets_the_walk_of_its_hook_once_and_only_for_its_list() {
    let _serial = crate::test_serial::lock();
    let t = table(0x7400, 60, None);
    let other = table(0x7410, 30, None);
    let want = dispatch_writes(t.list);
    assert!(want.as_ref().is_some_and(|w| !w.is_empty()), "the table is written through");
    let mut c = walk::Cache::new(t.list);
    c.roots();
    walk::hand_off(t.list, c);
    // Another list's hint does not take it, and answers by its own tables.
    assert_ne!(dispatch_writes(other.list), want);
    assert_eq!(dispatch_writes(t.list), want, "the handed-over walk answers what a fresh one does");
    assert!(walk::take_handoff(t.list).is_none(), "it is given out once");
    assert_eq!(dispatch_writes(t.list), want);
    // A cache that never walked, or was forgotten, hands over nothing.
    let mut c = walk::Cache::new(t.list);
    c.roots();
    c.forget();
    walk::hand_off(t.list, c);
    assert!(walk::take_handoff(t.list).is_none());
    crate::list::roots::clear_list(t.list as crate::object::This);
    crate::list::roots::clear_list(other.list as crate::object::This);
}

#[test]
fn a_discarded_handoff_is_gone_and_another_lists_stays() {
    let _serial = crate::test_serial::lock();
    let t = table(0x7450, 40, None);
    let mut c = walk::Cache::new(t.list);
    c.roots();
    walk::hand_off(t.list, c);
    discard_handoff(t.list + 1);
    assert_eq!(walk::peek_handoff(t.list, |_| ()).is_some(), walk::handoff_enabled(), "of another list");
    discard_handoff(t.list);
    assert!(walk::take_handoff(t.list).is_none());
    crate::list::roots::clear_list(t.list as crate::object::This);
}

#[test]
fn with_dispatch_writes_matches_and_keeps_pool_uav_capacity() {
    let _serial = crate::test_serial::lock();
    struct ResetPool;
    impl Drop for ResetPool {
        fn drop(&mut self) {
            crate::compute_hooks::ROOTS_POOL.force(None);
        }
    }
    let _reset = ResetPool;
    crate::compute_hooks::ROOTS_POOL.force(Some(true));
    std::thread::spawn(|| {
        // Mixed table (table UAVs + placed UAVs): matches `dispatch_writes`.
        let mixed = table(0x7420, 40, None);
        let expected = dispatch_writes(mixed.list);
        assert!(expected.as_ref().is_some_and(|w| !w.is_empty()));
        assert_eq!(with_dispatch_writes(mixed.list, |r| r.map(|s| s.to_vec())), expected);
        crate::list::roots::clear_list(mixed.list as crate::object::This);

        // UAV-only table (takes the borrowed `r.uav` path): preserves `r.uav` capacity in `POOL`.
        let list = 0x7430usize;
        let b = crate::resource::test_buffer(0x4000) as usize;
        let mut mem = vec![0u8; 18 * 32];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        test_record(base, View::Unordered(b, 0, None));
        crate::list::roots::set_for(list as crate::object::This, true, 0, base, true);
        let expected_uav = buffer_of(b).expect("buffer span");
        let got = with_dispatch_writes(list, |r| r.map(|s| s.to_vec()));
        assert_eq!(got, Some(vec![expected_uav]));
        let cap = walk::pool_top_uav_cap().expect("pooled Roots after with_dispatch_writes");
        assert!(cap > 0, "r.uav capacity must stay warm in the pool (got {cap})");
        crate::list::roots::clear_list(list as crate::object::This);

        // Unbound / empty list: `None` ("unknown").
        assert_eq!(with_dispatch_writes(0x7440, |r| r.map(|s| s.to_vec())), None);
    })
    .join()
    .unwrap();
}

/// `on_dispatch` then the hint's `dispatch_writes`, five threads: the walk done twice (old) against once.
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_hook_and_hint --no-capture`
#[test]
#[ignore = "timing: prints ns per dispatch (hook + hint), five threads"]
fn bench_hook_and_hint() {
    let _serial = crate::test_serial::lock();
    const N: u32 = 20_000;
    let run = |name: &str, handoff: bool| {
        let handles: Vec<_> = (0..5usize)
            .map(|i| {
                std::thread::spawn(move || {
                    let (_keep, list) = tables_of(0x7500 + i * 0x10, &[20, 40, 120, 12]);
                    let one = |list: usize| {
                        let mut c = walk::Cache::new(list);
                        c.both();
                        if handoff {
                            walk::hand_off(list, c);
                        }
                        std::hint::black_box(dispatch_writes(list));
                    };
                    for _ in 0..500 {
                        one(list);
                    }
                    let t = std::time::Instant::now();
                    for _ in 0..N {
                        one(list);
                    }
                    let d = t.elapsed();
                    crate::list::roots::clear_list(list as crate::object::This);
                    d
                })
            })
            .collect();
        let worst = handles.into_iter().map(|t| t.join().unwrap()).max().unwrap();
        println!("{name:34} {:8.0} ns/dispatch", worst.as_nanos() as f64 / f64::from(N));
    };
    run("hook + hint, walks twice", false);
    run("hook + hint, hand-off", true);
}

#[test]
fn the_census_takes_the_walk_of_the_hook_and_leaves_it_for_the_hint() {
    let _serial = crate::test_serial::lock();
    let t = table(0x7600, 60, None);
    let other = table(0x7610, 30, None);
    let (want_w, want_r) = crate::taint::written_and_read(t.list, true);
    assert!(!want_w.is_empty() && !want_r.is_empty(), "the table writes and reads buffers");
    // No hook ran: the census walks.
    assert_eq!(crate::taint::written_and_read_after_hook(t.list), (want_w.clone(), want_r.clone()));
    let mut c = walk::Cache::new(t.list);
    c.both();
    walk::hand_off(t.list, c);
    // The handed-over walk answers what a fresh one does, any number of times, and for its own list only.
    for _ in 0..3 {
        assert_eq!(crate::taint::written_and_read_after_hook(t.list), (want_w.clone(), want_r.clone()));
    }
    assert_eq!(crate::taint::written_and_read_after_hook(other.list), crate::taint::written_and_read(other.list, true));
    assert_ne!(crate::taint::written_and_read(other.list, true), (want_w.clone(), want_r.clone()));
    // It was only looked at: the hint still takes it, once.
    assert!(walk::take_handoff(t.list).is_some());
    assert!(walk::take_handoff(t.list).is_none());
    crate::list::roots::clear_list(t.list as crate::object::This);
    crate::list::roots::clear_list(other.list as crate::object::This);
}

/// What the census's question costs after `on_dispatch`: its own walk (old) against the hook's (new), five threads.
///
/// `cargo nextest run -p victory-gpu --release --run-ignored only bench_census_walk --no-capture`
#[test]
#[ignore = "timing: prints ns per census-frame dispatch, five threads"]
fn bench_census_walk() {
    let _serial = crate::test_serial::lock();
    const N: u32 = 20_000;
    let run = |name: &str, handed: bool| {
        let handles: Vec<_> = (0..5usize)
            .map(|i| {
                std::thread::spawn(move || {
                    let (_keep, list) = tables_of(0x7700 + i * 0x10, &[20, 40, 120, 12]);
                    let mut c = walk::Cache::new(list);
                    c.both();
                    walk::hand_off(list, c);
                    let one = || {
                        if handed {
                            std::hint::black_box(crate::taint::written_and_read_after_hook(list))
                        } else {
                            std::hint::black_box(crate::taint::written_and_read(list, true))
                        }
                    };
                    for _ in 0..500 {
                        one();
                    }
                    let t = std::time::Instant::now();
                    for _ in 0..N {
                        one();
                    }
                    let d = t.elapsed();
                    crate::list::roots::clear_list(list as crate::object::This);
                    d
                })
            })
            .collect();
        let worst = handles.into_iter().map(|t| t.join().unwrap()).max().unwrap();
        println!("{name:34} {:8.0} ns/dispatch", worst.as_nanos() as f64 / f64::from(N));
    };
    for _ in 0..3 {
        run("census walk of its own", false);
        run("census takes the hook's walk", true);
    }
}

#[test]
fn blood_taint_walk_table_matches_rust_across_all_variants_and_fallbacks() {
    let _serial = crate::test_serial::lock();
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            crate::descriptor::batch_memo_blood::set_test_enabled(None);
            super::walk_memo::FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _g = Guard;

    // 1. Mixed table covering all Slim variants, zero slots, and a foreign non-tag slot.
    let t = table(0x7800, 16, Some(10));
    let params = [(0u32, t.base)];
    let each = roots_of_each(t.list, true);

    // Rust baseline (Blood off)
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(false));
    let rust_r = walk::roots_of_params(&params, true);
    assert!(same(&rust_r, &each), "rust baseline matches roots_of_each");

    // Blood first pass (cold -> fallback populates BloodViewMemo)
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(true));
    super::walk_memo::FORCE.store(2, std::sync::atomic::Ordering::Relaxed); // ensure we test Blood directly, not walk_memo
    let blood_cold = walk::roots_of_params(&params, true);
    assert!(same(&blood_cold, &each), "blood cold fallback matches roots_of_each");

    // Blood second pass (warm -> full hit inside Blood kernel!)
    let blood_warm = walk::roots_of_params(&params, true);
    assert!(same(&blood_warm, &each), "blood warm hit matches roots_of_each");

    // 2. Empty / non-table buffer -> any_view == false -> raw span fallback parity.
    let mut raw_mem = vec![0u8; 20 * 32];
    let raw_base = (raw_mem.as_mut_ptr() as u64 + 31) & !31;
    // Put a non-tag word at slot 0 so it's clearly not a descriptor table.
    unsafe { (raw_base as *mut [u32; 3]).write_unaligned([0xdead_beef, 1, 2]) };
    crate::list::roots::set_for(0x7810 as crate::object::This, true, 1, raw_base, true);
    let raw_params = [(1u32, raw_base)];
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(false));
    let rust_raw = walk::roots_of_params(&raw_params, true);
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(true));
    let blood_raw = walk::roots_of_params(&raw_params, true);
    assert!(same(&blood_raw, &rust_raw), "raw non-table fallback matches");

    // 3. Stale frees / rewritten slot -> partial miss falls back cleanly to Rust.
    let mut stale_mem = vec![0u8; 16 * 32];
    let stale_base = (stale_mem.as_mut_ptr() as u64 + 31) & !31;
    let b1 = crate::resource::test_buffer(0x1000) as usize;
    let b2 = crate::resource::test_buffer(0x2000) as usize;
    test_record(stale_base, View::Unordered(b1, 0, None));
    test_record(stale_base + 32, View::Shader(b2, None));
    let sp = [(0u32, stale_base)];
    let _ = walk::roots_of_params(&sp, true); // populate Blood
    let warm_ok = walk::roots_of_params(&sp, true);
    assert_eq!(warm_ok.uav.len(), 1);
    assert_eq!(warm_ok.tables.len(), 2);
    // Replace slot 1 with a brand-new unseen view (partial miss on slot 1 after slot 0 hit).
    let b3 = crate::resource::test_buffer(0x3000) as usize;
    test_record(stale_base + 32, View::Shader(b3, None));
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(false));
    let want_after = walk::roots_of_params(&sp, true);
    crate::descriptor::batch_memo_blood::set_test_enabled(Some(true));
    let got_after = walk::roots_of_params(&sp, true);
    assert!(same(&got_after, &want_after), "partial miss must fall back cleanly without duplicating slot 0");
    assert_eq!(got_after.uav.len(), 1);
    assert_eq!(got_after.tables.len(), 2);

    crate::list::roots::clear_list(t.list as crate::object::This);
    crate::list::roots::clear_list(0x7810 as crate::object::This);
}

#[test]
#[ignore = "timing: taint::walk::roots_of_params Rust walk_memo vs Blood taint_walk_table"]
fn bench_taint_walk_table() {
    let _serial = crate::test_serial::lock();
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            crate::descriptor::batch_memo_blood::set_test_enabled(None);
            super::walk_memo::FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _g = Guard;

    // Simulate 16 distinct 16-slot tables (mimics 31.5% walk_memo miss rate on direct-mapped table).
    let buffers: Vec<_> = (0..16).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
    let mut shape = [0u32; 14];
    shape[0] = 1;
    shape[4] = 0x800;
    let mut placed = [0u32; 16];
    let n_tables = 64usize;
    let mut mems = Vec::with_capacity(n_tables);
    let mut addrs = Vec::with_capacity(n_tables);
    for t_idx in 0..n_tables {
        let mut mem = vec![0u8; 18 * 32];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        for i in 0..16usize {
            let at = base + (i as u64) * 32;
            let b = buffers[(i + t_idx) % buffers.len()];
            placed[10] = 0x5000_0000 + ((i + t_idx * 17) as u32) * 0x1000;
            match (i + t_idx) % 5 {
                0 => test_record(at, View::Unordered(b, 0, None)),
                1 => test_record(at, View::Shader(b, None)),
                2 => test_record(at, View::Constant(0x6000_0000 + (i as u64) * 256, 256)),
                3 => test_record(at, View::Placed(true, shape, placed)),
                _ => {} // zero slot
            }
        }
        addrs.push(base);
        mems.push(mem);
    }

    let iters = 100_000usize;
    for (label, use_blood, wm_force) in [
        ("Rust (view_memo, walk_memo off)", false, 2),
        ("Rust (view_memo + walk_memo on)", false, 1),
        ("Blood taint_walk_table (fused)", true, 2),
    ] {
        crate::descriptor::batch_memo_blood::set_test_enabled(Some(use_blood));
        super::walk_memo::FORCE.store(wm_force, std::sync::atomic::Ordering::Relaxed);
        // Warmup.
        for &base in &addrs {
            let _ = std::hint::black_box(walk::roots_of_params(&[(0, base)], true));
        }
        let t0 = std::time::Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let r = walk::roots_of_params(&[(0, addrs[i % n_tables])], true);
            acc += r.uav.len() + r.tables.len() + r.uav_placed.len();
            walk::pool_give(r);
        }
        let el = t0.elapsed();
        eprintln!("{label:<34}: {:6.1} ns/table (acc={acc})", el.as_nanos() as f64 / iters as f64);
    }
}
