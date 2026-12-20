use super::*;
use crate::list::roots::{clear_list, set_for, set_root_signature};
use std::sync::atomic::Ordering::Relaxed;

fn stamped() -> Vec<u64> {
    STAMPED.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Runs `f` with the shared-table path on and the switch forced.
fn with_switch<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let _serial = crate::test_serial::lock();
    crate::list::table_shared::test_on(true);
    FORCE.store(if on { 1 } else { 2 }, Relaxed);
    stamped();
    let r = f();
    FORCE.store(0, Relaxed);
    crate::list::table_shared::test_on(false);
    r
}

const LIST: usize = 0x0b17_0000;
fn list(n: usize) -> crate::object::This {
    (LIST + n * 0x100) as crate::object::This
}
fn table(n: u64) -> u64 {
    0x4000_0000 + n * 0x1000
}

#[test]
fn a_table_set_under_a_dead_bind_is_stamped_when_a_live_bind_comes() {
    with_switch(true, || {
        let l = list(1);
        clear_list(l);
        set_compute_state(l, true);
        set_for(l, true, 3, table(1), true);
        set_for(l, true, 1, table(2), true);
        pay_for(l);
        assert!(stamped().is_empty(), "nothing is read by a dropped dispatch");
        set_compute_state(l, false);
        assert!(stamped().is_empty(), "a bind does not pay: its tables are set after it");
        pay_for(l);
        assert_eq!(stamped(), vec![table(2), table(1)], "slot order");
        // Live now: a set is stamped at the set, and nothing is owed twice.
        set_for(l, true, 5, table(3), true);
        assert_eq!(stamped(), vec![table(3)]);
        pay_for(l);
        assert!(stamped().is_empty());
    });
}

#[test]
fn a_slot_set_again_or_cleared_owes_nothing_for_its_old_table() {
    with_switch(true, || {
        let l = list(2);
        clear_list(l);
        set_compute_state(l, true);
        set_for(l, true, 0, table(1), true);
        set_for(l, true, 0, table(2), true);
        set_for(l, true, 1, table(3), true);
        set_for(l, true, 1, 0xdead_0000, false); // now a plain address, not a table
        set_for(l, true, 2, table(4), true);
        set_root_signature(l, true, 0x77 as crate::object::This); // a new signature clears the roots
        set_compute_state(l, false);
        pay_for(l);
        assert!(stamped().is_empty(), "a debt dies with its slot");
        set_compute_state(l, true);
        set_for(l, true, 0, table(5), true);
        set_for(l, true, 0, table(6), true);
        set_compute_state(l, false);
        // The title sets slot 0 again after the bind: the table it replaced is never read.
        set_for(l, true, 0, table(7), true);
        assert_eq!(stamped(), vec![table(7)]);
        pay_for(l);
        assert!(stamped().is_empty());
    });
}

#[test]
fn graphics_tables_and_the_switch_off_are_stamped_at_the_set() {
    with_switch(true, || {
        let l = list(3);
        clear_list(l);
        set_compute_state(l, true);
        set_for(l, false, 0, table(1), true);
        assert_eq!(stamped(), vec![table(1)], "the graphics bind point is not compute");
    });
    with_switch(false, || {
        let l = list(4);
        clear_list(l);
        set_compute_state(l, true);
        set_for(l, true, 0, table(1), true);
        assert_eq!(stamped(), vec![table(1)]);
    });
}

/// The proof: over random recordings, every table a live bind point names is stamped by the time
/// the point goes live and stays stamped when a dispatch reads it, and the debt-paying path stamps
/// only tables the stamp-at-set path stamps too.
#[test]
fn at_every_live_dispatch_every_named_table_was_stamped_as_it_is_without_the_switch() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for round in 0..300usize {
        // One recording, as a list of ops.
        let ops: Vec<(u8, u64, u64)> = (0..60).map(|_| (next(6) as u8, next(6), next(40))).collect();
        let mut seen = [Vec::new(), Vec::new()];
        for (side, on) in [(0usize, false), (1, true)] {
            with_switch(on, || {
                let l = list(8 + round % 8);
                clear_list(l);
                let mut live = false;
                // The tables the title named per compute slot (the model of what a dispatch reads).
                let mut named: [Option<u64>; 6] = [None; 6];
                let mut sig = 1usize;
                let mut have_stamped = std::collections::HashSet::new();
                let mut all: Vec<u64> = Vec::new();
                for &(op, slot, n) in &ops {
                    match op {
                        0 | 1 => {
                            set_for(l, true, slot as u32, table(n), true);
                            named[slot as usize] = Some(table(n));
                        }
                        2 => {
                            set_for(l, true, slot as u32, 0xfeed_0000 + n, false);
                            named[slot as usize] = None;
                        }
                        3 => {
                            live = n % 3 != 0;
                            set_compute_state(l, !live);
                        }
                        4 => {
                            sig += 1;
                            set_root_signature(l, true, sig as crate::object::This);
                            named = [None; 6];
                        }
                        _ => {
                            if live {
                                // A dispatch of a live pipeline: its flush pays, then every table it names is stamped.
                                pay_for(l);
                                let now = stamped();
                                have_stamped.extend(now.iter().copied());
                                all.extend(now);
                                for t in named.iter().flatten() {
                                    assert!(have_stamped.contains(t), "round {round}: table {t:#x} read unstamped (switch {on})");
                                }
                            }
                        }
                    }
                }
                all.extend(stamped());
                seen[side] = all;
            });
        }
        // Never a stamp the old path would not make.
        let old: std::collections::HashSet<u64> = seen[0].iter().copied().collect();
        assert!(seen[1].iter().all(|t| old.contains(t)), "round {round}");
        assert!(seen[1].len() <= seen[0].len(), "round {round}");
    }
}

/// The batched counters add up to what a shared atomic would (threads, flush at 256) and cost less per table.
#[test]
fn batched_counters_total_exactly() {
    let _serial = crate::test_serial::lock();
    let (d0, _, f0) = counts();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..1000 {
                    bump(0);
                }
                for _ in 0..300 {
                    bump(1);
                }
                // Another thread's unflushed remainder is not in `counts()`: flush by hand for the sum.
                let h = HERE.with(std::cell::Cell::get);
                DEFERRED.fetch_add(u64::from(h[0]), Relaxed);
                FORGOTTEN.fetch_add(u64::from(h[1]), Relaxed);
                HERE.with(|c| c.set([0; 2]));
            });
        }
    });
    let (d1, _, f1) = counts();
    assert_eq!((d1 - d0, f1 - f0), (4000, 1200));
}

/// ns per counted table: one shared atomic vs the batch, `THREADS` threads.
#[test]
#[ignore = "timing"]
fn bench_owed_counters() {
    const N: u64 = 2_000_000;
    for threads in [1usize, 5] {
        let time = |f: &(dyn Fn() + Sync)| {
            let t = std::time::Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(f);
                }
            });
            t.elapsed().as_nanos() as f64 / (N * threads as u64) as f64
        };
        for _ in 0..2 {
            let shared = time(&|| {
                for _ in 0..N {
                    DEFERRED.fetch_add(1, Relaxed);
                }
            });
            let batched = time(&|| {
                for _ in 0..N {
                    bump(0);
                }
            });
            println!("owed counter, {threads} threads: shared atomic {shared:.1} ns, batched {batched:.1} ns");
        }
    }
}
