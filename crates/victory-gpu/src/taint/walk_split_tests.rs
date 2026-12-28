//! `VICTORY_LIST_HOOKS_V2`: a table walked with its constant buffer views apart answers what the plain walk answers, and the hook's cost.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_list_hooks_v2 --no-capture`

use super::*;
use crate::compute_hooks::LIST_HOOKS_V2;
use crate::descriptor::{View, test_record};

struct On;

impl On {
    fn new() -> Self {
        walk_memo::FORCE.store(1, Relaxed);
        LIST_HOOKS_V2.force(Some(true));
        Self
    }
}

impl Drop for On {
    fn drop(&mut self) {
        walk_memo::FORCE.store(0, Relaxed);
        walk_memo::BLOOD_FORCE.store(0, Relaxed);
        LIST_HOOKS_V2.force(None);
    }
}

/// `Roots` with its set-like list sorted: the one difference the walk may make.
fn parts(r: &Roots) -> impl PartialEq + std::fmt::Debug + use<> {
    let mut tables = r.tables.clone();
    tables.sort_unstable();
    (r.uav.clone(), r.raw.clone(), r.raw_inputs.clone(), r.raw_full.clone(), r.uav_placed.clone(), r.uav_other, tables)
}

struct Tables {
    _mem: Vec<u8>,
    base: u64,
    list: usize,
}

/// `n` tables of 16 slots, the roots of one list.
fn tables(list: usize, n: u64) -> Tables {
    let mut mem = vec![0u8; (n as usize * 18 + 2) * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    for t in 0..n {
        crate::list::roots::set_for(list as crate::object::This, true, t as u32, base + t * 18 * 32, true);
    }
    Tables { _mem: mem, base, list }
}

impl Tables {
    fn slot(&self, table: u64, i: u64) -> u64 {
        self.base + (table * 18 + i) * 32
    }
}

fn clear(at: u64) {
    // SAFETY: a slot of a `Tables`, alive in the caller.
    unsafe { std::ptr::write_bytes(at as *mut u8, 0, 32) };
}

#[test]
fn random_tables_answer_as_the_plain_walk_while_buffers_are_released() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut below = |n: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s % n
    };
    for backend in [1, 2] {
        walk_memo::BLOOD_FORCE.store(backend, Relaxed);
        let t = tables(0x7a00 + usize::from(backend) * 0x10, 3);
        let mut buffers: Vec<usize> = (0..6).map(|k| crate::resource::test_buffer(0x1000 * (k + 1)) as usize).collect();
        let hits = walk_memo::thread_counts()[0];
        for step in 0..4000u64 {
            // One slot changes a step, most often a constant: the live shape.
            let at = t.slot(below(3), below(16));
            let b = |i: u64| buffers[i as usize];
            match below(24) {
                0 => test_record(at, View::Unordered(b(below(6)), b(below(6)), None)),
                1 => test_record(at, View::Shader(b(below(6)), None)),
                2 => {
                    let (mut shape, mut words) = ([0u32; 14], [0u32; 16]);
                    shape[0] = below(2) as u32;
                    shape[4] = 0x800;
                    words[10] = 0x5000_0000 + below(64) as u32 * 0x1000;
                    test_record(at, View::Placed(true, shape, words));
                }
                3 => clear(at),
                4 => test_record(at, View::Constant(below(2) * 0x100, 256)),
                5 if step % 5 == 0 => {
                    // The title releases a buffer whose views are still in the tables.
                    let i = below(6) as usize;
                    crate::descriptor::forget(buffers[i]);
                    buffers[i] = crate::resource::test_buffer(0x1000 * (i as u64 + 1)) as usize;
                }
                6 if step % 7 == 0 => (0..16).for_each(|i| clear(t.slot(1, i))),
                _ if below(4) == 0 => test_record(at, View::Constant(0x6000_0000 + step * 256, 64 + below(8) as u32 * 64)),
                _ => {}
            }
            let each = parts(&roots_of_each(t.list, true));
            assert_eq!(parts(&walk::roots_of(t.list, true)), each, "backend {backend}, step {step}");
        }
        assert!(walk_memo::thread_counts()[0] - hits > 1000, "the memo answered");
        crate::list::roots::clear_list(t.list as crate::object::This);
    }
}

#[test]
fn a_new_constant_view_is_answered_from_the_memo_and_only_with_the_switch() {
    let _serial = crate::test_serial::lock();
    let _on = On::new();
    let t = tables(0x7a40, 1);
    let buffers = [0x1000, 0x2000].map(|n| crate::resource::test_buffer(n) as usize);
    test_record(t.slot(0, 0), View::Unordered(buffers[0], 0, None));
    test_record(t.slot(0, 1), View::Shader(buffers[1], None));
    for (on, at_least, at_most) in [(false, 0, 0), (true, 18, 20)] {
        LIST_HOOKS_V2.force(Some(on));
        let before = walk_memo::thread_counts()[0];
        for n in 0..20u64 {
            let range = (0x6000_0000 + (u64::from(on) * 100 + n) * 256, 256);
            test_record(t.slot(0, 2), View::Constant(range.0, 256));
            let r = walk::roots_of(t.list, true);
            assert_eq!(r.uav.len(), 1);
            assert_eq!(r.tables.last(), Some(&range));
        }
        let hits = walk_memo::thread_counts()[0] - before;
        assert!((at_least..=at_most).contains(&hits), "switch {on}: {hits} hits");
    }
    crate::list::roots::clear_list(t.list as crate::object::This);
}

#[test]
#[ignore = "timing: ns per compute hook chain and per table walk, VICTORY_LIST_HOOKS_V2 off and on, in turn"]
fn bench_list_hooks_v2() {
    use super::hook_bench::{Mix, QUIET, run};
    let _serial = crate::test_serial::lock();
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    QUIET.store(true, Relaxed);
    // The lists `run` makes, each with a program bound, as every dispatch has.
    for i in 0..5usize {
        for g in 0..4096 {
            crate::indirect_audit::note_compute_pipeline(0x10_0000 + (i * 5000 + g) * 0x10, "2506e7c55e535e91", true);
        }
    }
    let whole: fn(usize) = |l| crate::compute_hooks::run(l, false);
    let walk: fn(usize) = |l| {
        std::hint::black_box(walk::roots_of(l, true));
    };
    super::chain_bench::with_ticker(|| {
        for (mix, label) in [(Mix::Hit, "one content"), (Mix::Rotate, "8 contents"), (Mix::Fresh, "new constants each time")] {
            for threads in [1usize, 5] {
                for (f, what) in [(whole, "hook chain"), (walk, "table walk")] {
                    let mut ns = [Vec::new(), Vec::new()];
                    for round in 0..9 {
                        for side in [round % 2, 1 - round % 2] {
                            LIST_HOOKS_V2.force(Some(side == 1));
                            ns[side].push(run("", threads, mix, super::chain_bench::REAL, f));
                        }
                    }
                    let [old, new] = ns.map(|mut v| {
                        v.sort_by(f64::total_cmp);
                        (v[0], v[v.len() / 2])
                    });
                    println!(
                        "{what}, {label:24} {threads} thr: median {:6.0} -> {:6.0} ns ({:+.0} %)   best {:6.0} -> {:6.0}",
                        old.1, new.1, (new.1 / old.1 - 1.0) * 100.0, old.0, new.0
                    );
                }
            }
        }
    });
    LIST_HOOKS_V2.force(None);
    QUIET.store(false, Relaxed);
    crate::phys::vram_tiles::written::TEST_TRACKING.store(false, Relaxed);
}
