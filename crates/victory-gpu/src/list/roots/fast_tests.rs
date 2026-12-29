//! Parity tests and `--release` microbenchmarks for `VICTORY_ROOT_DISPATCH_FAST=1`.
//!
//! Run tests:
//!   `CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run -j 2 -p victory-gpu -E 'test(root) | test(dispatch)'`
//! Run bench:
//!   `CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run -j 2 -p victory-gpu --release --run-ignored only bench_root_dispatch_fast --no-capture`

use super::*;
use crate::resource::{hold_import, retire_imports};

struct FastGuard;

impl FastGuard {
    fn set(on: bool) -> Self {
        victory_vulkan::pipeline::force_root_dispatch_fast(if on { 1 } else { 2 });
        Self
    }
}

impl Drop for FastGuard {
    fn drop(&mut self) {
        victory_vulkan::pipeline::force_root_dispatch_fast(0);
    }
}

#[test]
fn root_dispatch_fast_defaults_on() {
    if std::env::var_os("VICTORY_ROOT_DISPATCH_FAST").is_none() {
        victory_vulkan::pipeline::force_root_dispatch_fast(0);
        assert!(victory_vulkan::pipeline::root_dispatch_fast());
    }
}

#[test]
fn root_dispatch_fast_flush_words_and_carry_match_legacy() {
    let _serial = crate::test_serial::lock();
    let _g = FastGuard::set(false);
    crate::list::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (4 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (4 << 20) - 0x10000, 31, 0xd800_0000_0000);

    let run_seq = |list: crate::list::This, on: bool| -> (Vec<Vec<(u32, u64)>>, Vec<(u32, u64)>) {
        let _fg = FastGuard::set(on);
        tests::WRITTEN.with(|w| w.borrow_mut().clear());
        tests::RECORDING.with(|r| r.set(true));
        for d in 0..8u64 {
            for slot in 0..6u32 {
                set_for(list, true, slot, base + u64::from(slot) * 0x1000 + (d % 3) * 256, false);
            }
            set_constants_for(list, true, 6, 0, &[d as u32, 7, 9, 11]);
            let _ = flush_if_dirty(list, true);
        }
        tests::RECORDING.with(|r| r.set(false));
        let written = tests::WRITTEN.with(|w| {
            w.borrow()
                .iter()
                .map(|(_, words, uncached)| {
                    assert_eq!(words, uncached, "cached words must match uncached");
                    words.clone()
                })
                .collect()
        });
        let carried = carry::of(&[list]);
        clear_list(list);
        (written, carried)
    };

    let (w_off, c_off) = run_seq(0x9A00 as crate::list::This, false);
    let (w_on, c_on) = run_seq(0x9A10 as crate::list::This, true);
    assert_eq!(w_off, w_on, "flush words must match between fast off and on");
    assert_eq!(c_off.len(), c_on.len(), "carry history length must match");

    crate::list::heap_roots::test_published(0);
    retire_imports(base, base + (4 << 20));
    drop(mem);
}

#[test]
fn root_dispatch_fast_written_batch_matches_single() {
    let _serial = crate::test_serial::lock();
    let _fg = FastGuard::set(true);
    let s1 = [(0x5500_0000_0000u64, 0x1000u64), (0x5500_0001_0000, 0x2000)];
    let s2: [(u64, u64); 0] = [];
    let s3 = [(0x5500_0002_0000u64, 0x1000u64)];
    let s4 = [(0x5500_0003_0000u64, 0x4000u64)];
    let b1 = [(0x5510_0000_0000u64, 0x1000u64), (0x5510_0001_0000, 0x2000)];
    let b2: [(u64, u64); 0] = [];
    let b3 = [(0x5510_0002_0000u64, 0x1000u64)];
    let b4 = [(0x5510_0003_0000u64, 0x4000u64)];

    for pass in 0..3 {
        let mut single_all = true;
        let mut single_demoted = 0u64;
        for r in [&s1[..], &s2[..], &s3[..], &s4[..]] {
            let (d, ok) = crate::phys::vram_tiles::written::note_told(r);
            single_demoted += d;
            single_all &= ok;
        }
        let (batch_demoted, batch_ok) = crate::phys::vram_tiles::written::note_told_batch(&[&b1, &b2, &b3, &b4]);
        assert_eq!(batch_demoted, single_demoted, "pass {pass} demoted");
        assert_eq!(batch_ok, single_all, "pass {pass} settled");
    }
}

#[test]
fn root_dispatch_fast_dispatch_hint_heap_matches_legacy() {
    use std::sync::Arc;
    use victory_vulkan::indirect_clamp::precise::WriteSet;
    use victory_vulkan::stream::Command;

    let _serial = crate::test_serial::lock();
    if !crate::dispatch_hint::enabled() {
        return;
    }
    let prog = crate::dispatch_access::Prog::UNRESOLVABLE;
    let list = 0x9B00usize;
    crate::dispatch_hint::set_bound(
        list,
        &(crate::dispatch_hint::Info { class: crate::dispatch_hint::Class::Heap, root_uav: false }, Arc::from("fast_heap_test"), prog),
    );
    let _off = FastGuard::set(false);
    let h_off = crate::dispatch_hint::hint(list, None);
    drop(_off);
    let _on = FastGuard::set(true);
    let mut h_on = None;
    for _ in 0..70 {
        h_on = crate::dispatch_hint::hint(list, None);
    }
    match (h_off, h_on) {
        (Some(Command::DispatchHint(a)), Some(Command::DispatchHint(b))) => {
            assert_eq!(a.args_in_uav, b.args_in_uav);
            match (a.writes, b.writes) {
                (WriteSet::Heap(ra), WriteSet::Heap(rb)) => assert_eq!(ra, rb),
                (WriteSet::Unknown, WriteSet::Unknown) => {}
                (x, y) => panic!("mismatched write sets: {x:?} vs {y:?}"),
            }
        }
        _ => panic!("unexpected hints for Class::Heap"),
    }
}

#[test]
#[ignore = "timing: measures exclude_table_if_needed with VICTORY_STAMP_FAST_V5 off vs on"]
fn bench_exclude_v5() {
    let base = 0x7100_0000_0000u64;
    let iters = 200_000usize;
    for (label, v5) in [("exclude_table v4 (V5=0)", false), ("exclude_table v5 (V5=1)", true)] {
        crate::list::table_stamp_v2::v5::clear_here();
        crate::list::table_stamp_v2::v5::TEST_ON.with(|t| t.set(Some(v5)));
        super::set::exclude_table_if_needed_for_test(base);
        let t0 = std::time::Instant::now();
        for i in 0..iters {
            let off = ((i & 7) as u64) * 0x400;
            super::set::exclude_table_if_needed_for_test(base + off);
        }
        let el = t0.elapsed();
        println!("{label}: {:.2} ns/call ({iters} calls)", el.as_nanos() as f64 / iters as f64);
    }
    crate::list::table_stamp_v2::v5::TEST_ON.with(|t| t.set(None));
    crate::list::table_stamp_v2::v5::clear_here();
}

#[test]
#[ignore = "timing: measures VICTORY_ROOT_DISPATCH_FAST off vs on in ns/call"]
fn bench_root_dispatch_fast() {
    use std::sync::Arc;
    use std::time::Instant;
    let _serial = crate::test_serial::lock();
    bench::pin(3);

    super::super::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (64 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (64 << 20) - 0x10000, 32, 0xd800_0000_0000);

    const ROUNDS: usize = 7;
    let report = |name: &str, mut off: Vec<f64>, mut on: Vec<f64>| {
        off.sort_by(f64::total_cmp);
        on.sort_by(f64::total_cmp);
        let med_off = off[ROUNDS / 2];
        let med_on = on[ROUNDS / 2];
        let pct = if med_off > 0.0 { 100.0 * (med_on - med_off) / med_off } else { 0.0 };
        println!("{name:34} off med {med_off:6.1} (best {:5.1}) | on med {med_on:6.1} (best {:5.1}) ns/call | {pct:+5.1}%", off[0], on[0]);
    };

    // 1. `set_for` (non-table root argument)
    {
        const N: u64 = 100_000;
        let list = 0x9C00 as crate::list::This;
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                let t = Instant::now();
                for k in 0..N {
                    set_for(list, true, (k % 8) as u32, base + (k % 1024) * 256, false);
                }
                dst.push(t.elapsed().as_nanos() as f64 / N as f64);
            }
        }
        clear_list(list);
        report("roots::set_for (8 slots)", off, on);
    }

    // 2. `flush_if_dirty` (1 thread)
    {
        const N: u64 = 40_000;
        let list = 0x9C10 as crate::list::This;
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                for slot in 0..6u32 {
                    set_for(list, true, slot, base + u64::from(slot) * 0x1000, false);
                }
                let mut total = 0u128;
                for k in 0..N {
                    set_for(list, true, 4, base + 0x10_0000 + (k % 512) * 256, false);
                    set_for(list, true, 5, base + 0x20_0000 + (k % 4096) * 256, false);
                    let t = Instant::now();
                    std::hint::black_box(flush_if_dirty(list, true));
                    total += t.elapsed().as_nanos();
                }
                dst.push(total as f64 / N as f64);
            }
        }
        clear_list(list);
        report("roots::flush_if_dirty (1 thr)", off, on);
    }

    // 3. `stats::claim_slice` + `slice_written` (5 threads, lap 1 contention)
    {
        const N: u64 = 100_000;
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                let worst = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..5u64)
                        .map(|tid| {
                            s.spawn(move || {
                                let t = Instant::now();
                                for k in 0..N {
                                    let idx = (tid * 13_000 + k) % victory_vulkan::pipeline::PARAMETERS_SLICES;
                                    if is_on {
                                        let (ok, clean) = victory_vulkan::stats::claim_slice_fast(idx, 1);
                                        if ok {
                                            victory_vulkan::stats::slice_written_fast(idx, 1, clean);
                                        }
                                    } else if victory_vulkan::stats::claim_slice(idx, 1) {
                                        victory_vulkan::stats::slice_written(idx, 1);
                                    }
                                }
                                t.elapsed().as_nanos() as f64 / N as f64
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max)
                });
                dst.push(worst);
            }
        }
        report("claim+slice_written (5 thr,lap1)", off, on);
    }

    // 4. `written::note_told` (4 slices) vs `note_told_batch`
    {
        const N: u64 = 80_000;
        let r1 = [(base + 0x1000, 0x1000u64), (base + 0x2000, 0x2000)];
        let r2 = [(base + 0x10000, 0x4000u64)];
        let r3 = [(base + 0x20000, 0x1000u64)];
        let r4 = [(base + 0x30000, 0x8000u64)];
        let _ = crate::phys::vram_tiles::written::note_told_batch(&[&r1, &r2, &r3, &r4]);
        let _ = crate::phys::vram_tiles::written::note_told_batch(&[&r1, &r2, &r3, &r4]);
        for r in [&r1[..], &r2[..], &r3[..], &r4[..]] {
            let _ = crate::phys::vram_tiles::written::note_told(r);
        }
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                let t = Instant::now();
                for _ in 0..N {
                    if is_on {
                        std::hint::black_box(crate::phys::vram_tiles::written::note_told_batch(&[&r1, &r2, &r3, &r4]));
                    } else {
                        for r in [&r1[..], &r2[..], &r3[..], &r4[..]] {
                            std::hint::black_box(crate::phys::vram_tiles::written::note_told(r));
                        }
                    }
                }
                dst.push(t.elapsed().as_nanos() as f64 / N as f64);
            }
        }
        report("written::note_told (4 slices)", off, on);
    }

    // 5. `dispatch_hint::hint` (`Class::Heap`, bounded, 5 threads)
    if crate::dispatch_hint::enabled() {
        const N: u64 = 60_000;
        let prog = crate::dispatch_access::Prog::UNRESOLVABLE;
        let hash: Arc<str> = Arc::from("bench_heap_hash");
        for tid in 0..5usize {
            crate::dispatch_hint::set_bound(
                0x9D00 + tid,
                &(crate::dispatch_hint::Info { class: crate::dispatch_hint::Class::Heap, root_uav: false }, Arc::clone(&hash), prog),
            );
        }
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                let worst = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..5usize)
                        .map(|tid| {
                            s.spawn(move || {
                                let list = 0x9D00 + tid;
                                let t = Instant::now();
                                for _ in 0..N {
                                    std::hint::black_box(crate::dispatch_hint::hint(list, None));
                                }
                                t.elapsed().as_nanos() as f64 / N as f64
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max)
                });
                dst.push(worst);
            }
        }
        report("dispatch_hint::hint Heap (5 thr)", off, on);
    }

    // 6. `table_shared_wide::try_hit` vs `try_hit_with_fill` (filled table hit)
    {
        const N: u64 = 100_000;
        let table = base + 0x50_0000;
        let layout = [0u16, 0, 0, 0, 4, 0, 0, 0];
        crate::list::table_fill_note(0, layout.as_ptr() as u64, table);
        crate::list::table_shared::test_on(true);
        crate::list::table_shared::ensure(table);
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            for (is_on, dst) in [(false, &mut off), (true, &mut on)] {
                let _fg = FastGuard::set(is_on);
                let t = Instant::now();
                for _ in 0..N {
                    crate::list::table_shared::ensure(table);
                }
                dst.push(t.elapsed().as_nanos() as f64 / N as f64);
            }
        }
        crate::list::table_shared::test_on(false);
        report("table_shared::ensure (filled hit)", off, on);
    }

    super::super::heap_roots::test_published(0);
    retire_imports(base, base + (64 << 20));
    drop(mem);
}
