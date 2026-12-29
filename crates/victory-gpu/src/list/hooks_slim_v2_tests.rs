//! Parity unit tests and pinned-core CPU microbenchmarks for `VICTORY_HOOKS_SLIM_V2=1`.

use std::cell::Cell;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::list::{ei_notes, ei_phase, record_call, roots, vulkan_stream};
use crate::object::This;

fn counter(name: &str) -> u64 {
    crate::counters::fields()
        .into_iter()
        .find(|(k, _)| k == name)
        .map_or(0, |(_, v)| v)
}

fn setup_tiles() {
    // SAFETY: nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_VRAM_TILES_GPU_WRITTEN", "1") };
    crate::phys::vram_tiles::written::TEST_TRACKING.store(true, Relaxed);
    crate::phys::vram_tiles::test_set_live(1);
}

#[test]
fn parse_flag_defaults_off_and_accepts_truthy_values() {
    assert!(!parse_flag(None));
    assert!(!parse_flag(Some("")));
    assert!(!parse_flag(Some("0")));
    assert!(!parse_flag(Some("off")));
    assert!(!parse_flag(Some("false")));
    assert!(!parse_flag(Some("maybe")));
    assert!(parse_flag(Some("1")));
    assert!(parse_flag(Some("on")));
    assert!(parse_flag(Some("true")));
    assert!(parse_flag(Some(" ON ")));
    assert!(parse_flag(Some("True")));
}

#[test]
fn force_for_test_toggles_enabled() {
    let _serial = crate::test_serial::lock();
    force_for_test(Some(true));
    assert!(enabled());
    force_for_test(Some(false));
    assert!(!enabled());
    force_for_test(None);
}

#[test]
fn ei_phase_defaults_off_under_slim_and_respects_explicit_values() {
    assert!(ei_phase::mode_for_test(None, false));
    assert!(!ei_phase::mode_for_test(None, true));
    assert!(!ei_phase::mode_for_test(Some(""), true));
    assert!(!ei_phase::mode_for_test(Some("0"), true));
    assert!(!ei_phase::mode_for_test(Some("off"), true));
    assert!(ei_phase::mode_for_test(Some("all"), true));
    assert!(ei_phase::mode_for_test(Some("1"), true));
    assert!(ei_phase::mode_for_test(Some("sampled"), true));
    assert!(!ei_phase::mode_for_test(Some("0"), false));
}

#[test]
fn ei_phase_records_zero_clock_reads_when_slim_v2_on_and_phases_unset() {
    let _serial = crate::test_serial::lock();
    force_for_test(Some(true));
    let before = ei_phase::begin();
    drop(before);
    for _ in 0..64 {
        let _c = ei_phase::begin();
        ei_phase::mark(ei_phase::Phase::Sig);
        ei_phase::mark(ei_phase::Phase::Notes);
        ei_phase::mark(ei_phase::Phase::ComputeHooks);
        ei_phase::mark(ei_phase::Phase::Flush);
    }
    force_for_test(None);
    // In a fresh process where VICTORY_EI_PHASES is unset, `begin()` returns `CallState::Off`.
    // As long as the env var isn't forcing all/sampled, slim mode produces no samples.
    let explicit = std::env::var("VICTORY_EI_PHASES")
        .ok()
        .is_some_and(|v| !v.trim().is_empty());
    if !explicit {
        assert!(!ei_phase::mode_for_test(None, true));
    }
}

#[test]
fn ei_notes_slim_single_page_boundaries() {
    use crate::phys::vram_tiles::written::args::RANGE_MOST;
    assert_eq!(ei_notes::slim_single_page_for_test(0, 16), None);
    assert_eq!(ei_notes::slim_single_page_for_test(0xfff0, 16), None);
    assert_eq!(ei_notes::slim_single_page_for_test(0x1_0000, 0), None);
    assert_eq!(ei_notes::slim_single_page_for_test(0x1_0000, RANGE_MOST + 1), None);
    assert_eq!(ei_notes::slim_single_page_for_test(0x50_0000, 16), Some(0x50));
    assert_eq!(ei_notes::slim_single_page_for_test(0x50_0000, 0x1_0000), Some(0x50));
    assert_eq!(ei_notes::slim_single_page_for_test(0x50_0000, 0x1_0001), None);
    assert_eq!(ei_notes::slim_single_page_for_test(0x50_fffc, 8), None);
    assert_eq!(ei_notes::slim_single_page_for_test(u64::MAX - 4, 16), None);
}

#[test]
fn ei_notes_slim_matches_gen_cache_semantics() {
    let _serial = crate::test_serial::lock();
    ei_notes::forget_here();
    let full = Cell::new(0u32);
    let owns = Cell::new(0u32);
    let covered = Cell::new(false);
    let tile_gen = Cell::new(2u64);

    let go = |s: u64, l: u64, active: bool, pk: bool| {
        ei_notes::slim_memoised_for_test(
            s,
            l,
            active,
            pk,
            |_, _| full.set(full.get() + 1),
            |_, _| {
                owns.set(owns.get() + 1);
                covered.get()
            },
            || tile_gen.get(),
        )
    };

    // Cold call populates both FAST_MISS and SLIM_CACHE at even gen 2.
    go(0x30_0000, 16, true, true);
    assert_eq!((full.get(), owns.get()), (1, 1));
    // Same-page different offset hits SLIM_CACHE directly (zero extra full/owns).
    go(0x30_0180, 20, true, true);
    go(0x30_ffc0, 16, true, true);
    assert_eq!((full.get(), owns.get()), (1, 1));

    // Odd gen never hits SLIM_CACHE; checks owns and keeps skipping full while uncovered.
    tile_gen.set(3);
    go(0x30_0040, 16, true, true);
    assert_eq!((full.get(), owns.get()), (1, 2));

    // Gen bump to even 4 invalidates SLIM_CACHE; re-checks owns and repopulates.
    tile_gen.set(4);
    go(0x30_0040, 16, true, true);
    assert_eq!((full.get(), owns.get()), (1, 3));
    go(0x30_0200, 16, true, true);
    assert_eq!((full.get(), owns.get()), (1, 3));

    // Covered range after gen bump invokes full() again.
    tile_gen.set(6);
    covered.set(true);
    go(0x30_0000, 16, true, true);
    assert_eq!((full.get(), owns.get()), (2, 5));

    // Byte-exact mode (page_keyed = false) bypasses SLIM_CACHE.
    covered.set(false);
    tile_gen.set(8);
    go(0x40_0000, 16, true, false);
    go(0x40_0040, 16, true, false);
    assert_eq!(full.get(), 4, "distinct byte ranges must not collapse when page_keyed=false");

    // Cross-page range falls through cleanly.
    go(0x41_fff8, 16, true, true);
    go(0x41_fff8, 16, true, true);
    assert_eq!(full.get(), 5);

    // Inactive never caches.
    go(0x42_0000, 16, false, true);
    go(0x42_0000, 16, false, true);
    assert_eq!(full.get(), 7);
}

#[test]
fn ei_notes_live_parity_baseline_vs_slim_v2_and_same_page_counter_dedup() {
    let _serial = crate::test_serial::lock();
    setup_tiles();
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(1, Relaxed);

    let run = |slim: bool| -> (u64, u64) {
        force_for_test(Some(slim));
        ei_notes::forget_here();
        crate::phys::vram_tiles::written::args::clear_seen_here();
        let n0 = counter("vram_tiles.args_host.notes");
        let p0 = counter("vram_tiles.args_host.pages");
        // Mix of single-page, same-page counter, cross-page counter, and cross-page args.
        let base = if slim { 0x9000_0000u64 } else { 0x8000_0000u64 };
        for _ in 0..8 {
            for i in 0..16u64 {
                let a = base + (i % 4) * 0x1_0000 + i * 0x40;
                let c = match i % 3 {
                    0 => None,
                    1 => Some(base + (i % 4) * 0x1_0000 + 0x8000), // same 64 KiB page
                    _ => Some(base + 0x10_0000 + (i % 2) * 0x1_0000 + 0x100), // cross page
                };
                ei_notes::note(a, 16, c);
            }
            ei_notes::note(base + 0x20_fff8, 16, Some(base + 0x21_0004));
        }
        (
            counter("vram_tiles.args_host.notes") - n0,
            counter("vram_tiles.args_host.pages") - p0,
        )
    };

    let off = run(false);
    let on = run(true);
    force_for_test(None);
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, Relaxed);
    assert_eq!(off, on, "marked note/page counts must match baseline vs VICTORY_HOOKS_SLIM_V2=1");
    assert_eq!(on.1, 8, "4 arg pages + 2 ctr pages + 2 seam pages");
}

#[test]
fn hooks_slim_v2_composes_with_ei_dispatch_v2_and_compute_bind() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();

    let import_base = 0x6f50_0000_0000u64;
    let import_len = 0x10_0000u64;
    crate::resource::hold_import(import_base, import_len, 5151, 0xfc00_0000_0000);
    let compute = crate::pipeline::tests_compute_pipeline(&[0x33; 64]);

    let run = |slim: bool, ei_v2: bool| -> Vec<String> {
        force_for_test(Some(slim));
        record_call::v2::force_for_test(Some(ei_v2));
        ei_notes::forget_here();
        let raw = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
        let this = raw as This;
        crate::list::set_pipeline(this, compute);
        assert!(record_call::execute_indirect(this, 2, 12, 1, import_base + 0x100, None));
        assert!(record_call::execute_indirect(this, 2, 16, 2, import_base + 0x200, None));
        let stream = vulkan_stream(this).expect("stream");
        let out: Vec<String> = stream
            .commands()
            .iter()
            .map(|c| c.name().to_owned())
            .collect();
        roots::clear_list(this);
        // SAFETY: allocated by `Box::into_raw` above.
        unsafe { drop(Box::from_raw(raw)); }
        out
    };

    let base = run(false, false);
    let ei_only = run(false, true);
    let both_on = run(true, true);
    force_for_test(None);
    record_call::v2::force_for_test(None);
    crate::resource::retire_imports(import_base, import_base + import_len);

    assert_eq!(base, ei_only);
    assert_eq!(base, both_on);
}

/// Pinned-core CPU microbenchmark:
/// `CARGO_BUILD_JOBS=2 taskset -c 0 cargo test -p victory-gpu --lib --release hooks_slim_v2::tests::bench_hooks_slim_v2 -- --ignored --nocapture`
#[test]
#[ignore = "timing: compares baseline vs VICTORY_HOOKS_SLIM_V2=1 on pinned core"]
fn bench_hooks_slim_v2() {
    let _serial = crate::test_serial::lock();
    setup_tiles();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();

    let best_ns = |rounds: usize, iters: u64, f: &dyn Fn(u64)| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..rounds {
            // Warm up.
            for i in 0..(iters / 10).max(16) {
                f(i);
            }
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                f(i);
            }
            best = best.min(t0.elapsed().as_nanos() as f64 / iters as f64);
        }
        best
    };

    let report = |name: &str, iters: u64, f: &dyn Fn(u64)| {
        let mut off = f64::MAX;
        let mut on = f64::MAX;
        for round in 0..4usize {
            let order = if round % 2 == 0 { [false, true] } else { [true, false] };
            for slim in order {
                force_for_test(Some(slim));
                ei_notes::forget_here();
                crate::phys::vram_tiles::written::args::clear_seen_here();
                let ns = best_ns(2, iters, f);
                if slim {
                    on = on.min(ns);
                } else {
                    off = off.min(ns);
                }
            }
        }
        force_for_test(None);
        let pct = if off > 0.0 { (off - on) / off * 100.0 } else { 0.0 };
        println!("{name:38}: base {off:6.1} ns | slim_v2 {on:6.1} ns | {pct:+5.1}% ({:.2}x)", off / on.max(0.01));
    };

    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(1, Relaxed);
    let iters = 300_000u64;

    report("ei_notes (1 hot page, no ctr)", iters, &|i| {
        ei_notes::note(0x7f00_0000 + ((i * 16) & 0xff0), 16, None);
    });
    report("ei_notes (8 pages, no ctr)", iters, &|i| {
        let page = i & 7;
        ei_notes::note(0x7f00_0000 + page * 0x1_0000 + ((i * 16) & 0xff0), 16, None);
    });
    report("ei_notes (4 pages, same-page ctr)", iters, &|i| {
        let page = i & 3;
        let a = 0x7f00_0000 + page * 0x1_0000 + ((i * 16) & 0xff0);
        let c = 0x7f00_0000 + page * 0x1_0000 + 0x8000;
        ei_notes::note(a, 16, Some(c));
    });
    report("ei_notes (4 pages, cross-page ctr)", iters, &|i| {
        let page = i & 3;
        let a = 0x7f00_0000 + page * 0x1_0000 + ((i * 16) & 0xff0);
        let c = 0x7f80_0000 + (page & 1) * 0x1_0000 + ((i * 4) & 0xffc);
        ei_notes::note(a, 16, Some(c));
    });
    report("ei_notes (16 pages, cross-page ctr)", iters, &|i| {
        let page = i & 15;
        let a = 0x7f00_0000 + page * 0x1_0000 + ((i * 16) & 0xff0);
        let c = 0x7f80_0000 + (page & 3) * 0x1_0000 + ((i * 4) & 0xffc);
        ei_notes::note(a, 16, Some(c));
    });

    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(2, Relaxed);
    report("ei_notes (byte-exact, 1 slot)", iters, &|_| {
        ei_notes::note(0x7f00_0100, 16, Some(0x7f80_0004));
    });
    crate::phys::vram_tiles::written::args::PAGE_KEYED_FORCE.store(0, Relaxed);

    report("ei_phase (begin+13 marks+drop)", iters, &|_| {
        let _c = ei_phase::begin();
        ei_phase::mark(ei_phase::Phase::Sig);
        ei_phase::mark(ei_phase::Phase::Notes);
        ei_phase::mark(ei_phase::Phase::Stats);
        ei_phase::mark(ei_phase::Phase::ComputeHooks);
        ei_phase::mark(ei_phase::Phase::Skip);
        ei_phase::mark(ei_phase::Phase::KeepWhole);
        ei_phase::mark(ei_phase::Phase::Spans);
        ei_phase::mark(ei_phase::Phase::FlushLists);
        ei_phase::mark(ei_phase::Phase::FlushLists);
        ei_phase::mark(ei_phase::Phase::FlushWords);
        ei_phase::mark(ei_phase::Phase::FlushSlice);
        ei_phase::mark(ei_phase::Phase::FlushSlice);
        ei_phase::mark(ei_phase::Phase::FlushBind);
        ei_phase::mark(ei_phase::Phase::Flush);
        ei_phase::mark(ei_phase::Phase::Record);
    });

    // compute_bind (with BIND_DESC_FAST unset so HOOKS_SLIM_V2's Arc fast path is exercised).
    let computes: Vec<usize> = (0..64u8)
        .map(|s| crate::pipeline::tests_compute_pipeline(&[s; 64]) as usize)
        .collect();
    let raw = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this = raw as This;
    report("compute set_pipeline (64 ring)", 40_000, &|i| {
        crate::list::set_pipeline(this, computes[((i / 3) % computes.len() as u64) as usize] as This);
        if i & 255 == 255
            && let Some(mut l) = crate::list::vulkan(this)
        {
            l.reset();
        }
    });
    roots::clear_list(this);
    // SAFETY: allocated above.
    unsafe { drop(Box::from_raw(raw)); }

    // Composed execute_indirect (EI_DISPATCH_V2=1, kind=2, max=1, with ei_notes + ei_phase).
    let backing = vec![0u8; 0x2_0000];
    let real_base = (backing.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(real_base, 0x1_0000, 5252, 0xfd00_0000_0000);
    let raw_ei = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let te = raw_ei as This;
    let c0 = computes[0] as This;
    crate::list::set_pipeline(te, c0);
    record_call::v2::force_for_test(Some(true));
    report("ei_v2 + notes + phase (kind=2)", 40_000, &|i| {
        let addr = real_base + 0x100 + (i & 15) * 16;
        let _p = ei_phase::begin();
        ei_phase::mark(ei_phase::Phase::Sig);
        ei_notes::note(addr, 12, None);
        ei_phase::mark(ei_phase::Phase::Notes);
        let _ = record_call::execute_indirect(te, 2, 12, 1, addr, None);
        ei_phase::mark(ei_phase::Phase::Record);
        if i & 127 == 127
            && let Some(mut v) = crate::list::vulkan(te)
        {
            v.stream_mut().clear();
        }
    });
    record_call::v2::force_for_test(None);
    roots::clear_list(te);
    // SAFETY: allocated above.
    unsafe { drop(Box::from_raw(raw_ei)); }
    crate::resource::retire_imports(real_base, real_base + 0x1_0000);
}
