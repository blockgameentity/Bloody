//! Unit parity tests and pinned-core CPU microbenchmarks for `VICTORY_DISPATCH_FAST_V3=1`.

use std::sync::Arc;
use std::time::Instant;

use victory_vulkan::indirect_clamp::precise::{DispatchHint, WriteSet};
use victory_vulkan::stream::Command;

use super::*;
use crate::dispatch_access::Prog;
use crate::dispatch_hint::{Class, Info};
use crate::list::record_call;

fn same_cmd(a: &Command, b: &Command) -> bool {
    match (a, b) {
        (Command::Draw { vertex_count: v1, instance_count: i1, first_vertex: f1, first_instance: fi1 },
         Command::Draw { vertex_count: v2, instance_count: i2, first_vertex: f2, first_instance: fi2 }) => {
            (v1, i1, f1, fi1) == (v2, i2, f2, fi2)
        }
        (Command::DrawIndexed { index_count: c1, instance_count: i1, first_index: f1, vertex_offset: o1, first_instance: fi1 },
         Command::DrawIndexed { index_count: c2, instance_count: i2, first_index: f2, vertex_offset: o2, first_instance: fi2 }) => {
            (c1, i1, f1, o1, fi1) == (c2, i2, f2, o2, fi2)
        }
        (Command::DrawMeshTasks { x: x1, y: y1, z: z1 }, Command::DrawMeshTasks { x: x2, y: y2, z: z2 }) => {
            (x1, y1, z1) == (x2, y2, z2)
        }
        (Command::Dispatch { x: x1, y: y1, z: z1 }, Command::Dispatch { x: x2, y: y2, z: z2 }) => {
            (x1, y1, z1) == (x2, y2, z2)
        }
        (Command::DispatchIndirect { buffer: b1, offset: o1 },
         Command::DispatchIndirect { buffer: b2, offset: o2 }) => (b1, o1) == (b2, o2),
        (Command::DrawIndirectCount { buffer: b1, offset: o1, count_buffer: cb1, count_offset: co1, max_count: m1 },
         Command::DrawIndirectCount { buffer: b2, offset: o2, count_buffer: cb2, count_offset: co2, max_count: m2 }) => {
            (b1, o1, cb1, co1, m1) == (b2, o2, cb2, co2, m2)
        }
        (Command::DrawIndexedIndirectCount { buffer: b1, offset: o1, count_buffer: cb1, count_offset: co1, max_count: m1 },
         Command::DrawIndexedIndirectCount { buffer: b2, offset: o2, count_buffer: cb2, count_offset: co2, max_count: m2 }) => {
            (b1, o1, cb1, co1, m1) == (b2, o2, cb2, co2, m2)
        }
        (Command::DispatchHint(DispatchHint { writes: w1, args: a1, args_in_uav: u1, access: c1 }),
         Command::DispatchHint(DispatchHint { writes: w2, args: a2, args_in_uav: u2, access: c2 })) => {
            (a1, u1, c1) == (a2, u2, c2)
                && matches!((w1, w2), (WriteSet::Unknown, WriteSet::Unknown))
        }
        _ => std::mem::discriminant(a) == std::mem::discriminant(b),
    }
}

#[test]
fn parse_flag_defaults_off_and_accepts_truthy_values() {
    assert!(!parse_flag(None));
    assert!(!parse_flag(Some("")));
    assert!(!parse_flag(Some("0")));
    assert!(!parse_flag(Some("off")));
    assert!(!parse_flag(Some("false")));
    assert!(parse_flag(Some("1")));
    assert!(parse_flag(Some("on")));
    assert!(parse_flag(Some("ON")));
    assert!(parse_flag(Some("true")));
    assert!(parse_flag(Some(" True ")));
}

#[test]
fn resolve_spans_parity_and_shadow_seq_invalidation() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    let mem = vec![0u64; 8192];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x4000, 94, 0xd700_0000_0000);

    let want_args = crate::resource::device_span_for(base, 32).expect("args span");
    let want_cnt = crate::resource::device_span_for(base + 16, 4).expect("colocated count");
    let want_far = crate::resource::device_span_for(base + 0x100, 4).expect("far count");
    let want_sub = crate::resource::device_span_for(base + 12, 12).expect("sub span");

    // Miss + fill.
    let (a, c, _) = resolve_spans(base, 32, Some(base + 16)).expect("v3 miss");
    assert_eq!((a, c), (want_args, Some(want_cnt)));

    // Exact hit.
    let (a2, c2, _) = resolve_spans(base, 32, Some(base + 16)).expect("v3 hit");
    assert_eq!((a2, c2), (want_args, Some(want_cnt)));

    // Interior sub-span hit inside `last`.
    let (asub, csub, _) = resolve_spans(base + 12, 12, None).expect("v3 sub");
    assert_eq!((asub, csub), (want_sub, None));

    // Non-colocated counter uses its own cached span.
    let (af, cf, _) = resolve_spans(base, 32, Some(base + 0x100)).expect("v3 far");
    assert_eq!((af, cf), (want_args, Some(want_far)));

    // Unaligned address rejected.
    assert!(resolve_spans(base + 2, 12, None).is_none());

    // Publishing a shadow still yields the exact same span.
    crate::phys::vram_shadow::publish_for_test(base + 0x2000, 0x1000);
    let (a3, c3, _) = resolve_spans(base, 32, Some(base + 16)).expect("v3 after pub");
    assert_eq!((a3, c3), (want_args, Some(want_cnt)));

    // Retiring import invalidates cache.
    crate::resource::retire_imports(base, base + 0x4000);
    clear_caches_for_test();
    drop(mem);
}

#[test]
fn args_note_cache_distinguishes_key_fields() {
    let _serial = crate::test_serial::lock();
    clear_caches_for_test();
    let ep = Epoch::now();
    let place = (0x5555u64, 0x100u64);
    let addr = 0x7000_1000u64;
    assert!(!args_note_cached_for_test(place.0, place.1, addr, 12, 12, 1));
    note_args_pair(place, addr, 12, 12, 1, None, ep);
    if crate::phys::vram_shadow::counters::armed() && ep.tiles & 1 == 0 && stable_shadow_seq(ep.shadow_seq) {
        assert!(args_note_cached_for_test(place.0, place.1, addr, 12, 12, 1));
        assert!(!args_note_cached_for_test(place.0, place.1, addr, 16, 12, 1));
        assert!(!args_note_cached_for_test(place.0, place.1, addr, 12, 16, 1));
        assert!(!args_note_cached_for_test(place.0, place.1, addr, 12, 12, 2));
        assert!(!args_note_cached_for_test(place.0, place.1 + 4, addr, 12, 12, 1));
        assert!(!args_note_cached_for_test(place.0 + 1, place.1, addr, 12, 12, 1));
    }
    // With counter pair, both keys are memoized independently.
    note_args_pair(place, addr, 16, 16, 2, Some((addr + 16, (place.0, place.1 + 16, 64))), ep);
    if crate::phys::vram_shadow::counters::armed() && ep.tiles & 1 == 0 && stable_shadow_seq(ep.shadow_seq) {
        assert!(args_note_cached_for_test(place.0, place.1, addr, 16, 16, 2));
        assert!(args_note_cached_for_test(place.0, place.1 + 16, addr + 16, 4, 0, 1));
    }
    clear_caches_for_test();
}

#[test]
fn v3_stream_parity_matches_v2_baseline_across_draw_dispatch_indirect() {
    let _serial = crate::test_serial::lock();
    let mem = vec![0u64; 8192];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x4000, 95, 0xd800_0000_0000);
    let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };

    let run_case = |v3_on: bool| -> Vec<Command> {
        record_call::v2::force_for_test(Some(true));
        crate::list::dispatch_lean::hooks_slim_v2::force_for_test(Some(true));
        force_for_test(Some(v3_on));
        record_call::v2::clear_span_cache_for_test();
        clear_caches_for_test();

        let list = Box::into_raw(crate::list::boxed(1, std::ptr::null(), false)) as This;
        crate::dispatch_hint::set_bound(
            list as usize,
            &(Info { class: Class::Roots, root_uav: false }, Arc::from("v3_parity"), prog),
        );
        // Draws (single-lock vs double-lock).
        record_call::draw(list, 3, 1, 0, 0);
        record_call::draw_indexed(list, 36, 2, 0, 0, 0);
        record_call::draw_mesh_tasks(list, 4, 1, 1);
        // Direct dispatch.
        record_call::dispatch(list, 2, 3, 1);
        // Single indirect dispatch.
        assert!(record_call::execute_indirect(list, 2, 12, 1, base, None));
        // Multi-dispatch indirect run (max=4, stride=16).
        assert!(record_call::execute_indirect(list, 2, 16, 4, base, None));
        // Counted indirect draw with colocated counter inside [base, base+20).
        assert!(record_call::execute_indirect(list, 0, 16, 2, base, Some(base + 16)));
        // Counted indirect indexed draw with far counter.
        assert!(record_call::execute_indirect(list, 1, 20, 1, base, Some(base + 0x100)));

        let cmds = crate::list::vulkan(list).unwrap().stream().commands().to_vec();
        crate::dispatch_hint::clear_bound_for_test(list as usize);
        crate::list::roots::clear_list(list);
        // SAFETY: allocated by `Box::into_raw` above.
        drop(unsafe { Box::from_raw(list as *mut crate::list::List) });
        cmds
    };

    let baseline = run_case(false);
    let v3 = run_case(true);
    force_for_test(None);
    record_call::v2::force_for_test(None);
    crate::list::dispatch_lean::hooks_slim_v2::force_for_test(None);

    assert_eq!(v3.len(), baseline.len(), "command count diverged");
    for (i, (a, b)) in v3.iter().zip(baseline.iter()).enumerate() {
        assert!(same_cmd(a, b), "command {i} diverged");
    }
    crate::resource::retire_imports(base, base + 0x4000);
    drop(mem);
}

#[cfg(target_os = "linux")]
fn pin_core(core: usize) {
    // SAFETY: `cpu_set_t` is zero-initialized and only `core` is set.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Pinned-core CPU microbenchmark comparing `V2+HOOKS_SLIM_V2` (`V3=0`) vs `VICTORY_DISPATCH_FAST_V3=1`.
/// Run: `taskset -c 0 cargo test -p victory-gpu --lib --release -- --ignored --nocapture bench_dispatch_fast_v3`
#[test]
#[ignore = "timing: pinned-core CPU bench for VICTORY_DISPATCH_FAST_V3 off vs on"]
fn bench_dispatch_fast_v3() {
    let _serial = crate::test_serial::lock();
    #[cfg(target_os = "linux")]
    pin_core(0);
    let mem = vec![0u64; 16384];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x8000, 96, 0xd900_0000_0000);
    // Publish a live shadow elsewhere so `vram_shadow::may_overlap` / `LOCAL_CHECK` is exercised like live runs.
    crate::phys::vram_shadow::publish_for_test(base + 0x6000, 0x1000);
    let list = Box::into_raw(crate::list::boxed(1, std::ptr::null(), false)) as This;
    let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };
    let b = crate::resource::test_buffer(0x4000) as usize;
    let mut table = vec![0u8; 8 * 32];
    let tbase = (table.as_mut_ptr() as u64 + 31) & !31;
    for i in 0..4u64 {
        crate::descriptor::test_record(tbase + i * 32, crate::descriptor::View::Unordered(b, 0, None));
    }
    crate::list::roots::set_for(list, true, 0, tbase, true);
    crate::dispatch_hint::set_bound(
        list as usize,
        &(Info { class: Class::Roots, root_uav: false }, Arc::from("v3_bench"), prog),
    );
    let _ = crate::list::state::flush_roots_cmd(list, true);
    record_call::v2::force_for_test(Some(true));
    crate::list::dispatch_lean::hooks_slim_v2::force_for_test(Some(true));

    let iters = 100_000u64;
    let bench = |name: &str, f: &mut dyn FnMut(bool)| {
        let mut ns = [0.0f64; 2];
        for round in 0..6 {
            for side in [round % 2, 1 - round % 2] {
                let on = side == 1;
                force_for_test(Some(on));
                record_call::v2::clear_span_cache_for_test();
                clear_caches_for_test();
                for _ in 0..4_000 { f(on); }
                if let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
                let t0 = Instant::now();
                for i in 0..iters {
                    f(on);
                    if i & 255 == 255
                        && let Some(mut l) = crate::list::vulkan(list)
                    {
                        l.reset();
                    }
                }
                ns[side] += t0.elapsed().as_nanos() as f64 / iters as f64;
            }
        }
        let (old, new) = (ns[0] / 6.0, ns[1] / 6.0);
        let pct = (new - old) / old * 100.0;
        println!("{name:42}: v2 {old:7.1} ns | v3 {new:7.1} ns ({pct:+5.1}%)");
    };

    // Phase breakdown of `execute_indirect` / `dispatch` in release.
    {
        let p_iters = 50_000u64;
        let phase = |name: &str, f: &mut dyn FnMut()| {
            for _ in 0..2_000 { f(); }
            if let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
            let t0 = Instant::now();
            for i in 0..p_iters {
                f();
                if i & 255 == 255 && let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
            }
            println!("  phase {name:34}: {:7.1} ns", t0.elapsed().as_nanos() as f64 / p_iters as f64);
        };
        phase("compute_hooks::run(true)", &mut || crate::compute_hooks::run(list as usize, true));
        phase("compute_hooks::run(false)", &mut || crate::compute_hooks::run(list as usize, false));
        phase("flush_roots_cmd(true, clean)", &mut || { std::hint::black_box(crate::list::state::flush_roots_cmd(list, true)); });
        phase("dispatch_hint::hint_v2(Some)", &mut || { std::hint::black_box(crate::dispatch_hint::hint_v2(list as usize, Some(base), false)); });
        phase("dispatch_hint::hint_run_v2(4)", &mut || {
            let mut out = smallvec::SmallVec::new();
            crate::dispatch_hint::hint_run_v2(list as usize, base, 16, 4, &mut out);
            std::hint::black_box(out);
        });
        phase("vram_shadow::check_view(base)", &mut || crate::phys::vram_shadow::check_view(base, 32));
        phase("vulkan(list)+push(Dispatch)", &mut || {
            if let Some(mut l) = crate::list::vulkan(list) {
                l.stream_mut().push(Command::Dispatch { x: 1, y: 1, z: 1 });
            }
        });
    }

    let want_args = crate::resource::device_span_for(base, 32).expect("args");
    // Exercise live overlapping shadow for `check_view` / `shadow_seq` test too.
    crate::phys::vram_shadow::publish_for_test(base, 0x1000);
    bench("resolve_spans (live shadow, exact)", &mut |on| {
        let res = if on {
            resolve_spans(base, 32, Some(base + 16)).map(|(a, c, _)| (a, c))
        } else {
            record_call::v2::resolve_spans(base, 32, Some(base + 16))
        };
        std::hint::black_box(res);
    });

    bench("note_args_pair (unarmed)", &mut |on| {
        if on {
            let ep = Epoch::now();
            note_args_pair((want_args.0, want_args.1), base, 32, 16, 2, Some((base + 16, (want_args.0, want_args.1 + 16, want_args.2 - 16))), ep);
        } else {
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1), base, 32, 16, 2);
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1 + 16), base + 16, 4, 0, 1);
        }
    });

    // Simulate armed `vram_shadow::counters` (watched range covering `base`) matching live `r200-w7-rt-safe`.
    crate::phys::vram_shadow::counters::sighted(base, 64, 1_000);
    bench("note_args_pair (ARMED watched!)", &mut |on| {
        if on {
            let ep = Epoch::now();
            note_args_pair((want_args.0, want_args.1), base, 32, 16, 2, Some((base + 16, (want_args.0, want_args.1 + 16, want_args.2 - 16))), ep);
        } else {
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1), base, 32, 16, 2);
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1 + 16), base + 16, 4, 0, 1);
        }
    });

    // Post-armed phase breakdown for `execute_indirect (dispatch max=1)`.
    {
        let p_iters = 50_000u64;
        let phase = |name: &str, f: &mut dyn FnMut()| {
            for _ in 0..2_000 { f(); }
            if let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
            let t0 = Instant::now();
            for i in 0..p_iters {
                f();
                if i & 255 == 255 && let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
            }
            println!("  armed {name:34}: {:7.1} ns", t0.elapsed().as_nanos() as f64 / p_iters as f64);
        };
        phase("args::note (12B max=1)", &mut || crate::phys::vram_shadow::args::note((want_args.0, want_args.1), base, 12, 12, 1));
        phase("note_args_pair (12B max=1)", &mut || note_args_pair((want_args.0, want_args.1), base, 12, 12, 1, None, Epoch { gens: 0, tiles: 0, shadow_seq: 0 }));
        phase("args::note (draw+ctr)", &mut || {
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1), base, 32, 16, 2);
            crate::phys::vram_shadow::args::note((want_args.0, want_args.1 + 16), base + 16, 4, 0, 1);
        });
    }

    bench("execute_indirect (dispatch max=1)", &mut |_| {
        std::hint::black_box(record_call::execute_indirect(list, 2, 12, 1, base, None));
    });

    bench("execute_indirect (dispatch max=4)", &mut |_| {
        std::hint::black_box(record_call::execute_indirect(list, 2, 16, 4, base, None));
    });

    bench("execute_indirect (draw max=2 + ctr)", &mut |_| {
        std::hint::black_box(record_call::execute_indirect(list, 0, 16, 2, base, Some(base + 16)));
    });

    bench("dispatch (direct, clean roots)", &mut |_| {
        record_call::dispatch(list, 1, 1, 1);
    });

    bench("draw (clean roots)", &mut |_| {
        record_call::draw(list, 3, 1, 0, 0);
    });

    bench("draw (DIRTY roots, 1 vs 2 locks)", &mut |_| {
        crate::list::roots::set_for(list, false, 0, tbase, true);
        record_call::draw(list, 3, 1, 0, 0);
    });

    force_for_test(None);
    record_call::v2::force_for_test(None);
    crate::list::dispatch_lean::hooks_slim_v2::force_for_test(None);
    crate::dispatch_hint::clear_bound_for_test(list as usize);
    crate::list::roots::clear_list(list);
    crate::descriptor::forget(b);
    crate::resource::retire_imports(base, base + 0x8000);
    // SAFETY: allocated by `Box::into_raw` above.
    drop(unsafe { Box::from_raw(list as *mut crate::list::List) });
    drop(mem);
}
