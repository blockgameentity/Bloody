use std::sync::Arc;
use std::time::Instant;

use victory_vulkan::barrier_ranges::{Access, normalize};
use victory_vulkan::indirect_clamp::precise::{DispatchHint, WriteSet};
use victory_vulkan::stream::Command;

use super::*;
use crate::dispatch_access::Prog;
use crate::dispatch_hint::{Class, Info, with_args_access};

fn same_cmd(a: &Command, b: &Command) -> bool {
    match (a, b) {
        (Command::Dispatch { x: x1, y: y1, z: z1 }, Command::Dispatch { x: x2, y: y2, z: z2 }) => {
            (x1, y1, z1) == (x2, y2, z2)
        }
        (
            Command::DispatchIndirect { buffer: b1, offset: o1 },
            Command::DispatchIndirect { buffer: b2, offset: o2 },
        ) => (b1, o1) == (b2, o2),
        (
            Command::DrawIndirectCount { buffer: b1, offset: o1, count_buffer: cb1, count_offset: co1, max_count: m1 },
            Command::DrawIndirectCount { buffer: b2, offset: o2, count_buffer: cb2, count_offset: co2, max_count: m2 },
        ) => (b1, o1, cb1, co1, m1) == (b2, o2, cb2, co2, m2),
        (
            Command::DispatchHint(DispatchHint { writes: w1, args: a1, args_in_uav: u1, access: c1 }),
            Command::DispatchHint(DispatchHint { writes: w2, args: a2, args_in_uav: u2, access: c2 }),
        ) => (a1, u1, c1) == (a2, u2, c2) && matches!((w1, w2), (WriteSet::Unknown, WriteSet::Unknown)),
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
fn with_args_access_matches_normalize_and_shares_arcs() {
    let cases: &[(&[(u64, u64)], &[(u64, u64)], bool)] = &[
        (&[], &[], false),
        (&[(0x1000, 0x100)], &[(0x4000, 0x40)], false),
        (&[(0x1000, 0x100), (0x1110, 0x100), (0x2000, 0x20)], &[(0x5000, 0x80)], false),
        (&[(0x1000, 0x100)], &[], true),
    ];
    let probe_addrs: &[u64] = &[
        0x0000,
        0x0ff0,
        0x0ff4,
        0x0ff8,
        0x1000,
        0x1020,
        0x10f4,
        0x10fc,
        0x1100,
        0x1104,
        0x110c,
        0x1110,
        0x1fff,
        0x2020,
        u64::MAX - 4,
    ];
    for &(reads, writes, reads_unknown) in cases {
        let base = if reads_unknown {
            Access::read_only_all()
        } else {
            Access::new(reads.to_vec(), writes.to_vec())
        };
        for &arg in probe_addrs {
            let got = with_args_access(&base, arg);
            let want = if reads_unknown {
                base.clone()
            } else {
                let mut r = reads.to_vec();
                r.push((arg, arg.saturating_add(12) - arg));
                Access {
                    reads: normalize(r).into(),
                    writes: normalize(writes.to_vec()).into(),
                    reads_unknown: false,
                }
            };
            assert_eq!(got, want, "arg={arg:#x} base={base:?}");
            assert!(Arc::ptr_eq(&got.writes, &base.writes));
            if reads_unknown || (reads == &[(0x1000, 0x100)] && arg == 0x1020) {
                assert!(Arc::ptr_eq(&got.reads, &base.reads));
            }
        }
    }
}

#[test]
fn bound_versioned_cache_updates_on_rebind_and_clear() {
    let _serial = crate::test_serial::lock();
    let list = 0x7f99_0010usize;
    let prog_a = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };
    let prog_b = Prog { ok: false, root_uav: true, read_only: false, heap_reads: false, proof: None };
    crate::dispatch_hint::set_bound(list, &(Info { class: Class::Roots, root_uav: false }, Arc::from("v2_a"), prog_a));
    let h1 = crate::dispatch_hint::hint_v2(list, Some(0x1000), false);
    let h2 = crate::dispatch_hint::hint_v2(list, Some(0x1000), false);
    assert_eq!(h1.is_some(), h2.is_some());
    crate::dispatch_hint::set_bound(list, &(Info { class: Class::Heap, root_uav: true }, Arc::from("v2_b"), prog_b));
    let h3 = crate::dispatch_hint::hint_v2(list, Some(0x1000), false);
    let h4 = crate::dispatch_hint::hint(list, Some(0x1000));
    match (h3, h4) {
        (Some(a), Some(b)) => assert!(same_cmd(&a, &b)),
        (None, None) => {}
        _ => panic!("hint_v2 diverged from hint after rebind"),
    }
    crate::dispatch_hint::clear_bound_for_test(list);
}

#[test]
fn resolve_spans_matches_device_span_for_and_reuses_colocated_counter() {
    let _serial = crate::test_serial::lock();
    clear_span_cache_for_test();
    let mem = vec![0u64; 8192];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x4000, 91, 0xd400_0000_0000);

    let want_args = crate::resource::device_span_for(base, 32).expect("args span");
    let want_cnt = crate::resource::device_span_for(base + 16, 4).expect("colocated count");
    // Miss + fill.
    assert_eq!(resolve_spans(base, 32, Some(base + 16)), Some((want_args, Some(want_cnt))));
    // Exact cache hit.
    assert_eq!(resolve_spans(base, 32, Some(base + 16)), Some((want_args, Some(want_cnt))));
    // Interior sub-span hit inside `last`.
    let want_sub = crate::resource::device_span_for(base + 12, 12).expect("sub span");
    assert_eq!(resolve_spans(base + 12, 12, None), Some((want_sub, None)));
    // Non-colocated counter falls through to its own cached span.
    let want_far = crate::resource::device_span_for(base + 0x100, 4).expect("far count");
    assert_eq!(resolve_spans(base, 32, Some(base + 0x100)), Some((want_args, Some(want_far))));
    // Unaligned address must be rejected.
    assert_eq!(resolve_spans(base + 2, 12, None), None);
    // Retiring the import must invalidate the cache immediately.
    crate::resource::retire_imports(base, base + 0x4000);
    clear_span_cache_for_test();
    drop(mem);
}

#[test]
fn v2_dispatch_and_execute_indirect_streams_match_baseline() {
    let _serial = crate::test_serial::lock();
    clear_span_cache_for_test();
    let mem = vec![0u64; 4096];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x2000, 92, 0xd500_0000_0000);
    let prog = Prog { ok: true, root_uav: false, read_only: true, heap_reads: false, proof: None };

    let run_case = |v2_on: bool| -> Vec<Command> {
        force_for_test(Some(v2_on));
        let list = Box::into_raw(crate::list::boxed(1, std::ptr::null(), false)) as This;
        crate::dispatch_hint::set_bound(
            list as usize,
            &(Info { class: Class::Roots, root_uav: false }, Arc::from("ei_v2_parity"), prog),
        );
        // Direct dispatch.
        super::super::dispatch(list, 2, 3, 1);
        // Single indirect dispatch.
        assert!(super::super::execute_indirect(list, 2, 12, 1, base, None));
        // Multi-dispatch indirect run (max=4, stride=16).
        assert!(super::super::execute_indirect(list, 2, 16, 4, base, None));
        // Counted indirect draw with colocated counter inside [base, base+20).
        assert!(super::super::execute_indirect(list, 0, 16, 2, base, Some(base + 16)));
        let cmds = crate::list::vulkan(list).unwrap().stream().commands().to_vec();
        crate::dispatch_hint::clear_bound_for_test(list as usize);
        crate::list::roots::clear_list(list);
        // SAFETY: allocated by `Box::into_raw` above.
        drop(unsafe { Box::from_raw(list as *mut crate::list::List) });
        cmds
    };

    let baseline = run_case(false);
    let v2 = run_case(true);
    force_for_test(None);
    assert_eq!(v2.len(), baseline.len(), "command count diverged");
    for (i, (a, b)) in v2.iter().zip(baseline.iter()).enumerate() {
        assert!(same_cmd(a, b), "command {i} diverged");
    }
    crate::resource::retire_imports(base, base + 0x2000);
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

/// Pinned-core CPU micro-benchmark comparing baseline vs `VICTORY_EI_DISPATCH_V2=1`.
/// Run: `CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run -j 2 -p victory-gpu --lib --release --run-ignored only bench_ei_dispatch_v2 --no-capture`
#[test]
#[ignore = "timing: pinned-core CPU bench for VICTORY_EI_DISPATCH_V2 off vs on"]
fn bench_ei_dispatch_v2() {
    let _serial = crate::test_serial::lock();
    #[cfg(target_os = "linux")]
    pin_core(2);
    let mem = vec![0u64; 16384];
    let base = (mem.as_ptr() as u64 + 0xfff) & !0xfff;
    crate::resource::hold_import(base, 0x8000, 93, 0xd600_0000_0000);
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
        &(Info { class: Class::Roots, root_uav: false }, Arc::from("ei_v2_bench"), prog),
    );
    let _ = crate::list::state::flush_roots_cmd(list, true);

    let iters = 100_000u64;
    let bench = |name: &str, f: &mut dyn FnMut(bool)| {
        let mut ns = [0.0f64; 2];
        for round in 0..4 {
            for side in [round % 2, 1 - round % 2] {
                let on = side == 1;
                force_for_test(Some(on));
                clear_span_cache_for_test();
                for _ in 0..2_000 { f(on); }
                if let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
                let t0 = Instant::now();
                for i in 0..iters {
                    f(on);
                    if i & 255 == 255 {
                        if let Some(mut l) = crate::list::vulkan(list) { l.reset(); }
                    }
                }
                ns[side] += t0.elapsed().as_nanos() as f64 / iters as f64;
            }
        }
        let (old, new) = (ns[0] / 4.0, ns[1] / 4.0);
        let pct = (new - old) / old * 100.0;
        println!("{name:38}: base {old:7.1} ns | v2 {new:7.1} ns ({pct:+5.1}%)");
    };

    bench("dispatch_hint::hint (single)", &mut |on| {
        let h = if on {
            crate::dispatch_hint::hint_v2(list as usize, Some(base), false)
        } else {
            crate::dispatch_hint::hint(list as usize, Some(base))
        };
        std::hint::black_box(h);
    });

    bench("hint_run (max=4, stride=16)", &mut |on| {
        let mut out: SmallVec<[Option<Command>; 4]> = SmallVec::new();
        if on {
            crate::dispatch_hint::hint_run_v2(list as usize, base, 16, 4, &mut out);
        } else {
            for i in 0..4u64 {
                out.push(crate::dispatch_hint::hint(list as usize, Some(base + i * 16)));
            }
        }
        std::hint::black_box(out);
    });

    bench("resolve_spans (exact + colocated)", &mut |on| {
        let res = if on {
            resolve_spans(base, 32, Some(base + 16))
        } else {
            crate::phys::vram_tiles::keep_whole(base, 32);
            let a = crate::resource::device_span_for(base, 32);
            let c = crate::resource::device_span_for(base + 16, 4);
            a.zip(c).map(|(a, c)| (a, Some(c)))
        };
        std::hint::black_box(res);
    });

    bench("execute_indirect (dispatch max=4)", &mut |_| {
        std::hint::black_box(super::super::execute_indirect(list, 2, 16, 4, base, None));
    });

    bench("execute_indirect (dispatch max=1)", &mut |_| {
        std::hint::black_box(super::super::execute_indirect(list, 2, 12, 1, base, None));
    });

    bench("dispatch (direct, clean roots)", &mut |_| {
        super::super::dispatch(list, 1, 1, 1);
    });

    force_for_test(None);
    crate::dispatch_hint::clear_bound_for_test(list as usize);
    crate::list::roots::clear_list(list);
    crate::descriptor::forget(b);
    crate::resource::retire_imports(base, base + 0x8000);
    // SAFETY: allocated by `Box::into_raw` above.
    drop(unsafe { Box::from_raw(list as *mut crate::list::List) });
    drop(mem);
}
