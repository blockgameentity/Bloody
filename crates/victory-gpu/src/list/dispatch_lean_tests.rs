//! Parity tests and `--release` microbenchmark for `VICTORY_DISPATCH_LEAN=1`.

use super::*;
use crate::list::{record_call, roots, vulkan_stream};
use crate::object::This;

#[test]
fn parse_flag_accepts_only_explicit_truthy_values() {
    assert!(!parse_flag(None));
    assert!(!parse_flag(Some("")));
    assert!(!parse_flag(Some("0")));
    assert!(!parse_flag(Some("off")));
    assert!(!parse_flag(Some("false")));
    assert!(!parse_flag(Some("no")));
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
fn trace_switches_follow_dispatch_lean_by_default() {
    let _serial = crate::test_serial::lock();
    force_for_test(Some(false));
    let off_once = super::super::roots::stamp_trace::once_enabled_for_test();
    let off_tables = super::super::roots::stamp_trace::tables_enabled_for_test();
    force_for_test(Some(true));
    let on_once = super::super::roots::stamp_trace::once_enabled_for_test();
    let on_tables = super::super::roots::stamp_trace::tables_enabled_for_test();
    force_for_test(None);
    assert!(on_once || std::env::var("VICTORY_TRACE_ONCE").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false")));
    assert!(on_tables || std::env::var("VICTORY_TRACE_TABLES").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false")));
    let _ = (off_once, off_tables);
}

#[test]
fn empty_taint_notes_match_off_and_on() {
    let _serial = crate::test_serial::lock();
    let empty = crate::taint::note_group::Lists {
        uav: &[],
        raw_full: &[],
        placed: &[],
        extra: &[],
    };
    force_for_test(Some(false));
    let off = crate::taint::notes::tell(0x7e01, &empty, false, true);
    force_for_test(Some(true));
    let on = crate::taint::notes::tell(0x7e01, &empty, false, true);
    force_for_test(None);
    assert_eq!(off, on);
    assert_eq!(on, 0);
}

#[test]
fn dispatch_access_lean_matches_standard_normalization_and_results() {
    let _serial = crate::test_serial::lock();
    let cases: &[&[(u64, u64)]] = &[
        &[],
        &[(0x2000, 0x100)],
        &[(0x3000, 0x100), (0x1000, 0x200), (0x1100, 0x300), (0x1400, 0x50), (0x9000, 0)],
        &[(u64::MAX - 10, 100), (u64::MAX - 5, 100)],
    ];
    for &case in cases {
        let mut sv = smallvec::SmallVec::<[(u64, u64); 16]>::from_slice(case);
        let got = crate::dispatch_access::normalize_into_arc_for_test(&mut sv);
        let want: std::sync::Arc<[(u64, u64)]> =
            victory_vulkan::barrier_ranges::normalize(case.to_vec()).into();
        assert_eq!(&*got, &*want, "mismatch for {case:?}");
    }

    let b = crate::resource::test_buffer(0x4000) as usize;
    let mut mem = vec![0u8; 18 * 32];
    let base = (mem.as_mut_ptr() as u64 + 31) & !31;
    crate::descriptor::test_record(base, crate::descriptor::View::Unordered(b, 0, None));
    crate::descriptor::test_record(base + 32, crate::descriptor::View::Constant(0x7000_0000, 256));
    let list = 0x7e10usize;
    roots::set_for(list as This, true, 0, base, true);
    let prog = crate::dispatch_access::Prog { ok: true, root_uav: false, read_only: true, heap_reads: false };

    force_for_test(Some(false));
    let off = crate::dispatch_access::access(list, prog, Some(0x8000_0000));
    force_for_test(Some(true));
    let on = crate::dispatch_access::access(list, prog, Some(0x8000_0000));
    force_for_test(None);
    assert_eq!(off, on);

    // Empty roots + no args returns identical empty Access.
    let empty_list = 0x7e11usize;
    force_for_test(Some(false));
    let off_e = crate::dispatch_access::access(empty_list, prog, None);
    force_for_test(Some(true));
    let on_e = crate::dispatch_access::access(empty_list, prog, None);
    force_for_test(None);
    assert_eq!(off_e, on_e);

    roots::clear_list(list as This);
    crate::descriptor::forget(b);
}

fn describe_cmd(c: &victory_vulkan::stream::Command) -> String {
    use victory_vulkan::stream::Command;
    match c {
        Command::Dispatch { x, y, z } => format!("Dispatch({x},{y},{z})"),
        Command::DispatchIndirect { buffer, offset } => {
            format!("DispatchIndirect({buffer:?},{offset})")
        }
        Command::DrawIndexedIndirect { buffer, offset, count } => {
            format!("DrawIndexedIndirect({buffer:?},{offset},{count})")
        }
        Command::DrawIndexedIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_count,
        } => format!(
            "DrawIndexedIndirectCount({buffer:?},{offset},{count_buffer:?},{count_offset},{max_count})"
        ),
        Command::DrawMeshTasksIndirect { buffer, offset, count } => {
            format!("DrawMeshTasksIndirect({buffer:?},{offset},{count})")
        }
        Command::BindDescriptorSets { point, layout, first_set, sets, .. } => {
            format!("BindDescriptorSets({point:?},{layout:?},{first_set},{sets:?})")
        }
        Command::DispatchHint(h) => {
            format!("DispatchHint({:?},{:?},{},{:?})", h.writes, h.args, h.args_in_uav, h.access)
        }
        other => format!("Other({:?})", std::mem::discriminant(other)),
    }
}

#[test]
fn dispatch_and_execute_indirect_record_identical_streams() {
    let _serial = crate::test_serial::lock();
    let import_base = 0x6f10_0000_0000u64;
    let import_len = 0x10_0000u64;
    crate::resource::hold_import(import_base, import_len, 4242, 0xf900_0000_0000);
    let b = crate::resource::test_buffer(0x4000) as usize;
    let mut mem = vec![0u8; 18 * 32];
    let table = (mem.as_mut_ptr() as u64 + 31) & !31;
    crate::descriptor::test_record(table, crate::descriptor::View::Unordered(b, 0, None));

    let run = |lean: bool| -> Vec<String> {
        force_for_test(Some(lean));
        let raw = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
        let this = raw as This;
        roots::set_for(this, true, 0, table, true);
        record_call::dispatch(this, 8, 4, 1);
        record_call::dispatch(this, 16, 1, 1);
        // Indirect dispatch (kind 2), max=1 and max=3.
        assert!(record_call::execute_indirect(this, 2, 12, 1, import_base + 0x100, None));
        assert!(record_call::execute_indirect(this, 2, 16, 3, import_base + 0x200, None));
        // Indirect indexed draw (kind 1) with colocated counter.
        roots::set_for(this, false, 0, import_base + 0x400, false);
        assert!(record_call::execute_indirect(this, 1, 20, 1, import_base + 0x300, Some(import_base + 0x310)));
        // Indirect mesh draw (kind 10).
        assert!(record_call::execute_indirect(this, 10, 12, 2, import_base + 0x500, None));
        let stream = vulkan_stream(this).expect("stream");
        let out: Vec<String> = stream.commands().iter().map(describe_cmd).collect();
        roots::clear_list(this);
        unsafe { drop(Box::from_raw(raw)); }
        out
    };

    let off = run(false);
    let on = run(true);
    force_for_test(None);
    crate::resource::retire_imports(import_base, import_base + import_len);
    crate::descriptor::forget(b);

    assert_eq!(off, on, "recorded command stream differs between VICTORY_DISPATCH_LEAN=0 and =1");
    assert!(on.len() >= 7, "expected dispatch + indirect commands, got {on:?}");
}

/// Release microbenchmark:
/// `CARGO_BUILD_JOBS=2 cargo test -p victory-gpu --lib --release dispatch_lean::tests::bench_dispatch_lean -- --ignored --nocapture`
#[test]
#[ignore = "timing: compares VICTORY_DISPATCH_LEAN off vs on across dispatch/indirect hot paths"]
fn bench_dispatch_lean() {
    let _serial = crate::test_serial::lock();
    let import_base = 0x6f20_0000_0000u64;
    let import_len = 0x40_0000u64;
    crate::resource::hold_import(import_base, import_len, 4343, 0xfa00_0000_0000);
    let b = crate::resource::test_buffer(0x4000) as usize;
    let mut mem = vec![0u8; 18 * 32];
    let table = (mem.as_mut_ptr() as u64 + 31) & !31;
    crate::descriptor::test_record(table, crate::descriptor::View::Unordered(b, 0, None));
    crate::descriptor::test_record(table + 32, crate::descriptor::View::Constant(import_base + 0x1000, 256));
    let raw = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this = raw as This;
    let id = this as usize;
    roots::set_for(this, true, 0, table, true);
    let prog = crate::dispatch_access::Prog { ok: true, root_uav: false, read_only: true, heap_reads: false };
    let empty_prog = crate::dispatch_access::Prog::UNRESOLVABLE;
    let empty_lists = crate::taint::note_group::Lists {
        uav: &[],
        raw_full: &[],
        placed: &[],
        extra: &[],
    };

    let iters = 100_000u64;

    // 1. dispatch_access::access (realistic root table + args).
    for (label, lean) in [("dispatch_access (OFF)", false), ("dispatch_access (ON)", true)] {
        force_for_test(Some(lean));
        let _ = crate::dispatch_access::access(id, prog, Some(import_base + 0x100));
        let t0 = std::time::Instant::now();
        for i in 0..iters {
            std::hint::black_box(crate::dispatch_access::access(id, prog, Some(import_base + 0x100 + (i & 7) * 16)));
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!("{label:36}: {ns:7.1} ns/call");
    }

    // 2. dispatch_access::access (unresolvable program bail).
    for (label, lean) in [("dispatch_access bail (OFF)", false), ("dispatch_access bail (ON)", true)] {
        force_for_test(Some(lean));
        let t0 = std::time::Instant::now();
        for _ in 0..iters * 5 {
            std::hint::black_box(crate::dispatch_access::access(id, empty_prog, None));
        }
        let ns = t0.elapsed().as_nanos() as f64 / (iters * 5) as f64;
        println!("{label:36}: {ns:7.1} ns/call");
    }

    // 3. taint::notes::tell (empty write lists, tracking=true).
    for (label, lean) in [("taint::notes::tell empty (OFF)", false), ("taint::notes::tell empty (ON)", true)] {
        force_for_test(Some(lean));
        let t0 = std::time::Instant::now();
        for _ in 0..iters * 5 {
            std::hint::black_box(crate::taint::notes::tell(id, &empty_lists, false, true));
        }
        let ns = t0.elapsed().as_nanos() as f64 / (iters * 5) as f64;
        println!("{label:36}: {ns:7.1} ns/call");
    }

    // 4. End-to-end record_call::dispatch + execute_indirect sequence (dirty root per call, real backing memory).
    let backing = vec![0u8; 0x2_0000];
    let real_base = (backing.as_ptr() as u64 + 0xfff) & !0xfff;
    let real_len = 0x1_0000u64;
    crate::resource::hold_import(real_base, real_len, 4444, 0xfb00_0000_0000);
    let seq_iters = 20_000u64;
    for (label, lean) in [("dispatch+ei sequence (OFF)", false), ("dispatch+ei sequence (ON)", true)] {
        force_for_test(Some(lean));
        let raw_run = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
        let tr = raw_run as This;
        roots::set_for(tr, true, 0, table, true);
        let t0 = std::time::Instant::now();
        for i in 0..seq_iters {
            let slot = (i & 3) as u32;
            let addr = real_base + 0x2000 + (i & 63) * 0x100;
            roots::set_for(tr, true, slot + 1, addr, false);
            record_call::dispatch(tr, 8, 4, 1);
            let _ = record_call::execute_indirect(tr, 2, 12, 1, real_base + 0x100 + (i & 15) * 16, None);
            if i & 127 == 127 {
                if let Some(mut v) = crate::list::vulkan(tr) {
                    v.stream_mut().clear();
                }
            }
        }
        let ns = t0.elapsed().as_nanos() as f64 / seq_iters as f64;
        println!("{label:36}: {ns:7.1} ns/pair");
        roots::clear_list(tr);
        unsafe { drop(Box::from_raw(raw_run)); }
    }

    // 5. Realistic direct-dirty dispatch + root flush cycle (no execute_indirect).
    for (label, lean) in [("dispatch dirty-root (OFF)", false), ("dispatch dirty-root (ON)", true)] {
        force_for_test(Some(lean));
        let raw_run = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
        let tr = raw_run as This;
        roots::set_for(tr, true, 0, table, true);
        let t0 = std::time::Instant::now();
        for i in 0..seq_iters {
            roots::set_for(tr, true, 1, real_base + 0x2000 + (i & 63) * 0x100, false);
            record_call::dispatch(tr, 8, 4, 1);
            if i & 127 == 127 {
                if let Some(mut v) = crate::list::vulkan(tr) {
                    v.stream_mut().clear();
                }
            }
        }
        let ns = t0.elapsed().as_nanos() as f64 / seq_iters as f64;
        println!("{label:36}: {ns:7.1} ns/call");
        roots::clear_list(tr);
        unsafe { drop(Box::from_raw(raw_run)); }
    }

    // 6. Real execute_indirect (kind=2, max=1) with clean roots (measures span + notes + hooks + record).
    for (label, lean) in [("execute_indirect clean (OFF)", false), ("execute_indirect clean (ON)", true)] {
        force_for_test(Some(lean));
        let raw_run = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
        let tr = raw_run as This;
        roots::set_for(tr, true, 0, table, true);
        let _ = record_call::execute_indirect(tr, 2, 12, 1, real_base + 0x100, None);
        let t0 = std::time::Instant::now();
        for i in 0..seq_iters {
            let _ = record_call::execute_indirect(tr, 2, 12, 1, real_base + 0x100 + (i & 15) * 16, None);
            if i & 127 == 127 {
                if let Some(mut v) = crate::list::vulkan(tr) {
                    v.stream_mut().clear();
                }
            }
        }
        let ns = t0.elapsed().as_nanos() as f64 / seq_iters as f64;
        println!("{label:36}: {ns:7.1} ns/call");
        roots::clear_list(tr);
        unsafe { drop(Box::from_raw(raw_run)); }
    }
    crate::resource::retire_imports(real_base, real_base + real_len);

    force_for_test(None);
    roots::clear_list(this);
    unsafe { drop(Box::from_raw(raw)); }
    crate::resource::retire_imports(import_base, import_base + import_len);
    crate::descriptor::forget(b);
}
