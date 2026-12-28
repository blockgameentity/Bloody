//! `VICTORY_ZERO_REDIRECT`: a module that reads the page of zeros stores the words of the one that skips its refused loads,
//! and every address it reads is one the guard admits, the guard's own, or in that page.

use victory_shader::guard_flat::{AT, PAGES, ZEROS_AT, ZEROS_BYTES};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::super::tests::{count, validate};
use super::super::tests_ptr::with_guard;
use super::super::tests_view_direct::{DATA, HEADER, Mem, ROOT, TABLE, layout, program};
use super::super::{ptr_regs, sim};

/// Bytes the fixture's data and root ranges hold.
const REACH: u64 = 32;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var(name, value) };
}

fn module(on: bool, code: &[u32]) -> Vec<u8> {
    set("VICTORY_GUARD_FLAT", "1");
    set("VICTORY_ZERO_REDIRECT", if on { "1" } else { "0" });
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: layout(),
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let build = || with_guard(true, false, || crate::driver::translate_program(&program).expect("it translates").spirv);
    let m = ptr_regs::tests::forced(build);
    assert_eq!(validate(&m), None);
    m
}

/// `s[12:15] = s_buffer_load_dwordx4(view, offset)` and `v[4:7] = buffer_load_dwordx4(view, v0 = offset)`, each word
/// stored to the root buffer, which holds all eight.
fn wide(offset: u32) -> Vec<u32> {
    let mut code = vec![
        0xBE84_0300, 0xBE85_0380, // s4 = s0, s5 = 0
        0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8C_C07F,
        0x7E00_0280 | (0x80 + offset), // v_mov_b32 v0, offset
        0xF428_0304, 0xFA00_0000 | offset,
        0xE038_1000, 0x8002_0400, // buffer_load_dwordx4 v[4:7], v0, s[8:11], 0 offen
        0xBF8C_0000,
        0x7E10_0202, 0x7E12_0203, // v[8:9] = s[2:3]
    ];
    for k in 0..4 {
        // global_store_dword v[8:9], v(4 + k) offset 4k; v10 = s(12 + k), stored at 16 + 4k.
        code.extend([0xDC70_8000 | (4 * k), 0x007D_0008 | (4 + k) << 8]);
        code.push(0x7E14_020C + k);
        code.extend([0xDC70_8010 + 4 * k, 0x007D_0A08]);
        code.push(0xBF8C_0000);
    }
    code.push(0xBF81_0000);
    code
}

/// What `m` stores, for a view of `len` bytes at `view_at`; fails on a load from anywhere it may not read.
fn stored(m: &[u8], len: u32, tag: bool, view_at: u64) -> Vec<(u64, u64)> {
    let mut mem = Mem::new(len, tag, true, view_at);
    sim::run_hooked(m, &[], &mut mem);
    let within = |a: u64, base: u64, bytes: u64| (base..base + bytes).contains(&a);
    for &a in &mem.loads {
        let ours = within(a, HEADER, 64) || within(a, HEADER + AT as u64, 4 * PAGES as u64);
        let zeros = within(a, HEADER + ZEROS_AT as u64, ZEROS_BYTES as u64);
        assert!(ours || zeros || within(a, TABLE, 0x1000) || within(a, DATA, REACH) || within(a, ROOT, REACH), "{a:#x}");
    }
    mem.stores.into_iter().filter(|s| s.0 != HEADER + 12).collect()
}

/// Both forms agree for views in range, ending inside the load, empty, past the import, untagged and stale.
fn same(what: &str, code: &[u32]) -> usize {
    let (old, new) = (module(false, code), module(true, code));
    for len in [0, 4, 8, 16, 20, 24, 32, 48, 64] {
        for (tag, at) in [(true, DATA), (false, DATA), (true, 0x9000_0000), (true, 0)] {
            let (a, b) = (stored(&old, len, tag, at), stored(&new, len, tag, at));
            assert_eq!(a, b, "{what} len {len} tag {tag} at {at:#x}");
        }
    }
    count(&old, Op::BranchConditional) - count(&new, Op::BranchConditional)
}

#[test]
fn wide_loads_give_the_words_of_the_branches() {
    let mut gone = 0;
    for offset in [0, 4, 8, 12, 16, 20, 28, 32, 48, 64] {
        gone += same(&format!("+{offset}"), &wide(offset));
    }
    assert!(gone >= 10, "{gone} branches gone");
}

/// Down to single dwords, whose groups the default leaves alone.
#[test]
fn narrow_loads_give_the_words_of_the_branches() {
    set("VICTORY_ZERO_REDIRECT_MIN", "1");
    let mut gone = 0;
    for load in [1, 2] {
        for offset in [0, 4, 24, 28, 32, 60] {
            for root in [0, 28, 32, 40] {
                gone += same(&format!("x{load} +{offset} root +{root}"), &program(offset, load, root));
            }
        }
    }
    assert!(gone >= 24, "{gone} branches gone");
}

#[test]
fn a_view_in_range_is_read_and_a_refused_one_reads_the_zeros() {
    let m = module(true, &wide(0));
    let words = |stores: Vec<(u64, u64)>| stores.iter().map(|s| s.1).collect::<Vec<_>>();
    let data: Vec<u64> = (1..=4).flat_map(|k| [0x1111_1111 * k; 2]).collect();
    assert_eq!(words(stored(&m, 32, true, DATA)), data);
    assert_eq!(words(stored(&m, 32, true, 0x9000_0000)), [0; 8]);
    let mut mem = Mem::new(32, true, true, 0x9000_0000);
    sim::run_hooked(&m, &[], &mut mem);
    assert!(mem.loads.contains(&(HEADER + ZEROS_AT as u64)));
}

/// Off, or a module without the flat guard: nothing is touched.
#[test]
fn a_module_without_the_header_is_left_alone() {
    set("VICTORY_GUARD_FLAT", "0");
    let m = with_guard(false, false, || super::super::tests::compute_module_with(&wide(0), 12, layout()));
    assert!(super::run(&m, 1).is_none());
}
