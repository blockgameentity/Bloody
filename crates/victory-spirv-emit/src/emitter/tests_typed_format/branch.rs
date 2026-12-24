//! `VICTORY_TYPED_BRANCH`: the kind-dispatched outlined `typed_ld` / `typed_st` give the same registers and bytes as
//! the per-channel `typed_dec` / `typed_enc` form, bit for bit, for every run-time format code and channel count,
//! on fixed and pseudo-random data, with and without the R8 fast arms and narrow stores.
use victory_shader::spv_features::{support, with_features};
use victory_spirv::ops::Op;

use super::super::sim;
use super::super::tests::{compute_module_with, count, validate};
use super::super::typed_format::{r8_load, r8_store};
use super::super::{tests_ptr, typed_format, typed_format_branch, typed_format_outline};
use super::{DATA, ELEMENTS, Host, MARK, OUT, TABLE, formats, layout, load_op, program_at, store_op, word24};

/// A fixed-seed xorshift: the same "random" data on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

/// Every `(op, channels, d16)` of the typed loads, then the typed stores.
fn ops(store: bool) -> Vec<(u32, usize, bool)> {
    let plain = |n: usize| if store { store_op(n as u32) } else { load_op(n as u32) };
    let d16 = |n: usize| 0xE000_2000 | (if store { 0x83 } else { 0x7F } + n as u32) << 18;
    (1..=4).map(|n| (plain(n), n, false)).chain((1..=4).map(|n| (d16(n), n, true))).collect()
}

fn module(regs: [u32; 4], op: u32, index: u32, branch: bool, r8: bool, outline: bool) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(outline));
    typed_format_branch::force(Some(branch));
    r8_load::force(Some(r8));
    r8_store::force(Some(r8));
    let m = tests_ptr::with_ptr_check(false, || compute_module_with(&program_at(regs, op, index), 8, layout()));
    r8_store::force(None);
    r8_load::force(None);
    typed_format_branch::force(None);
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

/// A view of marker bytes starting `base` bytes past `DATA`, the first eight overwritten by `element`.
fn host(stride: u32, code: u32, base: u8, element: [u8; 8]) -> Host {
    let mut h = Host::view(word24(stride, code), element);
    h.memory.insert(TABLE + 16, base);
    for k in 8..72u64 {
        h.memory.insert(DATA + k, 0xA5);
    }
    h
}

/// `(stride, code)` of every format plus the plain code-0 tail.
fn codes() -> Vec<(u32, u32)> {
    let mut codes: Vec<(u32, u32)> =
        formats().into_iter().map(|(_, widths, _, code)| (widths.iter().sum::<u32>().div_ceil(8).max(1), code)).collect();
    codes.push((4, 0));
    codes
}

fn elements(rng: &mut Rng) -> Vec<[u8; 8]> {
    let mut v = ELEMENTS.to_vec();
    for _ in 0..4 {
        let (a, b) = (rng.next(), rng.next());
        v.push([a.to_le_bytes(), b.to_le_bytes()].concat().try_into().unwrap());
    }
    v
}

fn assert_same(old: &[u8], new: &[u8], mut mk: impl FnMut() -> Host, what: impl Fn() -> String) {
    let (mut want, mut got) = (mk(), mk());
    sim::run_hooked(old, &[], &mut want);
    sim::run_hooked(new, &[], &mut got);
    assert_eq!(got.memory, want.memory, "{}", what());
}

#[test]
fn every_run_time_format_loads_the_same_registers_and_bytes() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let elements = elements(&mut rng);
    for r8 in [false, true] {
        for (op, n, d16) in ops(false) {
            for index in [0, 1, 3] {
                let old = module([MARK; 4], op, index, false, r8, true);
                let new = module([MARK; 4], op, index, true, r8, true);
                for (stride, code) in codes() {
                    for element in &elements {
                        // The plain code-0 tail reads whole dwords: only a dword-aligned base.
                        for base in (0..if code == 0 { 1 } else { 4 }).step_by(3).map(|b| b as u8) {
                            assert_same(&old, &new, || host(stride, code, base, *element), || {
                                format!("r8 {r8} code {code} n {n} d16 {d16} index {index} base {base} element {element:02x?}")
                            });
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_run_time_format_stores_the_same_bytes() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let regs: Vec<[u32; 4]> = [
        [0x5B, 0x1122_3344, 0x3C00_4000, 0xFFFF_0001],
        [0x1FF, 0xFFFF_FFFF, 0, 0x8000_0000],
        [0x3F00_0000, 0xBF80_0000, 0x7F80_0000, 0x7FC0_0000],
        [0x4000_0000, 0xC2C8_0000, 0x0000_8001, 0x3880_0000],
    ]
    .into_iter()
    .chain((0..4).map(|_| [rng.next(), rng.next(), rng.next(), rng.next()]))
    .collect();
    for features in [0, support::NARROW_STORES] {
        for r8 in [false, true] {
            for (op, n, d16) in ops(true) {
                for regs in &regs {
                    for index in [0, 1, 2, 5] {
                        let [old, new] =
                            [false, true].map(|on| with_features(features, || module(*regs, op, index, on, r8, true)));
                        for (stride, code) in codes() {
                            for element in [[0xA5; 8], [0x00; 8]] {
                                assert_same(&old, &new, || host(stride, code, 0, element), || {
                                    format!(
                                        "features {features} r8 {r8} code {code} n {n} d16 {d16} index {index} regs {regs:x?} element {element:02x?}"
                                    )
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_per_site_store_takes_the_same_bytes() {
    // Outline off: only the stores change (loads keep `typed_dec`), through the same encode.
    let regs = [0x5B, 0x1122_3344, 0x3C00_4000, 0xFFFF_0001];
    for (op, n, d16) in ops(true) {
        for index in [0, 3] {
            let [old, new] = [false, true].map(|on| module(regs, op, index, on, false, false));
            assert_eq!(validate(&new), None, "n {n} d16 {d16}");
            for (stride, code) in codes() {
                assert_same(&old, &new, || host(stride, code, 0, [0xA5; 8]), || format!("code {code} n {n} d16 {d16}"));
            }
        }
    }
}

#[test]
fn the_dispatch_is_phi_joined_valid_and_makes_no_per_channel_calls() {
    for store in [false, true] {
        for (op, n, d16) in ops(store) {
            let old = module([MARK; 4], op, 0, false, false, true);
            let new = module([MARK; 4], op, 0, true, false, true);
            assert_eq!(validate(&new), None, "store {store} n {n} d16 {d16}");
            let text = String::from_utf8_lossy(&new);
            assert!(!text.contains("typed_dec") && !text.contains("typed_enc"), "store {store} n {n}: per-channel helpers left");
            assert_eq!(count(&new, Op::LoopMerge), 0);
            assert!(count(&new, Op::Phi) > count(&old, Op::Phi), "store {store} n {n}: no phi join");
            // A Function variable per arm result is what costs registers: none may be added.
            assert!(
                count(&new, Op::Variable) <= count(&old, Op::Variable),
                "store {store} n {n} d16 {d16}: {} variables vs {}",
                count(&new, Op::Variable),
                count(&old, Op::Variable)
            );
        }
    }
}

#[test]
fn the_switch_off_keeps_the_old_output() {
    for store in [false, true] {
        for (op, _, _) in ops(store) {
            let a = module([MARK; 4], op, 0, false, false, true);
            typed_format_branch::force(Some(false));
            let b = module([MARK; 4], op, 0, false, false, true);
            typed_format_branch::force(None);
            assert_eq!(a, b);
        }
    }
}

/// Simulator steps (SPIR-V instructions executed) of the whole test program for one access.
fn steps(module: &[u8], mut host: Host) -> u64 {
    sim::group::run_group(module, &[vec![]], 64, 1, &mut host).steps[0]
}

#[test]
fn the_dispatch_executes_fewer_instructions_per_access() {
    // (dxgi id, name): the formats the hot kernels read and write.
    let hot = [(28, "R8G8B8A8_UNORM"), (10, "R16G16B16A16_FLOAT"), (34, "R16G16_FLOAT"), (26, "R11G11B10_FLOAT"), (12, "R16G16B16A16_UINT"), (30, "R8G8B8A8_UINT")];
    let all = formats();
    let (mut sum_old, mut sum_new) = (0u64, 0u64);
    for store in [false, true] {
        let (op, _, _) = ops(store)[3];
        let old = module([MARK; 4], op, 0, false, false, true);
        let new = module([MARK; 4], op, 0, true, false, true);
        for (id, name) in hot {
            let (_, widths, _, code) = all.iter().find(|f| f.0 == id).unwrap().clone();
            let stride = widths.iter().sum::<u32>().div_ceil(8);
            let h = || host(stride, code, 0, [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0x7B]);
            let (o, n) = (steps(&old, h()), steps(&new, h()));
            println!("steps {} xyzw {name}: old {o} new {n} ({:+.1}%)", if store { "store" } else { "load " }, (n as f64 / o as f64 - 1.0) * 100.0);
            sum_old += o;
            sum_new += n;
        }
    }
    assert!(sum_new < sum_old, "executed {sum_new} instructions vs {sum_old}");
}

/// Count GLSL.std.450 `UnpackHalf2x16` (extinst opcode 58) and `OpVariable` instructions inside the named function.
fn fn_op_counts(spirv: &[u8], name: &str) -> (usize, usize, usize, usize) {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut i = 5;
    let mut target_id = None;
    let mut in_fn = false;
    let (mut unpack_half, mut vars, mut sextract, mut uextract) = (0, 0, 0, 0);
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if len == 0 {
            break;
        }
        let ops = &words[i + 1..i + len];
        if op == Op::Name as u32 && ops.len() >= 2 {
            let bytes: Vec<u8> = ops[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
            if bytes.starts_with(format!("{name}\0").as_bytes()) {
                target_id = Some(ops[0]);
            }
        } else if op == Op::Function as u32 && ops.len() >= 2 {
            in_fn = Some(ops[1]) == target_id;
        } else if op == Op::FunctionEnd as u32 {
            in_fn = false;
        } else if in_fn {
            if op == Op::ExtInst as u32 && ops.len() >= 4 && ops[3] == 58 {
                unpack_half += 1;
            } else if op == Op::Variable as u32 {
                vars += 1;
            } else if op == Op::BitFieldSExtract as u32 {
                sextract += 1;
            } else if op == Op::BitFieldUExtract as u32 {
                uextract += 1;
            }
        }
        i += len;
    }
    (unpack_half, vars, sextract, uextract)
}

#[test]
fn outlined_typed_ld_uses_bitfield_extracts_packed_unpack_half_and_phi_w1() {
    let (op, _, _) = ops(false)[3]; // load xyzw
    let generic = module([MARK; 4], op, 0, false, false, true);
    assert_eq!(validate(&generic), None);
    let (unpack_half, vars, sextract, uextract) = fn_op_counts(&generic, "typed_ld");
    assert_eq!(vars, 0, "typed_words should use OpPhi, not OpVariable for w1");
    assert!(sextract > 0 && uextract > 0, "expected bitfield extracts: s={sextract} u={uextract}");
    assert!(unpack_half <= 2, "expected <= 2 UnpackHalf2x16 in typed_ld_generic, got {unpack_half}");

    let branched = module([MARK; 4], op, 0, true, false, true);
    assert_eq!(validate(&branched), None);
    let (b_unpack_half, b_vars, _, _) = fn_op_counts(&branched, "typed_ld");
    assert_eq!(b_vars, 0, "branched typed_words should use OpPhi, not OpVariable for w1");
    // R11G11B10 packs RG (1) + B (1) and f16 packs xy (1) + zw (1).
    assert!(b_unpack_half <= 4, "expected <= 4 UnpackHalf2x16 in branched typed_ld, got {b_unpack_half}");
}

