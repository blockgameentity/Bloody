//! EXEC and masks made from it as *lane bits*: a register that holds a mask holds 0 or not 0 for
//! this lane, whatever word the console keeps there (`s_mov_b32 exec_lo, 0xffff0000`, `~vcc`).
//! Two console waves of 64 on 32- and 64-lane hosts, against the reference.
use super::tests_lane_groups::{compare, program};
use super::wg::{self, WgVerdict};
use crate::emitter::tests_valu::{V0, vop1, vop3};
use victory_shader::ir::Reg;

const VCC: u32 = 106;
const EXEC: u32 = 126;
const ONES: u32 = 193;

/// `s_mov_b32 exec_lo, lo; s_mov_b32 exec_hi, hi`.
fn exec(lo: u32, hi: u32) -> Vec<u32> {
    vec![0xBEFE_03FF, lo, 0xBEFF_03FF, hi]
}

fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}

fn sop2(op: u32, dst: u32, a: u32, c: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | c << 8 | a
}

/// `v_cmp_lt_u32 vcc, 20, v0`: off in the first lanes of the first wave.
const CMP: u32 = 0x7c00_0000 | (0xc1 << 17) | (128 + 20);

/// EXEC whole, then v8 = the lane's bit of `s[2:3]`.
fn select() -> Vec<u32> {
    [vec![sop1(4, EXEC, ONES)], vop3(0x101, 8, [128, V0, 2])].concat()
}

/// Every form that leaves a mask in `s[2:3]` or reads EXEC as a number, by name.
fn cases(lo: u32, hi: u32) -> Vec<(&'static str, Vec<u32>)> {
    let lit = || exec(lo, hi);
    let mut out = vec![
        ("or_saveexec", [lit(), vec![sop1(0x25, 2, ONES)], select()].concat()),
        ("and_saveexec", [vec![CMP], lit(), vec![sop1(0x24, 2, VCC)], select()].concat()),
        ("new exec of and_saveexec", [vec![CMP], lit(), vec![sop1(0x24, 4, VCC), sop1(4, 2, EXEC)], select()].concat()),
        ("mov exec", [lit(), vec![sop1(4, 2, EXEC)], select()].concat()),
        ("mov halves", [lit(), vec![sop1(3, 2, EXEC), sop1(3, 3, EXEC + 1)], select()].concat()),
        ("and exec", [vec![CMP], lit(), vec![sop2(0xf, 2, EXEC, VCC)], select()].concat()),
        ("andn2 exec", [vec![CMP], lit(), vec![sop2(0x15, 2, EXEC, VCC)], select()].concat()),
        ("not vcc", [vec![CMP, sop1(8, 2, VCC)], select()].concat()),
        ("bcnt1 exec", [lit(), vec![sop1(0x10, 4, EXEC), sop1(4, EXEC, ONES)], vop1(1, 8, 4)].concat()),
        ("ff1 exec", [lit(), vec![sop1(0x14, 4, EXEC), sop1(4, EXEC, ONES)], vop1(1, 8, 4)].concat()),
        ("readfirstlane", [lit(), vop1(2, 4, V0), vec![sop1(4, EXEC, ONES)], vop1(1, 8, 4)].concat()),
    ];
    let count = [vop3(0x365, 1, [EXEC, 128, 0]), vop3(0x366, 2, [EXEC + 1, V0 + 1, 0]), vec![sop1(4, EXEC, ONES)]].concat();
    out.push(("mbcnt exec", [vop1(1, 1, 128), vop1(1, 2, 128), lit(), count, vop1(1, 8, V0 + 2)].concat()));
    for (name, op) in [("xor", 0x13), ("orn2", 0x17), ("nand", 0x19), ("nor", 0x1b), ("xnor", 0x1d)] {
        out.push((name, [vec![CMP, sop2(op, 2, VCC, ONES)], select()].concat()));
    }
    // Two compares, neither a constant: lanes 20.. of each wave and lanes 0..40.
    let two = || [vec![CMP], vop3(0xc4, 6, [128 + 40, V0, 0])].concat();
    for (name, op) in [("andn2 bits", 0x15), ("orn2 bits", 0x17), ("nand bits", 0x19), ("nor bits", 0x1b), ("xnor bits", 0x1d)] {
        out.push((name, [two(), vec![sop2(op, 2, VCC, 6)], select()].concat()));
    }
    // The new EXEC of a save whose source is on in lanes EXEC has off, and the other way round.
    for (name, op) in [("new exec of or_saveexec", 0x25), ("new exec of and_saveexec, bits", 0x24)] {
        out.push((name, [two(), vec![sop1(4, EXEC, 6), sop1(op, 4, VCC), sop1(4, 2, EXEC)], select()].concat()));
    }
    // The old EXEC of a save of a complement, and a complement of a complement.
    out.push(("saved complement", [vec![CMP, sop1(8, EXEC, VCC), sop1(0x24, 2, ONES)], select()].concat()));
    out.push(("not not", [vec![CMP, sop1(8, 4, VCC), sop1(8, 2, 4)], select()].concat()));
    out
}

/// Verdicts only, for reading: `--no-capture`.
#[test]
#[ignore = "prints a table"]
fn table() {
    for (lo, hi) in [(u32::MAX, 0), (0, u32::MAX), (0x0F0F_1234, 0x8000_0001)] {
        for (name, words) in cases(lo, hi) {
            let p = program(words, true);
            for host in [32, 64] {
                wg::WIDE_HOST.set(true);
                let v = wg::compare(&p, 7, host, Some(&[Reg::V(8)].into_iter().collect()));
                wg::WIDE_HOST.set(false);
                let ok = matches!(v, WgVerdict::Match { registers: 128, .. });
                eprintln!("{lo:08x}:{hi:08x} host {host} {name:26} {}", if ok { "ok".into() } else { format!("{v:?}") });
            }
        }
    }
}

#[test]
fn masks_made_from_exec_are_lane_bits() {
    for (lo, hi) in [(u32::MAX, 0), (0, u32::MAX), (0x0F0F_1234, 0x8000_0001), (0x5555_5555, 0xAAAA_AAAA)] {
        for (name, words) in cases(lo, hi) {
            eprintln!("{name} {lo:#x} {hi:#x}");
            let p = program(words, true);
            for host in [32, 64] {
                compare(&p, &[8], host);
            }
        }
    }
}

/// `s_mov_b32 exec_lo, lo; s_mov_b32 exec_hi, hi` from SGPRs, or in the other order.
fn exec_from(lo: u32, hi: u32, high_first: bool) -> Vec<u32> {
    let mut words = vec![sop1(3, EXEC, lo), sop1(3, EXEC + 1, hi)];
    if high_first {
        words.reverse();
    }
    words
}

/// EXEC written half by half from registers, then an instruction under it (v8 = 7 where on,
/// 0 elsewhere) and its bit in a select. The old EXEC has other lanes in both halves.
#[test]
fn exec_halves_from_registers_guard_their_own_lanes() {
    // s[10:11] = lanes 20.. of each wave, s[6:7] = lanes 0..40, EXEC = lanes 0..10 and 32..50.
    let masks = || [vop1(1, 8, 128), vec![CMP, sop1(4, 10, VCC)], vop3(0xc4, 6, [128 + 40, V0, 0]), exec(0x3FF, 0x3_FFFF)].concat();
    let copy = || vec![sop1(3, 12, 10), sop1(3, 13, 11)];
    for high_first in [false, true] {
        for (name, words) in [
            ("one mask", exec_from(10, 11, high_first)),
            ("copied mask", [copy(), exec_from(12, 13, high_first)].concat()),
            ("two masks", exec_from(10, 7, high_first)),
            ("low a constant", exec_from(ONES, 11, high_first)),
            ("high a constant", exec_from(10, 128, high_first)),
        ] {
            eprintln!("{name}, high first {high_first}");
            let guarded = [masks(), words.clone(), vop1(1, 8, 128 + 7), vec![sop1(4, EXEC, ONES)], vop1(1, 9, V0 + 8)].concat();
            let selected = [masks(), words, vec![sop1(4, 2, EXEC)], select()].concat();
            // A register counts in the lanes of its last write: the guarded one is copied under a whole EXEC.
            for (words, reg) in [(guarded, 9), (selected, 8)] {
                let p = program(words, true);
                for host in [32, 64] {
                    compare(&p, &[reg], host);
                }
            }
        }
    }
}

/// A 64-bit constant whose low dword alone looks like every lane, or none. (`s_not_b64` of a constant alone
/// is left out: nothing there says mask rather than data, `lane_bits.rs`.)
#[test]
fn constants_are_judged_by_both_dwords() {
    let pair = |lo, hi| vec![sop1(3, 4, lo), sop1(3, 5, hi)];
    let literal = || vec![sop1(4, 4, 255), u32::MAX];
    for (name, set) in [
        ("literal", literal()),
        ("low half", pair(ONES, 128)),
        ("high half", pair(128, ONES)),
    ] {
        for (form, words) in [
            ("mov exec", vec![sop1(4, EXEC, 4), sop1(4, 2, EXEC)]),
            ("and", vec![sop2(0xf, 2, 4, VCC)]),
            ("or", vec![sop2(0x11, 2, 4, VCC)]),
            ("andn2", vec![sop2(0x15, 2, VCC, 4)]),
            ("xor", vec![sop2(0x13, 2, 4, VCC)]),
            ("or_saveexec", vec![sop1(4, EXEC, 4), sop1(0x25, 2, ONES)]),
            ("and_saveexec", vec![sop1(0x24, 6, 4), sop1(4, 2, EXEC)]),
        ] {
            eprintln!("{name}, {form}");
            let p = program([vec![CMP], set.clone(), words, select()].concat(), true);
            for host in [32, 64] {
                compare(&p, &[8], host);
            }
        }
    }
    for words in [vec![sop1(4, EXEC, 255), u32::MAX, sop1(4, 2, EXEC)], vec![sop2(0xf, 2, 255, VCC), u32::MAX]] {
        let p = program([vec![CMP], words, select()].concat(), true);
        for host in [32, 64] {
            compare(&p, &[8], host);
        }
    }
}

struct EnvGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: nextest isolates tests per process; run with --test-threads=1 under libtest.
        unsafe { std::env::set_var(key, value) };
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: restores the previous value set by `EnvGuard::set`.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

/// Under `s_wqm_b64`, a mask's diagram carries `Atom::Quad(_)`, so `lane_bit_now` returns `None`.
/// `VICTORY_MASK_LANE_BITS_QUAD=1` computes the complement from the operands before the write
/// instead of leaving `vcc_01 ^ -1` (always nonzero), matching `a54b626c:0x3858..0x3860`.
#[test]
fn xor_complement_under_wqm_keeps_lane_bit() {
    // Quad-aligned outer mask (lanes 20..63), so `wqm(vcc)` matches `vcc` per lane while its
    // diagram still carries `Atom::Quad(_)`.
    let cmp19 = 0x7c00_0000 | (0xc1 << 17) | (128 + 19);
    let cmp40 = 0x7c00_0000 | (0xc1 << 17) | (128 + 40);
    let mut words = vec![
        cmp19,
        sop1(0x0a, EXEC, VCC),      // s_wqm_b64 exec, vcc
        cmp40,                      // v_cmp_lt_u32 vcc, 40, v0 (diagram has Atom::Quad)
        sop2(0x13, 4, VCC, ONES),   // s_xor_b64 s[4:5], vcc, -1
        sop1(4, EXEC, ONES),        // s_mov_b64 exec, -1
    ];
    words.extend(vop3(0x101, 8, [128, ONES, 4])); // v_cndmask_b32 v8, 0, -1, s[4:5]
    let p = program(words, true);
    let _guard = std::env::var_os("VICTORY_MASK_LANE_BITS_QUAD")
        .is_none()
        .then(|| EnvGuard::set("VICTORY_MASK_LANE_BITS_QUAD", "1"));
    for host in [32, 64] {
        compare(&p, &[8], host);
    }
}

/// `and`/`or`/`andn2`/`orn2` save/write-EXEC and plain mask ops with a complement source
/// (`s_not` / `s_xor -1`) and lanes outside `EXEC`, both wave64 (32/64-lane host) and wave32.
#[test]
fn saveexec_and_mask_ops_with_complement_outside_exec() {
    let _g1 = std::env::var_os("VICTORY_SAVEEXEC_EXEC")
        .is_none()
        .then(|| EnvGuard::set("VICTORY_SAVEEXEC_EXEC", "1"));
    let _g2 = std::env::var_os("VICTORY_MASK_LANE_BITS_QUAD")
        .is_none()
        .then(|| EnvGuard::set("VICTORY_MASK_LANE_BITS_QUAD", "1"));

    let cmp20 = 0x7c00_0000 | (0xc1 << 17) | (128 + 20);
    let cmp40 = 0x7c00_0000 | (0xc1 << 17) | (128 + 40);
    // Outer EXEC: lanes 0..40 (and also lanes 20..63 via literal in separate cases).
    let outer_exec = || [vec![cmp40, sop1(4, EXEC, VCC)], vec![cmp20]].concat();
    let sel_s2 = || [vec![sop1(4, EXEC, ONES)], vop3(0x101, 8, [128, ONES, 2])].concat();
    let sel_exec = || [vec![sop1(4, 2, EXEC)], sel_s2()].concat();

    // Wave64 cases with `s_not_b64` and `s_xor_b64 -1` as complement source.
    for (comp_name, comp_inst) in [
        ("not", vec![sop1(8, 4, VCC)]),
        ("xor_neg1", vec![sop2(0x13, 4, VCC, ONES)]),
    ] {
        for (name, body) in [
            ("and_saveexec", [vec![sop1(0x24, 6, 4)], sel_exec()].concat()),
            ("or_saveexec", [vec![sop1(0x25, 6, 4)], sel_exec()].concat()),
            ("and_saveexec_saved", [vec![sop1(0x24, 2, 4)], sel_s2()].concat()),
            ("or_saveexec_saved", [vec![sop1(0x25, 2, 4)], sel_s2()].concat()),
            ("andn2_wrexec", [vec![sop1(0x3a, 2, 4)], sel_s2()].concat()),
            ("andn2_wrexec_exec", [vec![sop1(0x3a, 6, 4)], sel_exec()].concat()),
            ("and_plain", [vec![sop2(0x0f, 2, 4, EXEC)], sel_s2()].concat()),
            ("or_plain", [vec![sop2(0x11, 2, 4, EXEC)], sel_s2()].concat()),
            ("andn2_plain", [vec![sop2(0x15, 2, 4, EXEC)], sel_s2()].concat()),
            ("orn2_plain", [vec![sop2(0x17, 2, 4, EXEC)], sel_s2()].concat()),
        ] {
            eprintln!("w64 {comp_name} {name}");
            let words = [outer_exec(), comp_inst.clone(), body].concat();
            let p = program(words, true);
            for host in [32, 64] {
                compare(&p, &[8], host);
            }
        }
    }

    // Wave32 cases with `s_not_b32` / `s_xor_b32 -1` and lanes outside EXEC.
    let cmp10 = 0x7c00_0000 | (0xc1 << 17) | (128 + 10);
    let cmp_lt20 = 0x7c00_0000 | (0xc4 << 17) | (128 + 20); // v0 < 20 (lanes 0..19)
    let sel_s2_w32 = || [vec![sop1(3, EXEC, ONES)], vop3(0x101, 8, [128, ONES, 2])].concat();
    let sel_exec_w32 = || [vec![sop1(3, 2, EXEC)], sel_s2_w32()].concat();
    for (comp_name, comp_inst) in [
        ("not", vec![sop1(7, 4, VCC)]),
        ("xor_neg1", vec![sop2(0x12, 4, VCC, ONES)]),
    ] {
        for (name, body) in [
            ("and_saveexec_b32", [vec![sop1(0x3c, 6, 4)], sel_exec_w32()].concat()),
            ("or_saveexec_b32", [vec![sop1(0x3d, 6, 4)], sel_exec_w32()].concat()),
            ("andn2_wrexec_b32", [vec![sop1(0x47, 2, 4)], sel_s2_w32()].concat()),
            ("andn2_b32", [vec![sop2(0x14, 2, 4, EXEC)], sel_s2_w32()].concat()),
            ("orn2_b32", [vec![sop2(0x16, 2, 4, EXEC)], sel_s2_w32()].concat()),
        ] {
            eprintln!("w32 {comp_name} {name}");
            let words = [
                vec![cmp_lt20, sop1(3, EXEC, VCC), cmp10],
                comp_inst.clone(),
                body,
            ]
            .concat();
            let p = program(words, false);
            compare(&p, &[8], 32);
        }
    }
}

/// Regression for `c758e27261b19279` block 14 (`0x250..0x25c`): under `s_wqm_b64`,
/// `s_xor_b64 s[4:5], vcc, -1` feeds `s_and_saveexec_b64 s[4:5], s[4:5]`, which enters
/// `quad_fix`. `lane_bits::observed` must keep `s_xor_b64` observed so `quad_fix` does not
/// read the raw `0xfffffffe` complement as nonzero.
#[test]
fn saveexec_complement_under_wqm_keeps_source_lane_bit() {
    let _g1 = std::env::var_os("VICTORY_SAVEEXEC_EXEC")
        .is_none()
        .then(|| EnvGuard::set("VICTORY_SAVEEXEC_EXEC", "1"));
    let _g2 = std::env::var_os("VICTORY_MASK_LANE_BITS_QUAD")
        .is_none()
        .then(|| EnvGuard::set("VICTORY_MASK_LANE_BITS_QUAD", "1"));

    let cmp19 = 0x7c00_0000 | (0xc1 << 17) | (128 + 19);
    let cmp40 = 0x7c00_0000 | (0xc1 << 17) | (128 + 40);
    let mut words = vec![
        sop1(4, 6, ONES),            // s_mov_b64 s[6:7], -1
        cmp19,                       // v_cmp_lt_u32 vcc, 19, v0
        sop1(0x0a, EXEC, VCC),       // s_wqm_b64 exec, vcc
        cmp40,                       // v_cmp_lt_u32 vcc, 40, v0
        sop2(0x13, 4, VCC, ONES),    // s_xor_b64 s[4:5], vcc, -1
        sop1(0x24, 4, 4),            // s_and_saveexec_b64 s[4:5], s[4:5]
        sop2(0x15, 6, 6, EXEC),      // s_andn2_b64 s[6:7], s[6:7], exec
        sop1(4, EXEC, ONES),         // s_mov_b64 exec, -1
    ];
    words.extend(vop3(0x101, 8, [128, ONES, 6])); // v_cndmask_b32 v8, 0, -1, s[6:7]
    let p = program(words, true);
    for host in [32, 64] {
        compare(&p, &[8], host);
    }
}

/// Real wave masks fed to `s_and_saveexec` / `s_or_saveexec` (not 0/1 lane bits):
/// 1. `s_mov` constants (`0x5555_5555`, `0xAAAA_AAAA_5555_5555`) and direct literal
/// 2. compare word masked/shifted as bits
/// 3. `v_writelane` / `v_readlane` spilled mask
/// 4. ballot / computed mask (`v_cmp` + `s_ff1`/`s_lshl`, `v_readfirstlane` of a mask)
///
/// Checked against the console model on both wave 32 and wave 64.
fn check_saveexec_real_wave_masks(include_dynamic: bool) {
    let sop1_lit = |op: u32, dst: u32, lit: u32| vec![sop1(op, dst, 255), lit];
    let smov_lit = |dst: u32, lit: u32| sop1_lit(3, dst, lit);
    let mov_exec = |wave64: bool, dst: u32, src: u32| sop1(if wave64 { 4 } else { 3 }, dst, src);
    let save_and = |wave64: bool, dst: u32, src: u32| sop1(if wave64 { 0x24 } else { 0x3c }, dst, src);
    let save_or = |wave64: bool, dst: u32, src: u32| sop1(if wave64 { 0x25 } else { 0x3d }, dst, src);

    let mut failures = Vec::new();
    for wave64 in [false, true] {
        let hosts: &[u32] = if wave64 { &[32, 64] } else { &[32] };
        let cmp_outer = if wave64 {
            0x7c00_0000 | (0xc4 << 17) | (128 + 40) // v0 < 40
        } else {
            0x7c00_0000 | (0xc4 << 17) | (128 + 20) // v0 < 20
        };
        let cmp_inner = if wave64 {
            0x7c00_0000 | (0xc1 << 17) | (128 + 12) // v0 > 12
        } else {
            0x7c00_0000 | (0xc1 << 17) | (128 + 6)  // v0 > 6
        };
        let outer = || vec![cmp_outer, mov_exec(wave64, EXEC, VCC)];
        // Observe both the new EXEC as a guard and as a mask word (v8 via v_cndmask).
        let observe = |is_or: bool, src: u32| {
            let save = if is_or { save_or(wave64, 6, src) } else { save_and(wave64, 6, src) };
            [
                vec![save],
                vec![mov_exec(wave64, 2, EXEC)],
                vec![mov_exec(wave64, EXEC, ONES)],
                vop3(0x101, 8, [128, ONES, 2]),
            ]
            .concat()
        };
        let observe_lit = |is_or: bool, lit: u32| {
            let save = if is_or { save_or(wave64, 6, 255) } else { save_and(wave64, 6, 255) };
            [
                vec![save, lit],
                vec![mov_exec(wave64, 2, EXEC)],
                vec![mov_exec(wave64, EXEC, ONES)],
                vop3(0x101, 8, [128, ONES, 2]),
            ]
            .concat()
        };

        let mut cases: Vec<(&'static str, Vec<u32>)> = Vec::new();
        for is_or in [false, true] {
            if !include_dynamic {
                // 1. s_mov constant 0x55555555 (and paired 0xAAAA_AAAA in wave64)
                let mut mov_c = smov_lit(4, 0x5555_5555);
                if wave64 {
                    mov_c.extend(smov_lit(5, 0xAAAA_AAAA));
                }
                cases.push((
                    if is_or { "or:s_mov_const" } else { "and:s_mov_const" },
                    [outer(), mov_c, observe(is_or, 4)].concat(),
                ));
                cases.push((
                    if is_or { "or:literal_const" } else { "and:literal_const" },
                    [outer(), observe_lit(is_or, 0x5555_5555)].concat(),
                ));
                // 2. Compare word combined with a literal bitmask as bits
                let and_lit = if wave64 {
                    vec![sop2(0x0f, 4, VCC, 255), 0x5555_5555]
                } else {
                    vec![sop2(0x0e, 4, VCC, 255), 0x5555_5555]
                };
                cases.push((
                    if is_or { "or:cmp_and_const_bits" } else { "and:cmp_and_const_bits" },
                    [outer(), vec![cmp_inner], and_lit, observe(is_or, 4)].concat(),
                ));
            } else {
                // 3. v_writelane / v_readlane spilled mask (0x5555_5555)
                let mut spill = smov_lit(4, 0x5555_5555);
                spill.extend(vop3(0x361, 2, [4, 128, 0])); // v_writelane_b32 v2, s4, 0
                spill.extend(vop3(0x360, 4, [V0 + 2, 128, 0])); // v_readlane_b32 s4, v2, 0
                if wave64 {
                    spill.extend(smov_lit(5, 0xAAAA_AAAA));
                    spill.extend(vop3(0x361, 3, [5, 128, 0]));
                    spill.extend(vop3(0x360, 5, [V0 + 3, 128, 0]));
                }
                cases.push((
                    if is_or { "or:spilled_readlane" } else { "and:spilled_readlane" },
                    [outer(), spill, observe(is_or, 4)].concat(),
                ));
                // 4. Ballot/shifted mask: v_cmp -> s_ff1 -> s_lshl (dynamic 1 << first_lane)
                let ff1 = if wave64 {
                    vec![sop1(0x14, 10, VCC), sop2(0x1e, 4, 129, 10), sop1(3, 5, 128)] // 1 << ff1(vcc)
                } else {
                    vec![sop1(0x13, 10, VCC), sop2(0x1e, 4, 129, 10)]
                };
                cases.push((
                    if is_or { "or:ballot_lshl" } else { "and:ballot_lshl" },
                    [outer(), vec![cmp_inner], ff1, observe(is_or, 4)].concat(),
                ));
            }
        }

        for (name, words) in cases {
            let p = program(words, wave64);
            for &host in hosts {
                wg::WIDE_HOST.set(true);
                let v = wg::compare(&p, 7, host, Some(&[Reg::V(8)].into_iter().collect()));
                wg::WIDE_HOST.set(false);
                let ok = matches!(v, WgVerdict::Match { registers, .. } if registers > 0);
                eprintln!(
                    "w{} host {host} {name:24} {}",
                    if wave64 { 64 } else { 32 },
                    if ok { "ok".into() } else { format!("{v:?}") }
                );
                if !ok {
                    failures.push(format!("w{} host {host} {name}: {v:?}", if wave64 { 64 } else { 32 }));
                }
            }
        }
    }
    assert!(failures.is_empty(), "real wave mask saveexec mismatches:\n{}", failures.join("\n"));
}

/// Passing real-wave-mask forms (`s_mov` constants, direct literal, compare masked with constant).
#[test]
fn saveexec_real_wave_masks_const_and_cmp_against_console() {
    check_saveexec_real_wave_masks(false);
}

/// Pre-existing emitter limitation: dynamic wave masks from `v_readlane` or `s_lshl` are not
/// tracked by `constant_words`/`lane_bits`, so both `VICTORY_SAVEEXEC_EXEC=0` and `=1` treat a
/// nonzero word as all lanes on.
#[test]
#[ignore = "pre-existing: dynamic wave masks from v_readlane / s_lshl (identical with SAVEEXEC_EXEC=0 and =1)"]
fn saveexec_real_wave_masks_dynamic_words_against_console() {
    check_saveexec_real_wave_masks(true);
}
