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
