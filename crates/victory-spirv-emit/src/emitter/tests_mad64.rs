//! `v_mad_u64_u32` / `v_mad_i64_i32` against the ISA's definition
//! (`D = S0 * S1 + S2` over 64 bits, carry out of the addition in the lane-mask
//! destination), over edge values.

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{Mods, V0, V1, mov, vop3m};

const DST: u32 = 4; // v[4:5]
const CARRY: u32 = 6; // s6

/// (low, high, carry) after running `parts`.
fn run(parts: &[Vec<u32>]) -> (u32, u32, u32) {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = crate::driver::translate_with_registers(&program).expect("it translates");
    let outcome = sim::run(&module);
    let read = |reg: Reg| -> u32 {
        let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
            return 0;
        };
        match outcome.vars.get(&id) {
            Some(Val::Int(v)) => *v,
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    };
    (read(Reg::V(DST as u8)), read(Reg::V(DST as u8 + 1)), read(Reg::S(CARRY as u8)) & 1)
}

#[test]
fn mad64_matches_the_isa_definition() {
    let edges32: [u32; 7] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xdead_beef];
    let edges64: [u64; 6] = [0, 1, 0xffff_ffff, 0x8000_0000_0000_0000, u64::MAX, 0x0123_4567_89ab_cdef];
    let mut bad = Vec::new();
    for (name, op, signed) in [("v_mad_u64_u32", 0x176u32, false), ("v_mad_i64_i32", 0x177, true)] {
        for &a in &edges32 {
            for &b in &edges32 {
                for &c in &edges64 {
                    let (lo, hi, carry) = run(&[
                        mov(0, a),
                        mov(1, b),
                        mov(2, c as u32),
                        mov(3, (c >> 32) as u32),
                        // src2 is the pair v[2:3].
                        vop3m(op, DST, [V0, V1, 256 + 2], Mods { abs: CARRY, ..Mods::default() }),
                    ]);
                    let product = if signed {
                        i64::from(a as i32).wrapping_mul(i64::from(b as i32)) as u64
                    } else {
                        u64::from(a) * u64::from(b)
                    };
                    let (want, over) = product.overflowing_add(c);
                    let got = u64::from(lo) | (u64::from(hi) << 32);
                    if (got, carry) != (want, u32::from(over)) {
                        bad.push(format!(
                            "{name}({a:#x}, {b:#x}, {c:#x}): got ({got:#x}, {carry}) want ({want:#x}, {})",
                            u32::from(over)
                        ));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} mismatches, first: {:?}", bad.len(), &bad[..bad.len().min(5)]);
}
