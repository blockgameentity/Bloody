//! Differential fuzz: the emitter's own arithmetic against `victory-isa-ref`.
//!
//! `victory-spirv-emit` computes a bit-manipulation or compare op by writing
//! SPIR-V, so "the emitter's arithmetic as a pure function" is the module it
//! emits, run by the test-only SPIR-V interpreter (`sim`). That needs no
//! device: `victory-isa-ref` is the other side, an independent reading of the
//! same ISA manual, and a disagreement is one of the two being wrong.
//!
//! The seed is fixed, so a failure names operands it can be replayed with.

use victory_isa_ref::{Op, Operands, Source, run_one};
use victory_shader::ir::{Reg, VCC};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests_valu::{Mods, V0, V1, V2, mov, smov, vop2, vop3, vop3m};

pub(super) mod split;
use split::{assert_covers, mine, split_tests};

/// Cases per op.
const CASES: usize = 10_000;
/// The destination VGPR every case writes.
const DST: u32 = 3;

/// A VOPC instruction: `src0` against the VGPR `vsrc1`.
fn vopc(op: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | op << 17 | (vsrc1 - 256) << 9 | src0]
}

/// Where the op puts its answer.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// A VGPR dword.
    Vgpr,
    /// A `v_cmp_*`: VCC's lane-0 bit.
    Vcc,
    /// A carry op: the dword and VCC's lane-0 bit.
    Carry,
}

/// One compared opcode.
struct Case {
    name: &'static str,
    /// The instruction, with its sources as `V0`, `V1`, `V2`.
    words: Vec<u32>,
    op: Op,
    /// How many of the three words the emitter reads, and how many the oracle
    /// does (the oracle spells `v_bfe_*`'s offset and width as one control
    /// word, so the two counts differ there).
    sources: usize,
    oracle_sources: usize,
    /// The oracle's sources, from the emitter's.
    oracle: fn([u32; 3]) -> [u32; 3],
    /// Per-operand masks: a shift count is a 5- or 6-bit field, and SPIR-V
    /// leaves a larger shift undefined, so the corpus stays inside the field.
    mask: [u32; 3],
    /// Whether VCC is set to 1 before the instruction (`v_add_co_ci_u32`).
    preset_vcc: bool,
    kind: Kind,
}

fn identity(w: [u32; 3]) -> [u32; 3] {
    w
}

fn vgpr(name: &'static str, opcode: u32, op: Op, mask: [u32; 3]) -> Case {
    Case {
        name,
        words: vop3(opcode, DST, [V0, V1, V2]),
        op,
        sources: 3,
        oracle_sources: 3,
        oracle: identity,
        mask,
        preset_vcc: false,
        kind: Kind::Vgpr,
    }
}

fn cmp(name: &'static str, opcode: u32, op: Op) -> Case {
    Case {
        name,
        words: vopc(opcode, V0, V1),
        op,
        sources: 2,
        oracle_sources: 2,
        oracle: identity,
        mask: [u32::MAX; 3],
        preset_vcc: false,
        kind: Kind::Vcc,
    }
}

/// The opcode list the harness compares.
fn cases() -> Vec<Case> {
    let shift = [u32::MAX, 31, u32::MAX];
    let mut out = vec![
        vgpr("v_xad_u32", 0x345, Op::VXadU32, [u32::MAX; 3]),
        vgpr("v_or3_b32", 0x372, Op::VOr3B32, [u32::MAX; 3]),
        vgpr("v_and_or_b32", 0x371, Op::VAndOrB32, [u32::MAX; 3]),
        vgpr("v_bfi_b32", 0x14a, Op::VBfiB32, [u32::MAX; 3]),
        vgpr("v_add3_u32", 0x36d, Op::VAdd3U32, [u32::MAX; 3]),
        vgpr("v_lshl_add_u32", 0x346, Op::VLshlAddU32, shift),
        vgpr("v_lshl_or_b32", 0x36f, Op::VLshlOrB32, shift),
        vgpr("v_bfm_b32", 0x363, Op::VBfmB32, [31, 31, u32::MAX]),
        vgpr("v_alignbit_b32", 0x14e, Op::VAlignbitB32, [u32::MAX, u32::MAX, 63]),
        vgpr("v_alignbyte_b32", 0x14f, Op::VAlignbyteB32, [u32::MAX, u32::MAX, 3]),
        vgpr("v_perm_b32", 0x344, Op::VPermB32, [u32::MAX; 3]),
        vgpr("v_bfe_u32", 0x148, Op::VBfeU32, [u32::MAX, 0x1f, 0x1f]),
        vgpr("v_bfe_i32", 0x149, Op::VBfeI32, [u32::MAX, 0x1f, 0x1f]),
    ];
    for (name, opcode, op) in [
        // `v_cmp_f_*`/`v_cmp_t_*` are absent here: the emitter refuses them, so
        // there is no arithmetic to compare (see the report on this module).
        ("v_cmp_lt_i32", 0x081, Op::VCmpLtI32),
        ("v_cmp_eq_i32", 0x082, Op::VCmpEqI32),
        ("v_cmp_le_i32", 0x083, Op::VCmpLeI32),
        ("v_cmp_gt_i32", 0x084, Op::VCmpGtI32),
        ("v_cmp_ne_i32", 0x085, Op::VCmpLgI32),
        ("v_cmp_ge_i32", 0x086, Op::VCmpGeI32),
        ("v_cmp_lt_u32", 0x0c1, Op::VCmpLtU32),
        ("v_cmp_eq_u32", 0x0c2, Op::VCmpEqU32),
        ("v_cmp_le_u32", 0x0c3, Op::VCmpLeU32),
        ("v_cmp_gt_u32", 0x0c4, Op::VCmpGtU32),
        ("v_cmp_ne_u32", 0x0c5, Op::VCmpLgU32),
        ("v_cmp_ge_u32", 0x0c6, Op::VCmpGeU32),
    ] {
        out.push(cmp(name, opcode, op));
    }
    // The carries: `v_add_co_u32` writes VCC, `v_add_co_ci_u32` reads it too.
    out.push(Case {
        name: "v_add_co_u32",
        words: vop3m(
            0x30F,
            DST,
            [V0, V1, 128],
            Mods { abs: u32::from(VCC), ..Mods::default() },
        ),
        op: Op::VAddCoU32,
        sources: 2,
        oracle_sources: 2,
        oracle: identity,
        mask: [u32::MAX; 3],
        preset_vcc: false,
        kind: Kind::Carry,
    });
    out.push(Case {
        name: "v_add_co_ci_u32",
        words: vop2(0x28, DST, V0, V1),
        op: Op::VAddcU32,
        sources: 2,
        oracle_sources: 2,
        oracle: identity,
        mask: [u32::MAX; 3],
        preset_vcc: true,
        kind: Kind::Carry,
    });
    out
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
}

/// The values that must be in the corpus: 0, all-ones, `INT_MIN`, the shift
/// counts, and a carry in of 1.
const EDGES: [u32; 8] = [0, 1, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 0x1f, 0x20, 0x3f];

/// Case `i`'s operands: the first cases pair the edge values, the rest are
/// pseudo-random from the fixed seed.
fn operands(rng: &mut Rng, i: usize, n: usize, mask: &[u32; 3]) -> [u32; 3] {
    let mut out = [0u32; 3];
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let word = match i {
            0..=7 => EDGES[(i + 3 * k) % EDGES.len()],
            8..=15 => EDGES[k % EDGES.len()],
            16..=23 => EDGES[(i * 5 + k) % EDGES.len()],
            _ => rng.next(),
        };
        *slot = word & mask[k];
    }
    out
}

/// What the emitter's module computes for `parts`: the destination dword and
/// VCC's lane 0, from one run.
///
/// A register the module never names is zero: VCC reads as clear before
/// anything writes it.
fn emitted(parts: &[Vec<u32>]) -> (u32, u32) {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) =
        crate::driver::translate_with_registers(&program).expect("it translates");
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
    (read(Reg::V(DST as u8)), read(Reg::S(VCC)) & 1)
}

/// The ops of one part, each on the operands it has always had: the parts share one random sequence, so the ops of
/// the others are drawn and dropped.
fn arithmetic_agrees(part: usize, parts: usize) {
    let mut rng = Rng(0x5DEE_CE66_D1CE_B00D);
    let mut disagreements: Vec<String> = Vec::new();
    let mut compared = 0usize;
    for (index, case) in cases().into_iter().enumerate() {
        if !mine(index, part, parts) {
            for i in 0..CASES {
                operands(&mut rng, i, case.sources, &case.mask);
            }
            continue;
        }
        for i in 0..CASES {
            let words = operands(&mut rng, i, case.sources, &case.mask);
            let srcs = (case.oracle)(words);
            let sources: Vec<Source> = srcs[..case.oracle_sources]
                .iter()
                .map(|w| Source::of(*w))
                .collect();
            let carry_in = case.preset_vcc && (i % 3 == 0);
            let mut operands = Operands::with(&sources);
            if case.preset_vcc {
                operands = operands.vcc(u64::from(carry_in));
            }
            let want = run_one(case.op, &operands);
            let mut parts: Vec<Vec<u32>> = Vec::new();
            if case.preset_vcc {
                parts.push(smov(VCC.into(), u32::from(carry_in)));
            }
            for (k, w) in words[..case.sources].iter().enumerate() {
                parts.push(mov(k as u32, *w));
            }
            parts.push(case.words.clone());
            compared += 1;
            let (got, got_vcc) = emitted(&parts);
            let ok = match case.kind {
                Kind::Vgpr => got == want.vector[0],
                Kind::Vcc => got_vcc == want.vcc as u32 & 1,
                Kind::Carry => got == want.vector[0] && got_vcc == want.vcc as u32 & 1,
            };
            if !ok && disagreements.len() < 8 {
                disagreements.push(format!(
                    "{} on {:#010x} {:#010x} {:#010x}: emitter {got:#010x}/vcc {got_vcc}, oracle {:#010x}/vcc {}",
                    case.name,
                    words[0],
                    words[1],
                    words[2],
                    want.vector[0],
                    want.vcc as u32 & 1
                ));
            }
        }
    }
    assert!(compared > 0);
    assert!(
        disagreements.is_empty(),
        "{} op(s) disagreed with the oracle:\n{}",
        disagreements.len(),
        disagreements.join("\n")
    );
}

split_tests!(arithmetic_agrees, PARTS:
    the_emitters_arithmetic_agrees_with_the_oracle_00 = 0,
    the_emitters_arithmetic_agrees_with_the_oracle_01 = 1,
    the_emitters_arithmetic_agrees_with_the_oracle_02 = 2,
    the_emitters_arithmetic_agrees_with_the_oracle_03 = 3,
    the_emitters_arithmetic_agrees_with_the_oracle_04 = 4,
    the_emitters_arithmetic_agrees_with_the_oracle_05 = 5,
    the_emitters_arithmetic_agrees_with_the_oracle_06 = 6,
    the_emitters_arithmetic_agrees_with_the_oracle_07 = 7,
    the_emitters_arithmetic_agrees_with_the_oracle_08 = 8,
    the_emitters_arithmetic_agrees_with_the_oracle_09 = 9,
    the_emitters_arithmetic_agrees_with_the_oracle_10 = 10,
    the_emitters_arithmetic_agrees_with_the_oracle_11 = 11,
    the_emitters_arithmetic_agrees_with_the_oracle_12 = 12,
    the_emitters_arithmetic_agrees_with_the_oracle_13 = 13,
);

#[test]
fn the_parts_cover_every_op_once() {
    assert_covers(PARTS, cases().len());
}
