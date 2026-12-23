//! What the vector instructions compute, exactly: each test assembles a few
//! machine instructions, translates them, runs the module on the one-lane
//! interpreter (`sim`) and reads the registers back. A test that only looked
//! at the module would pass `v_lshl_add_u32` computed as `(b + c) << a`.

use std::collections::HashMap;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};

pub const V0: u32 = 256;
pub const V1: u32 = 257;
pub const V2: u32 = 258;
pub const V3: u32 = 259;
pub const LITERAL: u32 = 255;

/// `v_mov_b32 v<dst>, <literal>` and its literal dword.
pub fn mov(dst: u32, value: u32) -> Vec<u32> {
    vec![0x7E00_0000 | dst << 17 | 1 << 9 | LITERAL, value]
}

pub fn mov_f(dst: u32, value: f32) -> Vec<u32> {
    mov(dst, value.to_bits())
}

/// `s_mov_b32 s<dst>, <literal>`.
pub fn smov(dst: u32, value: u32) -> Vec<u32> {
    vec![0xBE80_0300 | dst << 16 | LITERAL, value]
}

/// A VOP3 instruction with no modifiers.
pub fn vop3(op: u32, dst: u32, src: [u32; 3]) -> Vec<u32> {
    vop3m(op, dst, src, Mods::default())
}

#[derive(Default, Clone, Copy)]
pub struct Mods {
    pub neg: u32,
    pub abs: u32,
    pub opsel: u32,
    pub clamp: bool,
    pub omod: u32,
}

pub fn vop3m(op: u32, dst: u32, src: [u32; 3], m: Mods) -> Vec<u32> {
    vec![
        0xD400_0000 | op << 16 | m.opsel << 11 | m.abs << 8 | u32::from(m.clamp) << 15 | dst,
        src[0] | src[1] << 9 | src[2] << 18 | m.omod << 27 | m.neg << 29,
    ]
}

/// A VOP3P instruction: `opsel`/`opsel_hi`/`neg`/`neg_hi` as the ISA names them.
pub fn vop3p(
    op: u32,
    dst: u32,
    src: [u32; 3],
    opsel: u32,
    opsel_hi: u32,
    neg: u32,
    neg_hi: u32,
) -> Vec<u32> {
    vec![
        0xCC00_0000 | op << 16 | (opsel_hi >> 2 & 1) << 14 | opsel << 11 | neg_hi << 8 | dst,
        src[0] | src[1] << 9 | src[2] << 18 | (opsel_hi & 3) << 27 | neg << 29,
    ]
}

pub fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![op << 25 | dst << 17 | (vsrc1 - 256) << 9 | src0]
}

pub fn vop1(op: u32, dst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | dst << 17 | op << 9 | src0]
}

/// What a program left in its registers.
pub struct Regs {
    values: HashMap<Reg, Val>,
}

impl Regs {
    pub fn v(&self, n: u8) -> u32 {
        self.get(Reg::V(n))
    }
    pub fn f(&self, n: u8) -> f32 {
        f32::from_bits(self.v(n))
    }
    pub fn get(&self, reg: Reg) -> u32 {
        match self.values.get(&reg) {
            Some(Val::Int(v)) => *v,
            Some(Val::Float(v)) => v.to_bits(),
            Some(Val::Bool(b)) => u32::from(*b),
            other => panic!("{reg:?} holds {other:?}"),
        }
    }
}

/// Translates `words` (an `s_endpgm` is added), validates the module and
/// runs it.
pub fn run(parts: &[Vec<u32>]) -> Regs {
    run_tail(parts, &[])
}

/// As [`run`], with `tail` (a constant table, say) after the `s_endpgm`.
pub fn run_tail(parts: &[Vec<u32>], tail: &[u32]) -> Regs {
    let mut words: Vec<u32> = parts.iter().flatten().copied().collect();
    words.push(0xBF81_0000);
    words.extend_from_slice(tail);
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
    if let Some(error) = super::tests::validate(&module) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    let outcome = sim::run(&module);
    let values = registers
        .into_iter()
        .filter_map(|(reg, id)| outcome.vars.get(&id).map(|v| (reg, v.clone())))
        .collect();
    Regs { values }
}

/// A wave64 mask is the pair `s[126:127]`, and a saveexec saves both
/// dwords of it. It saved only the low one, so the restore `s_mov_b64 exec,
/// s[0:1]` put lanes 0-31 back and left 32-63 at whatever `exec_hi` still
/// held: the mask was silently truncated, not split and not refused.
#[test]
fn s_and_saveexec_b64_saves_the_whole_wave64_mask() {
    let r = run(&[
        smov(127, 1),      // s_mov_b32 exec_hi, 1
        vec![0xBE80_246A], // s_and_saveexec_b64 s[0:1], vcc
        vec![0xBEFE_0400], // s_mov_b64 exec, s[0:1]
        vec![0xBE82_0301], // s_mov_b32 s2, s1
        vec![0xBE83_037F], // s_mov_b32 s3, s127
    ]);
    assert_eq!(r.get(Reg::S(127)), 1, "exec_hi after the smov");
    assert_eq!(r.get(Reg::S(1)), 1, "the saved mask's high dword");
    assert_eq!(r.get(Reg::S(2)), 1, "the saved pair as a register read");
    assert_eq!(r.get(Reg::S(3)), 1, "the restored exec_hi");
}
