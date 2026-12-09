//! The instructions of AMD's unsigned divide, as the few operations they
//! mean: one [`Node`] per machine instruction, with its operands as values
//! or constants and the modifiers checked to be absent.

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{Inst, Reg, Value};

/// A source: the value a register held, or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Arg {
    Val(Reg, Value),
    Imm(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// `v_cvt_f32_u32`, or `v_cvt_f32_ubyte0` (`byte`).
    CvtF,
    Not,
    Rcp,
    MulF,
    CvtU,
    Rfl,
    Add,
    /// `a - b`.
    Sub,
    MulLo,
    MulHi,
    /// Unsigned `a >= b` into a lane mask.
    Ge,
    /// Unsigned `a < b` into a lane mask.
    Lt,
    /// `mask ? b : a`.
    Sel,
}

#[derive(Clone, Debug)]
pub(super) struct Node {
    pub kind: Kind,
    pub a: Arg,
    pub b: Arg,
    /// A select's lane mask: the registers it reads, with their values.
    pub mask: Vec<(Reg, Value)>,
    /// What the instruction made as its result (a compare: the mask).
    pub out: Vec<(Reg, Value)>,
    /// A `CvtF` that reads only the low byte of its source.
    pub byte: bool,
}

pub(super) fn arg(inst: &Inst, op: Operand) -> Option<Arg> {
    match op {
        Operand::Scalar { code, dwords: 1 } if code != NULL => {
            inst.read(Reg::S(code)).map(|v| Arg::Val(Reg::S(code), v))
        }
        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map(|v| Arg::Val(Reg::V(reg), v)),
        Operand::Const(c @ 128..=192) => Some(Arg::Imm(u32::from(c) - 128)),
        Operand::Const(c @ 193..=208) => Some(Arg::Imm((-(i32::from(c) - 192)) as u32)),
        Operand::Literal(l) => Some(Arg::Imm(l)),
        _ => None,
    }
}

fn dst_reg(op: Option<Operand>) -> Option<Reg> {
    match op? {
        Operand::Scalar { code, dwords: 1 } if code != NULL => Some(Reg::S(code)),
        Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
        _ => None,
    }
}

/// The node an instruction is, if it is one of the divide's.
pub(super) fn decode(inst: &Inst) -> Option<Node> {
    let name = inst.name();
    let (dst, src, compare): (Option<Reg>, Vec<Operand>, bool) = match &inst.fields {
        Fields::Valu(v) => {
            if v.neg != 0
                || v.abs != 0
                || v.neg_hi != 0
                || v.opsel != 0
                || v.clamp
                || v.omod != 0
                || v.sdwa.is_some()
                || v.dpp.is_some()
                || v.carry.is_some()
            {
                return None;
            }
            (dst_reg(v.dst), v.src.clone(), name.starts_with("v_cmp_"))
        }
        Fields::Sop { dst, src, imm: None } => (dst_reg(*dst), src.clone(), name.starts_with("s_cmp_")),
        _ => return None,
    };
    let two = |kind: Kind, swap: bool| -> Option<Node> {
        let (x, y) = (arg(inst, *src.first()?)?, arg(inst, *src.get(1)?)?);
        let (a, b) = if swap { (y, x) } else { (x, y) };
        let d = dst?;
        let out = vec![(d, inst.write(d)?)];
        (src.len() == 2).then_some(Node { kind, a, b, mask: vec![], out, byte: name == "v_cvt_f32_ubyte0" })
    };
    let one = |kind: Kind| -> Option<Node> {
        let a = arg(inst, *src.first()?)?;
        let d = dst?;
        let out = vec![(d, inst.write(d)?)];
        (src.len() == 1).then_some(Node { kind, a, b: a, mask: vec![], out, byte: name == "v_cvt_f32_ubyte0" })
    };
    let cmp = |kind: Kind, swap: bool| -> Option<Node> {
        let (x, y) = (arg(inst, *src.first()?)?, arg(inst, *src.get(1)?)?);
        let (a, b) = if swap { (y, x) } else { (x, y) };
        let out: Vec<(Reg, Value)> = inst
            .writes
            .iter()
            .copied()
            .filter(|(r, _)| matches!(r, Reg::S(_) | Reg::Scc))
            .collect();
        (src.len() == 2 && !out.is_empty() && inst.writes.len() == out.len())
            .then_some(Node { kind, a, b, mask: vec![], out, byte: name == "v_cvt_f32_ubyte0" })
    };
    if compare {
        return match name {
            "v_cmp_le_u32" | "s_cmp_le_u32" => cmp(Kind::Ge, true),
            "v_cmp_ge_u32" | "s_cmp_ge_u32" => cmp(Kind::Ge, false),
            "v_cmp_lt_u32" | "s_cmp_lt_u32" => cmp(Kind::Lt, false),
            "v_cmp_gt_u32" | "s_cmp_gt_u32" => cmp(Kind::Lt, true),
            _ => None,
        };
    }
    match name {
        "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" => one(Kind::CvtF),
        "s_not_b32" | "v_not_b32" => one(Kind::Not),
        "v_rcp_iflag_f32" => one(Kind::Rcp),
        "v_cvt_u32_f32" => one(Kind::CvtU),
        "v_readfirstlane_b32" => one(Kind::Rfl),
        "v_mul_f32" | "v_mul_legacy_f32" => two(Kind::MulF, false),
        "v_add_nc_u32" | "s_add_i32" | "s_add_u32" => two(Kind::Add, false),
        "v_sub_nc_u32" | "s_sub_i32" | "s_sub_u32" => two(Kind::Sub, false),
        "v_subrev_nc_u32" => two(Kind::Sub, true),
        "v_mul_lo_u32" | "s_mul_i32" => two(Kind::MulLo, false),
        "v_mul_hi_u32" | "s_mul_hi_u32" => two(Kind::MulHi, false),
        // `s_cselect_b32 d, x, y` is `scc ? x : y`.
        "s_cselect_b32" if src.len() == 2 => {
            let mask = vec![(Reg::Scc, inst.read(Reg::Scc)?)];
            let (x, y) = (arg(inst, src[0])?, arg(inst, src[1])?);
            let d = dst?;
            Some(Node { kind: Kind::Sel, a: y, b: x, mask, out: vec![(d, inst.write(d)?)], byte: false })
        }
        "v_cndmask_b32" if src.len() == 3 => {
            let Operand::Scalar { code, dwords } = src[2] else { return None };
            let mask: Vec<(Reg, Value)> = (0..dwords)
                .map(|k| inst.read(Reg::S(code + k)).map(|v| (Reg::S(code + k), v)))
                .collect::<Option<_>>()?;
            let (a, b) = (arg(inst, src[0])?, arg(inst, src[1])?);
            let d = dst_reg(match &inst.fields {
                Fields::Valu(v) => v.dst,
                _ => None,
            })?;
            Some(Node { kind: Kind::Sel, a, b, mask, out: vec![(d, inst.write(d)?)], byte: false })
        }
        _ => None,
    }
}
