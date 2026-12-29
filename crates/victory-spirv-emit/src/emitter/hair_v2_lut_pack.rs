//! Bit-packing, `mod 6` magic-division upper-bound recovery, and dead
//! `OpConstantComposite` pruning helpers for [`super::lut`].

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use super::super::ir::{
    ModuleIr, OP_BITCAST, OP_BITWISE_AND, OP_CONSTANT_COMPOSITE, OP_IADD, OP_IMUL, OP_ISUB,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_VARIABLE, def_id, inst_op, visit_operands,
};

pub(super) fn try_bitpack_lut(slice: &[u32]) -> Option<(u32, u32, u32)> {
    if slice.len() < 2 {
        return None;
    }
    let max_val = *slice.iter().max()?;
    let bits: u32 = if max_val <= 1 {
        1
    } else if max_val <= 3 {
        2
    } else if max_val <= 15 {
        4
    } else if max_val <= 255 {
        8
    } else {
        return None;
    };
    if slice.len() * (bits as usize) > 32 {
        return None;
    }
    let mut packed = 0u32;
    for (k, &v) in slice.iter().enumerate() {
        packed |= v << ((k as u32) * bits);
    }
    let mask = (1u32 << bits) - 1;
    Some((packed, bits, mask))
}

/// Returns `Some(val)` if `id` is a 32-bit `u32` or 64-bit `u64` constant with value `val`.
fn const_u64_eq(id: u32, val: u64, m: &ModuleIr) -> bool {
    if val <= u32::MAX as u64 && m.const_u32.get(&id) == Some(&(val as u32)) {
        return true;
    }
    for inst in &m.preamble {
        if inst_op(inst) == Op::Constant as u32 && inst.len() == 5 && inst[2] == id {
            let v = (inst[3] as u64) | ((inst[4] as u64) << 32);
            return v == val;
        }
    }
    false
}

/// Detects `x - floor(x / 6) * 6` computed via `UMulExtended(x, 0xAAAAAAAB) >> 34`
/// (exact unsigned division by 6 for all `u32`), proving result in `0..=5`.
pub(super) fn is_mod6_rem(id: u32, m: &ModuleIr, defs: &HashMap<u32, &[u32]>) -> bool {
    let Some(&inst) = defs.get(&id) else {
        return false;
    };
    let op = inst_op(inst);
    if op == OP_BITCAST && inst.len() == 4 {
        return is_mod6_rem(inst[3], m, defs);
    }
    if op == OP_SHIFT_RIGHT_LOGICAL
        && inst.len() == 5
        && const_u64_eq(inst[4], 2, m)
        && let Some(&shl) = defs.get(&inst[3])
        && inst_op(shl) == OP_SHIFT_LEFT_LOGICAL
        && shl.len() == 5
        && const_u64_eq(shl[4], 2, m)
    {
        return is_mod6_rem(shl[3], m, defs);
    }
    if op == OP_SHIFT_RIGHT_LOGICAL
        && inst.len() == 5
        && const_u64_eq(inst[4], 2, m)
        && let Some(&conv) = defs.get(&inst[3])
        && inst_op(conv) == Op::UConvert as u32
        && conv.len() == 4
        && let Some(&shl) = defs.get(&conv[3])
        && inst_op(shl) == OP_SHIFT_LEFT_LOGICAL
        && shl.len() == 5
        && const_u64_eq(shl[4], 2, m)
        && let Some(&widen) = defs.get(&shl[3])
        && inst_op(widen) == Op::UConvert as u32
        && widen.len() == 4
    {
        return is_mod6_rem(widen[3], m, defs);
    }
    if op == OP_ISUB && inst.len() == 5 {
        let (x, six_q) = (inst[3], inst[4]);
        let Some(&qinst) = defs.get(&six_q) else {
            return false;
        };
        let q_id = if inst_op(qinst) == OP_IMUL && qinst.len() == 5 {
            if m.const_u32.get(&qinst[4]) == Some(&6) {
                Some(qinst[3])
            } else if m.const_u32.get(&qinst[3]) == Some(&6) {
                Some(qinst[4])
            } else {
                None
            }
        } else if inst_op(qinst) == OP_IADD && qinst.len() == 5 {
            let mut found = None;
            for (a, b) in [(qinst[3], qinst[4]), (qinst[4], qinst[3])] {
                if let Some(&ai) = defs.get(&a)
                    && let Some(&bi) = defs.get(&b)
                    && inst_op(ai) == OP_BITWISE_AND
                    && ai.len() == 5
                    && inst_op(bi) == OP_SHIFT_LEFT_LOGICAL
                    && bi.len() == 5
                    && m.const_u32.get(&bi[4]) == Some(&1)
                    && let Some(&si) = defs.get(&bi[3])
                    && inst_op(si) == OP_SHIFT_RIGHT_LOGICAL
                    && si.len() == 5
                    && m.const_u32.get(&si[4]) == Some(&2)
                    && (ai[3] == si[3] && m.const_u32.get(&ai[4]) == Some(&0xffff_fffc)
                        || ai[4] == si[3] && m.const_u32.get(&ai[3]) == Some(&0xffff_fffc))
                {
                    found = Some(bi[3]);
                }
            }
            found
        } else {
            None
        };
        if let Some(q) = q_id
            && let Some(&qshr) = defs.get(&q)
            && inst_op(qshr) == OP_SHIFT_RIGHT_LOGICAL
            && qshr.len() == 5
            && m.const_u32.get(&qshr[4]) == Some(&2)
            && let Some(&ext) = defs.get(&qshr[3])
            && inst_op(ext) == Op::CompositeExtract as u32
            && ext.len() == 5
            && ext[4] == 1
            && let Some(&umul) = defs.get(&ext[3])
            && inst_op(umul) == Op::UMulExtended as u32
            && umul.len() == 5
        {
            const MAGIC_DIV6: u32 = 2_863_311_531; // ceil(2^34 / 6)
            let (ma, mb) = (umul[3], umul[4]);
            return (m.const_u32.get(&ma) == Some(&MAGIC_DIV6) && is_same_bits(mb, x, defs))
                || (m.const_u32.get(&mb) == Some(&MAGIC_DIV6) && is_same_bits(ma, x, defs));
        }
    }
    false
}

fn is_same_bits(a: u32, b: u32, defs: &HashMap<u32, &[u32]>) -> bool {
    if a == b {
        return true;
    }
    if let Some(&ai) = defs.get(&a)
        && inst_op(ai) == OP_BITCAST
        && ai.len() == 4
        && ai[3] == b
    {
        return true;
    }
    if let Some(&bi) = defs.get(&b)
        && inst_op(bi) == OP_BITCAST
        && bi.len() == 4
        && bi[3] == a
    {
        return true;
    }
    false
}

pub(super) fn prune_dead_composite_init(m: &mut ModuleIr, root: u32) {
    let mut stack = vec![root];
    let mut removed = Vec::new();
    while let Some(cid) = stack.pop() {
        if m.removed_globals.contains(&cid) || !m.comp_elems.contains_key(&cid) {
            continue;
        }
        let mut refs = 0usize;
        for inst in &m.preamble {
            let op = inst_op(inst);
            if def_id(inst) == Some(cid)
                || (op == OP_VARIABLE
                    && inst.len() >= 3
                    && m.removed_globals.contains(&inst[2]))
                || (op == OP_CONSTANT_COMPOSITE
                    && inst.len() >= 3
                    && m.removed_globals.contains(&inst[2]))
                || op == Op::Constant as u32
            {
                continue;
            }
            if op == OP_CONSTANT_COMPOSITE && inst.len() >= 4 {
                if inst[3..].contains(&cid) {
                    refs += 1;
                }
            } else if op == OP_VARIABLE && inst.len() == 5 {
                if inst[4] == cid {
                    refs += 1;
                }
            } else if inst.len() >= 2 && inst[1..].contains(&cid) {
                refs += 1;
            }
        }
        for f in &m.funcs {
            for b in &f.blocks {
                for inst in &b.insts {
                    visit_operands(inst, inst_op(inst), |u| {
                        if u == cid {
                            refs += 1;
                        }
                    });
                }
            }
        }
        if refs == 0 {
            m.removed_globals.insert(cid);
            removed.push(cid);
            if let Some(elems) = m.comp_elems.get(&cid) {
                for &e in elems {
                    if m.comp_elems.contains_key(&e) {
                        stack.push(e);
                    }
                }
            }
        }
    }
    if !removed.is_empty() {
        m.preamble.retain(|inst| {
            !(inst_op(inst) == OP_CONSTANT_COMPOSITE
                && inst.len() >= 3
                && m.removed_globals.contains(&inst[2]))
        });
    }
}
