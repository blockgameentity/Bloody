//! Peephole rewrites (`Select`, `LogicalAnd`/`Or`, `BitwiseAnd`, and 64-bit
//! page-table shift folds) shared by [`super::alg`] (`probes_slim_alg.rs`).

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::super::guard_spv::encode;
use super::ir::ModInfo;

pub(super) struct PeepState {
    pub(super) sel_of: HashMap<u32, (u32, u32, u32)>,
    pub(super) and_of: HashMap<u32, (u32, u32, u32)>,
    pub(super) shr_u64_16_of: HashMap<u32, u32>,
    pub(super) shl_u32_2_of: HashMap<u32, u32>,
    pub(super) uconv_u32_of: HashMap<u32, u32>,
    pub(super) u64_mask_u32_not3: Option<u32>,
    pub(super) u32_14: Option<u32>,
}

impl PeepState {
    pub(super) fn new() -> Self {
        Self {
            sel_of: HashMap::new(),
            and_of: HashMap::new(),
            shr_u64_16_of: HashMap::new(),
            shl_u32_2_of: HashMap::new(),
            uconv_u32_of: HashMap::new(),
            u64_mask_u32_not3: None,
            u32_14: None,
        }
    }

    pub(super) fn record(&mut self, op: u32, inst: &[u32], info: &ModInfo) {
        match op {
            x if x == Op::Select as u32 && inst.len() == 6 => {
                self.sel_of.insert(inst[2], (inst[3], inst[4], inst[5]));
            }
            x if x == Op::BitwiseAnd as u32 && inst.len() == 5 => {
                self.and_of.insert(inst[2], (inst[1], inst[3], inst[4]));
            }
            x if x == Op::ShiftRightLogical as u32
                && inst.len() == 5
                && info.int_width.get(&inst[1]).copied() == Some((64, 0))
                && info.const_u32.get(&inst[4]) == Some(&16) =>
            {
                self.shr_u64_16_of.insert(inst[2], inst[3]);
            }
            x if x == Op::UConvert as u32
                && inst.len() == 4
                && info.int_width.get(&inst[1]).copied() == Some((32, 0)) =>
            {
                self.uconv_u32_of.insert(inst[2], inst[3]);
            }
            x if x == Op::ShiftLeftLogical as u32
                && inst.len() == 5
                && info.int_width.get(&inst[1]).copied() == Some((32, 0))
                && info.const_u32.get(&inst[4]) == Some(&2) =>
            {
                self.shl_u32_2_of.insert(inst[2], inst[3]);
            }
            _ => {}
        }
    }

    /// Attempts an in-place rewrite or replacement; returns `Some(true)` if `inst`
    /// was replaced with a constant/value in `subst`, `Some(false)` if `inst` was
    /// rewritten in place (possibly pushing a helper inst into `kept`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_rewrite(
        &mut self,
        inst: &mut Vec<u32>,
        kept: &mut Vec<Vec<u32>>,
        info: &mut ModInfo,
        not_of: &HashMap<u32, u32>,
        subst: &mut HashMap<u32, u32>,
        bound: &mut u32,
        extra_consts: &mut Vec<Vec<u32>>,
    ) -> Option<bool> {
        let op = inst[0] & 0xFFFF;
        // `Select(c, Select(c, a, b), d) -> Select(c, a, d)` and symmetric false arm.
        if op == Op::Select as u32 && inst.len() == 6 {
            let (ty, c, t, f) = (inst[1], inst[3], inst[4], inst[5]);
            if let Some(&(tc, ta, _)) = self.sel_of.get(&t)
                && tc == c
            {
                *inst = encode(Op::Select as u32, &[ty, inst[2], c, ta, f]);
                return Some(false);
            }
            if let Some(&(fc, _, fb)) = self.sel_of.get(&f)
                && fc == c
            {
                *inst = encode(Op::Select as u32, &[ty, inst[2], c, t, fb]);
                return Some(false);
            }
        }
        // `LogicalAnd(a, Not(a)) -> false`, `LogicalOr(a, Not(a)) -> true`.
        if (op == Op::LogicalAnd as u32 || op == Op::LogicalOr as u32) && inst.len() == 5 {
            let (a, b) = (inst[3], inst[4]);
            if (not_of.get(&a) == Some(&b) || not_of.get(&b) == Some(&a))
                && let Some(cv) =
                    info.get_or_add_bool_const(op == Op::LogicalOr as u32, bound, extra_consts)
            {
                subst.insert(inst[2], cv);
                return Some(true);
            }
        }
        // `BitwiseAnd(BitwiseAnd(x, c1), c2) -> BitwiseAnd(x, c1 & c2)`.
        if op == Op::BitwiseAnd as u32 && inst.len() == 5 {
            let (ty, res, a, b) = (inst[1], inst[2], inst[3], inst[4]);
            if let Some(&c2) = info.const_u32.get(&b)
                && let Some(&(aty, x, c1_id)) = self.and_of.get(&a)
                && aty == ty
                && let Some(&c1) = info.const_u32.get(&c1_id)
            {
                let c_merged = info.get_or_add_u32_const(ty, c1 & c2, bound, extra_consts);
                *inst = encode(Op::BitwiseAnd as u32, &[ty, res, x, c_merged]);
                return Some(false);
            }
        }
        // `UConvert(u64, ShiftLeft(UConvert(u32, ShiftRightLogical(u64, addr, 16)), 2))`
        // -> `BitwiseAnd(ShiftRightLogical(u64, addr, 14), 0xFFFF_FFFCu64)`
        if op == Op::UConvert as u32
            && inst.len() == 4
            && info.int_width.get(&inst[1]).copied() == Some((64, 0))
            && let Some(&u_pre) = self.shl_u32_2_of.get(&inst[3])
            && let Some(&s1) = self.uconv_u32_of.get(&u_pre)
            && let Some(&addr) = self.shr_u64_16_of.get(&s1)
            && info.u32_ty != 0
        {
            let u64_ty = inst[1];
            let res = inst[2];
            let c14 = *self.u32_14.get_or_insert_with(|| {
                info.get_or_add_u32_const(info.u32_ty, 14, bound, extra_consts)
            });
            let mask_id = *self.u64_mask_u32_not3.get_or_insert_with(|| {
                let id = *bound;
                *bound += 1;
                extra_consts.push(encode(Op::Constant as u32, &[u64_ty, id, 0xFFFF_FFFC, 0]));
                id
            });
            let sh = *bound;
            *bound += 1;
            kept.push(encode(Op::ShiftRightLogical as u32, &[u64_ty, sh, addr, c14]));
            *inst = encode(Op::BitwiseAnd as u32, &[u64_ty, res, sh, mask_id]);
            return Some(false);
        }
        None
    }
}
