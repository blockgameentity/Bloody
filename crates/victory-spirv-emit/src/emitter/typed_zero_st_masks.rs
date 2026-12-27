//! Mask emitter for [`super::typed_zero_st`]: builds `(v0=0, m0, v1=0, m1)` from `(cnt, cls)`.

use std::collections::BTreeMap;

use victory_spirv::ops::Op;

use super::guard_spv::{OP_CONSTANT, OP_SELECT, OP_ULT, encode};

const OP_TYPE_FUNCTION: u32 = Op::TypeFunction as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IEQUAL: u32 = Op::IEqual as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;

pub(super) struct ZeroBuild {
    pub bound: u32,
    pub u32_ty: u32,
    pub bool_ty: u32,
    pub void_ty: u32,
    pub u32_consts: BTreeMap<u32, u32>,
    pub fn_types: BTreeMap<Vec<u32>, u32>,
    pub new_globals: Vec<u32>,
    pub new_names: Vec<u32>,
    pub new_fns: Vec<u32>,
}

impl ZeroBuild {
    pub fn fresh(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.fresh();
        self.new_globals.extend(encode(OP_CONSTANT, &[self.u32_ty, id, val]));
        self.u32_consts.insert(val, id);
        id
    }

    pub fn fn_type(&mut self, param_tys: &[u32]) -> u32 {
        if let Some(&id) = self.fn_types.get(param_tys) {
            return id;
        }
        let id = self.fresh();
        let mut ops = Vec::with_capacity(2 + param_tys.len());
        ops.extend([id, self.void_ty]);
        ops.extend_from_slice(param_tys);
        self.new_globals.extend(encode(OP_TYPE_FUNCTION, &ops));
        self.fn_types.insert(param_tys.to_vec(), id);
        id
    }

    /// Emits exact `(v0=0, m0, v1=0, m1)` masks for `code` over channels `ks` into `self.new_fns`.
    pub fn emit_zero_masks(&mut self, code: u32, v4uint_ty: u32, ks: &[u32], out_id: u32) {
        let [c0, c1, c2, c3] = [0, 1, 2, 3].map(|v| self.const_u32(v));
        let (low, cnt, sh, cls) = (self.fresh(), self.fresh(), self.fresh(), self.fresh());
        let (u32_ty, bool_ty) = (self.u32_ty, self.bool_ty);
        self.new_fns.extend(encode(OP_BITWISE_AND, &[u32_ty, low, code, c3]));
        self.new_fns.extend(encode(OP_IADD, &[u32_ty, cnt, low, c1]));
        self.new_fns.extend(encode(OP_SHR, &[u32_ty, sh, code, c2]));
        self.new_fns.extend(encode(OP_BITWISE_AND, &[u32_ty, cls, sh, c3]));

        let max_c = ks.iter().copied().max().map_or(1, |m| (m + 1).min(4) as usize);
        let mut class_m0 = [c0; 4];
        for (cl, slot) in class_m0.iter_mut().enumerate() {
            let val_by_c: [u32; 4] = std::array::from_fn(|i| {
                ks.iter().filter(|&&k| (k as usize) <= i && k < 4).fold(0u32, |m, &k| m | channel_mask(cl, k as usize))
            });
            let mut cur = self.const_u32(val_by_c[max_c - 1]);
            for c in (1..max_c).rev() {
                let (cc, vc) = (self.const_u32(c as u32), self.const_u32(val_by_c[c - 1]));
                let (is_c, sel) = (self.fresh(), self.fresh());
                self.new_fns.extend(encode(OP_IEQUAL, &[bool_ty, is_c, cnt, cc]));
                self.new_fns.extend(encode(OP_SELECT, &[u32_ty, sel, is_c, vc, cur]));
                cur = sel;
            }
            *slot = cur;
        }
        let mut m0 = class_m0[3];
        for cl in (0..3).rev() {
            let ccl = self.const_u32(cl as u32);
            let (is_cl, sel) = (self.fresh(), self.fresh());
            self.new_fns.extend(encode(OP_IEQUAL, &[bool_ty, is_cl, cls, ccl]));
            self.new_fns.extend(encode(OP_SELECT, &[u32_ty, sel, is_cl, class_m0[cl], m0]));
            m0 = sel;
        }
        // Only class 1 (16-bit) places channels 2 (low 16) and 3 (high 16) in dword 1.
        let (has_k2, has_k3) = (ks.contains(&2), ks.contains(&3));
        let m1 = if !has_k2 && !has_k3 {
            c0
        } else {
            let is16 = self.fresh();
            self.new_fns.extend(encode(OP_IEQUAL, &[bool_ty, is16, cls, c1]));
            let mut acc = c0;
            for (present, k_id, mask) in [(has_k2, c2, 0x0000_FFFFu32), (has_k3, c3, 0xFFFF_0000u32)] {
                if !present {
                    continue;
                }
                let m = self.const_u32(mask);
                let (p, both, masked) = (self.fresh(), self.fresh(), self.fresh());
                self.new_fns.extend(encode(OP_ULT, &[bool_ty, p, k_id, cnt]));
                self.new_fns.extend(encode(OP_SELECT, &[u32_ty, both, p, m, c0]));
                self.new_fns.extend(encode(OP_SELECT, &[u32_ty, masked, is16, both, c0]));
                if acc == c0 {
                    acc = masked;
                } else {
                    let or_id = self.fresh();
                    self.new_fns.extend(encode(OP_BITWISE_OR, &[u32_ty, or_id, acc, masked]));
                    acc = or_id;
                }
            }
            acc
        };
        self.new_fns.extend(encode(OP_COMPOSITE_CONSTRUCT, &[v4uint_ty, out_id, c0, m0, c0, m1]));
    }
}

/// Dword-0 mask for class `cl` (0..=3) and channel `k` (0..=3), matching `typed_format_conv::FIELDS`.
pub(super) fn channel_mask(cl: usize, k: usize) -> u32 {
    match (cl, k) {
        (0, 0..=3) => 0xFFu32 << (8 * k),
        (1, 0) => 0x0000_FFFF,
        (1, 1) => 0xFFFF_0000,
        (2, 0..=2) => 0x3FFu32 << (10 * k),
        (2, 3) => 0xC000_0000,
        (3, 0) => 0x0000_07FF,
        (3, 1) => 0x003F_F800,
        (3, 2) => 0xFFC0_0000,
        _ => 0,
    }
}
