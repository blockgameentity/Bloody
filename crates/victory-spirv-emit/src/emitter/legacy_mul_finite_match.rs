//! Pattern matching and floored-reader proofs for [`super::legacy_mul_finite`].

use std::collections::HashMap;

use victory_spirv::ops::Op;

use super::super::finite_flow::Domain;
use super::super::guard_spv::{
    Inst, OP_EXT_INST, OP_FNEGATE, OP_FORD_LT, OP_LOGICAL_OR, OP_SELECT, ops_of,
};

const OP_PHI: u32 = Op::Phi as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;

const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FMA: u32 = 50;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;

pub(super) struct LegacyProduct {
    pub(super) prod_id: u32,
    pub(super) prod_is_fmul: bool,
    pub(super) factors: [u32; 2],
    pub(super) zero: u32,
    pub(super) tests: Vec<(u32, u32)>,
}

pub(super) struct Ctx<'a> {
    pub(super) w: &'a [u32],
    pub(super) insts: &'a [Inst],
    pub(super) f32_ty: u32,
    pub(super) bool_ty: u32,
    pub(super) glsl_id: u32,
    pub(super) const_f32: &'a HashMap<u32, u32>,
    pub(super) def: &'a HashMap<u32, usize>,
    pub(super) users: &'a HashMap<u32, Vec<usize>>,
}

impl Ctx<'_> {
    fn of(&self, id: u32) -> Option<(Inst, &[u32])> {
        let i = self.insts[*self.def.get(&id)?];
        Some((i, ops_of(self.w, i)))
    }

    fn glsl(&self, i: Inst, o: &[u32], which: u32) -> bool {
        i.op == OP_EXT_INST && o.len() > 4 && o[2] == self.glsl_id && o[3] == which
    }

    fn factors(&self, i: Inst, o: &[u32]) -> Option<([u32; 2], bool)> {
        if i.op == OP_FMUL && o.len() == 4 {
            return Some(([o[2], o[3]], true));
        }
        (self.glsl(i, o, GLSL_FMA) && o.len() == 7 && self.const_f32.get(&o[6]) == Some(&0))
            .then(|| ([o[4], o[5]], false))
    }

    pub(super) fn match_product(&self, i: Inst, o: &[u32]) -> Option<LegacyProduct> {
        if i.op != OP_SELECT || o[0] != self.f32_ty || self.const_f32.get(&o[3]) != Some(&0) {
            return None;
        }
        let (j, m) = self.of(o[4])?;
        let (factors, prod_is_fmul) = self.factors(j, m)?;
        let mut tests = Vec::new();
        self.zero_tests(o[2], &mut tests)?;
        let sides = factors.map(|x| self.magnitude(x));
        tests.iter().all(|t| sides.contains(&t.0)).then_some(LegacyProduct {
            prod_id: o[4],
            prod_is_fmul,
            factors,
            zero: o[3],
            tests,
        })
    }

    pub(super) fn magnitude(&self, mut x: u32) -> u32 {
        while let Some((i, o)) = self.of(x) {
            x = if i.op == OP_FNEGATE && o.len() == 3 {
                o[2]
            } else if self.glsl(i, o, GLSL_FABS) && o.len() == 5 {
                o[4]
            } else {
                break;
            };
        }
        x
    }

    fn zero_tests(&self, cond: u32, out: &mut Vec<(u32, u32)>) -> Option<()> {
        let (i, o) = self.of(cond)?;
        match i.op {
            OP_LOGICAL_OR if o.len() == 4 => {
                self.zero_tests(o[2], out)?;
                self.zero_tests(o[3], out)
            }
            OP_FORD_LT if o.len() == 4 && self.const_f32.get(&o[3]) == Some(&f32::MIN_POSITIVE.to_bits()) => {
                let (j, p) = self.of(o[2])?;
                self.glsl(j, p, GLSL_FABS).then(|| out.push((self.magnitude(o[2]), cond)))
            }
            OP_FORD_EQ if o.len() == 4 && self.const_f32.get(&o[3]).is_some_and(|&b| (b & 0x7fff_ffff) == 0) => {
                out.push((self.magnitude(o[2]), cond));
                Some(())
            }
            _ => None,
        }
    }

    pub(super) fn zero_test_arg(&self, i: Inst, o: &[u32], fabs_src: &HashMap<u32, u32>) -> Option<u32> {
        if i.op == OP_FORD_LT && self.const_f32.get(&o[3]) == Some(&f32::MIN_POSITIVE.to_bits()) {
            return fabs_src.get(&o[2]).copied();
        }
        if i.op == OP_FORD_EQ && self.const_f32.get(&o[3]).is_some_and(|&b| (b & 0x7fff_ffff) == 0) {
            return Some(o[2]);
        }
        None
    }

    /// If `x = OpSelect(c, a, b)` where one arm is `±0.0` and the other is never zero/denormal,
    /// returns `Some((c, negate))` such that `zero_test(x) == (if negate { !c } else { c })`.
    pub(super) fn select_zero_test(
        &self,
        x: u32,
        domain: &impl Fn(u32) -> Domain,
        is_zero: impl Fn(u32) -> bool,
    ) -> Option<(u32, bool)> {
        let (i, o) = self.of(x)?;
        if i.op != OP_SELECT || o.len() != 5 || o[0] != self.f32_ty {
            return None;
        }
        if self.of(o[2]).is_some_and(|(_, co)| co.first() != Some(&self.bool_ty)) {
            return None;
        }
        if is_zero(o[3]) && !domain(o[4]).may_zero_or_denorm {
            Some((o[2], false))
        } else if is_zero(o[4]) && !domain(o[3]).may_zero_or_denorm {
            Some((o[2], true))
        } else {
            None
        }
    }

    pub(super) fn floored(
        &self,
        x: u32,
        products: &HashMap<u32, LegacyProduct>,
        domain: &impl Fn(u32) -> Domain,
        known: &mut HashMap<u32, bool>,
    ) -> bool {
        if let Some(&k) = known.get(&x) {
            return k;
        }
        known.insert(x, false);
        let users = self.users.get(&x).map_or(&[][..], Vec::as_slice);
        let mut read = false;
        let all = users.iter().all(|&u| {
            let (i, o) = (self.insts[u], ops_of(self.w, self.insts[u]));
            let floor = |k: u32| self.const_f32.get(&k).is_some_and(|&b| b < f32::INFINITY.to_bits());
            let pos_floor = |k: u32| {
                self.const_f32
                    .get(&k)
                    .is_some_and(|&b| b >= f32::MIN_POSITIVE.to_bits() && b < f32::INFINITY.to_bits())
            };
            let nonneg_posz = |d: Domain| d.has_non_nan() && d.lo >= 0.0 && !d.may_neg_zero;
            if self.glsl(i, o, GLSL_FABS) {
                return self.only_tests(o[1], products, domain, known);
            }
            if i.op == OP_FORD_EQ
                && o.len() == 4
                && o[2] == x
                && self.const_f32.get(&o[3]).is_some_and(|&b| (b & 0x7fff_ffff) == 0)
            {
                return self.only_tests(o[1], products, domain, known);
            }
            read = true;
            match i.op {
                OP_FORD_LT => floor(o[2]) && o[3] == x,
                OP_FORD_GT => floor(o[3]) && o[2] == x,
                OP_FORD_GTE => pos_floor(o[3]) && o[2] == x,
                OP_FORD_LTE => pos_floor(o[2]) && o[3] == x,
                OP_SELECT => o[2] != x && (o[3] == x || o[4] == x) && self.floored(o[1], products, domain, known),
                OP_PHI => o[0] == self.f32_ty && self.floored(o[1], products, domain, known),
                _ if self.glsl(i, o, GLSL_NMAX) => {
                    let other = if o[4] == x { o[5] } else { o[4] };
                    let dy = domain(other);
                    if other != x && (floor(other) || (!dy.may_nan && nonneg_posz(dy))) {
                        true
                    } else if other == x || (dy.may_nan && (!dy.has_non_nan() || nonneg_posz(dy))) {
                        self.floored(o[1], products, domain, known)
                    } else {
                        false
                    }
                }
                _ if self.glsl(i, o, GLSL_NCLAMP) => {
                    o[4] == x
                        && o[5] != x
                        && o[6] != x
                        && (floor(o[5]) || (!domain(o[5]).may_nan && nonneg_posz(domain(o[5]))))
                }
                _ if self.factors(i, o).is_some() => self.product_of(o[1], products, domain, known),
                _ => false,
            }
        });
        known.insert(x, all && read);
        all && read
    }

    fn product_of(
        &self,
        m: u32,
        products: &HashMap<u32, LegacyProduct>,
        domain: &impl Fn(u32) -> Domain,
        known: &mut HashMap<u32, bool>,
    ) -> bool {
        let selects = |u: &usize| {
            let o = ops_of(self.w, self.insts[*u]);
            self.insts[*u].op == OP_SELECT && o[4] == m && products.contains_key(&o[1])
        };
        match self.users.get(&m) {
            Some(users) if users.iter().all(selects) => {
                users.iter().all(|&u| self.floored(ops_of(self.w, self.insts[u])[1], products, domain, known))
            }
            _ => self.of(m).is_some_and(|(i, _)| i.op == OP_EXT_INST) && self.floored(m, products, domain, known),
        }
    }

    fn only_tests(
        &self,
        id: u32,
        products: &HashMap<u32, LegacyProduct>,
        domain: &impl Fn(u32) -> Domain,
        known: &mut HashMap<u32, bool>,
    ) -> bool {
        self.users.get(&id).is_some_and(|users| {
            users.iter().all(|&u| {
                let (i, o) = (self.insts[u], ops_of(self.w, self.insts[u]));
                match i.op {
                    OP_SELECT => o[2] == id && products.contains_key(&o[1]) && self.floored(o[1], products, domain, known),
                    OP_LOGICAL_OR => self.only_tests(o[1], products, domain, known),
                    OP_FORD_LT => {
                        o[2] == id
                            && self.zero_tests(o[1], &mut Vec::new()).is_some()
                            && self.only_tests(o[1], products, domain, known)
                    }
                    _ => false,
                }
            })
        })
    }
}
