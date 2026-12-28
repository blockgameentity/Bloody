//! The rules of [`super::late_fold`] about values put together from parts and taken apart again: composites, the two
//! halves of a 64-bit address, words widened only to be compared.

use victory_spirv::ops::Op;

use super::guard_spv::{OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_SELECT};
use super::late_fold::{Def, Folder, Now, OP_IMUL, OP_SHL, OP_SHR, OP_UCONVERT};

const OP_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_UMUL_EXTENDED: u32 = Op::UMulExtended as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_OR: u32 = Op::BitwiseOr as u32;
pub(super) const GLSL_UNPACK_HALF: u32 = 62;

impl Folder {
    pub(super) fn extract(&mut self, d: &Def) -> Option<Now> {
        let (from, at) = (d.ops[0], d.ops[1]);
        let of = self.defs.get(&from)?.clone();
        match of.op {
            // A part that is the size of an element is the element when every part before it is one too.
            OP_CONSTRUCT => {
                let upto = of.ops.get(..=at as usize)?;
                upto.iter().all(|&p| self.ty(p) == d.ty).then(|| Now::Is(upto[at as usize]))
            }
            // The low half of a wide product the program also makes narrow.
            OP_UMUL_EXTENDED if at == 0 => {
                let (a, b) = (of.ops[0], of.ops[1]);
                self.products.contains(&(a.min(b), a.max(b))).then(|| Now::Made(OP_IMUL, vec![a, b]))
            }
            OP_EXT_INST if of.ops[..2] == [self.meta.glsl_id, GLSL_UNPACK_HALF] && self.once(from) => {
                let word = self.defs.get(&of.ops[2])?;
                let k = self.k32(*word.ops.get(1)?)?;
                let half = 0xffff_u32 << (16 * at);
                let (x, at) = match word.op {
                    OP_AND if k & half == half => (word.ops[0], at),
                    OP_SHR if k == 16 && at == 0 => (word.ops[0], 1),
                    _ => return None,
                };
                let both = self.make(OP_EXT_INST, of.ty, &[of.ops[0], GLSL_UNPACK_HALF, x]);
                Some(Now::Made(OP_COMPOSITE_EXTRACT, vec![both, at]))
            }
            _ => None,
        }
    }

    /// The two words a 64-bit value was put together from: `u64(lo) | u64(hi) << 32`.
    fn words(&self, id: u32) -> Option<(u32, u32)> {
        let or = self.def(id, OP_OR)?;
        let word = |id: u32| {
            let from = self.def(id, OP_UCONVERT)?.ops[0];
            (self.ty(from) == self.meta.u32_ty).then_some(from)
        };
        let high = |id: u32| {
            let s = self.def(id, OP_SHL)?;
            (self.k(s.ops[1]) == Some(32)).then(|| word(s.ops[0]))?
        };
        let (a, b) = (or.ops[0], or.ops[1]);
        word(a).zip(high(b)).or_else(|| word(b).zip(high(a)))
    }

    /// `u32(x)` or `u32(x >> 32)` of an `x` made of two words, also behind a select against a constant.
    pub(super) fn half_of_wide(&mut self, d: &Def) -> Option<Now> {
        let mut x = d.ops[0];
        let mut high = false;
        if let Some(s) = self.def(x, OP_SHR)
            && self.k(s.ops[1]) == Some(32)
        {
            (x, high) = (s.ops[0], true);
        }
        let pick = |(lo, hi): (u32, u32)| if high { hi } else { lo };
        if let Some(both) = self.words(x) {
            return Some(Now::Is(pick(both)));
        }
        let s = self.def(x, OP_SELECT)?;
        let (c, a, b) = (s.ops[0], s.ops[1], s.ops[2]);
        let part = pick(self.words(a)?);
        let other = *self.u64_of.get(&b)?;
        let other = self.u32(if high { (other >> 32) as u32 } else { other as u32 });
        Some(Now::Made(OP_SELECT, vec![c, part, other]))
    }

    /// A 64-bit compare of a widened word with a constant that fits a word.
    pub(super) fn narrow_compare(&mut self, d: &Def) -> Option<Now> {
        let word = |f: &Self, id: u32| f.def(id, OP_UCONVERT).map(|c| c.ops[0]).filter(|&x| f.ty(x) == f.meta.u32_ty);
        let small = |f: &Self, id: u32| f.u64_of.get(&id).and_then(|&v| u32::try_from(v).ok());
        let (a, b) = (d.ops[0], d.ops[1]);
        if let (Some(k), Some(x)) = (small(self, a), word(self, b)) {
            return Some(Now::Made(d.op, vec![self.u32(k), x]));
        }
        let (x, k) = (word(self, a)?, small(self, b)?);
        Some(Now::Made(d.op, vec![x, self.u32(k)]))
    }
}
