//! `VICTORY_SASS_SLIM=1` (default off; keyed in both shader caches): spellings the NVIDIA compiler makes long machine code of,
//! written another way.
//!
//! Each rule was picked by the driver's own statistics (`victory shader-stats`, RTX 4090, 2026-12-28), not by SPIR-V counts:
//!
//! | what | made of it before | now |
//! |---|---|---|
//! | `BitField{U,S}Extract(x, 0, n)`, `n` chosen at run time | offset and count packed into a word and taken apart again: 9 for the pair | `x << (32 - n) >> (32 - n)`: 4 |
//! | `max(x, c) - c` | a saturating subtraction in 64 bits: 7 | `max(max(x, 0) - c, 0)`: 2 or 3 |
//! | `x + y < x ? ~0 : x + y` | a saturating addition in 64 bits: 7 | `min(x, ~y) + y`: 3 |
//! | a field width chosen by a 2-bit format, and its divisor `2^n - 1` | a compare and three selects per constant and format | a byte of one constant; the divisor from the width |
//! | `a * b + c` whose product is exact | two instructions (`NoContraction` forbids joining them) | `Fma`: the same bits |
//!
//! Every rule gives the same bits for every input: a width is proved to be 1..=31, a table is compared entry for entry, and a
//! product counts as exact only for a factor of -1, 0 or 1, or a power of two times the reciprocal of a whole number. No
//! memory access, barrier or branch is touched and no value moves to another block, so nothing lives longer.
//!
//! Tried and left out (`b2c93c42`): value numbering at this point (+32 instructions, 16 bytes more spilled), and
//! `ConvertFToU` pushed into a select of constants (-104 instructions, but 128 -> 168 registers).

use std::collections::{BTreeMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMIN, OP_BITCAST, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_ISUB,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, OP_ULT, ops_of, to_words,
};
use super::late_fold::{Def, Folder, Now, OP_SHL, OP_SHR, rewrite};

const OP_SAR: u32 = Op::ShiftRightArithmetic as u32;
const OP_SBFE: u32 = Op::BitFieldSExtract as u32;
const OP_UBFE: u32 = Op::BitFieldUExtract as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_NOT: u32 = Op::Not as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IEQ: u32 = Op::IEqual as u32;
const OP_INE: u32 = Op::INotEqual as u32;
const OP_FADD: u32 = Op::FAdd as u32;
const OP_FSUB: u32 = Op::FSub as u32;
const OP_FMUL: u32 = Op::FMul as u32;
const OP_FDIV: u32 = Op::FDiv as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_S_TO_F: u32 = Op::ConvertSToF as u32;
const OP_U_TO_F: u32 = Op::ConvertUToF as u32;
const GLSL_FMA: u32 = 50;
const ONE: u32 = 0x3f80_0000;
/// How deep a tree of selects is followed.
const DEPTH: usize = 12;

/// Whether `VICTORY_SASS_SLIM` is enabled (default on; `=0` disables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SASS_SLIM").is_none_or(|v| v != "0")
}

/// Applies [`run`] in place when `VICTORY_SASS_SLIM=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// The rewritten module; `None` when no rule applied.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut rules = Rules::read(bytes)?;
    let mut out = rewrite(bytes, |f, id, d| rules.apply(f, id, d))?;
    if !rules.drop_nc.is_empty() {
        out = strip_nc(&out, &rules.drop_nc);
    }
    Some(super::guard_coalesce::pure_dce(&out).unwrap_or(out))
}

/// Drops `OpDecorate %id NoContraction` for dead single-use `FMul`s folded into `Fma` so `pure_dce` removes them.
fn strip_nc(bytes: &[u8], ids: &HashSet<u32>) -> Vec<u8> {
    let Some((w, insts)) = to_words(bytes) else { return bytes.to_vec() };
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == OP_DECORATE && o.len() >= 2 && o[1] == Decoration::NoContraction as u32 && ids.contains(&o[0]) {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    super::guard_spv::to_bytes(&out)
}

/// A field width as a function of a 2-bit selector.
struct Width {
    id: u32,
    selector: u32,
    of: [u32; 4],
}

struct Rules {
    f32_ty: u32,
    true_id: u32,
    /// Values with a decoration other than `NoContraction`: left alone.
    pinned: HashSet<u32>,
    /// Branch operands of another `OpSelect` (skip inner selects so `width` fires on the root).
    select_children: HashSet<u32>,
    /// Single-use `OpFMul` results folded into `Fma`, whose `NoContraction` should be dropped before `pure_dce`.
    drop_nc: HashSet<u32>,
    /// The widths seen so far, newest last.
    widths: Vec<Width>,
}

impl Rules {
    fn read(bytes: &[u8]) -> Option<Self> {
        let (w, insts) = to_words(bytes)?;
        let mut r = Self {
            f32_ty: 0,
            true_id: 0,
            pinned: HashSet::new(),
            select_children: HashSet::new(),
            drop_nc: HashSet::new(),
            widths: Vec::new(),
        };
        for &i in &insts {
            let o = ops_of(&w, i);
            match i.op {
                op if op == Op::TypeFloat as u32 && o.len() == 2 && o[1] == 32 => r.f32_ty = o[0],
                op if op == Op::ConstantTrue as u32 => r.true_id = o[1],
                OP_SELECT if o.len() >= 5 => {
                    r.select_children.insert(o[3]);
                    r.select_children.insert(o[4]);
                }
                OP_DECORATE if o[1] == Decoration::NoContraction as u32 => {}
                OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING => _ = r.pinned.insert(o[0]),
                _ => {}
            }
        }
        Some(r)
    }

    fn apply(&mut self, f: &mut Folder, id: u32, d: &Def) -> Option<Now> {
        if self.pinned.contains(&id) {
            return None;
        }
        match d.op {
            OP_UBFE | OP_SBFE => field(f, d),
            OP_ISUB => saturated_sub(f, d),
            OP_FADD => self.exact_product(f, d),
            OP_SELECT if d.ty == f.meta.u32_ty => saturated_add(f, d).or_else(|| self.width(f, id, d)),
            OP_SELECT if d.ty == self.f32_ty && d.ty != 0 => self.divisor(f, d),
            _ => None,
        }
    }

    /// A choice between more than two widths by one 2-bit selector: a byte of a constant.
    fn width(&mut self, f: &mut Folder, id: u32, d: &Def) -> Option<Now> {
        if self.select_children.contains(&id) {
            return None;
        }
        // Cheap look first: this runs for every select of the module.
        widths_of(f, d.ops[1])?;
        widths_of(f, d.ops[2])?;
        let (selectors, all) = self.table(f, d)?;
        let ([selector], &[a, b, c, e]) = (&selectors[..], &all[..]) else { return None };
        let of = [a, b, c, e];
        if of.iter().any(|v| !(1..32).contains(v)) || of.iter().collect::<HashSet<_>>().len() < 3 {
            return None;
        }
        self.widths.push(Width { id, selector: selector.0, of });
        let packed = f.u32(u32::from_le_bytes(of.map(|v| v as u8)));
        let (three, byte, u) = (f.u32(3), f.u32(255), f.meta.u32_ty);
        let by = f.make(OP_SHL, u, &[selector.0, three]);
        let low = f.make(OP_SHR, u, &[packed, by]);
        Some(Now::Made(OP_AND, vec![low, byte]))
    }

    /// `c ? 2^(n-1) - 1 : 2^n - 1` as a float, spelled as a tree of selects beside the one that makes the width `n`.
    fn divisor(&self, f: &mut Folder, d: &Def) -> Option<Now> {
        if self.widths.is_empty() {
            return None;
        }
        let (selectors, all) = self.table(f, d)?;
        let [s, t] = selectors[..] else { return None };
        if all.iter().collect::<HashSet<_>>().len() < 5 {
            return None;
        }
        let at = |width: usize, other: usize, first: bool| if first { all[width * t.1 + other] } else { all[other * t.1 + width] };
        let full = |n: u32| ((1u32 << n) - 1) as f32;
        let (n, whole) = self.widths.iter().rev().take(8).find_map(|w| {
            let first = w.selector == s.0;
            if !first && w.selector != t.0 {
                return None;
            }
            let other = if first { t } else { s };
            // For each value of the other selector, whether the divisor is of the whole width; `None`: of neither.
            let whole: Option<Vec<bool>> = (0..other.1)
                .map(|o| {
                    let is = |less: u32| (0..4).all(|k| at(k, o, first) == full(w.of[k] - less).to_bits());
                    if is(0) { Some(true) } else { is(1).then_some(false) }
                })
                .collect();
            // The select's own condition has to be what tells the two apart.
            let whole = whole?;
            let own = whole.iter().enumerate().all(|(o, &v)| self.eval(f, d.ops[0], &[(other.0, o as u32)], 0) == Some(v.into()));
            own.then_some((w.id, d.ops[0]))
        })?;
        let (one, two, u) = (f.u32(1), f.u32(2), f.meta.u32_ty);
        let start = f.make(OP_SELECT, u, &[whole, two, one]);
        let top = f.make(OP_SHL, u, &[start, n]);
        let top = f.make(OP_SHR, u, &[top, one]);
        let max = f.make(OP_ISUB, u, &[top, one]);
        Some(Now::Made(OP_U_TO_F, vec![max]))
    }

    /// `a * b + c` with a product no rounding touches is `Fma(a, b, c)`.
    fn exact_product(&mut self, f: &Folder, d: &Def) -> Option<Now> {
        if d.ty != self.f32_ty || d.ty == 0 || f.meta.glsl_id == 0 {
            return None;
        }
        for (p, c) in [(d.ops[0], d.ops[1]), (d.ops[1], d.ops[0])] {
            let Some(m) = f.def(p, OP_FMUL).filter(|m| f.once(p) && m.ops.len() == 2) else { continue };
            for (a, b) in [(m.ops[0], m.ops[1]), (m.ops[1], m.ops[0])] {
                if unit(f, a) || (power_of_two(f, b) && reciprocal(f, a, 0)) {
                    if !self.pinned.contains(&p) {
                        self.drop_nc.insert(p);
                    }
                    return Some(Now::Made(OP_EXT_INST, vec![f.meta.glsl_id, GLSL_FMA, a, b, c]));
                }
            }
        }
        None
    }

    /// The value of a tree of selects over constants for every value of the one or two small fields that decide it.
    #[allow(clippy::type_complexity)] fn table(&self, f: &Folder, d: &Def) -> Option<(Vec<(u32, usize)>, Vec<u32>)> {
        let mut found = BTreeMap::new();
        for &o in &d.ops {
            selectors(f, self.true_id, o, 0, &mut found)?;
        }
        let list: Vec<_> = found.into_iter().collect();
        let sizes = match list[..] {
            [a] => [a.1, 1],
            [a, b] => [a.1, b.1],
            _ => return None,
        };
        let mut all = Vec::with_capacity(sizes[0] * sizes[1]);
        for v in 0..sizes[0] * sizes[1] {
            let at = [v / sizes[1], v % sizes[1]];
            let env: Vec<_> = list.iter().zip(at).map(|(s, v)| (s.0, v as u32)).collect();
            let pick = self.eval(f, d.ops[0], &env, 0)?;
            all.push(self.eval(f, d.ops[if pick != 0 { 1 } else { 2 }], &env, 0)?);
        }
        Some((list, all))
    }

    fn eval(&self, f: &Folder, id: u32, env: &[(u32, u32)], depth: usize) -> Option<u32> {
        if let Some(v) = env.iter().find(|e| e.0 == id) {
            return Some(v.1);
        }
        if let Some(v) = bits(f, id) {
            return Some(v);
        }
        if id == self.true_id || id == f.meta.false_id {
            return Some((id == self.true_id).into());
        }
        if depth > DEPTH {
            return None;
        }
        let d = f.defs.get(&id)?;
        let of = |k: usize| self.eval(f, d.ops[k], env, depth + 1);
        Some(match d.op {
            OP_SELECT => of(if of(0)? != 0 { 1 } else { 2 })?,
            OP_IEQ => (of(0)? == of(1)?).into(),
            OP_INE => (of(0)? != of(1)?).into(),
            OP_LOGICAL_AND => of(0)? & of(1)?,
            OP_LOGICAL_OR => of(0)? | of(1)?,
            _ => return None,
        })
    }
}

/// The bits of a 32-bit scalar constant of any type.
fn bits(f: &Folder, id: u32) -> Option<u32> {
    f.def(id, Op::Constant as u32).filter(|d| d.ops.len() == 1).map(|d| d.ops[0]).or_else(|| f.k32(id))
}

/// The fields of 1 to 3 bits the tree `id` is decided by, with how many values each has; `None`: by something else too.
fn selectors(f: &Folder, yes: u32, id: u32, depth: usize, out: &mut BTreeMap<u32, usize>) -> Option<()> {
    if bits(f, id).is_some() || (id != 0 && (id == yes || id == f.meta.false_id)) {
        return Some(());
    }
    let d = f.defs.get(&id)?;
    let operands = match d.op {
        OP_UBFE if d.ty == f.meta.u32_ty => {
            let count = bits(f, d.ops[2]).filter(|c| (1..=3).contains(c))?;
            out.insert(id, 1 << count);
            return (out.len() <= 2).then_some(());
        }
        OP_SELECT | OP_IEQ | OP_INE | OP_LOGICAL_AND | OP_LOGICAL_OR if depth < DEPTH => &d.ops,
        _ => return None,
    };
    operands.iter().try_for_each(|&o| selectors(f, yes, o, depth + 1, out))
}

/// Whether every leaf of a tree of selects is a constant `ok` takes.
fn leaves(f: &Folder, id: u32, depth: usize, ok: &impl Fn(u32) -> bool) -> bool {
    match (bits(f, id), f.def(id, OP_SELECT)) {
        (Some(v), _) => ok(v),
        (_, Some(d)) if depth < DEPTH => d.ops[1..].iter().all(|&o| leaves(f, o, depth + 1, ok)),
        _ => false,
    }
}

fn widths_of(f: &Folder, id: u32) -> Option<()> {
    leaves(f, id, 0, &|v| (1..32).contains(&v)).then_some(())
}

/// A field from bit 0 whose width is 1..=31, whatever is chosen: shifted to the top of the word and back.
fn field(f: &mut Folder, d: &Def) -> Option<Now> {
    let word = d.ty == f.meta.u32_ty || d.ty == f.meta.i32_ty;
    let (x, count) = (d.ops[0], d.ops[2]);
    if !word || d.ty == 0 || f.k32(d.ops[1]) != Some(0) || bits(f, count).is_some() || f.ty(count) != f.meta.u32_ty {
        return None;
    }
    // A width made a byte of a constant by [`Rules::width`] is known by its bytes.
    let table = |f: &Folder| {
        let low = f.def(count, OP_AND).filter(|a| f.k32(a.ops[1]) == Some(255))?;
        let packed = f.k32(f.def(low.ops[0], OP_SHR)?.ops[0])?;
        let by = f.def(f.def(low.ops[0], OP_SHR)?.ops[1], OP_SHL).filter(|s| f.k32(s.ops[1]) == Some(3))?;
        let selector = f.def(by.ops[0], OP_UBFE).filter(|s| matches!(f.k32(s.ops[2]), Some(1 | 2)))?;
        (selector.ty == f.meta.u32_ty && packed.to_le_bytes().iter().all(|b| (1..32).contains(b))).then_some(())
    };
    widths_of(f, count).or_else(|| table(f))?;
    // Both signs of one word share the first shift.
    let x = f.def(x, OP_BITCAST).map(|b| b.ops[0]).filter(|&b| [f.meta.u32_ty, f.meta.i32_ty].contains(&f.ty(b))).unwrap_or(x);
    let ty = f.ty(x);
    if ty == 0 || (ty != f.meta.u32_ty && ty != f.meta.i32_ty) {
        return None;
    }
    let (all, u) = (f.u32(32), f.meta.u32_ty);
    let by = f.make(OP_ISUB, u, &[all, count]);
    let top = f.make(OP_SHL, ty, &[x, by]);
    Some(Now::Made(if d.op == OP_SBFE { OP_SAR } else { OP_SHR }, vec![top, by]))
}

/// `SMax(x, c) - c` for a positive `c`.
fn saturated_sub(f: &mut Folder, d: &Def) -> Option<Now> {
    let (u, glsl) = (f.meta.u32_ty, f.meta.glsl_id);
    let c = f.k32(d.ops[1]).filter(|c| (1..1 << 31).contains(c))?;
    let m = f.def(d.ops[0], OP_EXT_INST).filter(|m| m.ops[0] == glsl && m.ops[1] == GLSL_SMAX && m.ty == u)?;
    let x = match (f.k32(m.ops[2]), f.k32(m.ops[3])) {
        (None, Some(k)) if k == c => m.ops[2],
        (Some(k), None) if k == c => m.ops[3],
        _ => return None,
    };
    if d.ty != u {
        return None;
    }
    // Without the inner maximum `x - c` could wrap for a negative `x`.
    let zero = f.u32(0);
    let at_least = f.make(OP_EXT_INST, u, &[glsl, GLSL_SMAX, x, zero]);
    let less = f.make(OP_ISUB, u, &[at_least, d.ops[1]]);
    Some(Now::Made(OP_EXT_INST, vec![glsl, GLSL_SMAX, less, zero]))
}

/// `x + y < x ? ~0 : x + y`.
fn saturated_add(f: &mut Folder, d: &Def) -> Option<Now> {
    let (u, glsl) = (f.meta.u32_ty, f.meta.glsl_id);
    if f.k32(d.ops[1]) != Some(u32::MAX) || glsl == 0 {
        return None;
    }
    let sum = f.def(d.ops[2], OP_IADD).filter(|s| s.ty == u)?;
    let wraps = f.def(d.ops[0], OP_ULT).filter(|c| c.ops[0] == d.ops[2])?;
    let x = wraps.ops[1];
    let y = match sum.ops[..] {
        [a, b] if a == x => b,
        [a, b] if b == x => a,
        _ => return None,
    };
    let typed = |id: u32| f.ty(id) == u;
    if !typed(x) || !typed(y) {
        return None;
    }
    let room = f.make(OP_NOT, u, &[y]);
    let low = f.make(OP_EXT_INST, u, &[glsl, GLSL_UMIN, x, room]);
    Some(Now::Made(OP_IADD, vec![low, y]))
}

/// A value of -1, 0 or 1: one of these constants, or the difference of two that are 0 or 1.
fn unit(f: &Folder, id: u32) -> bool {
    let bit = |id| leaves(f, id, 0, &|v| v == 0 || v == ONE);
    match f.def(id, OP_FSUB) {
        Some(d) => bit(d.ops[0]) && bit(d.ops[1]),
        None => leaves(f, id, 0, &|v| v & 0x7fff_ffff == 0 || v & 0x7fff_ffff == ONE),
    }
}

/// A constant `+-2^k` that takes the reciprocal of a 32-bit whole number nowhere near the ends of the exponent range.
fn power_of_two(f: &Folder, id: u32) -> bool {
    bits(f, id).is_some_and(|v| v & 0x7f_ffff == 0 && (90..150).contains(&(v >> 23 & 255)))
}

/// `1 / float(n)` for a 32-bit integer `n`, through phis that hold only such values or 0.
fn reciprocal(f: &Folder, id: u32, depth: usize) -> bool {
    let whole = |d: &Def| {
        let from = f.ty(d.ops[0]);
        matches!(d.op, OP_S_TO_F | OP_U_TO_F) && from != 0 && (from == f.meta.u32_ty || from == f.meta.i32_ty)
    };
    if let Some(d) = f.def(id, OP_FDIV) {
        return bits(f, d.ops[0]) == Some(ONE) && f.defs.get(&d.ops[1]).is_some_and(whole);
    }
    depth < 3
        && f.def(id, OP_PHI).is_some_and(|d| d.ops.iter().step_by(2).all(|&v| bits(f, v) == Some(0) || reciprocal(f, v, depth + 1)))
}

#[cfg(test)]
#[path = "tests_sass_slim.rs"]
mod tests;
