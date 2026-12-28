//! `VICTORY_GUARD_ROW_SHARE=1` (default off; keyed): one guarded address for the rows of a record.
//!
//! A bindless descriptor is two 16-byte rows, and [`super::zero_redirect`] gives each load its own `ok ? address : zeros`,
//! although both rows stand behind one check. The second row pays for everything again:
//!
//! ```text
//! a0 = base + u64(off & ~3);        p0 = ok ? a0 : zeros;   load p0
//! a1 = base + u64((off + 16) & ~3); p1 = ok ? a1 : zeros;   load p1      ->      p1 = p0 + 16;   load p1
//! ```
//!
//! NVIDIA's compiler cannot do it: it does not know that `off + 16` never passes 2^32, nor that the bytes 16 past the zeros
//! are zeros too. Both are proved here, and a constant past one base fits the load's own immediate offset.
//!
//! [`run`] walks `main` in dominator order:
//! - an alignment mask `x & ~3` of a value whose low two bits are known to be 0 goes;
//! - `base + u64(x + k)` becomes `earlier + (k - k0)` of a dominating `earlier = base + u64(x + k0)`. That needs `x + k` below
//!   2^32: by the low zero bits of `x` (`k` fits in them), by its range ([`Ranges`]), or, when nothing but
//!   `ok ? .. : zeros` uses the address, by an `ok` that holds `x < limit` with a `limit` low enough;
//! - `ok ? base + k : zeros` becomes `(ok ? base : zeros) + k`, and the select in brackets is shared by all it dominates.
//!
//! **Exact.** An admitted access has the same address. A refused one reads `k` bytes further into the zeros, so the last is
//! done only where every use of the address is a plain load that ends inside them ([`Pass::end`]). No check is widened and
//! no load moves.
//!
//! What stays live is one 64-bit address in place of the base, offset and condition the later row needed. Runs last, on the
//! final conditions. Counts only: no GPU time measured.

use std::collections::{HashMap, HashSet};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, Inst, ModMeta, OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT, OP_EXT_INST, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOGICAL_AND,
    GLSL_SMAX, GLSL_UMAX, OP_SELECT, OP_TYPE_INT, OP_ULT, build_cfg, def_id, encode, find_functions, lca, ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};
use super::known_range::Ranges;

const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_OR: u32 = Op::BitwiseOr as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_TO_PTR: u32 = Op::ConvertUToPtr as u32;

/// Definitions followed from one value.
const DEPTH: u32 = 24;

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_GUARD_ROW_SHARE").is_none_or(|v| v != "0")
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// `main` with its guarded addresses shared, dead values swept; `None` when nothing was shared or the module has no zeros.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let header = super::zero_redirect::Main::read(bytes)?.header_id();
    let (w, insts) = to_words(bytes)?;
    let entry = insts.iter().find(|i| i.op == OP_ENTRY_POINT).map(|&i| ops_of(&w, i)[1])?;
    let (fs, fe) = find_functions(&insts).into_iter().find(|&(fs, _)| ops_of(&w, insts[fs])[1] == entry)?;
    let cfg = build_cfg(&w, &insts, fs, fe)?;
    let meta = scan_meta(&w, &insts);
    let range_meta = scan_meta(&w, &insts);
    let mut pass = Pass::new((&w, &insts, &cfg), (meta, Ranges::new(&w, &insts, &range_meta)), (fs, fe), header)?;
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        (cfg.blocks[b].1 + 1..cfg.blocks[b].2).for_each(|at| pass.visit(b, at));
        stack.extend(&cfg.children[b]);
    }
    let out = pass.write()?;
    Some(super::guard_coalesce::pure_dce(&out).unwrap_or(out))
}

/// What an address is before its constant: a `u64`, or `base + u64(x)`, `x` with or without its low two bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Sum {
    base: u32,
    x: u32,
    masked: bool,
}

/// An address the later ones may start from.
#[derive(Clone, Copy)]
struct Anchor {
    block: usize,
    id: u32,
    k: u32,
}

struct Pass<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    cfg: &'a FnCfg,
    meta: ModMeta,
    ranges: Ranges<'a>,
    /// The words of every value, as rewritten so far.
    defs: HashMap<u32, Vec<u32>>,
    /// Instructions of `main` that use a value, before any rewrite. Ids keep their uses: only definitions change.
    uses: HashMap<u32, Vec<usize>>,
    /// Bytes of the scalar and vector types a load may have.
    sizes: HashMap<u32, u64>,
    wide: HashMap<u32, u64>,
    header: u32,
    /// Ids of the zeros' address: made in the entry block, before any use.
    zeros: HashSet<u32>,
    sums: HashMap<Sum, Vec<Anchor>>,
    /// `(ok, base, zeros)`.
    selects: HashMap<(u32, u32, u32), Vec<Anchor>>,
    /// Rewritten instructions, by index.
    out: HashMap<usize, Vec<u32>>,
    bound: u32,
    consts: Vec<Vec<u32>>,
}

impl<'a> Pass<'a> {
    fn new(
        (w, insts, cfg): (&'a [u32], &'a [Inst], &'a FnCfg),
        (meta, ranges): (ModMeta, Ranges<'a>),
        (fs, fe): (usize, usize),
        header: u32,
    ) -> Option<Pass<'a>> {
        let (mut defs, mut uses): (HashMap<_, _>, HashMap<u32, Vec<usize>>) = Default::default();
        let (mut sizes, mut wide) = (HashMap::new(), HashMap::new());
        for &i in &insts[..meta.first_fn_inst] {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_INT | OP_TYPE_FLOAT => drop(sizes.insert(o[0], u64::from(o[1] / 8))),
                OP_TYPE_VECTOR => drop(sizes.get(&o[1]).map(|s| s * u64::from(o[2])).map(|s| sizes.insert(o[0], s))),
                OP_CONSTANT if o[0] == meta.u64_ty && o.len() == 4 => {
                    wide.insert(o[1], u64::from(o[2]) | u64::from(o[3]) << 32);
                }
                _ => {}
            }
        }
        for (at, &i) in insts.iter().enumerate().take(fe).skip(fs + 1) {
            defs.extend(def_id(w, i).map(|id| (id, w[i.at..i.at + i.len].to_vec())));
            let mut ops = ops_of(w, i).to_vec();
            rewrite_values(i.op, &mut ops, |id| {
                uses.entry(id).or_default().push(at);
                id
            })
            .then_some(())?;
        }
        Some(Pass {
            w,
            insts,
            cfg,
            ranges,
            defs,
            uses,
            sizes,
            wide,
            header,
            bound: w[3],
            meta,
            zeros: HashSet::new(),
            sums: HashMap::new(),
            selects: HashMap::new(),
            out: HashMap::new(),
            consts: Vec::new(),
        })
    }

    /// Opcode and operands of a value's definition in `main`.
    fn def(&self, id: u32) -> Option<(u32, &[u32])> {
        self.defs.get(&id).map(|d| (d[0] & 0xffff, &d[1..]))
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    fn is_word(&self, ty: u32) -> bool {
        ty == self.meta.u32_ty || ty == self.meta.i32_ty
    }

    fn visit(&mut self, block: usize, at: usize) {
        let i = self.insts[at];
        let o = ops_of(self.w, i);
        if !matches!(i.op, OP_AND | OP_IADD | OP_SELECT) || self.meta.decorated.contains(&o[1]) {
            return;
        }
        match (i.op, o) {
            (OP_AND, &[ty, id, a, b]) if self.is_word(ty) => {
                if let Some(x) = self.aligned(a, b).filter(|&x| self.zero_bits(x, 0) >= 2) {
                    let Some(from) = self.def(x).map(|d| d.1[0]) else { return };
                    self.set(at, id, encode(if from == ty { OP_COPY_OBJECT } else { OP_BITCAST }, &[ty, id, x]));
                }
            }
            (OP_IADD, &[ty, id, a, b]) if ty == self.meta.u64_ty => {
                if a == self.header && self.wide.get(&b) == Some(&(ZEROS_AT as u64)) {
                    self.zeros.insert(id);
                } else {
                    self.address(block, at, id, a, b);
                }
            }
            (OP_SELECT, &[ty, id, ok, addr, zeros]) if ty == self.meta.u64_ty && self.zeros.contains(&zeros) => {
                self.select(block, at, id, (ok, addr, zeros));
            }
            _ => {}
        }
    }

    /// `base + u64(x + k)` from a dominating one with the same base and `x`.
    fn address(&mut self, block: usize, at: usize, id: u32, a: u32, b: u32) {
        let Some((sum, k, sure)) = self.sum(id, a, b).or_else(|| self.sum(id, b, a)) else { return };
        let seen = self.sums.get(&sum).and_then(|v| v.iter().find(|p| lca(self.cfg, p.block, block) == p.block));
        match seen.copied() {
            Some(p) => {
                let by = u64::from(k).wrapping_sub(u64::from(p.k));
                self.set_past(at, id, p.id, by);
            }
            // An address right only behind its check is no start for others.
            None if sure => self.sums.entry(sum).or_default().push(Anchor { block, id, k }),
            None => {}
        }
    }

    /// `base + of` as a [`Sum`], its constant, and whether that holds whatever the guard says.
    fn sum(&mut self, id: u32, base: u32, of: u32) -> Option<(Sum, u32, bool)> {
        let (OP_UCONVERT, &[_, _, low]) = self.def(of)? else { return None };
        let mut x = self.through(low);
        // A constant offset has no `x` to share.
        self.is_word(self.def(x)?.1[0]).then_some(())?;
        let mut masked = false;
        if let (OP_AND, &[_, _, a, b]) = self.def(x)?
            && let Some(inner) = self.aligned(a, b)
        {
            (x, masked) = (self.through(inner), true);
        }
        let (mut k, mut sure) = (0, true);
        if let Some((op @ (OP_IADD | OP_OR), &[_, _, a, b])) = self.def(x) {
            let split = self.constant(b).map(|k| (a, k)).or_else(|| self.constant(a).map(|k| (b, k)));
            if let Some((rest, by)) = split.filter(|s| !masked || s.1 % 4 == 0) {
                let rest = self.through(rest);
                let bits = self.zero_bits(rest, 0);
                let fits = bits >= 32 || u64::from(by) < 1 << bits;
                let short = |most: u32| most.checked_add(by).is_some();
                if fits || op == OP_IADD && short(self.ranges.of(rest, 0).1) {
                    (x, k) = (rest, by);
                } else if op == OP_IADD && self.checked(id, rest).is_some_and(short) {
                    (x, k, sure) = (rest, by, false);
                }
            }
        }
        masked &= self.zero_bits(x, 0) < 2;
        Some((Sum { base, x, masked }, k, sure))
    }

    /// The most `x` can be where the address `id` matters: every use is `ok ? id : zeros` with `x < limit` in `ok`.
    fn checked(&self, id: u32, x: u32) -> Option<u32> {
        let mut most = 0;
        for &at in self.uses.get(&id)? {
            let o = ops_of(self.w, self.insts[at]);
            let (OP_SELECT, &[_, _, ok, addr, zeros]) = (self.insts[at].op, o) else { return None };
            (addr == id && self.zeros.contains(&zeros)).then_some(())?;
            most = most.max(self.below(ok, x, 0)?);
        }
        Some(most)
    }

    /// The most `x` can be when `ok` is true, if `ok` limits it.
    fn below(&self, ok: u32, x: u32, depth: u32) -> Option<u32> {
        match self.def(ok)? {
            (OP_LOGICAL_AND, &[_, _, a, b]) if depth < 4 => {
                self.below(a, x, depth + 1).or_else(|| self.below(b, x, depth + 1))
            }
            (OP_ULT, &[_, _, a, limit]) if self.through(a) == x => self.most(limit)?.checked_sub(1),
            _ => None,
        }
    }

    /// The most `max(v, c) - c` can be, and a constant.
    fn most(&self, limit: u32) -> Option<u32> {
        if let Some(v) = self.constant(limit) {
            return Some(v);
        }
        let (OP_ISUB, &[_, _, cut, c]) = self.def(limit)? else { return None };
        let (OP_EXT_INST, &[_, _, set, which, a, b]) = self.def(cut)? else { return None };
        let less = self.constant(c)?;
        (set == self.meta.glsl_id && [a, b].iter().any(|&v| self.constant(v) == Some(less))).then_some(())?;
        match which {
            GLSL_UMAX => Some(u32::MAX - less),
            // At least `c`, so not negative.
            GLSL_SMAX => (i32::MAX as u32).checked_sub(less),
            _ => None,
        }
    }

    /// `ok ? base + k : zeros` as `(ok ? base : zeros) + k`, the select shared.
    fn select(&mut self, block: usize, at: usize, id: u32, (ok, addr, zeros): (u32, u32, u32)) {
        let (mut base, mut k) = (addr, 0u64);
        for _ in 0..DEPTH {
            let Some((OP_IADD, &[_, _, a, b])) = self.def(base) else { break };
            let Some((rest, &by)) = self.wide.get(&b).map(|v| (a, v)).or_else(|| self.wide.get(&a).map(|v| (b, v))) else {
                break;
            };
            // Backwards the zeros end at once: such an address is a base of its own.
            let Some(sum) = k.checked_add(by).filter(|&s| s < ZEROS_BYTES as u64) else { break };
            (base, k) = (rest, sum);
        }
        let key = (ok, base, zeros);
        let seen = self.selects.get(&key).and_then(|v| v.iter().find(|p| lca(self.cfg, p.block, block) == p.block)).copied();
        if seen.is_none() && k == 0 {
            return self.selects.entry(key).or_default().push(Anchor { block, id, k: 0 });
        }
        match seen {
            _ if self.end(id, k, 0).is_none() => return,
            Some(p) => return self.set_past(at, id, p.id, k),
            None => {}
        }
        let first = self.bound;
        self.bound += 1;
        let words = encode(OP_SELECT, &[self.meta.u64_ty, first, ok, base, zeros]);
        self.defs.insert(first, words.clone());
        self.selects.entry(key).or_default().push(Anchor { block, id: first, k: 0 });
        self.set_past(at, id, first, k);
        self.out.entry(at).and_modify(|out| *out = [words, std::mem::take(out)].concat());
    }

    /// Where the furthest load through the address `id` ends, `id` being `k` past the zeros' start; `None` when
    /// something else than loads uses it or one leaves the zeros.
    fn end(&self, id: u32, k: u64, depth: u32) -> Option<u64> {
        (depth < DEPTH && k < ZEROS_BYTES as u64).then_some(())?;
        let mut end = k;
        for &at in self.uses.get(&id).into_iter().flatten() {
            let (op, o) = (self.insts[at].op, ops_of(self.w, self.insts[at]));
            let to = match (op, o) {
                (OP_IADD, &[_, sum, a, b]) => {
                    let by = *self.wide.get(if a == id { &b } else { &a })?;
                    self.end(sum, k.checked_add(by)?, depth + 1)?
                }
                (OP_SELECT, &[_, next, ok, a, zeros]) if a == id && ok != id && self.zeros.contains(&zeros) => {
                    self.end(next, k, depth + 1)?
                }
                (OP_TO_PTR, &[_, pointer, _]) => {
                    let mut last = k;
                    for &load in self.uses.get(&pointer).into_iter().flatten() {
                        (self.insts[load].op == OP_LOAD).then_some(())?;
                        last = last.max(k + self.sizes.get(&ops_of(self.w, self.insts[load])[0])?);
                    }
                    last
                }
                _ => return None,
            };
            end = end.max(to);
        }
        (end <= ZEROS_BYTES as u64).then_some(end)
    }

    /// `x` of `x & ~3`.
    fn aligned(&self, a: u32, b: u32) -> Option<u32> {
        [(a, b), (b, a)].into_iter().find(|&(_, m)| self.constant(m) == Some(!3)).map(|(x, _)| x)
    }

    /// The value behind copies and 32-bit bitcasts.
    fn through(&self, mut id: u32) -> u32 {
        for _ in 0..DEPTH {
            let Some((OP_BITCAST | OP_COPY_OBJECT, &[ty, _, of])) = self.def(id) else { break };
            if !self.is_word(ty) || !self.def(of).is_some_and(|d| self.is_word(d.1[0])) {
                break;
            }
            id = of;
        }
        id
    }

    /// How many low bits of a 32-bit value are 0, at least.
    fn zero_bits(&self, id: u32, depth: u32) -> u32 {
        if let Some(v) = self.constant(id) {
            return v.trailing_zeros();
        }
        let Some((op, o)) = self.def(id).filter(|d| depth < DEPTH / 3 && self.is_word(d.1[0])) else { return 0 };
        let of = |id: u32| self.zero_bits(id, depth + 1);
        match (op, o) {
            (OP_IADD | OP_ISUB | OP_OR, &[_, _, a, b]) => of(a).min(of(b)),
            (OP_AND, &[_, _, a, b]) => of(a).max(of(b)),
            (OP_IMUL, &[_, _, a, b]) => (of(a) + of(b)).min(32),
            (OP_SHL, &[_, _, a, by]) => match self.constant(by) {
                Some(by @ 0..=31) => (of(a) + by).min(32),
                _ => 0,
            },
            (OP_SELECT, &[_, _, _, a, b]) => of(a).min(of(b)),
            (OP_BITCAST | OP_COPY_OBJECT, &[_, _, a]) => of(a),
            (OP_PHI, _) => o[2..].as_chunks::<2>().0.iter().map(|e| of(e[0])).min().unwrap_or(0),
            _ => 0,
        }
    }

    fn set(&mut self, at: usize, id: u32, words: Vec<u32>) {
        self.defs.insert(id, words.clone());
        self.out.insert(at, words);
    }

    /// `id = from + by`.
    fn set_past(&mut self, at: usize, id: u32, from: u32, by: u64) {
        let ty = self.meta.u64_ty;
        if by == 0 {
            return self.set(at, id, encode(OP_COPY_OBJECT, &[ty, id, from]));
        }
        let k = self.meta.u64_const(by, &mut self.bound, &mut self.consts);
        self.wide.insert(k, by);
        self.set(at, id, encode(OP_IADD, &[ty, id, from, k]));
    }

    fn write(self) -> Option<Vec<u8>> {
        if self.out.is_empty() {
            return None;
        }
        let first = self.insts[self.meta.first_fn_inst].at;
        let mut words = [&self.w[..first], &self.consts.concat()].concat();
        words[3] = self.bound;
        for (at, i) in self.insts.iter().enumerate().skip(self.meta.first_fn_inst) {
            words.extend(self.out.get(&at).map_or(&self.w[i.at..i.at + i.len], |new| new));
        }
        // Uses of a copy go to what it copies.
        let copy = |o: &Vec<u32>| (o[0] & 0xffff == OP_COPY_OBJECT).then(|| (o[2], o[3]));
        let same: HashMap<u32, u32> = self.out.values().filter_map(copy).collect();
        let (_, insts) = to_words(&to_bytes(&words))?;
        for i in insts.into_iter().skip_while(|i| i.op != OP_FUNCTION).filter(|i| !matches!(i.op, OP_FUNCTION | OP_LABEL)) {
            rewrite_values(i.op, &mut words[i.at + 1..i.at + i.len], |mut id| {
                while let Some(&of) = same.get(&id) {
                    id = of;
                }
                id
            })
            .then_some(())?;
        }
        Some(to_bytes(&words))
    }
}

#[cfg(test)]
#[path = "tests_guard_row_share.rs"]
mod tests;
