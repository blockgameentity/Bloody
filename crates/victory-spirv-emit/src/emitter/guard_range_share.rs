//! Shared guarded-address & offset-range coalescing helpers for
//! [`super::guard_range_coalesce`] (`VICTORY_GUARD_RANGE_COALESCE=1`).
//!
//! Extends [`super::guard_row_share`] for the remaining surviving patterns measured across top
//! GTA VI shaders (`b2c93c42`, `e93df671`, `a08d5ded`, `af41f5f8`, `0c9f3d9e`, `1e0c7e3e`):
//! - Proves non-wrapping `off + k < 2^32` through `UMin(a, b)`, `SMax(a, 0)`,
//!   `ISub(SMax(a, 0), c)`, `OpSelect`, and `OpULessThanEqual` (not only `ISub(UMax/SMax, c)`).
//! - Shares `ok ? (base + u64(off + k)) : zeros` from a dominating `p0 = ok ? (base + u64(off + k0)) : zeros`
//!   with `k >= k0` in the **same loop nest**, keeping live ranges inside the loop nest and
//!   proving every transitive use is a plain `OpLoad` ending within `ZEROS_BYTES`.
//! - Shares `ok ? (addr + k) : zeros` from a dominating `ok ? addr : zeros` in the same loop nest
//!   when every transitive use is a plain `OpLoad` ending within `ZEROS_BYTES`.
//!
//! Every rule is bit-exact: admitted accesses compute the identical address, refused accesses
//! read at most `k + load_size <= ZEROS_BYTES` inside the zero page.

use std::collections::{HashMap, HashSet};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, Inst, ModMeta, OP_BITCAST, OP_CONSTANT, OP_COPY_OBJECT,
    OP_EXT_INST, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOGICAL_AND, OP_SELECT, OP_TYPE_INT, OP_ULE,
    OP_ULT, OP_UGT_EQ, build_cfg, def_id, encode, find_functions, lca, ops_of, rewrite_values,
    scan_meta, to_bytes, to_words,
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
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_UMIN: u32 = GLSL_UMIN;
const OP_UMAX: u32 = GLSL_UMAX;
const OP_SMAX: u32 = GLSL_SMAX;

const DEPTH: u32 = 24;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Sum {
    base: u32,
    x: u32,
    masked: bool,
}

#[derive(Clone, Copy)]
struct Anchor {
    block: usize,
    id: u32,
    k: u32,
}

/// Returns `Some(new_bytes)` if any guarded address or select was shared in `main`.
pub(super) fn share_guarded_addresses(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let header = super::zero_redirect::Main::read(bytes)?.header_id();
    let (w, insts) = to_words(bytes)?;
    let entry = insts.iter().find(|i| i.op == OP_ENTRY_POINT).map(|&i| ops_of(&w, i)[1])?;
    let (fs, fe) = find_functions(&insts).into_iter().find(|&(fs, _)| ops_of(&w, insts[fs])[1] == entry)?;
    let cfg = build_cfg(&w, &insts, fs, fe)?;
    let meta = scan_meta(&w, &insts);
    let range_meta = scan_meta(&w, &insts);
    let (_, nests) = super::guard_range_coalesce::preds_and_nests(&w, &insts, &cfg);
    let mut pass = Pass::new(
        (&w, &insts, &cfg),
        (meta, Ranges::new(&w, &insts, &range_meta)),
        (fs, fe),
        header,
        nests,
    )?;
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        for at in cfg.blocks[b].1 + 1..cfg.blocks[b].2 {
            pass.visit(b, at);
        }
        stack.extend(&cfg.children[b]);
    }
    let count = pass.rewrites;
    let out = pass.write()?;
    Some((out, count))
}

struct Pass<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    cfg: &'a FnCfg,
    meta: ModMeta,
    ranges: Ranges<'a>,
    nests: Vec<Vec<usize>>,
    defs: HashMap<u32, Vec<u32>>,
    uses: HashMap<u32, Vec<usize>>,
    sizes: HashMap<u32, u64>,
    wide: HashMap<u32, u64>,
    header: u32,
    zeros: HashSet<u32>,
    /// Unconditionally valid `base + u64(x + k)` anchors.
    sums: HashMap<Sum, Vec<Anchor>>,
    /// Guard-conditional `(ok, base + u64(x + k))` anchors (valid only where `ok` holds).
    guarded_sums: HashMap<(u32, Sum), Vec<Anchor>>,
    /// `(ok, base, zeros)` -> dominating `OpSelect(ok, base, zeros)` anchors.
    selects: HashMap<(u32, u32, u32), Vec<Anchor>>,
    out: HashMap<usize, Vec<u32>>,
    bound: u32,
    consts: Vec<Vec<u32>>,
    rewrites: usize,
}

impl<'a> Pass<'a> {
    fn new(
        (w, insts, cfg): (&'a [u32], &'a [Inst], &'a FnCfg),
        (meta, ranges): (ModMeta, Ranges<'a>),
        (fs, fe): (usize, usize),
        header: u32,
        nests: Vec<Vec<usize>>,
    ) -> Option<Pass<'a>> {
        let (mut defs, mut uses): (HashMap<_, _>, HashMap<u32, Vec<usize>>) = Default::default();
        let (mut sizes, mut wide) = (HashMap::new(), HashMap::new());
        for &i in &insts[..meta.first_fn_inst] {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_INT | OP_TYPE_FLOAT => {
                    sizes.insert(o[0], u64::from(o[1] / 8));
                }
                OP_TYPE_VECTOR => {
                    if let Some(&s) = sizes.get(&o[1]) {
                        sizes.insert(o[0], s * u64::from(o[2]));
                    }
                }
                OP_CONSTANT if o[0] == meta.u64_ty && o.len() == 4 => {
                    wide.insert(o[1], u64::from(o[2]) | (u64::from(o[3]) << 32));
                }
                _ => {}
            }
        }
        for (at, &i) in insts.iter().enumerate().take(fe).skip(fs + 1) {
            if let Some(id) = def_id(w, i) {
                defs.insert(id, w[i.at..i.at + i.len].to_vec());
            }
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
            meta,
            ranges,
            nests,
            defs,
            uses,
            sizes,
            wide,
            header,
            zeros: HashSet::new(),
            sums: HashMap::new(),
            guarded_sums: HashMap::new(),
            selects: HashMap::new(),
            out: HashMap::new(),
            bound: w[3],
            consts: Vec::new(),
            rewrites: 0,
        })
    }

    fn def(&self, id: u32) -> Option<(u32, &[u32])> {
        self.defs.get(&id).map(|d| (d[0] & 0xffff, &d[1..]))
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    fn is_word(&self, ty: u32) -> bool {
        ty == self.meta.u32_ty || ty == self.meta.i32_ty
    }

    fn same_nest(&self, a: usize, b: usize) -> bool {
        self.nests[a] == self.nests[b]
    }

    fn dom_anchor(&self, list: &[Anchor], block: usize) -> Option<Anchor> {
        list.iter()
            .copied()
            .find(|p| self.same_nest(p.block, block) && lca(self.cfg, p.block, block) == p.block)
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
                    self.set(
                        at,
                        id,
                        encode(if from == ty { OP_COPY_OBJECT } else { OP_BITCAST }, &[ty, id, x]),
                    );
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

    fn address(&mut self, block: usize, at: usize, id: u32, a: u32, b: u32) {
        let Some((sum, k, ok_guard)) = self.sum(id, a, b).or_else(|| self.sum(id, b, a)) else {
            return;
        };
        if let Some(p) = self.sums.get(&sum).and_then(|v| self.dom_anchor(v, block)) {
            let by = u64::from(k).wrapping_sub(u64::from(p.k));
            self.set_past(at, id, p.id, by);
            return;
        }
        match ok_guard {
            None => self.sums.entry(sum).or_default().push(Anchor { block, id, k }),
            Some(ok) => {
                if let Some(p) = self
                    .guarded_sums
                    .get(&(ok, sum))
                    .and_then(|v| self.dom_anchor(v, block))
                    .filter(|p| k >= p.k)
                {
                    let by = u64::from(k - p.k);
                    self.set_past(at, id, p.id, by);
                } else {
                    self.guarded_sums.entry((ok, sum)).or_default().push(Anchor { block, id, k });
                }
            }
        }
    }

    /// Returns `(sum, k, guard_ok)` where `guard_ok == None` means unconditionally non-wrapping.
    fn sum(&mut self, id: u32, base: u32, of: u32) -> Option<(Sum, u32, Option<u32>)> {
        let (OP_UCONVERT, &[_, _, low]) = self.def(of)? else { return None };
        let mut x = self.through(low);
        self.is_word(self.def(x)?.1[0]).then_some(())?;
        let mut masked = false;
        if let (OP_AND, &[_, _, a, b]) = self.def(x)?
            && let Some(inner) = self.aligned(a, b)
        {
            (x, masked) = (self.through(inner), true);
        }
        let (mut k, mut guard_ok) = (0u32, None);
        if let Some((op @ (OP_IADD | OP_OR), &[_, _, a, b])) = self.def(x) {
            let split = self.constant(b).map(|k| (a, k)).or_else(|| self.constant(a).map(|k| (b, k)));
            if let Some((rest, by)) = split.filter(|s| !masked || s.1 % 4 == 0) {
                let rest = self.through(rest);
                let bits = self.zero_bits(rest, 0);
                let fits = bits >= 32 || u64::from(by) < (1u64 << bits);
                let short = |most: u32| most.checked_add(by).is_some();
                if fits || (op == OP_IADD && short(self.ranges.of(rest, 0).1)) {
                    (x, k) = (rest, by);
                } else if op == OP_IADD
                    && let Some((ok, most)) = self.checked_single_ok(id, rest)
                    && short(most)
                {
                    (x, k, guard_ok) = (rest, by, ok);
                }
            }
        }
        masked &= self.zero_bits(x, 0) < 2;
        Some((Sum { base, x, masked }, k, guard_ok))
    }

    /// Checks that every use of `id` is `OpSelect(ok, id, zeros)` proving `x <= most`.
    /// Returns `Some((Some(shared_ok), most))` if all uses share one `ok`, or `Some((None, most))` otherwise.
    fn checked_single_ok(&self, id: u32, x: u32) -> Option<(Option<u32>, u32)> {
        let mut most = 0u32;
        let mut shared_ok: Option<u32> = None;
        let mut first = true;
        for &at in self.uses.get(&id)? {
            let o = ops_of(self.w, self.insts[at]);
            let (OP_SELECT, &[_, _, ok, addr, zeros]) = (self.insts[at].op, o) else {
                return None;
            };
            (addr == id && self.zeros.contains(&zeros)).then_some(())?;
            most = most.max(self.below(ok, x, 0)?);
            if first {
                shared_ok = Some(ok);
                first = false;
            } else if shared_ok != Some(ok) {
                shared_ok = None;
            }
        }
        (!first).then_some((shared_ok, most))
    }

    /// Upper bound on `x` when `ok` is true.
    fn below(&self, ok: u32, x: u32, depth: u32) -> Option<u32> {
        if depth >= 6 {
            return None;
        }
        match self.def(ok)? {
            (OP_LOGICAL_AND, &[_, _, a, b]) => {
                self.below(a, x, depth + 1).or_else(|| self.below(b, x, depth + 1))
            }
            (OP_ULT, &[_, _, a, limit]) if self.through(a) == x => {
                self.most(limit, 0)?.checked_sub(1)
            }
            (OP_ULE, &[_, _, a, limit]) if self.through(a) == x => self.most(limit, 0),
            (OP_UGT_EQ, &[_, _, limit, a]) if self.through(a) == x => self.most(limit, 0),
            _ => None,
        }
    }

    /// Sound upper bound on an unsigned 32-bit value.
    pub(super) fn most(&self, id: u32, depth: u32) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        if let Some(v) = self.constant(id) {
            return Some(v);
        }
        match self.def(id)? {
            (OP_EXT_INST, &[_, _, set, which, a, b]) if set == self.meta.glsl_id => match which {
                OP_UMIN => match (self.most(a, depth + 1), self.most(b, depth + 1)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (None, None) => None,
                },
                OP_SMAX if self.is_nonneg_simple(a, depth + 1) || self.is_nonneg_simple(b, depth + 1) => {
                    Some(i32::MAX as u32)
                }
                _ => None,
            },
            (OP_SELECT, &[_, _, _, a, b]) => Some(self.most(a, depth + 1)?.max(self.most(b, depth + 1)?)),
            (OP_AND, &[_, _, a, b]) => self
                .constant(b)
                .or_else(|| self.constant(a))
                .or_else(|| self.most(a, depth + 1)),
            (OP_SHR_L, &[_, _, _, by]) => match self.constant(by) {
                Some(s @ 1..=31) => Some(u32::MAX >> s),
                _ => None,
            },
            (OP_ISUB, &[_, _, cut, c]) => {
                let less = self.constant(c)?;
                let (OP_EXT_INST, &[_, _, set, which, a, b]) = self.def(cut)? else {
                    return None;
                };
                if set != self.meta.glsl_id {
                    return None;
                }
                match which {
                    OP_UMAX if [a, b].iter().any(|&v| self.constant(v) == Some(less)) => {
                        Some(u32::MAX - less)
                    }
                    OP_SMAX if [a, b].iter().any(|&v| self.constant(v) == Some(less)) => {
                        (i32::MAX as u32).checked_sub(less)
                    }
                    OP_SMAX if [a, b].iter().any(|&v| self.constant(v) == Some(0)) => {
                        (i32::MAX as u32).checked_sub(less)
                    }
                    _ => None,
                }
            }
            (OP_BITCAST | OP_COPY_OBJECT, &[ty, _, inner]) if self.is_word(ty) => {
                self.most(inner, depth + 1)
            }
            _ => None,
        }
    }

    fn is_nonneg_simple(&self, id: u32, depth: u32) -> bool {
        if depth >= 8 {
            return false;
        }
        if let Some(c) = self.constant(id) {
            return c <= i32::MAX as u32;
        }
        match self.def(id) {
            Some((OP_EXT_INST, &[_, _, set, OP_SMAX, a, b])) if set == self.meta.glsl_id => {
                self.is_nonneg_simple(a, depth + 1) || self.is_nonneg_simple(b, depth + 1)
            }
            Some((OP_EXT_INST, &[_, _, set, OP_UMIN, a, b])) if set == self.meta.glsl_id => {
                self.is_nonneg_simple(a, depth + 1) || self.is_nonneg_simple(b, depth + 1)
            }
            Some((OP_AND, &[_, _, a, b])) => {
                self.is_nonneg_simple(a, depth + 1) || self.is_nonneg_simple(b, depth + 1)
            }
            Some((OP_SHR_L, &[_, _, _, by])) => self.constant(by).is_some_and(|s| (1..=31).contains(&s)),
            Some((OP_SELECT, &[_, _, _, a, b])) => {
                self.is_nonneg_simple(a, depth + 1) && self.is_nonneg_simple(b, depth + 1)
            }
            Some((OP_BITCAST | OP_COPY_OBJECT, &[ty, _, inner])) if self.is_word(ty) => {
                self.is_nonneg_simple(inner, depth + 1)
            }
            _ => false,
        }
    }

    fn select(&mut self, block: usize, at: usize, id: u32, (ok, addr, zeros): (u32, u32, u32)) {
        let (mut base, mut k) = (addr, 0u64);
        for _ in 0..DEPTH {
            let Some((OP_IADD, &[_, _, a, b])) = self.def(base) else { break };
            let Some((rest, &by)) = self
                .wide
                .get(&b)
                .map(|v| (a, v))
                .or_else(|| self.wide.get(&a).map(|v| (b, v)))
            else {
                break;
            };
            let Some(sum) = k.checked_add(by).filter(|&s| s < ZEROS_BYTES as u64) else { break };
            (base, k) = (rest, sum);
        }
        let key = (ok, base, zeros);
        let seen = self.selects.get(&key).and_then(|v| self.dom_anchor(v, block));
        if seen.is_none() && k == 0 {
            self.selects.entry(key).or_default().push(Anchor { block, id, k: 0 });
            return;
        }
        match seen {
            _ if self.end(id, k, 0).is_none() => return,
            Some(p) => {
                self.set_past(at, id, p.id, k);
                return;
            }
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

    fn aligned(&self, a: u32, b: u32) -> Option<u32> {
        [(a, b), (b, a)].into_iter().find(|&(_, m)| self.constant(m) == Some(!3)).map(|(x, _)| x)
    }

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

    fn zero_bits(&self, id: u32, depth: u32) -> u32 {
        if let Some(v) = self.constant(id) {
            return v.trailing_zeros();
        }
        let Some((op, o)) = self.def(id).filter(|d| depth < DEPTH / 3 && self.is_word(d.1[0])) else {
            return 0;
        };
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
        self.rewrites += 1;
    }

    fn set_past(&mut self, at: usize, id: u32, from: u32, by: u64) {
        let ty = self.meta.u64_ty;
        if by == 0 {
            self.set(at, id, encode(OP_COPY_OBJECT, &[ty, id, from]));
            return;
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
        let copy = |o: &Vec<u32>| (o[0] & 0xffff == OP_COPY_OBJECT).then(|| (o[2], o[3]));
        let same: HashMap<u32, u32> = self.out.values().filter_map(copy).collect();
        let (_, insts) = to_words(&to_bytes(&words))?;
        for i in insts
            .into_iter()
            .skip_while(|i| i.op != OP_FUNCTION)
            .filter(|i| !matches!(i.op, OP_FUNCTION | OP_LABEL))
        {
            rewrite_values(i.op, &mut words[i.at + 1..i.at + i.len], |mut id| {
                let mut steps = 0;
                while let Some(&of) = same.get(&id) {
                    if of == id || steps >= 1024 {
                        break;
                    }
                    id = of;
                    steps += 1;
                }
                id
            })
            .then_some(())?;
        }
        Some(to_bytes(&words))
    }
}
