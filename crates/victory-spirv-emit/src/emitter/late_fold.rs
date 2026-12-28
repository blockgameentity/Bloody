//! `VICTORY_LATE_FOLD=1` (default off; keyed in both shader caches): the last look at a finished module.
//!
//! What a small kernel still carried after every other pass (`CS_InstanceRotationFixup`, 95 console instructions, 923
//! SPIR-V ones with the switches of `ab-emit-all`; static counts):
//!
//! - **Helpers nothing calls** ([`super::uncalled`]): 215 of the 923. `call_free` has the bodies expanded, the
//!   originals stay in the module (86 of 225 in `CS_BatchCullInitArgs`). The driver throws them away: this is size for the
//!   caches, the validator and the driver's front end, **not GPU time**.
//! - **The guard's snapshot in `Private` variables**: once those helpers are gone the entry function is its only
//!   reader, so [`super::private_dead`] and [`super::private_promote`] finish it.
//! - **Range algebra** the expanded resolves leave ([`Folder::fold`]): it only becomes visible when several passes have
//!   spliced their pieces together, and none of them runs after the others.
//!
//! Every rule is an identity on all bit patterns, over integers, booleans and composites. The one float rule moves *which*
//! half of a word `UnpackHalf2x16` is asked for, not what it computes. No memory access is added, removed or
//! moved. An operand a rule reaches through another value is defined above that value, so it is
//! defined above the use too. A result with a decoration is left alone; an unknown shape is left alone.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, ModMeta, OP_BITCAST, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_EXT_INST, OP_FUNCTION, OP_ISUB, OP_LOGICAL_AND,
    OP_LOGICAL_OR, OP_SELECT, OP_UGT_EQ, OP_ULE, OP_ULT, encode, is_id_annotation, ops_of, rewrite_values,
    scan_meta, to_bytes, to_words,
};

const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_INE: u32 = Op::INotEqual as u32;
const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_SGT: u32 = Op::SGreaterThan as u32;
const OP_SGE: u32 = Op::SGreaterThanEqual as u32;
const OP_SLT: u32 = Op::SLessThan as u32;
const OP_SLE: u32 = Op::SLessThanEqual as u32;
/// `OpDecorationGroup`, `OpGroupDecorate`, `OpGroupMemberDecorate`.
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;
/// Rounds of folding and value numbering: a rule can open another, and all that were seen settle in three.
const ROUNDS: usize = 4;

/// Whether `VICTORY_LATE_FOLD` is enabled (default on; `=0` disables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LATE_FOLD").is_none_or(|v| v != "0")
}

/// Applies [`run`] in place when `VICTORY_LATE_FOLD=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// The folded module, when it is smaller.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut m = super::uncalled::strip(bytes).unwrap_or_else(|| bytes.to_vec());
    if super::private_dead::enabled() {
        m = super::private_dead::strip_stores(m).0;
    }
    if super::private_promote::enabled()
        && let Some(out) = super::private_promote::run(&m)
    {
        m = out;
    }
    for _ in 0..ROUNDS {
        let Some(folded) = fold(&m) else { break };
        m = super::late_gvn::run(&folded).unwrap_or(folded);
        if let Some(out) = super::guard_coalesce::pure_dce(&m) {
            m = out;
        }
    }
    if let Some(out) = super::const_fold_late::run(&m) {
        m = out;
    }
    (m.len() < bytes.len()).then_some(m)
}

/// A value: its instruction with the aliases resolved, `ops` without type and result.
#[derive(Clone)]
pub(super) struct Def {
    pub(super) op: u32,
    pub(super) ty: u32,
    pub(super) ops: Vec<u32>,
}

/// What becomes of an instruction.
pub(super) enum Now {
    /// The value is that other one.
    Is(u32),
    /// It is computed so; instructions the rule needs before it are in [`Folder::before`].
    Made(u32, Vec<u32>),
}

pub(super) struct Folder {
    pub(super) meta: ModMeta,
    true_id: u32,
    pub(super) u64_of: HashMap<u32, u64>,
    /// Every value so far, and the scalar constants.
    pub(super) defs: HashMap<u32, Def>,
    /// Uses at the start of the round: what a rule may count on to die. Never a condition of correctness.
    uses: HashMap<u32, u32>,
    /// Products written out, so that the low half of a wide one can be the same value.
    pub(super) products: HashSet<(u32, u32)>,
    alias: HashMap<u32, u32>,
    bound: u32,
    consts: Vec<Vec<u32>>,
    before: Vec<Vec<u32>>,
}

/// One round of the rules over every function; `None` when nothing applied.
pub(super) fn fold(bytes: &[u8]) -> Option<Vec<u8>> {
    rewrite(bytes, |f, id, d| if f.meta.decorated.contains(&id) { None } else { f.fold(d) })
}

/// One walk over every value of every function, in the order written; `rule` says what becomes of it. `None` when nothing did.
pub(super) fn rewrite(bytes: &[u8], mut rule: impl FnMut(&mut Folder, u32, &Def) -> Option<Now>) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let meta = scan_meta(&w, &insts);
    let first = meta.first_fn_inst;
    let mut f = Folder {
        true_id: 0,
        u64_of: meta.u64_const_id.iter().map(|(&v, &id)| (id, v)).collect(),
        defs: HashMap::new(),
        uses: HashMap::new(),
        products: HashSet::new(),
        alias: HashMap::new(),
        bound: w[3],
        consts: Vec::new(),
        before: Vec::new(),
        meta,
    };
    for (k, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT_TRUE if o[0] == f.meta.bool_ty => f.true_id = o[1],
            OP_IMUL => _ = f.products.insert((o[2].min(o[3]), o[2].max(o[3]))),
            _ => {}
        }
        if k < first {
            // Constants give their type to the rules that ask for it.
            if i.op == OP_CONSTANT {
                f.defs.insert(o[1], Def { op: i.op, ty: o[0], ops: o[2..].to_vec() });
            }
        } else {
            let mut seen = o.to_vec();
            rewrite_values(i.op, &mut seen, |id| {
                *f.uses.entry(id).or_default() += 1;
                id
            });
        }
    }
    let mut body: Vec<u32> = Vec::with_capacity(w.len());
    let mut changed = false;
    for &i in &insts[first..] {
        let alias = &f.alias;
        rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| alias.get(&id).copied().unwrap_or(id));
        let whole = w[i.at..i.at + i.len].to_vec();
        let Some(d) = typed(&w, i) else {
            body.extend(whole);
            continue;
        };
        let id = whole[2];
        let now = rule(&mut f, id, &d);
        for made in std::mem::take(&mut f.before) {
            f.note(&made);
            body.extend(made);
        }
        match now {
            None => {
                f.defs.insert(id, d);
                body.extend(whole);
            }
            Some(Now::Is(other)) => {
                changed = true;
                f.alias.insert(id, other);
            }
            Some(Now::Made(op, ops)) => {
                changed = true;
                let made = encode(op, &[&[d.ty, id], &ops[..]].concat());
                f.note(&made);
                body.extend(made);
            }
        }
    }
    if !changed {
        return None;
    }
    let mut all = w[..5].to_vec();
    all[3] = f.bound;
    for i in &insts[..first] {
        // The name of a value that is another one now would name nothing.
        if !(is_id_annotation(i.op) && f.alias.contains_key(&w[i.at + 1])) {
            all.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    all.extend(f.consts.iter().flatten());
    // A phi may name a value further down that became another one after the phi was written.
    let at = all.len();
    all.extend(body);
    let (_, again) = to_words(&to_bytes(&all))?;
    for i in again.iter().filter(|i| i.at >= at) {
        rewrite_values(i.op, &mut all[i.at + 1..i.at + i.len], |id| f.alias.get(&id).copied().unwrap_or(id));
    }
    Some(to_bytes(&all))
}

/// The instruction as a value, when it has a type and a result.
fn typed(w: &[u32], i: Inst) -> Option<Def> {
    let o = ops_of(w, i);
    let typed = i.op != OP_FUNCTION && victory_spirv::opt::defined_id_index(i.op as u16) == Some(Some(1));
    (typed && o.len() >= 2).then(|| Def { op: i.op, ty: o[0], ops: o[2..].to_vec() })
}

impl Folder {
    fn note(&mut self, made: &[u32]) {
        self.defs.insert(made[2], Def { op: made[0] & 0xffff, ty: made[1], ops: made[3..].to_vec() });
    }

    pub(super) fn def(&self, id: u32, op: u32) -> Option<&Def> {
        self.defs.get(&id).filter(|d| d.op == op)
    }

    pub(super) fn ty(&self, id: u32) -> u32 {
        self.defs.get(&id).map_or(0, |d| d.ty)
    }

    pub(super) fn once(&self, id: u32) -> bool {
        self.uses.get(&id).copied().unwrap_or(0) <= 1
    }

    /// The bits of a 32-bit constant.
    pub(super) fn k32(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    /// The value of an integer constant of either width.
    pub(super) fn k(&self, id: u32) -> Option<u64> {
        self.k32(id).map(u64::from).or_else(|| self.u64_of.get(&id).copied())
    }

    pub(super) fn u32(&mut self, v: u32) -> u32 {
        self.meta.u32_const(v, &mut self.bound, &mut self.consts)
    }

    pub(super) fn make(&mut self, op: u32, ty: u32, ops: &[u32]) -> u32 {
        let id = self.bound;
        self.bound += 1;
        self.before.push(encode(op, &[&[ty, id], ops].concat()));
        id
    }

    fn fold(&mut self, d: &Def) -> Option<Now> {
        let o = &d.ops;
        match d.op {
            OP_LOGICAL_AND if d.ty == self.meta.bool_ty => {
                let (a, b) = (o[0], o[1]);
                match () {
                    () if a == b || b == self.true_id => Some(Now::Is(a)),
                    () if a == self.true_id => Some(Now::Is(b)),
                    () if self.meta.false_id != 0 && (a == self.meta.false_id || b == self.meta.false_id) => {
                        Some(Now::Is(self.meta.false_id))
                    }
                    () => self.interval(d),
                }
            }
            OP_LOGICAL_OR if d.ty == self.meta.bool_ty && self.meta.false_id != 0 => {
                let no = self.meta.false_id;
                (o[0] == no).then_some(Now::Is(o[1])).or((o[1] == no || o[0] == o[1]).then_some(Now::Is(o[0])))
            }
            // `x + 0`, `x >> 0`, `x << 0`: the operand may have the other signedness, then it is not the same value.
            OP_IADD | OP_SHL | OP_SHR if self.k(o[1]) == Some(0) && self.ty(o[0]) == d.ty => Some(Now::Is(o[0])),
            OP_IADD if self.k(o[0]) == Some(0) && self.ty(o[1]) == d.ty => Some(Now::Is(o[1])),
            OP_BITCAST if self.ty(o[0]) == d.ty && d.ty != 0 => Some(Now::Is(o[0])),
            // A chain of chains is one chain.
            OP_ACCESS_CHAIN => {
                let base = self.def(o[0], OP_ACCESS_CHAIN)?;
                Some(Now::Made(OP_ACCESS_CHAIN, [&base.ops[..], &o[1..]].concat()))
            }
            OP_COMPOSITE_EXTRACT if o.len() == 2 => self.extract(d),
            OP_UCONVERT if d.ty == self.meta.u32_ty => self.half_of_wide(d),
            OP_ULE | OP_ULT | OP_UGT | OP_UGT_EQ => self.narrow_compare(d),
            OP_SELECT => self.select(d),
            _ => None,
        }
    }

    /// The operands of a tree of `&&` whose inner nodes nothing else reads.
    fn leaves(&self, id: u32, root: bool, out: &mut Vec<u32>) {
        match self.def(id, OP_LOGICAL_AND) {
            Some(d) if (root || self.once(id)) && out.len() < 6 => {
                for &a in &d.ops {
                    self.leaves(a, false, out);
                }
            }
            _ => out.push(id),
        }
    }

    /// `v >= A && v + k <= B && v + k >= v` (no wrap) is `v - A < B - k - A + 1`, for `A + k <= B`.
    fn interval(&mut self, d: &Def) -> Option<Now> {
        let mut all = Vec::new();
        for &a in &d.ops {
            self.leaves(a, false, &mut all);
        }
        let [_, _, _] = all[..] else { return None };
        let end = all.iter().find_map(|&l| {
            let c = self.def(l, OP_ULE)?;
            Some((l, c.ops[0], self.k32(c.ops[1])?))
        })?;
        let sum = self.def(end.1, OP_IADD).filter(|s| s.ty == self.meta.u32_ty)?;
        let (v, k) = (sum.ops[0], self.k32(sum.ops[1])?);
        let from = |l: u32| self.def(l, OP_UGT_EQ).filter(|c| c.ops[0] == v).and_then(|c| self.k32(c.ops[1]));
        let no_wrap = |l: u32| self.def(l, OP_UGT_EQ).is_some_and(|c| c.ops[..] == [end.1, v]);
        let low = all.iter().find_map(|&l| from(l))?;
        if !all.iter().any(|&l| no_wrap(l)) || self.ty(v) != self.meta.u32_ty {
            return None;
        }
        let room = end.2.checked_sub(low.checked_add(k)?)?.checked_add(1)?;
        let (low, room, ty) = (self.u32(low), self.u32(room), self.meta.u32_ty);
        let off = self.make(OP_ISUB, ty, &[v, low]);
        Some(Now::Made(OP_ULT, vec![off, room]))
    }

    fn select(&mut self, d: &Def) -> Option<Now> {
        let (c, t, e) = (d.ops[0], d.ops[1], d.ops[2]);
        if t == e || c == self.true_id {
            return Some(Now::Is(t));
        }
        if self.meta.false_id != 0 && c == self.meta.false_id {
            return Some(Now::Is(e));
        }
        if self.ty(c) != self.meta.bool_ty {
            return None;
        }
        // `c ? (g ? x : e) : e` is `c && g ? x : e`: one `&&` for every default the same record is read with.
        if let Some(s) = self.def(t, OP_SELECT)
            && s.ops[2] == e
            && self.once(t)
            && self.ty(s.ops[0]) == self.meta.bool_ty
        {
            let (g, x, ty) = (s.ops[0], s.ops[1], self.meta.bool_ty);
            let both = self.make(OP_LOGICAL_AND, ty, &[c, g]);
            return Some(Now::Made(OP_SELECT, vec![both, x, e]));
        }
        self.min_or_max(d).or_else(|| self.own_default(d))
    }

    /// `a < b ? a : b` and its relatives.
    fn min_or_max(&self, d: &Def) -> Option<Now> {
        let (c, t, e) = (d.ops[0], d.ops[1], d.ops[2]);
        let ty = self.meta.u32_ty;
        let cmp = self.defs.get(&c).filter(|_| self.once(c) && self.meta.glsl_id != 0)?;
        // `UMin`, `SMin`, `UMax`, `SMax`.
        let (first, second) = match cmp.op {
            OP_ULT | OP_ULE => (38, 41),
            OP_UGT | OP_UGT_EQ => (41, 38),
            OP_SLT | OP_SLE => (39, 42),
            OP_SGT | OP_SGE => (42, 39),
            _ => return None,
        };
        let which = match (cmp.ops[0], cmp.ops[1]) {
            (a, b) if (a, b) == (t, e) => first,
            (a, b) if (a, b) == (e, t) => second,
            _ => return None,
        };
        (d.ty == ty && self.ty(t) == ty && self.ty(e) == ty)
            .then(|| Now::Made(OP_EXT_INST, vec![self.meta.glsl_id, which, t, e]))
    }

    /// `g && x != K ? x : K` is `g ? x : K`: at `x == K` both arms are `K`.
    fn own_default(&mut self, d: &Def) -> Option<Now> {
        let (c, x, k) = (d.ops[0], d.ops[1], d.ops[2]);
        self.k(k)?;
        if !self.once(c) {
            return None;
        }
        let mut all = Vec::new();
        self.leaves(c, true, &mut all);
        let had = all.len();
        all.retain(|&l| {
            let same = |c: &Def| c.ops[..] == [x, k] || c.ops[..] == [k, x];
            !self.def(l, OP_INE).is_some_and(same)
        });
        if all.len() == had {
            return None;
        }
        let Some((&first, rest)) = all.split_first() else { return Some(Now::Is(x)) };
        let ty = self.meta.bool_ty;
        let g = rest.iter().fold(first, |g, &l| self.make(OP_LOGICAL_AND, ty, &[g, l]));
        Some(Now::Made(OP_SELECT, vec![g, x, k]))
    }
}

#[cfg(test)]
#[path = "tests_late_fold.rs"]
pub(super) mod tests;
