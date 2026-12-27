//! A guard helper's body without its branches, for [`super::resolve_batch`].
//!
//! [`Flat::call`] writes one call out as straight-line code: `if (c) { .. }` runs always, a load of title memory in it goes
//! through `c ? address : zeros` (the page of [`super::zero_redirect`]) and the phi after it becomes a select. What the call
//! answers is the same. Every instruction carries its *round*, the loads that must have answered before it can start, and
//! [`Flat::take`] hands the code out round by round: the loads of one round stand together, whichever call they come from.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::{StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_LABEL, OP_LOGICAL_AND, OP_SELECT,
    OP_SELECTION_MERGE, encode, rewrite_values,
};

const OP_LOAD: u32 = Op::Load as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;

/// `Modf` and `Frexp` of `GLSL.std.450` write through a pointer.
const GLSL_WRITES: [u32; 2] = [35, 51];

/// The instructions of one function after its `OpFunction` and parameters.
pub(super) struct Func {
    pub(super) params: Vec<u32>,
    pub(super) body: Vec<Vec<u32>>,
}

/// What the module declares, as far as a helper's body needs it.
#[derive(Default)]
pub(super) struct Decls {
    pub(super) bool_ty: u32,
    pub(super) u64_ty: u32,
    pub(super) glsl: u32,
    /// Member types of the struct types.
    pub(super) structs: HashMap<u32, Vec<u32>>,
    /// Types whose values one `bool` cannot select between.
    pub(super) whole: HashSet<u32>,
    /// Storage class of each pointer type, and of each module-scope variable.
    pub(super) pointers: HashMap<u32, u32>,
    pub(super) variables: HashMap<u32, u32>,
    pub(super) funcs: HashMap<u32, Func>,
}

/// A value: one id, or a struct by its members.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Val {
    Id(u32),
    Struct(Vec<u32>),
}

/// Straight-line code under construction.
pub(super) struct Flat<'a> {
    pub(super) decls: &'a Decls,
    pub(super) bound: u32,
    /// The address of the zeros.
    zeros: u32,
    code: Vec<(usize, Vec<u32>)>,
    /// The round in which a value made here is there.
    ready: HashMap<u32, usize>,
    /// By opcode and operands: the same instruction is written once.
    made: HashMap<Vec<u32>, u32>,
    /// Across dominating groups (when `VICTORY_RESOLVE_HOIST=1`): `key -> [(group_idx, id, title_dep)]`.
    made_hist: HashMap<Vec<u32>, Vec<(usize, u32, bool)>>,
    /// Values derived from a title-memory `OpLoad`.
    title_dep: HashSet<u32>,
    /// Current group index and optional cross-group reuse predicate `(prev_group, title_dep) -> bool`.
    group_idx: usize,
    reuse: bool,
    reuse_ok: HashSet<(usize, bool)>,
    /// `Private` variables read.
    pub(super) private: Vec<u32>,
    /// It reads title memory: an address not made of a `u64` in a `Private` variable, the guard header's.
    pub(super) title: bool,
    /// Addresses made of the header's.
    guard: HashSet<u32>,
}

impl<'a> Flat<'a> {
    pub(super) fn new(decls: &'a Decls, bound: u32, zeros: u32) -> Self {
        let (code, ready, made, made_hist, title_dep, reuse_ok, private, guard) = Default::default();
        Self {
            decls,
            bound,
            zeros,
            code,
            ready,
            made,
            made_hist,
            title_dep,
            group_idx: 0,
            reuse: false,
            reuse_ok,
            private,
            title: false,
            guard,
        }
    }

    /// Enables cross-group reuse and records which earlier groups dominate `group_idx`.
    pub(super) fn begin_group(&mut self, group_idx: usize, mut allow: impl FnMut(usize, bool) -> bool) {
        self.reuse = true;
        self.group_idx = group_idx;
        self.reuse_ok.clear();
        for g in 0..group_idx {
            for dep in [false, true] {
                if allow(g, dep) {
                    self.reuse_ok.insert((g, dep));
                }
            }
        }
    }

    /// The code so far, by rounds.
    pub(super) fn take(&mut self) -> Vec<u32> {
        // Stable: an instruction's operands are ready no later than its own round.
        self.code.sort_by_key(|c| c.0);
        self.made.clear();
        self.ready.clear();
        self.code.drain(..).flat_map(|c| c.1).collect()
    }

    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// `op` with the result type and the operands after the result id.
    fn emit(&mut self, op: u32, ty: u32, rest: &[u32]) -> Option<u32> {
        self.emit_inner(op, ty, rest, false)
    }

    fn emit_inner(&mut self, op: u32, ty: u32, rest: &[u32], force_title: bool) -> Option<u32> {
        let key: Vec<u32> = [&[op, ty], rest].concat();
        if self.reuse
            && let Some(hist) = self.made_hist.get(&key)
            && let Some(&(_, id, _)) = hist
                .iter()
                .find(|&&(g, _, dep)| g < self.group_idx && self.reuse_ok.contains(&(g, dep || force_title)))
        {
            return Some(id);
        }
        if let Some(&id) = self.made.get(&key) {
            return Some(id);
        }
        let id = self.id();
        let words = encode(op, &[&[ty, id], rest].concat());
        let mut round = 0;
        let mut dep = force_title;
        rewrite_values(op, &mut words[1..].to_vec(), |v| {
            round = round.max(self.ready.get(&v).copied().unwrap_or(0));
            dep |= self.title_dep.contains(&v);
            v
        })
        .then_some(())?;
        self.code.push((round, words));
        self.ready.insert(id, round + usize::from(op == OP_LOAD));
        if dep {
            self.title_dep.insert(id);
        }
        if op == OP_IADD && rest.iter().any(|v| self.guard.contains(v)) {
            self.guard.insert(id);
        }
        self.made.insert(key.clone(), id);
        if self.reuse {
            self.made_hist.entry(key).or_default().push((self.group_idx, id, dep));
        }
        Some(id)
    }

    /// The struct `v` of type `ty` under the id `id`.
    pub(super) fn construct(&mut self, ty: u32, id: u32, v: &[u32]) {
        let round = v.iter().filter_map(|m| self.ready.get(m)).copied().max().unwrap_or(0);
        self.code.push((round, encode(OP_CONSTRUCT, &[&[ty, id], v].concat())));
    }

    fn select(&mut self, ty: u32, cond: u32, a: &Val, b: &Val) -> Option<Val> {
        if a == b {
            return Some(a.clone());
        }
        let whole = |ty: &u32| self.decls.whole.contains(ty);
        let (Val::Struct(a), Val::Struct(b)) = (a, b) else {
            let (&Val::Id(a), &Val::Id(b)) = (a, b) else { return None };
            // A struct nobody took apart: not one the helpers make.
            return (!self.decls.structs.contains_key(&ty) && !whole(&ty)).then_some(())
                .and_then(|()| self.emit(OP_SELECT, ty, &[cond, a, b])).map(Val::Id);
        };
        let types = self.decls.structs.get(&ty).filter(|t| t.len() == a.len() && t.len() == b.len())?;
        if types.iter().zip(a.iter().zip(b)).any(|(ty, (a, b))| a != b && whole(ty)) {
            return None;
        }
        let mut out = Vec::new();
        for ((&ty, &a), &b) in types.iter().zip(a).zip(b) {
            out.push(if a == b { a } else { self.emit(OP_SELECT, ty, &[cond, a, b])? });
        }
        Some(Val::Struct(out))
    }

    /// What `func(args)` answers where `cond` holds; anything at all, without a fault, where it does not. `None`: its body has
    /// something that cannot run always.
    pub(super) fn call(&mut self, func: u32, args: &[Val], cond: Option<u32>) -> Option<Val> {
        let decls = self.decls;
        let f = decls.funcs.get(&func).filter(|f| f.params.len() == args.len())?;
        let mut vals: HashMap<u32, Val> = f.params.iter().copied().zip(args.iter().cloned()).collect();
        // Pointers made of an address, and those into a `StorageBuffer` or `Private` variable.
        let (mut physical, mut classes): (HashMap<u32, (u32, u32)>, HashMap<u32, u32>) = Default::default();
        let mut conds: HashMap<u32, Option<u32>> = HashMap::new();
        // By merge label: the condition and the block that branched on it.
        let mut heads: HashMap<u32, (u32, u32)> = HashMap::new();
        let (mut here, mut under, mut merge) = (0, cond, None);
        for i in &f.body {
            let (op, o) = (i[0] & 0xffff, &i[1..]);
            let get = |vals: &HashMap<u32, Val>, id: u32| vals.get(&id).cloned().unwrap_or(Val::Id(id));
            let one = |vals: &HashMap<u32, Val>, id: u32| match get(vals, id) {
                Val::Id(id) => Some(id),
                Val::Struct(_) => None,
            };
            match op {
                OP_LABEL => {
                    if here != 0 {
                        under = *conds.get(&o[0])?;
                    }
                    here = o[0];
                }
                OP_SELECTION_MERGE => merge = Some(o[0]),
                OP_BRANCH_CONDITIONAL => {
                    let m = merge.take().filter(|&m| o[2] == m && o[1] != m)?;
                    let c = one(&vals, o[0])?;
                    let both = match under {
                        Some(u) => self.emit(OP_LOGICAL_AND, decls.bool_ty, &[u, c])?,
                        None => c,
                    };
                    conds.insert(o[1], Some(both));
                    conds.insert(m, under);
                    heads.insert(m, (c, here));
                }
                // Forward to a merge block already met: no loop, no early way out.
                OP_BRANCH => heads.contains_key(&o[0]).then_some(())?,
                OP_PHI => {
                    let &(c, head) = heads.get(&here)?;
                    let [a, from_a, b, from_b] = o[2..] else { return None };
                    let (then, other) = match (from_a == head, from_b == head) {
                        (false, true) => (a, b),
                        (true, false) => (b, a),
                        _ => return None,
                    };
                    let v = self.select(o[0], c, &get(&vals, then), &get(&vals, other))?;
                    vals.insert(o[1], v);
                }
                OP_TO_PTR => _ = physical.insert(o[1], (o[0], one(&vals, o[2])?)),
                OP_ACCESS_CHAIN => {
                    let base = classes.get(&o[2]).or(decls.variables.get(&o[2])).copied()?;
                    let mut rest = o[2..].to_vec();
                    for id in &mut rest {
                        *id = one(&vals, *id)?;
                    }
                    let id = self.emit(op, o[0], &rest)?;
                    classes.insert(o[1], base);
                    vals.insert(o[1], Val::Id(id));
                }
                OP_LOAD => {
                    // Volatile, made visible and the like ask for a place of their own.
                    if !matches!(o[3..], [] | [memory_access::ALIGNED, _]) {
                        return None;
                    }
                    let id = if let Some(&(ty, mut addr)) = physical.get(&o[2]) {
                        let is_title = !self.guard.contains(&addr);
                        self.title |= is_title;
                        if let Some(c) = under {
                            addr = self.emit(OP_SELECT, decls.u64_ty, &[c, addr, self.zeros])?;
                        }
                        let ptr = self.emit(OP_TO_PTR, ty, &[addr])?;
                        self.emit_inner(op, o[0], &[&[ptr], &o[3..]].concat(), is_title)?
                    } else {
                        let class = classes.get(&o[2]).or(decls.variables.get(&o[2])).copied()?;
                        if class == StorageClass::Private as u32 && decls.variables.contains_key(&o[2]) {
                            self.private.push(o[2]);
                        } else if class != StorageClass::StorageBuffer as u32 || under != cond {
                            return None;
                        }
                        let id = self.emit(op, o[0], &[&[one(&vals, o[2])?], &o[3..]].concat())?;
                        if class == StorageClass::Private as u32 && o[0] == decls.u64_ty {
                            self.guard.insert(id);
                        }
                        id
                    };
                    vals.insert(o[1], Val::Id(id));
                }
                OP_CALL => {
                    let args: Vec<Val> = o[3..].iter().map(|&a| get(&vals, a)).collect();
                    let v = self.call(o[2], &args, under)?;
                    vals.insert(o[1], v);
                }
                OP_CONSTRUCT if decls.structs.contains_key(&o[0]) => {
                    let members = o[2..].iter().map(|&m| one(&vals, m)).collect::<Option<_>>()?;
                    vals.insert(o[1], Val::Struct(members));
                }
                OP_COMPOSITE_EXTRACT if matches!(vals.get(&o[2]), Some(Val::Struct(_))) => {
                    let Some(Val::Struct(members)) = vals.get(&o[2]) else { return None };
                    let v = *members.get(*o.get(3)? as usize).filter(|_| o.len() == 4)?;
                    vals.insert(o[1], Val::Id(v));
                }
                OP_RETURN_VALUE => return (under == cond).then(|| get(&vals, o[0])),
                _ => {
                    let pure = match op {
                        OP_EXT_INST => o[2] == decls.glsl && !GLSL_WRITES.contains(&o[3]),
                        // Vectors and composites, conversions, arithmetic, logic, bits.
                        _ => matches!(op, 77..=84 | 109..=117 | 124 | 126..=205),
                    };
                    let mut words = o.to_vec();
                    let mut whole = pure;
                    whole &= rewrite_values(op, &mut words, |id| match get(&vals, id) {
                        Val::Id(id) => id,
                        Val::Struct(_) => {
                            whole = false;
                            id
                        }
                    });
                    if !whole {
                        return None;
                    }
                    let id = self.emit(op, words[0], &words[2..])?;
                    vals.insert(o[1], Val::Id(id));
                }
            }
        }
        None
    }
}
