//! `VICTORY_ZERO_REDIRECT` (default on, `=0` = the branches; keyed): a refused load reads a page of zeros instead of
//! being skipped.
//!
//! A guarded load is `if (ok) { loads } else 0`, and a constant buffer's rows are masked once more by the view's own
//! size, `row_ok ? component : 0`. NVIDIA's compiler turns the first into a predicated load and a predicated `R = 0` per
//! component, the second into a select per component, and where `ok` is a uniform predicate it copies it into an ordinary
//! one before every single one of them: a quarter of the longest path of `CS_Gather_Classified_2` (2026-12-25).
//! A load that always runs, through `ok ? base : zeros`, gives the same words: two selects for a group of loads.
//!
//! - [`run`] first merges `if (ok) { loads }` whose phis are 0 on the other side, when the phis hold at least
//!   [`least`] dwords (below that the two halves of the address cost as much as the zeros they replace);
//! - then drops the per-component masks of a load all of whose parts go through one condition, and puts that condition on
//!   the load's address.
//!
//! The zeros are the guard table's own unused bytes between its header and the flat table
//! ([`victory_shader::guard_flat::ZEROS_AT`]), whose address `main`'s entry block has loaded. A module without that load
//! has no guard of this form and is left alone; so is every function but `main`.

use std::collections::{HashMap, HashSet};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_BITCAST, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_LABEL, OP_LOOP_MERGE,
    OP_SELECT, OP_SELECTION_MERGE, OP_SWITCH, def_id, encode, find_functions, ops_of, rewrite_values, scan_meta, to_bytes,
    to_words,
};

const OP_PHI: u32 = Op::Phi as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;

/// The memory operand `Aligned`, alone.
const ALIGNED: u32 = 2;

/// Constant offsets past the selected base stay inside the zeros with the widest load after them.
const MAX_OFFSET: u64 = (ZEROS_BYTES - 64) as u64;

/// The dwords a group's phis must hold to be merged.
fn least() -> usize {
    std::env::var("VICTORY_ZERO_REDIRECT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_ZERO_REDIRECT") && super::ptr_flat::enabled()
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv, least())
    {
        *spirv = out;
    }
}

/// Both rewrites of `main`; `None` when nothing changed.
pub(super) fn run(bytes: &[u8], least: usize) -> Option<Vec<u8>> {
    let merged = rewrite(bytes, |m| m.merge_groups(least));
    let masked = rewrite(merged.as_deref().unwrap_or(bytes), Main::mask_addresses);
    masked.or(merged)
}

fn rewrite(bytes: &[u8], pass: impl FnOnce(&mut Main) -> bool) -> Option<Vec<u8>> {
    let mut main = Main::read(bytes)?;
    pass(&mut main).then(|| main.write())
}

/// `main` of a module, one word vector an instruction, and what the passes ask about it.
pub(super) struct Main {
    head: Vec<u32>,
    tail: Vec<u32>,
    body: Vec<Vec<u32>>,
    bound: u32,
    u64_ty: u32,
    /// The `u64` constants, and the `u32` and `i32` ones' bits.
    wide: HashMap<u32, u64>,
    zeros: HashSet<u32>,
    /// Components of a vector type; anything else counts as one.
    vectors: HashMap<u32, usize>,
    /// Constants to add before the functions.
    consts: Vec<Vec<u32>>,
    /// Index in `body` of the guard header's load.
    header: usize,
    /// The address of the zeros, once something uses it.
    page: Option<u32>,
}

fn op(i: &[u32]) -> u32 {
    i[0] & 0xffff
}

/// The result of an instruction with a type and an id.
fn result(i: &[u32]) -> Option<u32> {
    def_id(i, Inst { op: op(i), at: 0, len: i.len() })
}

impl Main {
    pub(super) fn read(bytes: &[u8]) -> Option<Main> {
        let (w, insts) = to_words(bytes)?;
        let meta = scan_meta(&w, &insts);
        let entry = insts.iter().find(|i| i.op == OP_ENTRY_POINT).map(|&i| ops_of(&w, i)[1])?;
        let (fs, fe) = find_functions(&insts).into_iter().find(|&(fs, _)| ops_of(&w, insts[fs])[1] == entry)?;
        let (mut zeros, mut wide, mut vectors) = (HashSet::new(), HashMap::new(), HashMap::new());
        let (mut storage, mut blocks) = (HashSet::new(), HashSet::new());
        for &i in &insts[..meta.first_fn_inst] {
            let o = ops_of(&w, i);
            match i.op {
                OP_CONSTANT => {
                    if o[2..].iter().all(|&v| v == 0) {
                        zeros.insert(o[1]);
                    }
                    if o[0] == meta.u64_ty && o.len() == 4 {
                        wide.insert(o[1], u64::from(o[2]) | u64::from(o[3]) << 32);
                    }
                }
                OP_NULL => drop(zeros.insert(o[1])),
                OP_CONSTANT_COMPOSITE if o[2..].iter().all(|c| zeros.contains(c)) => drop(zeros.insert(o[1])),
                OP_TYPE_VECTOR => drop(vectors.insert(o[0], o[2] as usize)),
                OP_TYPE_POINTER if o[1] == StorageClass::StorageBuffer as u32 => drop(storage.insert(o[0])),
                OP_VARIABLE if storage.contains(&o[0]) => drop(blocks.insert(o[1])),
                _ => {}
            }
        }
        let body: Vec<Vec<u32>> = insts[fs..=fe].iter().map(|i| w[i.at..i.at + i.len].to_vec()).collect();
        let header = header_load(&body, &blocks, meta.u64_ty, &meta.const_u32)?;
        let (from, to) = (insts[fs].at, insts[fe].at + insts[fe].len);
        // Constants go before the first function, which `head` ends at only when that is `main`.
        (meta.first_fn_inst == fs).then_some(())?;
        Some(Main {
            head: w[..from].to_vec(),
            tail: w[to..].to_vec(),
            bound: w[3],
            u64_ty: meta.u64_ty,
            body,
            wide,
            zeros,
            vectors,
            consts: Vec::new(),
            header,
            page: None,
        })
    }

    pub(super) fn write(mut self) -> Vec<u8> {
        self.head[3] = self.bound;
        let words: Vec<u32> = [self.head, self.consts.concat(), self.body.concat(), self.tail].concat();
        to_bytes(&words)
    }

    /// The guard header's address.
    pub(super) fn header_id(&self) -> u32 {
        self.body[self.header][2]
    }

    /// The next free id, for a pass that makes its own ([`super::resolve_batch`]).
    pub(super) fn bound(&self) -> u32 {
        self.bound
    }

    pub(super) fn set_bound(&mut self, bound: u32) {
        self.bound = bound;
    }

    /// Drops the instruction at `at` of the body; indices stay.
    pub(super) fn clear(&mut self, at: usize) {
        self.body[at].clear();
    }

    /// Puts `words` before the instruction at `at`.
    pub(super) fn put(&mut self, at: usize, words: Vec<u32>) {
        self.body[at].splice(0..0, words);
    }

    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// The address of the zeros: `header + ZEROS_AT`, beside the header's load.
    pub(super) fn page(&mut self) -> u32 {
        if let Some(page) = self.page {
            return page;
        }
        let (at, page) = (self.id(), self.id());
        self.consts.push(encode(OP_CONSTANT, &[self.u64_ty, at, ZEROS_AT as u32, 0]));
        self.page = Some(page);
        // Joined to the load's words: the indices into `body` stay.
        let header = self.body[self.header][2];
        let add = encode(OP_IADD, &[self.u64_ty, page, header, at]);
        self.body[self.header].extend(add);
        page
    }

    /// `cond ? addr : zeros` for the pointer made of `addr`, sharing the selected base of `made`: appends to `out` and
    /// answers the address to use.
    fn selected(
        &mut self,
        addr: u32,
        cond: u32,
        defs: &HashMap<u32, Vec<u32>>,
        made: &mut HashMap<(u32, u32), u32>,
        out: &mut Vec<u32>,
    ) -> u32 {
        let split = defs.get(&addr).filter(|d| op(d) == OP_IADD).and_then(|d| {
            let offset = self.wide.get(&d[4]).filter(|&&c| c <= MAX_OFFSET)?;
            Some((d[3], d[4], *offset))
        });
        let base = split.map_or(addr, |s| s.0);
        let page = self.page();
        let chosen = match made.get(&(base, cond)) {
            Some(&id) => id,
            None => {
                let id = self.id();
                out.extend(encode(OP_SELECT, &[self.u64_ty, id, cond, base, page]));
                made.insert((base, cond), id);
                id
            }
        };
        let Some((_, offset, _)) = split else { return chosen };
        let id = self.id();
        out.extend(encode(OP_IADD, &[self.u64_ty, id, chosen, offset]));
        id
    }

    /// Merges `if (ok) { loads }` into the block before it.
    fn merge_groups(&mut self, least: usize) -> bool {
        let preds = predecessors(&self.body);
        let defs: HashMap<u32, Vec<u32>> =
            self.body.iter().filter(|i| op(i) == OP_IADD).filter_map(|i| Some((result(i)?, i.clone()))).collect();
        let mut targets: HashMap<u32, u32> = HashMap::new();
        for i in &self.body {
            for &t in match op(i) {
                OP_SELECTION_MERGE => &i[1..2],
                OP_LOOP_MERGE => &i[1..3],
                _ => &[],
            } {
                *targets.entry(t).or_default() += 1;
            }
        }
        // Where each merged block's label went, and the value of each phi that is gone.
        let (mut moved, mut values): (HashMap<u32, u32>, HashMap<u32, u32>) = Default::default();
        let (mut label, mut at) = (0, 0);
        while at < self.body.len() {
            if op(&self.body[at]) == OP_LABEL {
                label = self.body[at][1];
            }
            let Some(g) = self.group_at(at, least, &preds, &targets) else {
                at += 1;
                continue;
            };
            let mut made = HashMap::new();
            for k in g.loads.clone() {
                if op(&self.body[k]) != OP_TO_PTR {
                    continue;
                }
                let mut out = Vec::new();
                let addr = self.body[k][3];
                let to = self.selected(addr, g.cond, &defs, &mut made, &mut out);
                self.body[k][3] = to;
                out.extend(&self.body[k]);
                self.body[k] = out;
            }
            // The merge, the branch, the group's label; its branch, the merge block's label and phis.
            for k in (at..g.loads.start).chain(g.loads.end..g.end) {
                self.body[k].clear();
            }
            values.extend(g.values);
            moved.insert(g.merge, label);
            at = g.end;
        }
        if values.is_empty() {
            return false;
        }
        self.rename(&values, &moved);
        true
    }

    /// The group whose merge instruction is at `at`, if it is one.
    fn group_at(
        &self,
        at: usize,
        least: usize,
        preds: &HashMap<u32, Vec<u32>>,
        targets: &HashMap<u32, u32>,
    ) -> Option<Group> {
        let body = &self.body;
        let [merge, branch, then] = body.get(at..at + 3)? else { return None };
        if op(merge) != OP_SELECTION_MERGE || op(branch) != OP_BRANCH_CONDITIONAL || op(then) != OP_LABEL {
            return None;
        }
        let (merge, cond, inside) = (merge[1], branch[1], then[1]);
        // Nothing else may name either label but a phi of a later block, which is renamed.
        let sole = preds.get(&inside)?.len() == 1 && preds.get(&merge)?.len() == 2;
        if branch[2..4] != [inside, merge] || !sole || targets.get(&merge) != Some(&1) || targets.contains_key(&inside) {
            return None;
        }
        let start = at + 3;
        // Ids of the group that are 0 when all its loads read 0, and the pointers made in it.
        let (mut zero, mut pointers, mut loads) = (HashSet::new(), HashSet::new(), 0);
        let mut k = start;
        while op(body.get(k)?) != OP_BRANCH {
            let i = &body[k];
            let id = result(i)?;
            let is_zero = |v: &u32| zero.contains(v) || self.zeros.contains(v);
            let stays_zero = match op(i) {
                OP_TO_PTR => {
                    pointers.insert(id);
                    false
                }
                OP_LOAD if i.get(4) == Some(&ALIGNED) && pointers.contains(&i[3]) => {
                    loads += 1;
                    true
                }
                OP_BITCAST | OP_COMPOSITE_EXTRACT | OP_UCONVERT | OP_SHL | OP_SHR => is_zero(&i[3]),
                OP_AND => is_zero(&i[3]) || is_zero(&i[4]),
                OP_CONSTRUCT => i[3..].iter().all(is_zero),
                OP_IADD => false,
                _ => return None,
            };
            if stays_zero {
                zero.insert(id);
            }
            k += 1;
        }
        let end = k;
        let (out, after) = (&body[k], body.get(k + 1)?);
        if loads == 0 || out[1] != merge || op(after) != OP_LABEL || after[1] != merge {
            return None;
        }
        let (mut values, mut dwords) = (Vec::new(), 0);
        k += 2;
        while op(body.get(k)?) == OP_PHI {
            let phi = &body[k];
            let [a, from_a, b, from_b] = phi[3..] else { return None };
            // The other edge is the block before, whatever a merge above has made of its name.
            let (value, other) = match (from_a == inside, from_b == inside) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => return None,
            };
            if !zero.contains(&value) || !self.zeros.contains(&other) {
                return None;
            }
            dwords += self.vectors.get(&phi[1]).copied().unwrap_or(1);
            values.push((phi[2], value));
            k += 1;
        }
        if dwords < least.max(1) {
            return None;
        }
        Some(Group { cond, merge, loads: start..end, end: k, values })
    }

    /// Uses of `values`' keys become their values, and phis name the block a label went into.
    pub(super) fn rename(&mut self, values: &HashMap<u32, u32>, moved: &HashMap<u32, u32>) {
        fn follow(map: &HashMap<u32, u32>, mut id: u32) -> u32 {
            while let Some(&to) = map.get(&id) {
                id = to;
            }
            id
        }
        for words in &mut self.body {
            let mut at = 0;
            // One entry can hold several instructions by now.
            while at < words.len() {
                let len = (words[at] >> 16) as usize;
                let (code, ops) = (words[at] & 0xffff, &mut words[at + 1..at + len]);
                let known = rewrite_values(code, ops, |id| follow(values, id));
                debug_assert!(known, "opcode {code}");
                if code == OP_PHI {
                    for pair in ops[2..].as_chunks_mut::<2>().0.iter_mut() {
                        pair[1] = follow(moved, pair[1]);
                    }
                }
                at += len;
            }
        }
    }

    /// `ok ? part : 0` over every part of a load becomes a load from `ok ? address : zeros`.
    fn mask_addresses(&mut self) -> bool {
        #[allow(clippy::type_complexity)] let (mut defs, mut place, mut uses): (HashMap<u32, Vec<u32>>, HashMap<u32, usize>, HashMap<u32, Vec<usize>>) =
            Default::default();
        for (k, i) in self.body.iter().enumerate() {
            if let Some(id) = result(i) {
                defs.insert(id, i.clone());
                place.insert(id, k);
            }
            let mut ops = i[1..].to_vec();
            let known = rewrite_values(op(i), &mut ops, |id| {
                uses.entry(id).or_default().push(k);
                id
            });
            if !known {
                return false;
            }
        }
        // By the pointer's place: the condition; by the select's id: the part it masked.
        let (mut conds, mut values): (HashMap<usize, u32>, HashMap<u32, u32>) = Default::default();
        for i in &self.body {
            if op(i) != OP_LOAD || i.get(4) != Some(&ALIGNED) {
                continue;
            }
            let (load, pointer) = (i[2], i[3]);
            let Some(&made) = place.get(&pointer).filter(|&&k| op(&self.body[k]) == OP_TO_PTR) else { continue };
            if uses.get(&pointer).map_or(0, Vec::len) != 1 {
                continue;
            }
            let Some((cond, masked)) = self.one_mask(load, &uses) else { continue };
            // Both dominate the masks, so the earlier one dominates the other.
            let before = place.get(&cond).is_none_or(|&c| c < made);
            if before && masked.len() >= 2 {
                conds.insert(made, cond);
                values.extend(masked);
            }
        }
        if conds.is_empty() {
            return false;
        }
        let mut made = HashMap::new();
        for k in 0..self.body.len() {
            if op(&self.body[k]) == OP_LABEL {
                made.clear();
            }
            if let Some(&cond) = conds.get(&k) {
                let mut out = Vec::new();
                let to = self.selected(self.body[k][3], cond, &defs, &mut made, &mut out);
                self.body[k][3] = to;
                out.extend(&self.body[k]);
                self.body[k] = out;
            } else if self.body[k].len() == 6 && op(&self.body[k]) == OP_SELECT && values.contains_key(&self.body[k][2]) {
                self.body[k].clear();
            }
        }
        self.rename(&values, &HashMap::new());
        true
    }

    /// The one condition every use of `load`'s parts is masked by, with `(select, part)` pairs.
    fn one_mask(&self, load: u32, uses: &HashMap<u32, Vec<usize>>) -> Option<(u32, Vec<(u32, u32)>)> {
        let (mut cond, mut masked) = (None, Vec::new());
        let mut parts = vec![load];
        while let Some(part) = parts.pop() {
            for &k in uses.get(&part).into_iter().flatten() {
                let i = &self.body[k];
                match op(i) {
                    OP_COMPOSITE_EXTRACT | OP_BITCAST => parts.push(i[2]),
                    OP_SELECT if i[4] == part && self.zeros.contains(&i[5]) => {
                        if *cond.get_or_insert(i[3]) != i[3] {
                            return None;
                        }
                        masked.push((i[2], part));
                    }
                    _ => return None,
                }
            }
        }
        Some((cond?, masked))
    }
}

/// `if (cond) { loads }` in `body`, up to the end of the phis after it.
struct Group {
    cond: u32,
    merge: u32,
    loads: std::ops::Range<usize>,
    end: usize,
    /// Phi and the value it takes from the group.
    values: Vec<(u32, u32)>,
}

/// The place of `main`'s load of the guard header's address in its entry block: `block[0][POINTER_CHECK_SLOT]`.
fn header_load(body: &[Vec<u32>], blocks: &HashSet<u32>, u64_ty: u32, consts: &HashMap<u32, u32>) -> Option<usize> {
    let first = body.iter().position(|i| op(i) == OP_LABEL)?;
    let (mut roots, mut slots) = (blocks.clone(), HashSet::new());
    for (k, i) in body.iter().enumerate().skip(first + 1) {
        match op(i) {
            OP_LABEL => return None,
            OP_ACCESS_CHAIN if roots.contains(&i[3]) => {
                if i.last().and_then(|c| consts.get(c)) == Some(&victory_shader::emit::POINTER_CHECK_SLOT) {
                    slots.insert(i[2]);
                } else {
                    roots.insert(i[2]);
                }
            }
            OP_LOAD if i[1] == u64_ty && slots.contains(&i[3]) => return Some(k),
            _ => {}
        }
    }
    None
}

/// The blocks that branch to each label, one entry an edge.
fn predecessors(body: &[Vec<u32>]) -> HashMap<u32, Vec<u32>> {
    let (mut preds, mut label): (HashMap<u32, Vec<u32>>, u32) = Default::default();
    for i in body {
        let to: Vec<u32> = match op(i) {
            OP_LABEL => {
                label = i[1];
                continue;
            }
            OP_BRANCH => vec![i[1]],
            OP_BRANCH_CONDITIONAL => i[2..4].to_vec(),
            OP_SWITCH => std::iter::once(i[2]).chain(i[3..].as_chunks::<2>().0.iter().map(|p| p[1])).collect(),
            _ => continue,
        };
        for t in to {
            preds.entry(t).or_default().push(label);
        }
    }
    preds
}

#[cfg(test)]
#[path = "tests_zero_redirect.rs"]
mod tests;
