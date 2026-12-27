//! `VICTORY_BOUNDS_UNSWITCH` (`=1` or `=outer`; unset: `outer` for compute programs, `=0` off; keyed): an innermost loop that tests the sizes of views it does not change is
//! emitted twice, and one test before it picks the copy without those tests.
//!
//! A guarded load asks `end <= size` with a constant `end`. For a view bound outside the loop the answer never changes,
//! and the compare already stands before the loop, but NVIDIA's compiler makes it again at every use: 48 `UISETP` and 58
//! `USEL` of the 466 instructions of the march loop of `CS_Gather_Classified_*` (`30c0886e`, `390928c0`; w309).
//!
//! ```text
//! Q:  fast = (size_1 >= largest end_1) & (size_2 >= largest end_2) & ...;  OpSelectionMerge M;  OpBranchConditional fast F S
//! F..: the loop with every such condition `true`;  Mf: its merge, to M
//! S..: the loop as it was;                         Ms: its merge, to M
//! M:  the code after the loop, with a phi for every value the loop hands on
//! ```
//!
//! The test is exact: the fast copy runs only where every condition it drops is true, so a view one byte short takes the
//! loop as it was, guards and all. No load moves.
//!
//! A condition counts when it is `constant <= size` in one of its unsigned spellings, a conjunction of those, or one of
//! them over `row_ok ? size : 0`; `size` must be computed before the loop. [`run`] refuses a loop with a second way in or
//! out, one with barriers, subgroup operations, implicit derivatives or calls (lanes may take different copies), one under
//! [`MIN_SITES`] uses, over [`MAX_INSTS`] instructions or over [`MAX_BOUNDS`] sizes.
//!
//! `=outer`: the outermost loop that qualifies is copied, with the loops in it, up to [`MAX_OUTER`] instructions. The march
//! loops hold most of the tests and are not innermost. One view that is absent would send the whole dispatch to the loop as it
//! was, so only sizes the loop tests on every trip are asked for; a view read on a side path alone keeps its tests. A loop
//! with subgroup operations is copied when every size asked for is the same in all lanes ([`uniform`]).
//!
//! Runs after [`super::known_range`], when the guards are inlined and variables are phis, and before
//! [`super::zero_redirect`], which would turn the branches of both copies into address selects.

use std::collections::{BTreeMap, HashMap, HashSet};

use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, Inst, ModMeta, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID, OP_FUNCTION, OP_FUNCTION_END,
    OP_LABEL, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_SELECT, OP_SELECTION_MERGE, OP_SWITCH, OP_UGT_EQ, OP_ULE,
    OP_ULT, build_cfg, def_id, encode, find_functions, lca, ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};

use crate::module::Stage;

const OP_UGT: u32 = Op::UGreaterThan as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_NOT: u32 = Op::LogicalNot as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_PARAMETER: u32 = Op::FunctionParameter as u32;
const OP_UNREACHABLE: u32 = 255;
const OP_EXTRACT: u32 = Op::CompositeExtract as u32;
const NON_UNIFORM: u32 = 5300;

/// Uses of dropped conditions below which a second copy is not worth its code.
const MIN_SITES: usize = 8;
/// Instructions of the largest loop copied.
const MAX_INSTS: usize = 4000;
/// The same for [`Mode::Outer`], the loops inside counted.
const MAX_OUTER: usize = 12_000;
/// Sizes the entry test compares at most.
const MAX_BOUNDS: usize = 16;
/// Loops copied in one module at most.
const MAX_LOOPS: usize = 8;
/// Conjunctions and selects followed below a condition.
const MAX_DEPTH: usize = 8;

/// Which loops are copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Loops that hold no other.
    Inner,
    /// The outermost that qualifies; only sizes it tests on every trip.
    Outer,
}

/// Unset: compute programs only, the ones priced (w363: five fog and sky kernels, 1.43 -> 1.36 ms a frame in sum).
fn mode(stage: Stage) -> Option<Mode> {
    let Ok(v) = std::env::var("VICTORY_BOUNDS_UNSWITCH") else {
        return (stage == Stage::Compute).then_some(Mode::Outer);
    };
    match v.trim() {
        "1" => Some(Mode::Inner),
        "outer" => Some(Mode::Outer),
        _ => None,
    }
}

/// `VICTORY_BOUNDS_UNSWITCH_MIN_PCT=<pct>` (default unset = no density floor; keyed):
/// refuse to clone a loop unless `sites * 100 >= (merge - head) * pct`.
/// Prevents cloning giant loops (e.g. `e93df6716fe499af`: two 7.4k-line loops cloned for
/// 13 dropped `OpSelect`s each) while keeping dense unswitches (e.g. `30c0886e`).
fn min_pct() -> usize {
    std::env::var("VICTORY_BOUNDS_UNSWITCH_MIN_PCT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// Copies the loops, then folds what the constant conditions of the fast copies decide.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    let Some(mode) = mode(stage) else { return };
    let (out, loops) = run_min_pct(spirv, mode, min_pct());
    if loops == 0 {
        return;
    }
    tracing::debug!(loops, "loops unswitched on their view bounds");
    *spirv = out;
    super::known_range::apply(spirv);
    if super::const_branches::enabled()
        && let Some(folded) = super::const_branches::fold(spirv)
    {
        *spirv = folded;
    }
}

/// The module with its loops unswitched, and how many were. The dropped conditions are the constant `true`, not folded yet.
#[cfg(test)]
pub(super) fn run(bytes: &[u8], mode: Mode) -> (Vec<u8>, usize) {
    run_min_pct(bytes, mode, 0)
}

/// Same as [`run`], refusing loops where `sites * 100 < (merge - head) * min_pct`.
pub(super) fn run_min_pct(bytes: &[u8], mode: Mode, min_pct: usize) -> (Vec<u8>, usize) {
    let (mut cur, mut loops, mut done) = (bytes.to_vec(), 0, HashSet::new());
    while loops < MAX_LOOPS
        && let Some(next) = round(&cur, mode, min_pct, &mut done)
    {
        cur = next;
        loops += 1;
    }
    (cur, loops)
}

/// The first loop not in `done` (header labels) that qualifies, copied.
fn round(bytes: &[u8], mode: Mode, min_pct: usize, done: &mut HashSet<u32>) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let m = Code::new(&w, &insts);
    for (start, end) in find_functions(&insts) {
        let mut cfg = None;
        for at in (start..end).filter(|&i| insts[i].op == OP_LOOP_MERGE) {
            let head = (start..at).rev().find(|&i| insts[i].op == OP_LABEL)?;
            // Whatever comes of it, once is enough.
            if !done.insert(m.ops(head)[0]) {
                continue;
            }
            let Some(&merge) = m.labels.get(&m.ops(at)[0]).filter(|&&x| x > at && x < end) else { continue };
            let within: Vec<usize> = (at + 1..merge).filter(|&i| insts[i].op == OP_LOOP_MERGE).collect();
            let fits = match mode {
                Mode::Inner => merge - head <= MAX_INSTS && within.is_empty(),
                Mode::Outer => merge - head <= MAX_OUTER,
            };
            if !fits {
                continue;
            }
            let Some(shape) = m.shape(start, end, head, merge, mode) else { continue };
            if cfg.is_none() {
                cfg = Some(build_cfg(&w, &insts, start, end)?);
            }
            let Some(plan) = cfg.as_ref().and_then(|cfg| m.plan(cfg, &shape, mode, min_pct, m.ops(at)[1])) else { continue };
            if let Some((out, copy)) = m.rebuild(&shape, &plan) {
                done.insert(copy[&m.ops(head)[0]]);
                // The loops inside went with it: neither of their two copies is copied again.
                for i in within {
                    let inner = (head..i).rev().find(|&i| insts[i].op == OP_LABEL)?;
                    done.extend([m.ops(inner)[0], copy[&m.ops(inner)[0]]]);
                }
                return Some(to_bytes(&out));
            }
        }
    }
    None
}

/// What an operation needs of the lanes beside its own, so that they must not be in another copy of the loop. Every
/// extension's operation is taken for one.
fn needs_other_lanes(op: u32) -> bool {
    matches!(op,
        57 // OpFunctionCall: whatever it calls
        | 87 | 89 | 91 | 93 | 305 | 307 | 309 | 311 // samples with an implicit level
        | 105 // OpImageQueryLod
        | 207..=215 // derivatives
        | 224 // OpControlBarrier
        | 261..=271 | 333..=366 // group and subgroup operations
        | 4096..)
}

/// Subgroup operations: right in either copy when the whole subgroup is in it.
fn subgroup(op: u32) -> bool {
    matches!(op, 333..=366)
}

/// `size >= least`, as the module spells it.
#[derive(Clone, Copy)]
struct Bound {
    size: u32,
    least: u32,
    op: u32,
    /// The compare's constant, and whether it is the first operand.
    constant: u32,
    first: bool,
}

/// A loop with one way in and one way out, as instruction indices.
struct Shape {
    start: usize,
    end: usize,
    /// The labels of the header and of the merge block; the loop is what lies between.
    head: usize,
    merge: usize,
    /// The label of the block that enters the loop.
    pre: u32,
    /// Merge blocks inside the loop nothing reaches, laid out elsewhere (`OpLabel`, `OpUnreachable`).
    stubs: Vec<u32>,
    /// It holds subgroup operations: every lane must take the same copy.
    together: bool,
}

struct Plan {
    /// The conditions that hold in the fast copy.
    known: HashSet<u32>,
    /// One compare a size.
    tests: Vec<Bound>,
    /// Values of the loop used after it, with their types.
    live: BTreeMap<u32, u32>,
}

struct Code<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    meta: ModMeta,
    /// Instruction of each value and of each label of the functions.
    defs: HashMap<u32, usize>,
    labels: HashMap<u32, usize>,
}

impl<'a> Code<'a> {
    fn new(w: &'a [u32], insts: &'a [Inst]) -> Code<'a> {
        let meta = scan_meta(w, insts);
        let (mut defs, mut labels) = (HashMap::new(), HashMap::new());
        for (k, &i) in insts.iter().enumerate().skip(meta.first_fn_inst) {
            if i.op == OP_LABEL {
                labels.insert(ops_of(w, i)[0], k);
            } else if let Some(id) = def_id(w, i) {
                defs.insert(id, k);
            }
        }
        Code { w, insts, meta, defs, labels }
    }

    fn ops(&self, i: usize) -> &'a [u32] {
        ops_of(self.w, self.insts[i])
    }

    /// The blocks an instruction names, phis apart. Of a switch every word: a literal can only cause a refusal.
    fn targets(&self, i: usize) -> &'a [u32] {
        let o = self.ops(i);
        match self.insts[i].op {
            OP_BRANCH | OP_SELECTION_MERGE => &o[..1],
            OP_BRANCH_CONDITIONAL => &o[1..3],
            OP_LOOP_MERGE => &o[..2],
            OP_SWITCH => &o[1..],
            _ => &[],
        }
    }

    fn shape(&self, start: usize, end: usize, head: usize, merge: usize, mode: Mode) -> Option<Shape> {
        let (head_id, merge_id) = (self.ops(head)[0], self.ops(merge)[0]);
        let inside = |i: usize| (head..merge).contains(&i);
        let within = |t: u32| self.labels.get(&t).is_some_and(|&l| inside(l));
        let (mut pre, mut block, mut together) = (None, 0, false);
        let (mut stubs, mut others) = (HashSet::new(), HashSet::new());
        for i in start..end {
            let op = self.insts[i].op;
            if op == OP_LABEL {
                block = self.ops(i)[0];
            }
            if inside(i) {
                if mode == Mode::Outer && subgroup(op) {
                    together = true;
                } else if op == OP_SWITCH || needs_other_lanes(op) {
                    return None;
                }
                for &t in self.targets(i).iter().filter(|&&t| t != merge_id && !within(t)) {
                    let at = *self.labels.get(&t)?;
                    if self.insts[at + 1].op != OP_UNREACHABLE {
                        return None;
                    }
                    stubs.insert(t);
                }
                continue;
            }
            for (k, &t) in self.targets(i).iter().enumerate() {
                others.insert(t);
                if t == merge_id || (within(t) && t != head_id) {
                    return None;
                }
                if t != head_id {
                    continue;
                }
                match op {
                    OP_BRANCH | OP_BRANCH_CONDITIONAL if pre.is_none() => pre = Some(block),
                    // The header is also the merge block of what comes before it.
                    OP_SELECTION_MERGE => {}
                    OP_LOOP_MERGE if k == 0 => {}
                    _ => return None,
                }
            }
        }
        if !stubs.is_disjoint(&others) {
            return None;
        }
        let mut stubs: Vec<u32> = stubs.into_iter().collect();
        stubs.sort_unstable();
        Some(Shape { start, end, head, merge, pre: pre?, stubs, together })
    }

    /// What to test and to drop; `next` is the loop's continue target.
    fn plan(&self, cfg: &FnCfg, s: &Shape, mode: Mode, min_pct: usize, next: u32) -> Option<Plan> {
        // The checks among the conditions, and where each is used.
        let mut checks: BTreeMap<u32, (Vec<Bound>, Vec<usize>)> = BTreeMap::new();
        let mut refused: HashSet<u32> = HashSet::new();
        for i in s.head + 1..s.merge {
            let o = self.ops(i);
            let conditions = match self.insts[i].op {
                OP_SELECT | OP_NOT => &o[2..3],
                OP_LOGICAL_AND | OP_LOGICAL_OR => &o[2..4],
                OP_BRANCH_CONDITIONAL => &o[..1],
                _ => continue,
            };
            for &c in conditions {
                if let Some((_, sites)) = checks.get_mut(&c) {
                    sites.push(i);
                } else if !refused.contains(&c) {
                    let mut needs = Vec::new();
                    if !self.needs(s, c, MAX_DEPTH, &mut needs) || !needs.iter().all(|b| self.dominates(cfg, self.source(s, b.size), s.pre)) {
                        refused.insert(c);
                        continue;
                    }
                    checks.insert(c, (needs, vec![i]));
                }
            }
        }
        if mode == Mode::Outer {
            let next = self.block(cfg, *self.labels.get(&next)?)?;
            let every_trip = |i: usize| self.block(cfg, i).is_some_and(|b| lca(cfg, b, next) == b);
            let asked: HashSet<u32> = checks
                .values()
                .filter(|(_, sites)| sites.iter().any(|&i| every_trip(i)))
                .flat_map(|(needs, _)| needs.iter().map(|b| b.size))
                .collect();
            let asked = if s.together { self.uniform(s, asked) } else { asked };
            checks.retain(|_, (needs, _)| needs.iter().all(|b| asked.contains(&b.size)));
        }
        let mut tests: BTreeMap<u32, Bound> = BTreeMap::new();
        for &b in checks.values().flat_map(|(needs, _)| needs) {
            let widest = tests.entry(b.size).or_insert(b);
            if widest.least < b.least {
                *widest = b;
            }
        }
        let sites: usize = checks.values().map(|(_, sites)| sites.len()).sum();
        if sites < MIN_SITES || tests.is_empty() || tests.len() > MAX_BOUNDS {
            return None;
        }
        if min_pct > 0 && sites.saturating_mul(100) < (s.merge - s.head).saturating_mul(min_pct) {
            return None;
        }
        Some(Plan { known: checks.into_keys().collect(), tests: tests.into_values().collect(), live: self.live(s)? })
    }

    /// Adds to `out` what must hold for the condition `id` to be true; `false` when it is no bounds check of this kind.
    fn needs(&self, s: &Shape, id: u32, depth: usize, out: &mut Vec<Bound>) -> bool {
        let Some(&at) = self.defs.get(&id).filter(|_| depth > 0) else { return false };
        let (op, o) = (self.insts[at].op, self.ops(at));
        match op {
            OP_COPY_OBJECT => return self.needs(s, o[2], depth - 1, out),
            OP_LOGICAL_AND => return self.needs(s, o[2], depth - 1, out) && self.needs(s, o[3], depth - 1, out),
            OP_ULE | OP_ULT | OP_UGT_EQ | OP_UGT => {}
            _ => return false,
        }
        let first = matches!(op, OP_ULE | OP_ULT);
        let (constant, size) = if first { (o[2], o[3]) } else { (o[3], o[2]) };
        let least = self.constant(constant).and_then(|c| c.checked_add(u32::from(matches!(op, OP_ULT | OP_UGT))));
        least.is_some_and(|least| self.reaches(s, Bound { size, least, op, constant, first }, depth, out))
    }

    /// The same for `size >= least`.
    fn reaches(&self, s: &Shape, b: Bound, depth: usize, out: &mut Vec<Bound>) -> bool {
        if b.least == 0 {
            return true;
        }
        let Some(&at) = self.defs.get(&b.size) else { return false };
        let o = self.ops(at);
        // `row_ok ? size : 0`, with `least` over 0.
        if self.insts[at].op == OP_SELECT && depth > 0 && self.constant(o[4]) == Some(0) {
            let mark = out.len();
            if self.needs(s, o[2], depth - 1, out) && self.reaches(s, Bound { size: o[3], ..b }, depth - 1, out) {
                return true;
            }
            out.truncate(mark);
        }
        if at < s.head {
            out.push(b);
            return true;
        }
        // A field, taken in the loop, of a record read before it: the first of its kind stands for all.
        let field = self.insts[at].op == OP_EXTRACT && self.defs.get(&o[2]).is_some_and(|&from| from < s.head);
        if field {
            let same = |i: &usize| self.insts[*i].op == OP_EXTRACT && self.ops(*i)[2..] == o[2..];
            let first = (s.head..=at).find(same).unwrap_or(at);
            out.push(Bound { size: self.ops(first)[1], ..b });
        }
        field
    }

    /// The value from before the loop that `size` is, or is a field of.
    fn source(&self, s: &Shape, size: u32) -> u32 {
        self.field(s, size).map_or(size, |at| self.ops(at)[2])
    }

    /// The instruction that takes `size` from its record, when that stands in the loop.
    fn field(&self, s: &Shape, size: u32) -> Option<usize> {
        self.defs.get(&size).copied().filter(|&at| at >= s.head)
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.meta.const_u32.get(&id).or_else(|| self.meta.const_i32_bits.get(&id)).copied()
    }

    /// The block that holds the instruction `at`, if anything reaches it.
    fn block(&self, cfg: &FnCfg, at: usize) -> Option<usize> {
        let b = cfg.blocks.partition_point(|b| b.2 <= at);
        cfg.blocks.get(b).is_some_and(|x| x.1 <= at && cfg.reachable[b]).then_some(b)
    }

    /// Whether the value `id` can be used at the end of the block `label`.
    fn dominates(&self, cfg: &FnCfg, id: u32, label: u32) -> bool {
        let at = |map: &HashMap<u32, usize>, id: u32| map.get(&id).and_then(|&at| self.block(cfg, at));
        match (at(&self.defs, id), at(&self.labels, label)) {
            (Some(a), Some(b)) => lca(cfg, a, b) == a,
            _ => false,
        }
    }

    /// The values of the loop used after it (what the merge block's phis take is theirs); `None` if one cannot go
    /// through a phi.
    fn live(&self, s: &Shape) -> Option<BTreeMap<u32, u32>> {
        let mut live = BTreeMap::new();
        for i in (s.start..s.head).chain(self.after_phis(s)..s.end) {
            if matches!(self.insts[i].op, OP_FUNCTION | OP_PARAMETER | OP_FUNCTION_END | OP_LABEL) {
                continue;
            }
            let known = rewrite_values(self.insts[i].op, &mut self.ops(i).to_vec(), |id| {
                if let Some(&at) = self.defs.get(&id).filter(|&at| (s.head..s.merge).contains(at)) {
                    live.insert(id, self.ops(at)[0]);
                }
                id
            });
            known.then_some(())?;
        }
        for &i in &self.insts[..self.meta.first_fn_inst] {
            let o = ops_of(self.w, i);
            // A phi does not hand the decoration on.
            if i.op == OP_DECORATE && o[1] == NON_UNIFORM && live.contains_key(&o[0]) {
                return None;
            }
        }
        // Booleans, numbers and vectors of them.
        let plain: HashSet<u32> =
            self.insts[..self.meta.first_fn_inst].iter().filter(|i| (20..=23).contains(&i.op)).map(|&i| ops_of(self.w, i)[0]).collect();
        live.values().all(|ty| plain.contains(ty)).then_some(live)
    }

    /// The first instruction of the merge block that is no phi.
    fn after_phis(&self, s: &Shape) -> usize {
        (s.merge + 1..s.end).find(|&i| self.insts[i].op != OP_PHI).unwrap_or(s.end)
    }

    /// The module with both copies, and what each value and label of the loop is called in the fast one.
    fn rebuild(&self, s: &Shape, p: &Plan) -> Option<(Vec<u32>, HashMap<u32, u32>)> {
        let (head, merge) = (self.ops(s.head)[0], self.ops(s.merge)[0]);
        let mut bound = self.w[3];
        let mut fresh = || {
            bound += 1;
            bound - 1
        };
        let [entry, slow_merge, fast_merge] = [fresh(), fresh(), fresh()];
        let mut copy: HashMap<u32, u32> = HashMap::from([(merge, fast_merge)]);
        for i in s.head..s.merge {
            if let Some(id) = def_id(self.w, self.insts[i]) {
                copy.insert(id, fresh());
            }
        }
        for &stub in &s.stubs {
            copy.insert(stub, fresh());
        }
        let globals = &self.insts[..self.meta.first_fn_inst];
        let given = globals.iter().find(|i| i.op == OP_CONSTANT_TRUE).map(|i| self.w[i.at + 2]);
        let yes = given.unwrap_or_else(&mut fresh);
        let in_fast = |id: u32| if p.known.contains(&id) { yes } else { copy.get(&id).copied().unwrap_or(id) };
        let words = |i: usize| self.w[self.insts[i].at..self.insts[i].at + self.insts[i].len].to_vec();
        // The block that enters the loop is the test now; only the header's phis name it.
        let from_entry = |i: usize, w: &mut [u32]| {
            if self.insts[i].op == OP_PHI {
                w[3..].chunks_mut(2).filter(|pair| pair[1] == s.pre).for_each(|pair| pair[1] = entry);
            }
        };

        // The test, and the fast copy behind it.
        let mut fast: Vec<u32> = encode(OP_LABEL, &[entry]);
        let mut all = None;
        for t in &p.tests {
            let size = self.field(s, t.size).map_or(t.size, |at| {
                let (o, id) = (self.ops(at), fresh());
                fast.extend(encode(OP_EXTRACT, &[&[o[0], id][..], &o[2..]].concat()));
                id
            });
            let ok = fresh();
            let (a, b) = if t.first { (t.constant, size) } else { (size, t.constant) };
            fast.extend(encode(t.op, &[self.meta.bool_ty, ok, a, b]));
            all = Some(match all {
                None => ok,
                Some(so_far) => {
                    let both = fresh();
                    fast.extend(encode(OP_LOGICAL_AND, &[self.meta.bool_ty, both, so_far, ok]));
                    both
                }
            });
        }
        fast.extend(encode(OP_SELECTION_MERGE, &[merge, 0]));
        fast.extend(encode(OP_BRANCH_CONDITIONAL, &[all?, copy[&head], head]));
        for i in s.head..s.merge {
            let mut w = words(i);
            if self.insts[i].op == OP_LABEL {
                w[1] = copy[&w[1]];
            } else if self.insts[i].op == OP_SELECT && p.known.contains(&w[3]) {
                // Keep the result id (including decorations), but remove the
                // select itself. known_range redirects uses and leaves dead
                // instructions behind, and may be disabled independently.
                w = encode(OP_COPY_OBJECT, &[w[1], copy[&w[2]], in_fast(w[4])]);
            } else {
                rewrite_values(self.insts[i].op, &mut w[1..], in_fast).then_some(())?;
                if let Some(id) = def_id(self.w, self.insts[i]) {
                    w[2] = copy[&id];
                }
                from_entry(i, &mut w);
            }
            fast.extend(w);
        }

        // The merge blocks: each copy's own, then the old one, which joins them.
        let mut slow_out = encode(OP_LABEL, &[slow_merge]);
        let mut fast_out = encode(OP_LABEL, &[fast_merge]);
        let mut joined = encode(OP_LABEL, &[merge]);
        for i in s.merge + 1..self.after_phis(s) {
            let o = self.ops(i);
            let (a, b) = (fresh(), fresh());
            slow_out.extend(encode(OP_PHI, &[&[o[0], a][..], &o[2..]].concat()));
            let mut theirs = [&[o[0], b][..], &o[2..]].concat();
            theirs[2..].iter_mut().for_each(|id| *id = in_fast(*id));
            fast_out.extend(encode(OP_PHI, &theirs));
            joined.extend(encode(OP_PHI, &[o[0], o[1], a, slow_merge, b, fast_merge]));
        }
        let mut after: HashMap<u32, u32> = HashMap::from([(head, entry)]);
        for (&id, &ty) in &p.live {
            let either = fresh();
            joined.extend(encode(OP_PHI, &[ty, either, id, slow_merge, in_fast(id), fast_merge]));
            after.insert(id, either);
        }
        slow_out.extend(encode(OP_BRANCH, &[merge]));
        fast_out.extend(encode(OP_BRANCH, &[merge]));
        fast.extend(fast_out);
        for stub in &s.stubs {
            fast.extend(encode(OP_LABEL, &[copy[stub]]));
            fast.extend(encode(OP_UNREACHABLE, &[]));
        }

        let mut out = self.w[..5].to_vec();
        for (i, inst) in self.insts.iter().enumerate() {
            if i == self.meta.first_fn_inst && given.is_none() {
                out.extend(encode(OP_CONSTANT_TRUE, &[self.meta.bool_ty, yes]));
            }
            if i == s.head {
                out.append(&mut fast);
            }
            if i == s.merge {
                out.append(&mut slow_out);
                out.append(&mut joined);
            }
            if (s.merge..self.after_phis(s)).contains(&i) {
                continue;
            }
            let mut w = words(i);
            if (s.head..s.merge).contains(&i) {
                if inst.op != OP_LABEL {
                    rewrite_values(inst.op, &mut w[1..], |id| if id == merge { slow_merge } else { id }).then_some(())?;
                    from_entry(i, &mut w);
                }
            } else if (s.start..s.end).contains(&i) && !matches!(inst.op, OP_FUNCTION | OP_PARAMETER | OP_LABEL) {
                rewrite_values(inst.op, &mut w[1..], |id| after.get(&id).copied().unwrap_or(id)).then_some(())?;
            }
            out.extend_from_slice(&w);
            if matches!(inst.op, OP_DECORATE | OP_DECORATE_ID)
                && let Some(&id) = copy.get(&w[1])
            {
                w[1] = id;
                out.extend(w);
            }
        }
        out[3] = bound;
        Some((out, copy))
    }
}

#[path = "bounds_unswitch_uniform.rs"]
mod uniform;

#[cfg(test)]
#[path = "bounds_unswitch_tests.rs"]
mod tests;
