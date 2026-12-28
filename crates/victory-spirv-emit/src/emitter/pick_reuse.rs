//! `VICTORY_SAMPLER_PICK_REUSE=1` (default off; keyed): one sampler index for every sample that takes the same sampler.
//!
//! [`super::sampler_pick`] hashes the four words of an S# at every sample. [`super::late_gvn`] already merges a hash that an
//! equal one dominates, so no such repeat is left (census of 2026-12-26: 0 of 8,541 in 1,643 cached modules). What is
//! left are equal hashes that do not dominate each other: every sample tests the dimension of its view and hashes in both
//! arms, samples stand behind conditions one after another, and the hash sits in the waterfall loop of its image although
//! the words do not change there. The console samples from four SGPRs and does none of this.
//!
//! [`run`] numbers the values of `main` and keeps one hash per number, at the nearest block above all its uses:
//!
//! - Pure arithmetic is numbered as `late_gvn` does. Loads get a number only in a module that writes no memory
//!   ([`Module::quiet`]) and whose native program does not ask for fresh memory: elsewhere the words may be rewritten
//!   between two samples, and only samples of the very same word values share a hash.
//! - The hash moves up only where it saves something: two of its uses follow each other on one path, or a loop is left, or
//!   every path makes it anyway. Otherwise the uses are split by the arm they are in and each part is tried again.
//! - What the hash needs and is not made above the new place is copied there. Nothing copied can fault: arithmetic, the
//!   root parameters at constant places, a title load through `ok ? base : zeros` ([`super::zero_redirect`]), and a guard
//!   helper that reads nothing but the guard's own table.
//! - Out of a loop only under the register cap of the other hoists ([`super::licm_budget::regs`]).

mod module;

use std::collections::{HashMap, HashSet};

use victory_shader::guard_flat::ZEROS_AT;
use victory_spirv::enums::{StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, Inst, OP_FUNCTION, OP_FUNCTION_END, OP_SELECT, build_cfg, def_id, encode, lca, merge_insert_pos, ops_of,
    rewrite_values, to_bytes, to_words,
};
use self::module::Module;
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};

const OP_AND: u32 = Op::BitwiseAnd as u32;
const OP_XOR: u32 = Op::BitwiseXor as u32;
const OP_SHR: u32 = Op::ShiftRightLogical as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;

/// The last multiplier of `victory_shader::sampler_state::hash_with`: nothing else multiplies by it.
const LAST_MULTIPLIER: u32 = 0x2C1B_3C6D;

const PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;
const STORAGE: u32 = StorageClass::StorageBuffer as u32;

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_SAMPLER_PICK_REUSE").is_some_and(|v| v == "1")
}

/// `fresh`: the native program asks for memory newer than its caches hold ([`super::read_load_cse::wants_fresh`]).
pub(crate) fn apply(spirv: &mut Vec<u8>, fresh: bool) {
    if enabled()
        && let Some(out) = run(spirv, fresh)
    {
        *spirv = out;
    }
}

/// The module with its equal sampler hashes shared; `None` when it has none to share.
pub(super) fn run(bytes: &[u8], fresh: bool) -> Option<Vec<u8>> {
    let (mut w, insts) = to_words(bytes)?;
    let module = Module::read(&w, &insts, fresh)?;
    let mut main = Main::read(&w, &insts, &module)?;
    let picks = main.picks();
    if picks.is_empty() {
        return None;
    }
    main.loops = Loops::read(bytes, &main);
    for (class, sites) in picks {
        main.share(class, sites);
    }
    let (same, inserts, bound) = (main.same, main.inserts, main.bound);
    if same.is_empty() {
        return None;
    }
    let mut out = w[..5].to_vec();
    out[3] = bound;
    let mut inside = false;
    for (k, &i) in insts.iter().enumerate() {
        inside = inside && i.op != OP_FUNCTION_END || i.op == OP_FUNCTION;
        out.extend(inserts.get(&k).into_iter().flatten().flatten());
        if inside && !rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| same.get(&id).copied().unwrap_or(id)) {
            return None;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    let shared = to_bytes(&out);
    tracing::debug!(shared = same.len(), "equal sampler hashes shared");
    let pure = module.pure;
    let swept = super::guard_coalesce::pure_dce_with(&shared, |op, o| match op {
        OP_LOAD => plain(&o[3..]),
        OP_CALL => pure.contains(&o[2]),
        _ => false,
    });
    Some(swept.unwrap_or(shared))
}

/// No memory operands, or an alignment and nothing else.
fn plain(access: &[u32]) -> bool {
    matches!(access, [] | [memory_access::ALIGNED, _])
}

/// The register estimate of `main`'s loops.
#[derive(Default)]
struct Loops {
    /// Header and blocks, innermost last for any block.
    all: Vec<(usize, HashSet<usize>)>,
    /// Dwords each loop reads from outside, with what was moved out of it.
    live: Vec<usize>,
    cap: Option<usize>,
}

impl Loops {
    fn read(bytes: &[u8], main: &Main<'_>) -> Loops {
        let blocks = &main.cfg.blocks;
        let mut preds = vec![Vec::new(); blocks.len()];
        for (b, to) in main.cfg.succs.iter().enumerate().filter(|b| main.cfg.reachable[b.0]) {
            to.iter().for_each(|&t| preds[t].push(b));
        }
        let mut all: Vec<(usize, HashSet<usize>)> = Vec::new();
        for (h, from) in preds.iter().enumerate() {
            let mut todo: Vec<usize> = from.iter().copied().filter(|&p| main.dominates(h, p)).collect();
            if todo.is_empty() {
                continue;
            }
            let mut set = HashSet::from([h]);
            while let Some(b) = todo.pop() {
                if set.insert(b) {
                    todo.extend(&preds[b]);
                }
            }
            all.push((h, set));
        }
        all.sort_by_key(|l| (std::cmp::Reverse(l.1.len()), l.0));
        let cap = super::licm_budget::regs(false);
        let live = cap.and_then(|_| estimate(bytes, main, &all)).unwrap_or_else(|| vec![0; all.len()]);
        Loops { all, live, cap }
    }

    /// The loops `site` is in and `home` is not.
    fn left(&self, site: usize, home: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.all.len()).filter(move |&l| self.all[l].1.contains(&site) && !self.all[l].1.contains(&home))
    }
}

/// [`super::licm_pressure::live_in`] of every loop.
fn estimate(bytes: &[u8], main: &Main<'_>, loops: &[(usize, HashSet<usize>)]) -> Option<Vec<usize>> {
    let all = victory_spirv::parse::parse(bytes)?;
    let types = super::licm_pressure::Types::of(&all);
    let first = main.cfg.blocks[0].1;
    let body = &all[first..main.module.main.1];
    let mut block_of = vec![0; body.len()];
    for (b, &(_, start, end)) in main.cfg.blocks.iter().enumerate() {
        block_of[start - first..end - first].fill(b);
    }
    let def: HashMap<u32, usize> =
        main.defs.iter().filter(|d| *d.1 >= first).map(|(&id, &k)| (id, k - first)).collect();
    let live = |set: &HashSet<usize>| {
        let indices = (0..body.len()).filter(|&k| set.contains(&block_of[k]) && body[k].op != Op::Label as u32);
        super::licm_pressure::live_in(body, &block_of, set, &types, &def, indices)
    };
    Some(loops.iter().map(|l| live(&l.1)).collect())
}

/// `main`, its values by number, and what is to change.
struct Main<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    module: &'a Module,
    cfg: FnCfg,
    /// Depth-first entry and exit of each block in the dominator tree.
    spans: Vec<(usize, usize)>,
    /// The place of an instruction in `insts`, and its block, by result id.
    defs: HashMap<u32, usize>,
    block_of: HashMap<u32, usize>,
    /// The number of a value: the id of the first one like it.
    number: HashMap<u32, u32>,
    /// The values of a number: id, block, place.
    members: HashMap<u32, Vec<(u32, usize, usize)>>,
    loops: Loops,
    bound: u32,
    /// Instructions to add before an instruction, and the ids that another replaces.
    inserts: HashMap<usize, Vec<Vec<u32>>>,
    same: HashMap<u32, u32>,
}

/// One hash: its id, block and place.
type Site = (u32, usize, usize);

impl<'a> Main<'a> {
    fn read(w: &'a [u32], insts: &'a [Inst], module: &'a Module) -> Option<Main<'a>> {
        let cfg = build_cfg(w, insts, module.main.0, module.main.1)?;
        let mut main = Main {
            spans: vec![(usize::MAX, 0); cfg.blocks.len()],
            w,
            insts,
            module,
            cfg,
            defs: HashMap::new(),
            block_of: HashMap::new(),
            number: HashMap::new(),
            members: HashMap::new(),
            loops: Loops::default(),
            bound: w[3],
            inserts: HashMap::new(),
            same: HashMap::new(),
        };
        let mut seen: HashMap<Vec<u32>, u32> = HashMap::new();
        // Down the dominator tree: a value's operands have their numbers before it, but for phis.
        let (mut stack, mut clock) = (vec![(0, false)], 0);
        while let Some((b, done)) = stack.pop() {
            if done {
                main.spans[b].1 = clock;
                continue;
            }
            main.spans[b].0 = clock;
            clock += 1;
            stack.push((b, true));
            stack.extend(main.cfg.children[b].iter().map(|&c| (c, false)));
            #[allow(clippy::needless_range_loop)] for k in main.cfg.blocks[b].1..main.cfg.blocks[b].2 {
                let Some(id) = def_id(w, insts[k]).filter(|_| insts[k].op != Op::Label as u32) else { continue };
                let number = main.key(insts[k]).map_or(id, |key| *seen.entry(key).or_insert(id));
                main.defs.insert(id, k);
                main.block_of.insert(id, b);
                main.number.insert(id, number);
                main.members.entry(number).or_default().push((id, b, k));
            }
        }
        Some(main)
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        (self.spans[a].0..self.spans[a].1).contains(&self.spans[b].0)
    }

    fn number(&self, id: u32) -> u32 {
        self.number.get(&id).copied().unwrap_or(id)
    }

    /// What makes two instructions compute one value; `None` for one that is like no other.
    fn key(&self, i: Inst) -> Option<Vec<u32>> {
        let o = ops_of(self.w, i);
        if self.module.meta.decorated.contains(&o[1]) || !self.movable(i) {
            return None;
        }
        let literal = |pos| match i.op {
            OP_LOAD => pos > 0,
            _ => is_literal_tail(i.op, pos),
        };
        let mut args: Vec<u32> =
            o[2..].iter().enumerate().map(|(pos, &a)| if literal(pos) { a } else { self.number(a) }).collect();
        if is_commutative_exact(i.op) {
            args.sort_unstable();
        }
        args.extend([i.op, o[0]]);
        Some(args)
    }

    /// Whether the instruction gives the same value wherever its operands are at hand.
    fn movable(&self, i: Inst) -> bool {
        let o = ops_of(self.w, i);
        match i.op {
            OP_LOAD => {
                let class = self.module.classes.get(&o[2]).copied();
                self.module.quiet
                    && plain(&o[3..])
                    && (class == Some(PHYSICAL) || class == Some(STORAGE) || self.module.settled.contains(&o[2]))
            }
            OP_ACCESS_CHAIN => true,
            OP_CALL => self.module.pure.contains(&o[2]),
            _ => is_cse_eligible(i.op, &o[2..], self.module.meta.glsl_id),
        }
    }

    /// Whether the instruction may run where the program did not run it, its operands being the same.
    fn harmless(&self, i: Inst) -> bool {
        let o = ops_of(self.w, i);
        let class = |id| self.module.classes.get(&id).copied();
        match i.op {
            OP_LOAD if class(o[2]) == Some(PHYSICAL) => self.guarded(o[2]),
            // Only constant places of a block: an index the program tests first may be out of it.
            OP_ACCESS_CHAIN => o[3..].iter().all(|a| !self.defs.contains_key(a)),
            _ => self.movable(i),
        }
    }

    /// Whether the pointer is `(ok ? base : zeros) + constant`.
    fn guarded(&self, pointer: u32) -> bool {
        let of = |id: u32, op: u32| self.defs.get(&id).map(|&k| self.insts[k]).filter(|i| i.op == op).map(|i| ops_of(self.w, i));
        let Some(mut at) = of(pointer, OP_TO_PTR).map(|o| o[2]) else { return false };
        if let Some(sum) = of(at, OP_IADD) {
            if self.defs.contains_key(&sum[3]) {
                return false;
            }
            at = sum[2];
        }
        let zeros = |id: u32| {
            let page = self.module.meta.u64_const_id.get(&(ZEROS_AT as u64));
            self.block_of.get(&id) == Some(&0) && of(id, OP_IADD).is_some_and(|o| page == Some(&o[3]))
        };
        of(at, OP_SELECT).is_some_and(|o| zeros(o[4]))
    }

    /// The hashes of `main` by number, in the order of the module.
    fn picks(&self) -> Vec<(u32, Vec<Site>)> {
        let mut found: Vec<(u32, Vec<Site>)> = Vec::new();
        let mut place: HashMap<u32, usize> = HashMap::new();
        for (b, &(_, start, end)) in self.cfg.blocks.iter().enumerate().filter(|b| self.cfg.reachable[b.0]) {
            for k in start..end {
                let Some(id) = self.is_pick(k) else { continue };
                let number = self.number(id);
                let at = *place.entry(number).or_insert_with(|| {
                    found.push((number, Vec::new()));
                    found.len() - 1
                });
                found[at].1.push((id, b, k));
            }
        }
        found
    }

    /// `(m ^ m >> 17) & mask` with `m` a product by [`LAST_MULTIPLIER`], undecorated.
    fn is_pick(&self, k: usize) -> Option<u32> {
        let of = |id: &u32, op: u32| self.defs.get(id).map(|&k| self.insts[k]).filter(|i| i.op == op).map(|i| ops_of(self.w, i));
        let o = Some(self.insts[k]).filter(|i| i.op == OP_AND).map(|i| ops_of(self.w, i))?;
        let fold = o[2..4].iter().find_map(|id| of(id, OP_XOR))?;
        let last = |id: &u32| {
            let value = |c: &u32| self.module.meta.const_u32.get(c).or_else(|| self.module.meta.const_i32_bits.get(c)).copied();
            of(id, OP_IMUL).is_some_and(|m| m[2..4].iter().any(|c| value(c) == Some(LAST_MULTIPLIER)))
        };
        let tail = fold[2..4].iter().any(last) && fold[2..4].iter().any(|id| of(id, OP_SHR).is_some_and(|s| last(&s[2])));
        (tail && !self.module.meta.decorated.contains(&o[1])).then_some(o[1])
    }

    /// Gives `sites`, hashes of one number, as few hashes as it may.
    fn share(&mut self, number: u32, mut sites: Vec<Site>) {
        let mut home = sites[0].1;
        for s in &sites[1..] {
            home = lca(&self.cfg, home, s.1);
        }
        sites.sort_by_key(|s| s.2);
        if let Some(&first) = sites.iter().find(|s| s.1 == home) {
            // A hash above all the others; alone or not, it may still leave the loops around it.
            let to = self.climb(number, home, &sites).unwrap_or(first.0);
            self.same.extend(sites.iter().filter(|s| s.0 != to).map(|s| (s.0, to)));
            return;
        }
        if self.pays(home, &sites) && self.fits(home, &sites)
            && let Some(to) = self.climb(number, home, &sites).or_else(|| self.build(number, home)) {
                self.leave(home, &sites);
                self.same.extend(sites.iter().map(|s| (s.0, to)));
                return;
            }
        // By the arm they are in.
        let arms = self.cfg.children[home].clone();
        for arm in arms {
            let part: Vec<Site> = sites.iter().copied().filter(|s| self.dominates(arm, s.1)).collect();
            if !part.is_empty() {
                self.share(number, part);
            }
        }
    }

    /// The value made before the outermost loop around `home` that it may leave, if any.
    fn climb(&mut self, number: u32, home: usize, sites: &[Site]) -> Option<u32> {
        let mut best = None;
        let mut at = home;
        while let Some(header) = self.loops.all.iter().rev().find(|l| l.1.contains(&at)).map(|l| l.0) {
            if header == 0 {
                break;
            }
            at = self.cfg.idom[header];
            if !self.fits(at, sites) || !self.can_build(number, at) {
                break;
            }
            best = Some(at);
        }
        let to = self.build(number, best?)?;
        self.leave(best?, sites);
        Some(to)
    }

    /// Whether a hash at `home` is run less often than those of `sites`, or as often and no path makes it in vain.
    fn pays(&self, home: usize, sites: &[Site]) -> bool {
        if sites.iter().any(|s| self.loops.left(s.1, home).next().is_some()) {
            return true;
        }
        let at: HashSet<usize> = sites.iter().map(|s| s.1).collect();
        // Blocks after `from` in one pass, not past a block of `at`.
        let ahead = |from: usize| {
            let (mut seen, mut todo, mut hit, mut out) = (HashSet::new(), vec![from], false, false);
            while let Some(b) = todo.pop() {
                out |= self.cfg.succs[b].is_empty();
                for &next in &self.cfg.succs[b] {
                    if self.dominates(next, b) {
                        out = true;
                    } else if at.contains(&next) {
                        hit = true;
                    } else if seen.insert(next) {
                        todo.push(next);
                    }
                }
            }
            (hit, out)
        };
        at.iter().any(|&b| ahead(b).0) || !ahead(home).1
    }

    /// Whether every loop a value made in `home` runs through keeps under the cap.
    fn fits(&self, home: usize, sites: &[Site]) -> bool {
        let Some(cap) = self.loops.cap else { return true };
        sites.iter().all(|s| self.loops.left(s.1, home).all(|l| self.loops.live[l] < cap))
    }

    /// Notes the value `home` keeps alive in the loops of `sites`.
    fn leave(&mut self, home: usize, sites: &[Site]) {
        let left: HashSet<usize> = sites.iter().flat_map(|s| self.loops.left(s.1, home)).collect();
        left.into_iter().for_each(|l| self.loops.live[l] += 1);
    }

    fn can_build(&self, number: u32, home: usize) -> bool {
        self.plan(number, home, &mut Vec::new(), &mut HashSet::new())
    }

    /// The value of `number` at the end of block `home`.
    fn build(&mut self, number: u32, home: usize) -> Option<u32> {
        let mut plan = Vec::new();
        if !self.plan(number, home, &mut plan, &mut HashSet::new()) {
            return None;
        }
        let place = self.place(home);
        for number in plan {
            let i = self.insts[self.members[&number][0].2];
            let mut o = ops_of(self.w, i).to_vec();
            let mut lost = false;
            for (pos, a) in o.iter_mut().enumerate().skip(2) {
                let literal = if i.op == OP_LOAD { pos > 2 } else { is_literal_tail(i.op, pos - 2) };
                if !literal && self.defs.contains_key(a) {
                    match self.at_hand(self.number(*a), home) {
                        Some(id) => *a = id,
                        None => lost = true,
                    }
                }
            }
            if lost {
                return None;
            }
            o[1] = self.bound;
            self.bound += 1;
            self.inserts.entry(place).or_default().push(encode(i.op, &o));
            self.members.get_mut(&number)?.push((o[1], home, place));
        }
        self.at_hand(number, home)
    }

    /// The values to copy for `number` to exist at the end of `home`, operands first, if all of them may be.
    fn plan(&self, number: u32, home: usize, plan: &mut Vec<u32>, planned: &mut HashSet<u32>) -> bool {
        if planned.contains(&number) || self.at_hand(number, home).is_some() {
            return true;
        }
        let Some(&(_, _, k)) = self.members.get(&number).and_then(|m| m.first()) else { return false };
        let i = self.insts[k];
        let o = ops_of(self.w, i);
        if self.module.meta.decorated.contains(&o[1]) || !self.movable(i) || !self.harmless(i) {
            return false;
        }
        for (pos, &a) in o.iter().enumerate().skip(2) {
            let literal = if i.op == OP_LOAD { pos > 2 } else { is_literal_tail(i.op, pos - 2) };
            if !literal && self.defs.contains_key(&a) && !self.plan(self.number(a), home, plan, planned) {
                return false;
            }
        }
        planned.insert(number);
        plan.push(number);
        true
    }

    fn place(&self, home: usize) -> usize {
        merge_insert_pos(self.insts, self.cfg.blocks[home].1, self.cfg.blocks[home].2)
    }

    /// A value of `number` that exists at the end of `home`.
    fn at_hand(&self, number: u32, home: usize) -> Option<u32> {
        self.members.get(&number)?.iter().find(|m| self.dominates(m.1, home)).map(|m| m.0)
    }
}

#[cfg(test)]
#[path = "tests_pick_reuse.rs"]
mod tests;
