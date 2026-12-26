//! Which lanes a register can differ in, as conditions over the lane-mask bits of the
//! program ([`crate::structure`]'s atoms and masks). vodka's lane-condition analysis is the
//! model (`emit/sites.rs` `Lanes`, GPL-3.0), run forwards here.
//!
//! The flow is the wave's, not a lane's: every lane goes wherever the console's branches
//! take the wave, and a vector instruction writes the lanes of its EXEC and no others. A
//! branch says something of one lane only on its "no lane" side (the lane's bit is off
//! there). The masks come from [`wave_masks`]: the structurised program's own are simplified
//! by what lanes that reach a block know, which is not so of a lane the wave carries along.
//!
//! An atom is a lane's bit of one value. It says nothing of that value's next definition,
//! so a condition that goes round a loop's back edge forgets the atoms born in the loop,
//! and a walk's code (which the query replaces) forgets the atoms born in that walk where the
//! pass steps over it (`flow`'s `walk_step`): between such steps a candidate body's own
//! masks, which are made from the walk's, keep their meaning, and so does a later walk's
//! choice of lanes made from an earlier one's body.
//! Forgetting takes a variable out existentially: the condition holds in at least the
//! lanes it held in before. An atom no later instruction, join or branch speaks of is
//! taken out too, which changes no answer and keeps the conditions small.

use std::collections::{HashMap, HashSet};

use crate::ir::{self, EXEC, Inst, Program, Reg, Value};
use crate::ir::Exit;
use crate::structure::wave::{WaveMasks, wave_masks};
use crate::structure::{Atom, Bool, Bools};

/// The value an atom is the lane's bit of.
fn value_of(atom: Atom) -> Option<Value> {
    match atom {
        Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::QuadLive(v) | Atom::Opaque(v) => Some(v),
        Atom::Constant(_) | Atom::WaveNone(_) => None,
    }
}

pub(super) struct Conditions {
    st: WaveMasks,
    wave64: bool,
    /// Per walk, the values its replaced code defines, and all of them together.
    walks: Vec<HashSet<Value>>,
    walk: HashSet<Value>,
    /// Per block: its branch is a walk's replaced code.
    walk_branch: Vec<bool>,
    /// Per loop header: the values defined in its natural loop.
    loops: HashMap<usize, HashSet<Value>>,
    /// Per block: reverse-postorder index (`usize::MAX`: not reached).
    index: Vec<usize>,
    /// Per block: its mask joins that are atoms, each the atom and what each predecessor
    /// brings (`None`: nothing is known of it).
    joins: Vec<Vec<(Atom, Vec<Option<Bool>>)>>,
    /// Per block: the successor its branch takes only where no lane has its bit set.
    none: Vec<Option<usize>>,
    preds: Vec<Vec<usize>>,
    exits: Vec<Exit>,
    /// Per block: the atoms some condition at or after it speaks of.
    live: Vec<HashSet<Atom>>,
}

fn defined(p: &Program, b: usize) -> impl Iterator<Item = Value> {
    let block = &p.blocks[b];
    let writes = block.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1));
    block.phis.iter().map(|ph| ph.value).chain(writes)
}

impl Conditions {
    /// `walks`: what each walk's replaced code defines (a body's values are kept code's).
    pub fn new(p: &Program, walks: Vec<HashSet<Value>>, walk_branch: Vec<bool>) -> Result<Self, String> {
        let st = wave_masks(p).map_err(|e| format!("lane conditions: {e}"))?;
        let order = ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let walk = walks.iter().flatten().copied().collect();
        let mut members: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &q in &order {
            for s in p.blocks[q].exit.successors() {
                if index[s] > index[q] {
                    continue;
                }
                let set = members.entry(s).or_default();
                set.insert(s);
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if index[x] != usize::MAX && set.insert(x) {
                        work.extend(p.blocks[x].preds.iter().copied());
                    }
                }
            }
        }
        let loops = members
            .into_iter()
            .map(|(h, set)| (h, set.into_iter().flat_map(|b| defined(p, b)).collect()))
            .collect();
        let atoms: HashSet<Atom> = st.bools.atoms().iter().copied().collect();
        let joins = p
            .blocks
            .iter()
            .map(|b| {
                let phis = b.phis.iter().filter(|ph| atoms.contains(&Atom::Phi(ph.value)));
                phis.map(|ph| {
                    // (wave64: the other dword's join of the same block; without one the
                    // join's mask stays unknown)
                    let high = match ph.reg {
                        Reg::S(c) if p.wave64 => b.phis.iter().find(|h| h.reg == Reg::S(c ^ 1)),
                        _ => Some(ph),
                    };
                    let arg = |(n, &a): (usize, &Value)| st.masks.get(&(a, high?.args[n])).copied();
                    (Atom::Phi(ph.value), ph.args.iter().enumerate().map(arg).collect())
                })
                .collect()
            })
            .collect();
        let preds = p.blocks.iter().map(|b| b.preds.clone()).collect();
        let none = no_lane_sides(p);
        let exits = p.blocks.iter().map(|b| b.exit).collect();
        Ok(Self { st, wave64: p.wave64, walks, walk, walk_branch, loops, index, joins, none, preds, exits, live: Vec::new() })
    }

    /// The lane's bit of the mask with these dwords (in wave32 the same one twice).
    pub fn mask(&self, low: Value, high: Value) -> Option<Bool> {
        self.st.masks.get(&(low, high)).copied()
    }

    pub fn bools(&mut self) -> &mut Bools {
        &mut self.st.bools
    }

    pub fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.st.bools.and(a, b)
    }

    pub fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.st.bools.or(a, b)
    }

    /// `a` without `b`.
    pub fn less(&mut self, a: Bool, b: Bool) -> Bool {
        let not = self.st.bools.not(b);
        self.st.bools.and(a, not)
    }

    /// The lanes in EXEC at `inst`; `None`: not known.
    pub fn exec(&self, inst: &Inst) -> Option<Bool> {
        exec_of(&self.st, self.wave64, inst)
    }

    pub fn without_walks(&mut self, c: Bool) -> Bool {
        self.without(c, None)
    }

    /// `c` without what walk `k` (`None`: any walk) says.
    pub fn without(&mut self, c: Bool, k: Option<usize>) -> Bool {
        let walk = k.map_or(&self.walk, |k| &self.walks[k]);
        let gone = |a| value_of(a).is_some_and(|v| walk.contains(&v));
        forget(&mut self.st.bools, c, &gone, &mut HashMap::new())
    }

    /// Over the edge from `q` to `s`, `c` (a lane's condition at `q`'s end) as it holds at
    /// `s`'s start.
    pub fn carry(&mut self, c: Bool, q: usize, s: usize) -> Bool {
        // (a back edge's condition may hold more than the branch tests, and what it says is
        // forgotten with the loop's atoms anyway)
        let forward = self.index[s] > self.index[q];
        let when = match (self.none[q], self.st.when[q], &self.exits[q]) {
            (Some(to), Some(when), &Exit::Branch { taken, not_taken }) if forward && to == s && taken != not_taken => {
                if s == taken {
                    when
                } else {
                    let b = self.bools();
                    b.not(when)
                }
            }
            _ => Bool::TRUE,
        };
        // (a kept branch, a candidate body's too, speaks of the same values the state does;
        // forgetting them out of `!(walk's lanes & its own)` would leave nothing)
        let when = if self.walk_branch[q] { self.without_walks(when) } else { when };
        let c = self.and(c, when);
        let c = self.joined(c, q, s);
        match self.live.get(s) {
            Some(live) => forget(&mut self.st.bools, c, &|a| !live.contains(&a), &mut HashMap::new()),
            None => c,
        }
    }

    /// Finds what stays live: `entries` are conditions held for the pass itself, each
    /// spoken of in the blocks of its `bool`s.
    pub fn liveness(&mut self, p: &Program, entries: &[(&[bool], Bool)]) {
        let b = &self.st.bools;
        let mut live: Vec<HashSet<Atom>> = vec![HashSet::new(); p.blocks.len()];
        for (n, block) in p.blocks.iter().enumerate() {
            let execs: Vec<Bool> = block.insts.iter().filter_map(|i| exec_of(&self.st, self.wave64, i)).collect();
            let kept = entries.iter().filter(|(blocks, _)| blocks[n]).map(|(_, c)| c);
            for c in execs.into_iter().chain(kept.copied()).chain(self.st.when[n]) {
                support(b, c, &mut live[n], &mut HashSet::new());
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for n in (0..p.blocks.len()).rev() {
                for s in p.blocks[n].exit.successors() {
                    let mut add: HashSet<Atom> = live[s].clone();
                    let arg = self.preds[s].iter().position(|&q| q == n);
                    for (atom, args) in &self.joins[s] {
                        if live[s].contains(atom)
                            && let Some(Some(m)) = arg.map(|k| args[k])
                        {
                            support(b, m, &mut add, &mut HashSet::new());
                        }
                    }
                    let before = live[n].len();
                    live[n].extend(add);
                    changed |= live[n].len() != before;
                }
            }
        }
        self.live = live;
    }
}

fn exec_of(st: &WaveMasks, wave64: bool, inst: &Inst) -> Option<Bool> {
    let low = inst.read(Reg::S(EXEC))?;
    let high = if wave64 { inst.read(Reg::S(EXEC + 1))? } else { low };
    st.masks.get(&(low, high)).copied()
}

/// Whether `name` is a scalar operation on a whole lane mask: `_b32` in wave32, `_b64` in
/// wave64, where a `_b32` one has half the lanes in its operands and its SCC.
pub(super) fn whole_mask(wave64: bool, name: &str) -> bool {
    name.ends_with(if wave64 { "_b64" } else { "_b32" })
}

/// Per block: the successor taken only where the mask its branch tests is zero in the
/// whole wave: taken for `z` and `scc0`, not taken for `nz` and `scc1`. SCC counts only
/// where a mask operation set it (else the branch says nothing of a lane).
pub(super) fn no_lane_sides(p: &Program) -> Vec<Option<usize>> {
    let def: HashMap<Value, &str> =
        p.blocks.iter().flat_map(|b| &b.insts).flat_map(|i| i.writes.iter().map(move |w| (w.1, i.name()))).collect();
    let mask_op = |name: &str| {
        whole_mask(p.wave64, name)
            && (["s_and_b", "s_andn2_b", "s_or_b", "s_orn2_b"].iter().any(|p| name.starts_with(p))
                || name.contains("saveexec"))
    };
    p.blocks
        .iter()
        .map(|block| {
            let Exit::Branch { taken, not_taken } = block.exit else { return None };
            let branch = block.insts.last()?;
            match branch.name() {
                "s_cbranch_execz" | "s_cbranch_vccz" => Some(taken),
                "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(not_taken),
                name @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                    let scc = branch.read(Reg::Scc)?;
                    mask_op(def.get(&scc)?).then_some(if name.ends_with('0') { taken } else { not_taken })
                }
                _ => None,
            }
        })
        .collect()
}

/// Stands for join `k`'s new value while the old one is still spoken of. [`wave_masks`]
/// runs without wave branches, so it makes no atom of this kind.
fn next(k: usize) -> Atom {
    Atom::WaveNone(u32::MAX - k as u32)
}

impl Conditions {
    /// Over the edge from `q` to `s`: every mask joined at `s` becomes, at once, the one `q`
    /// brings. Round a back edge the loop's values and the joins' old ones are then
    /// forgotten, and what is left speaks of the new turn's.
    fn joined(&mut self, mut c: Bool, q: usize, s: usize) -> Bool {
        let back = self.index[s] <= self.index[q];
        let mut set = Vec::new();
        if let Some(n) = self.preds[s].iter().position(|&p| p == q) {
            for (k, (atom, args)) in self.joins[s].iter().enumerate() {
                let live = self.live.get(s).is_none_or(|l| l.contains(atom));
                let Some(m) = args[n].filter(|_| live) else { continue };
                let name = if back { next(k) } else { *atom };
                let x = self.st.bools.atom(name, 0);
                let differ = self.st.bools.xor(x, m);
                let not = self.st.bools.not(differ);
                c = self.st.bools.and(c, not);
                set.push((name, *atom));
            }
        }
        if !back {
            return c;
        }
        if let Some(inside) = self.loops.get(&s) {
            let gone = |a| value_of(a).is_some_and(|v| inside.contains(&v));
            c = forget(&mut self.st.bools, c, &gone, &mut HashMap::new());
        }
        for (new, atom) in set {
            let off = cofactor(&mut self.st.bools, c, new, false, &mut HashMap::new());
            let on = cofactor(&mut self.st.bools, c, new, true, &mut HashMap::new());
            let x = self.st.bools.atom(atom, 0);
            c = self.st.bools.ite(x, on, off);
        }
        c
    }
}

/// `c` where `atom` is `value`.
fn cofactor(b: &mut Bools, c: Bool, atom: Atom, value: bool, memo: &mut HashMap<Bool, Bool>) -> Bool {
    let Some((a, lo, hi)) = b.node(c) else { return c };
    if a == atom {
        return if value { hi } else { lo };
    }
    if let Some(&r) = memo.get(&c) {
        return r;
    }
    let lo = cofactor(b, lo, atom, value, memo);
    let hi = cofactor(b, hi, atom, value, memo);
    let x = b.atom(a, 0);
    let r = b.ite(x, hi, lo);
    memo.insert(c, r);
    r
}

/// The atoms `c` speaks of.
fn support(b: &Bools, c: Bool, out: &mut HashSet<Atom>, seen: &mut HashSet<Bool>) {
    if let Some((atom, lo, hi)) = b.node(c)
        && seen.insert(c)
    {
        out.insert(atom);
        support(b, lo, out, seen);
        support(b, hi, out, seen);
    }
}

/// `c` with the atoms `gone` says taken out existentially.
fn forget(b: &mut Bools, c: Bool, gone: &dyn Fn(Atom) -> bool, memo: &mut HashMap<Bool, Bool>) -> Bool {
    let Some((atom, lo, hi)) = b.node(c) else { return c };
    if let Some(&r) = memo.get(&c) {
        return r;
    }
    let lo = forget(b, lo, gone, memo);
    let hi = forget(b, hi, gone, memo);
    let r = if gone(atom) {
        b.or(lo, hi)
    } else {
        // (the atom is known, so where it would be born does not matter)
        let x = b.atom(atom, 0);
        b.ite(x, hi, lo)
    };
    memo.insert(c, r);
    r
}

/// Whether a register is one lane's (a VGPR). A scalar register is the whole wave's: what
/// is wrong in it is carried over every edge whole.
pub(super) fn per_lane(r: Reg) -> bool {
    matches!(r, Reg::V(_))
}
