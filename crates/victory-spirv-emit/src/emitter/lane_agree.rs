//! `VICTORY_LDS_NO_SKIP`, the exact plan: one word for the whole workgroup where each half loads its own.
//!
//! The console's wave makes one scalar load; here each half makes it, and a store of the program may fall between
//! the two ([`super::scalar_alias`]). A branch on the word can then send the halves apart, and the exchange behind it
//! hangs the card. The plan keeps such an exchange and makes the halves agree instead: where the word is loaded,
//! lane `n` of the lower half publishes word `n`, all meet at one barrier, and every invocation goes on with the
//! published words. Either half's word is one the console could have read.
//!
//! [`agree`] names the loads that decide whether some exchange runs, or, where no load can be met by all
//! (it stands in an arm of some lanes, or the scalar was made there), the instruction that makes the branch's own
//! word. A branch nothing can settle is marked divergent, and its blocks exchange nothing.
//!
//! With several console waves in the group only loads at an address all waves share are agreed on: a word a wave
//! computes is its own.

use std::collections::{BTreeMap, HashMap};

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_shader::native::NativeProgram;
use victory_shader::structure::{Atom, LaneExit, Structured};
use victory_spirv::builder::Builder;

use super::Emitter;
use super::barrier_flow::{Exchanged, workgroup_uniform_values};
use super::lane_flow::Flow;
use super::lane_rendezvous::is_collective_kind;
use super::lane_reload::{spread, values};
use super::scalar_alias::{Reloads, is_scalar_load};

/// The instructions whose words the workgroup agrees on, and which values of each.
pub(crate) type Agreed = BTreeMap<(usize, usize), Vec<Value>>;

/// Words of one exchange: a lane of the lower half publishes each.
const MOST: usize = 32;

/// The blocks that exchange, and what is agreed on for it.
pub(super) struct Agreement {
    pub(super) uniform: Vec<bool>,
    pub(super) at: Agreed,
}

#[derive(Clone, Copy)]
enum Def {
    Phi(usize, usize),
    Inst(usize, usize),
}

struct Search<'a> {
    p: &'a Program,
    st: &'a Structured,
    flow: &'a Flow,
    reloads: Reloads,
    deciders: Vec<Vec<usize>>,
    defs: HashMap<Value, Def>,
}

impl<'a> Search<'a> {
    fn new(p: &'a Program, st: &'a Structured, flow: &'a Flow) -> Self {
        let mut defs = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            defs.extend(blk.phis.iter().enumerate().map(|(k, f)| (f.value, Def::Phi(b, k))));
            for (k, inst) in blk.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, Def::Inst(b, k))));
            }
        }
        Self { p, st, flow, reloads: Reloads::of(p, &flow.succ), deciders: flow.deciders(), defs }
    }

    /// The scalars a branch every lane of a half takes together is decided by.
    fn words(&self, b: usize) -> Vec<Value> {
        let LaneExit::Branch { when, .. } = self.st.exits[b] else { return Vec::new() };
        let atoms = self.st.bools.support(when);
        atoms.iter().filter_map(|a| if let Atom::Uniform(v) = a { Some(*v) } else { None }).collect()
    }

    /// The branches that decide whether a block of `asks` runs, and the loads of `may` (at blocks of `sites`) their
    /// words come from. A block with such a load asks too: it gets an exchange.
    fn behind(&self, asks: &[bool], sites: &[bool], walk_reads: bool) -> (Vec<bool>, Agreed) {
        let mut asks: Vec<bool> = asks.iter().zip(sites).map(|(a, s)| *a && *s).collect();
        let mut work: Vec<usize> = (0..asks.len()).filter(|&b| asks[b]).collect();
        let (mut decides, mut at) = (vec![false; asks.len()], Agreed::new());
        let mut seen = std::collections::HashSet::new();
        while let Some(b) = work.pop() {
            let mut branches = self.deciders[b].clone();
            while let Some(x) = branches.pop() {
                if self.flow.divergent[x] || std::mem::replace(&mut decides[x], true) {
                    continue;
                }
                let mut values = self.words(x);
                while let Some(v) = values.pop() {
                    if !seen.insert(v) {
                        continue;
                    }
                    match self.defs.get(&v) {
                        Some(&Def::Phi(j, k)) => {
                            values.extend(&self.p.blocks[j].phis[k].args);
                            // Which argument it is follows from the way taken.
                            self.p.blocks[j].preds.iter().for_each(|&q| {
                                branches.push(q);
                                branches.extend(&self.deciders[q]);
                            });
                        }
                        Some(&Def::Inst(j, k)) => {
                            let inst = &self.p.blocks[j].insts[k];
                            if sites[j] && self.reloads.may_differ(self.p, &self.flow.succ, j, k) {
                                at.entry((j, k)).or_insert_with(|| words_of(inst));
                                if !std::mem::replace(&mut asks[j], true) {
                                    work.push(j);
                                }
                                if walk_reads {
                                    values.extend(sources(&self.p.blocks[j].insts, k));
                                }
                            } else {
                                values.extend(sources(&self.p.blocks[j].insts, k));
                            }
                        }
                        None => {}
                    }
                }
            }
        }
        (decides, at)
    }
}

/// The scalar words an instruction writes.
fn words_of(inst: &Inst) -> Vec<Value> {
    inst.writes.iter().filter(|w| !matches!(w.0, Reg::V(_))).map(|w| w.1).collect()
}

/// The values the scalar result of instruction `k` can carry a half's own word from.
fn sources(block: &[Inst], k: usize) -> Vec<Value> {
    let inst = &block[k];
    let scalars = |inst: &Inst| inst.reads.iter().filter(|r| !matches!(r.0, Reg::V(_))).map(|r| r.1).collect();
    match &inst.fields {
        Fields::Valu(_) if !is_collective_kind(inst) => Vec::new(),
        Fields::Valu(_) => match super::readfirst_mov::copy_of(block, k) {
            Some(copy) if inst.name() == "v_readfirstlane_b32" => inst.reads.iter().chain(&copy.reads).map(|r| r.1).collect(),
            _ => scalars(inst),
        },
        _ => scalars(inst),
    }
}

/// Blocks whose meaning needs both halves: a lane read, a mask read as a number, a wave's test, LDS and its barriers.
fn asking(p: &Program, st: &Structured) -> Vec<bool> {
    let masks = super::mask_words::read_as_words(p, st);
    let asks = |i: &Inst| {
        is_collective_kind(i)
            || i.name() == "s_barrier"
            || matches!(i.fields, Fields::Ds { .. })
            || i.reads.iter().chain(&i.writes).any(|(_, v)| masks.contains(v))
    };
    (0..p.blocks.len()).map(|b| st.wave_skips.contains_key(&b) || p.blocks[b].insts.iter().any(asks)).collect()
}

/// One console wave: every block of `sites(divergent)` that asks stays one, with the words agreed on that keep the
/// halves together. Branches that decide nothing of the kind and may part them are marked in `divergent`.
pub(super) fn agree(
    p: &Program,
    st: &Structured,
    flow: &Flow,
    divergent: &mut [bool],
    sites: impl Fn(&[bool]) -> Vec<bool>,
) -> Agreement {
    let mut uniform = sites(divergent);
    let search = Search::new(p, st, flow);
    let (decides, mut at) = search.behind(&asking(p, st), &uniform, false);
    let mut split = vec![false; p.blocks.len()];
    loop {
        let agreed = |b: usize, k: usize| uniform[b] && at.contains_key(&(b, k));
        let mut tainted = vec![false; values(p)];
        for (b, blk) in p.blocks.iter().enumerate() {
            for (k, inst) in blk.insts.iter().enumerate() {
                if search.reloads.may_differ(p, &flow.succ, b, k) && !agreed(b, k) {
                    inst.writes.iter().for_each(|w| tainted[w.1.0 as usize] = true);
                }
            }
        }
        // Where the halves do not run together, a scalar is a half's own.
        let apart: Vec<bool> = uniform.iter().map(|u| !u).collect();
        spread(p, &apart, &split, &mut tainted, agreed);
        let mut moved = false;
        for b in 0..p.blocks.len() {
            if divergent[b] {
                continue;
            }
            let hot: Vec<Value> = search.words(b).into_iter().filter(|v| tainted[v.0 as usize]).collect();
            if hot.is_empty() && !(apart[b] && st.wave_skips.contains_key(&b)) {
                continue;
            }
            moved = true;
            let mut settled = decides[b] && !hot.is_empty();
            for &v in &hot {
                // The branch's own word, where both halves make it.
                match search.defs.get(&v) {
                    Some(&Def::Inst(j, k)) if settled && uniform[j] && !p.blocks[j].insts[k].name().starts_with("v_") => {
                        let words = at.entry((j, k)).or_default();
                        settled = !words.contains(&v);
                        words.push(v);
                    }
                    _ => settled = false,
                }
            }
            if !settled {
                (divergent[b], split[b]) = (true, true);
            }
        }
        if !moved {
            break;
        }
        uniform = sites(divergent);
    }
    at.retain(|site, words| {
        words.sort_unstable_by_key(|v| v.0);
        words.dedup();
        uniform[site.0]
    });
    Agreement { uniform, at }
}

/// Several console waves: the sites every wave of the workgroup reaches or none does, with the loads agreed on
/// whose address all waves share.
pub(super) fn agree_waves(
    program: &NativeProgram,
    p: &Program,
    st: &Structured,
    flow: &Flow,
    divergent: &mut [bool],
    sites: impl Fn(&[bool]) -> Vec<bool>,
) -> Agreement {
    let search = Search::new(p, st, flow);
    let (_, mut at) = search.behind(&asking(p, st), &sites(divergent), true);
    // Taken as agreed on first; each round drops what then turns out not to be met by all.
    let (group, uniform) = loop {
        let known = Exchanged { agreed: Some(&at), ..Exchanged::default() };
        let (group, tainted) = workgroup_uniform_values(program, p, st, known);
        let mut now = divergent.to_vec();
        for x in (0..group.len()).filter(|&x| group[x]) {
            now[x] |= flow.succ[x].iter().any(|&t| !group[t]);
        }
        let met: Vec<bool> = sites(&now).into_iter().zip(&group).map(|(s, g)| s && *g).collect();
        let before = at.len();
        at.retain(|&(b, k), _| met[b] && !p.blocks[b].insts[k].reads.iter().any(|r| tainted[r.1.0 as usize]));
        if at.len() == before {
            divergent.copy_from_slice(&now);
            break (group, met);
        }
    };
    debug_assert_eq!(group.len(), uniform.len());
    Agreement { uniform, at }
}

#[cfg(test)]
thread_local! {
    /// Reads of a lane of the other half answered with 0, since the last reset (`archdiff/tests_xchg_census.rs`).
    pub(super) static ZEROED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// `Some`: the blocks with an exchange that the last nesting copied into arms lanes may take apart.
    pub(super) static COPIED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

impl Emitter<'_> {
    /// Whether block `block` is a point of the exact plan that every invocation of the workgroup runs together.
    pub(super) fn exact_site(&self, block: usize) -> bool {
        self.lane_xchg.exact
            && self.lane_xchg.uniform.get(block).copied().unwrap_or(false)
            && (self.machine.is_none() || block == 0)
    }

    /// After instruction `at` of block `block`: its agreed words are still this half's own.
    pub(crate) fn owe_agreed(&mut self, block: usize, at: usize, inst: &Inst) {
        if !self.exact_site(block) || !self.split_wave() {
            return;
        }
        if let Some(words) = self.lane_xchg.agreed.get(&(block, at)) {
            let made = inst.writes.iter().filter(|w| words.contains(&w.1));
            self.lane_xchg.owed.extend(made.copied());
        }
    }

    /// Before `next` (`None`: the end of the block): publishes the words owed, one exchange for as many loads as
    /// stand together.
    pub(crate) fn settle_agreed(&mut self, b: &mut Builder, next: Option<&Inst>) {
        if self.lane_xchg.owed.is_empty() {
            return;
        }
        let waits = |i: &Inst| {
            let touches = i.reads.iter().chain(&i.writes).any(|(r, _)| self.lane_xchg.owed.iter().any(|o| o.0 == *r));
            let plain = match i.fields {
                Fields::Sopp { .. } => matches!(i.name(), "s_waitcnt" | "s_nop" | "s_clause" | "s_inst_prefetch"),
                Fields::Sop { .. } | Fields::Valu(_) => !is_collective_kind(i),
                _ => is_scalar_load(i),
            };
            plain && !touches && self.lane_xchg.owed.len() + i.writes.len() <= MOST
        };
        if next.is_some_and(waits) {
            return;
        }
        let owed = std::mem::take(&mut self.lane_xchg.owed);
        self.close_guard(b);
        let (u, pred) = (self.types.u32_, self.types.bool_);
        let Some(index_var) = self.index_var() else { return };
        let index = b.load(u, index_var);
        let zero = b.constant_u32(0);
        let mut payload = zero;
        for (n, &(reg, _)) in owed.iter().enumerate() {
            let word = self.load_reg_i32(b, reg);
            let word = b.bitcast(u, word);
            let slot = b.constant_u32(n as u32);
            let mine = b.iequal(pred, index, slot);
            payload = b.select(u, mine, word, payload);
        }
        let Some(bank) = self.publish_exact(b, payload) else { return };
        for (n, &(reg, _)) in owed.iter().enumerate() {
            let slot = b.constant_u32(n as u32);
            let word = self.read_exact(b, bank, slot);
            self.store_i32(b, reg, word);
        }
        self.finish_exact(b);
        self.capture_atoms(b, &owed);
        self.capture_addr_terms(b, &owed);
    }
}
