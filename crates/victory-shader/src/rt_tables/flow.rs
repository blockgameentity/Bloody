//! What the code kept outside the walks may read, as one forward pass over registers.
//!
//! With every walk a query, a register a walk wrote keeps the value it had before unless
//! the table lists it, so no kept instruction may read it in a lane that ran the walk (in a
//! candidate body: only that site's candidate registers). Which lanes those are is said by
//! the conditions of [`super::lanes`], so a lane that skips a walk may read the register,
//! and one that ran it may not. A node pointer, and the structure's address, may only feed
//! the committed status test, address arithmetic and the listed loads; a listed field
//! load's unknown bits must be dropped by each use.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::body::{Range, constant};
use super::first_lane;
use super::lanes::{Conditions, per_lane, whole_mask};
use super::types::{Field, Site};
use super::walk::{block_at, inst_at, old_reads, reads_of, regs_of, status_test};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, Value};
use crate::structure::Bool;

/// One site with its walk blocks and body.
pub(super) struct Cut<'a> {
    pub site: &'a Site,
    pub walk: Vec<bool>,
    pub body: Option<Range>,
}

impl Cut<'_> {
    fn in_body(&self, b: usize, i: usize) -> bool {
        self.body.as_ref().is_some_and(|r| r.contains(b, i))
    }

    /// What the walk's code outside its body defines: what the query takes away.
    fn replaced_values(&self, p: &Program) -> HashSet<Value> {
        let mut values = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| self.walk[*b]) {
            if !self.body.as_ref().is_some_and(|r| r.phis(b)) {
                values.extend(block.phis.iter().map(|ph| ph.value));
            }
            let insts = block.insts.iter().enumerate().filter(|(i, _)| !self.in_body(b, *i));
            values.extend(insts.flat_map(|(_, inst)| inst.writes.iter().map(|w| w.1)));
        }
        values
    }
}

/// What may be wrong with a register's content.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    /// The walk would have written it and the query does not.
    Dead,
    /// A candidate register: what [`Kind::Dead`] is, except in this site's body.
    Candidate(usize),
    /// A node pointer or the structure's address, or arithmetic on one.
    Address,
    /// A field load: the query does not give these bits.
    Unknown(u32),
}

/// Per kind of wrong content: the lanes in which the register has it.
type Taint = BTreeMap<Kind, Bool>;
type State = BTreeMap<Reg, Taint>;

/// How many passes over the program the conditions get to settle.
const ROUNDS: usize = 256;

#[derive(Clone, Copy)]
enum Listed {
    View,
    Root,
    Field(Field),
}

struct Flow<'a> {
    p: &'a Program,
    cuts: &'a [Cut<'a>],
    listed: HashMap<usize, Listed>,
    lanes: Conditions,
    /// Per site, the lanes that enter its walk, and whether that is exact (only then does
    /// what the query writes end what was wrong before).
    entry: Vec<(Bool, bool)>,
    /// No kept instruction reads LDS: what kept code writes there (a walk stack's first
    /// entry) is dead.
    lds_write_only: bool,
    /// The `v_readfirstlane_b32`s that read a lane of EXEC ([`first_lane`]).
    first: HashSet<(usize, usize)>,
    /// The VGPRs any walk writes.
    walk_vgprs: BTreeSet<Reg>,
    /// Offsets of NOP'd `v_cndmask` HitKind selects and sentinel-proved dead clears.
    kind_nops: HashSet<usize>,
    sentinels: HashMap<usize, BTreeSet<Reg>>,
}

/// Whether bit L of each scalar `inst` writes comes only from lane L's values: a compare's
/// or a carry's mask, or bitwise work on masks. A scalar value that is the same for every
/// lane has its hazard in every lane already, and so keeps it through these.
pub(super) fn lane_bits(wave64: bool, inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => name.starts_with("v_cmp") || v.carry.is_some(),
        Fields::Sop { .. } if whole_mask(wave64, name) => {
            ["s_mov_b", "s_and_b", "s_or_b", "s_xor_b", "s_not_b", "s_andn2_b", "s_orn2_b"]
                .iter()
                .any(|p| name.starts_with(p))
                || name.contains("saveexec")
        }
        _ => false,
    }
}

/// Whether `r` is a dword of EXEC (in wave32 `exec_hi` is a register like any other).
fn is_exec(wave64: bool, r: Reg) -> bool {
    r == Reg::S(EXEC) || wave64 && r == Reg::S(EXEC + 1)
}

fn touches_exec(wave64: bool, inst: &Inst) -> bool {
    inst.reads.iter().chain(&inst.writes).any(|x| is_exec(wave64, x.0))
}

/// Whether `inst` runs only in the lanes of EXEC.
fn masked(inst: &Inst) -> bool {
    !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. })
        && !matches!(inst.name(), "v_readlane_b32" | "v_writelane_b32" | "v_readfirstlane_b32")
}

/// Whether `inst` reads other lanes' registers than its own.
fn cross_lane(inst: &Inst) -> bool {
    let name = inst.name();
    name.starts_with("v_readlane")
        || name.starts_with("v_permlane")
        || matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")
        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
}

impl Flow<'_> {
    /// The site whose walk code (not body) instruction `(b, i)` is.
    fn replaced(&self, b: usize, i: usize) -> Option<usize> {
        self.cuts.iter().position(|c| c.walk[b] && !c.in_body(b, i))
    }

    fn add(&mut self, t: &mut Taint, kind: Kind, lanes: Bool) {
        if lanes == Bool::FALSE {
            return;
        }
        let have = t.entry(kind).or_insert(Bool::FALSE);
        *have = self.lanes.or(*have, lanes);
    }

    /// Ends what was wrong in the lanes `written`.
    fn end(&mut self, t: &mut Taint, written: Bool) {
        for lanes in t.values_mut() {
            *lanes = self.lanes.less(*lanes, written);
        }
        t.retain(|_, lanes| *lanes != Bool::FALSE);
    }

    /// What a walk's instruction leaves: in the substituted program it writes nothing, so
    /// the register differs in the entering lanes; a listed output and a candidate
    /// register the query writes.
    fn walk_step(&mut self, state: &mut State, k: usize, inst: &Inst) {
        // What a body's conditions said of this walk's values is gone with them.
        for t in state.values_mut() {
            for lanes in t.values_mut() {
                *lanes = self.lanes.without(*lanes, Some(k));
            }
        }
        let site = self.cuts[k].site;
        let (entry, exact) = self.entry[k];
        for &(r, _) in &inst.writes {
            if is_exec(self.p.wave64, r) {
                continue;
            }
            let born = if per_lane(r) { entry } else { Bool::TRUE };
            let written = site.meaning(r).is_some() || site.candidate(r);
            let mut t = if per_lane(r) { state.remove(&r).unwrap_or_default() } else { Taint::new() };
            if written && exact {
                self.end(&mut t, born);
            }
            if let Some(m) = site.meaning(r) {
                if m.pointer() {
                    self.add(&mut t, Kind::Address, born);
                }
            } else if site.candidate(r) {
                self.add(&mut t, Kind::Candidate(k), born);
                let pointer = site.body.as_ref().is_some_and(|body| {
                    body.candidates.iter().any(|c| Reg::V(c.0) == r && c.1.pointer())
                });
                if pointer {
                    self.add(&mut t, Kind::Address, born);
                }
            } else {
                self.add(&mut t, Kind::Dead, born);
            }
            if t.is_empty() {
                state.remove(&r);
            } else {
                state.insert(r, t);
            }
        }
    }

    /// Where a body starts: its query has written every candidate register for the lanes
    /// that run it, whatever those registers held for them before.
    fn candidates_written(&mut self, state: &mut State, b: usize, i: usize) {
        let cuts = self.cuts;
        let Some(k) = cuts.iter().position(|c| c.body.as_ref().is_some_and(|r| r.c == (b, i))) else { return };
        let Some(body) = &cuts[k].site.body else { return };
        let range = cuts[k].body.as_ref().expect("body range");
        // Hoisted scalar constants and wave32 shared instance SGPRs live at body entry
        // (restored by `cut::listed` in the query head before C).
        for (s, _) in super::body_pre::hoisted_consts(self.p, range) {
            state.remove(&Reg::S(s));
        }
        for s in super::body_pre::body_instance_sgprs(self.p, &cuts[k].walk, cuts[k].site, range) {
            let mut t = Taint::new();
            t.insert(Kind::Address, Bool::TRUE);
            state.insert(Reg::S(s), t);
        }
        // EXEC as the body begins (not known where the block sets it before reading it).
        let insts = &self.p.blocks[b].insts[i..];
        let first = insts.iter().find(|i| touches_exec(self.p.wave64, i));
        let Some(lanes) = first.and_then(|i| self.lanes.exec(i)) else { return };
        for &(r, m) in body.candidates {
            let r = Reg::V(r);
            let mut t = state.remove(&r).unwrap_or_default();
            self.end(&mut t, lanes);
            // The candidates are lanes of those that entered the walk.
            let ran = self.lanes.and(lanes, self.entry[k].0);
            self.add(&mut t, Kind::Candidate(k), ran);
            if m.pointer() {
                self.add(&mut t, Kind::Address, ran);
            }
            state.insert(r, t);
        }
    }

    fn step(&mut self, state: &mut State, b: usize, i: usize, inst: &Inst, check: bool) -> Result<(), String> {
        if let Some(k) = self.replaced(b, i) {
            self.walk_step(state, k, inst);
            return Ok(());
        }
        self.candidates_written(state, b, i);
        // The lanes that may run it, and those that surely do. A mask made from a walk's
        // values (a candidate body's) is one unknown set of lanes for as long as no walk
        // code runs, which is when `walk_step` forgets it.
        let (guard, sure) = match masked(inst).then(|| self.lanes.exec(inst)) {
            None => (Bool::TRUE, Bool::TRUE),
            Some(None) => (Bool::TRUE, Bool::FALSE),
            Some(Some(m)) => (m, m),
        };
        let body = self.cuts.iter().position(|c| c.in_body(b, i));
        let guard = match self.first.contains(&(b, i)).then(|| self.lanes.exec(inst)) {
            Some(Some(m)) => m,
            _ => guard,
        };
        // A body runs candidates of lanes that entered its walk and no others. (The walk's
        // own masks say so round its loop, which the query replaces.)
        let guard = match body {
            Some(k) => self.lanes.and(guard, self.entry[k].0),
            None => guard,
        };
        let at = inst.machine.offset;
        let listed = self.listed.get(&at).copied();
        if self.kind_nops.contains(&at) {
            return Ok(());
        }
        let alu = matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_));
        let dead_store = self.lds_write_only && matches!(inst.fields, Fields::Ds { .. });
        let mut address = Bool::FALSE;
        let mut shifted_unknown = 0u32;
        let reads = if inst.name() == "v_writelane_b32" { inst.reads[..inst.src_reads].iter().map(|r| r.0).collect() } else { reads_of(inst) };
        for r in reads {
            if is_exec(self.p.wave64, r) {
                continue;
            }
            if check && cross_lane(inst) && self.walk_vgprs.contains(&r) {
                return Err(format!("{at:#x} ({}) reads other lanes' {r:?}, which a walk writes", inst.name()));
            }
            let Some(hazards) = state.get(&r).cloned() else { continue };
            for (kind, lanes) in hazards {
                let lanes = self.lanes.and(lanes, guard);
                if lanes == Bool::FALSE {
                    continue;
                }
                let wrong = match kind {
                    Kind::Dead => Some("which a walk wrote and no output lists"),
                    Kind::Candidate(k) if body == Some(k) => None,
                    Kind::Candidate(_) => Some("a candidate register, outside its body"),
                    Kind::Address if status_test(inst, r) => None,
                    Kind::Address => match listed {
                        Some(Listed::Root | Listed::Field(_)) => None,
                        _ if dead_store && inst.name().starts_with("ds_write") => None,
                        _ if alu => {
                            address = self.lanes.or(address, lanes);
                            None
                        }
                        _ => Some("the structure's address"),
                    },
                    Kind::Unknown(bits) => match propagated_unknown(inst, r, bits) {
                        Some(new_bits) => {
                            shifted_unknown |= new_bits;
                            None
                        }
                        None => Some("with bits the query does not give"),
                    },
                };
                if let Some(wrong) = wrong
                    && check
                {
                    return Err(format!("{at:#x} ({}) reads {r:?}, {wrong}", inst.name()));
                }
            }
        }
        let (mut gives_address, mut gives_unknown) = (address, shifted_unknown);
        match listed {
            Some(Listed::View) => gives_address = guard,
            Some(Listed::Root) => gives_address = Bool::FALSE,
            Some(Listed::Field(f)) => {
                gives_address = if f == Field::Base { guard } else { Bool::FALSE };
                gives_unknown = f.unknown();
            }
            None => {}
        }
        let keeps = old_reads(inst);
        for &(r, _) in &inst.writes {
            if is_exec(self.p.wave64, r) {
                continue;
            }
            // Lanes that do not run it keep a VGPR's old value, and some writes keep part.
            let mut t = if per_lane(r) || keeps.contains(&r) {
                state.remove(&r).unwrap_or_default()
            } else {
                state.remove(&r);
                Taint::new()
            };
            if per_lane(r) && !keeps.contains(&r) {
                self.end(&mut t, sure);
            }
            let own = per_lane(r) || lane_bits(self.p.wave64, inst);
            let wave = |c: Bool| if own || c == Bool::FALSE { c } else { Bool::TRUE };
            self.add(&mut t, Kind::Address, wave(gives_address));
            if gives_unknown != 0 {
                self.add(&mut t, Kind::Unknown(gives_unknown), wave(guard));
            }
            if !t.is_empty() {
                state.insert(r, t);
            }
        }
        if let Some(regs) = self.sentinels.get(&at)
            && let Some(m) = self.p.blocks[b].insts.get(i + 1).and_then(|n| self.lanes.exec(n))
        {
            super::sentinel::clear_dead(state, regs, &mut self.lanes, m);
        }
        Ok(())
    }

    /// `from`, the state at the end of block `q`, joined into the state at the start of `s`.
    fn carry(&mut self, into: &mut State, from: &State, q: usize, s: usize) {
        for (&r, hazards) in from {
            for (&kind, &lanes) in hazards {
                let lanes = match per_lane(r) {
                    true => self.lanes.carry(lanes, q, s),
                    false => lanes,
                };
                if lanes == Bool::FALSE {
                    continue;
                }
                let t = into.entry(r).or_default();
                self.add(t, kind, lanes);
            }
        }
    }

    fn after(&mut self, b: usize, mut state: State) -> State {
        let p = self.p;
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            // Errors are reported by the final pass, on the fixed point.
            let _ = self.step(&mut state, b, i, inst, false);
        }
        state
    }

    /// The state at each block's start.
    fn solve(&mut self) -> Result<Vec<Option<State>>, String> {
        let p = self.p;
        let order = ir::reverse_postorder(&p.blocks);
        let mut input: Vec<Option<State>> = vec![None; p.blocks.len()];
        let mut out: Vec<Option<State>> = vec![None; p.blocks.len()];
        for _ in 0..ROUNDS {
            let mut changed = false;
            for &b in &order {
                let mut state = State::new();
                for &q in &p.blocks[b].preds {
                    if let Some(o) = out[q].clone() {
                        self.carry(&mut state, &o, q, b);
                    }
                }
                input[b] = Some(state.clone());
                let state = self.after(b, state);
                if out[b].as_ref() != Some(&state) {
                    out[b] = Some(state);
                    changed = true;
                }
            }
            if self.lanes.bools().overflowed() {
                return Err("lane conditions too large".into());
            }
            if !changed {
                return Ok(input);
            }
        }
        Err("lane conditions do not settle".into())
    }

    /// The lanes that enter walk `k` at block `e`: EXEC on each way in from outside it. They
    /// are exactly known where the ways in bring one mask that says nothing of the walk.
    fn entering(&mut self, k: usize, c: &Cut, e: usize) -> (Bool, bool) {
        let p = self.p;
        let block = &p.blocks[e];
        let masks: Vec<Option<Bool>> = match block.phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
            Some(ph) => {
                let high = match p.wave64 {
                    true => block.phis.iter().find(|h| h.reg == Reg::S(EXEC + 1)),
                    false => Some(ph),
                };
                let of = |(n, &v): (usize, &Value)| self.lanes.mask(v, high?.args[n]);
                let outside = block.preds.iter().zip(ph.args.iter().enumerate()).filter(|(q, _)| !c.walk[**q]);
                outside.map(|(_, a)| of(a)).collect()
            }
            None => {
                // EXEC as it comes in: not what an instruction reads after the block has
                // set it anew.
                // (a wave64 block that joins the high dword alone: not known)
                if p.wave64 && block.phis.iter().any(|h| h.reg == Reg::S(EXEC + 1)) {
                    return (Bool::TRUE, false);
                }
                let first = block.insts.iter().find(|i| touches_exec(p.wave64, i));
                vec![first.and_then(|i| self.lanes.exec(i))]
            }
        };
        let mut lanes = Bool::FALSE;
        let mut exact = masks.windows(2).all(|m| m[0] == m[1]);
        for m in masks {
            exact &= m.is_some();
            lanes = self.lanes.or(lanes, m.unwrap_or(Bool::TRUE));
        }
        let free = self.lanes.without(lanes, Some(k));
        exact &= free == lanes;
        (free, exact)
    }
}

/// Exact unknown-bit mask after `inst` reads `r` (whose `unknown` bits are unprovided).
/// Returns `Some(0)` if every unknown bit is cleared, `Some(new_bits)` if the operation is a
/// pure positional bit move/mask that preserves which bits are unknown, or `None` if unknown
/// bits could leak into other bits or control/memory.
fn propagated_unknown(inst: &Inst, r: Reg, unknown: u32) -> Option<u32> {
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.sdwa.is_some() || v.dpp.is_some() {
        return None;
    }
    let this = |op: &Operand| regs_of(op).first() == Some(&r);
    let k = |n: usize| v.src.get(n).and_then(constant);
    match (inst.name(), &v.src[..]) {
        ("v_and_b32", [a, c]) if this(a) => constant(c).map(|c| c & unknown),
        ("v_and_b32", [c, a]) if this(a) => constant(c).map(|c| c & unknown),
        ("v_lshrrev_b32", [_, a]) if this(a) => k(0).filter(|&s| s < 32).map(|s| unknown >> s),
        ("v_lshlrev_b32", [_, a]) if this(a) => k(0).filter(|&s| s < 32).map(|s| unknown << s),
        ("v_bfe_u32", [a, _, _]) if this(a) => match (k(1), k(2)) {
            (Some(off), Some(width)) if off < 32 && width < 32 => Some((unknown >> off) & ((1u32 << width) - 1)),
            _ => None,
        },
        ("v_mov_b32", [a]) if this(a) => Some(unknown),
        _ => None,
    }
}

/// The listed loads of `cuts`, each checked to be one.
fn listed(p: &Program, cuts: &[Cut]) -> Result<HashMap<usize, Listed>, String> {
    let mut at = HashMap::new();
    for c in cuts {
        let site = c.site;
        let (_, view) = inst_at(p, site.view).ok_or_else(|| format!("no instruction at the view load {:#x}", site.view))?;
        if view.name() != "s_load_dwordx4" {
            return Err(format!("the view load at {:#x} is {}", site.view, view.name()));
        }
        at.insert(site.view, Listed::View);
        let body = site.body.iter().flat_map(|b| b.loads);
        let loads = site
            .roots
            .iter()
            .map(|&o| (o, Listed::Root))
            .chain(site.loads.iter().chain(body).map(|&(o, f)| (o, Listed::Field(f))));
        for (o, what) in loads {
            let (_, inst) = inst_at(p, o).ok_or_else(|| format!("no instruction at the listed load {o:#x}"))?;
            let loads_memory = matches!(inst.fields, Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. });
            if !loads_memory || !inst.name().contains("load") {
                return Err(format!("the listed load at {o:#x} is {}", inst.name()));
            }
            at.insert(o, what);
        }
    }
    Ok(at)
}

/// The check over the whole program.
pub(super) fn check(p: &Program, cuts: &[Cut]) -> Result<(), String> {
    let walk_branch = p
        .blocks
        .iter()
        .enumerate()
        .map(|(b, block)| {
            let last = block.insts.len().saturating_sub(1);
            cuts.iter().any(|c| c.walk[b] && !c.in_body(b, last))
        })
        .collect();
    let lanes = Conditions::new(p, cuts.iter().map(|c| c.replaced_values(p)).collect(), walk_branch)?;
    let mut flow = Flow {
        p,
        cuts,
        listed: listed(p, cuts)?,
        lanes,
        entry: Vec::new(),
        lds_write_only: true,
        first: first_lane::held(p),
        walk_vgprs: BTreeSet::new(),
        kind_nops: cuts.iter().filter_map(|c| super::body_pre::body_kind_select(p, c.site, c.body.as_ref()?)).collect(),
        sentinels: super::sentinel::proved(p, cuts),
    };
    for (k, c) in cuts.iter().enumerate() {
        let e = block_at(p, c.site.entry).ok_or("no block at E")?;
        let entry = flow.entering(k, c, e);
        flow.entry.push(entry);
    }
    let entries: Vec<(&[bool], Bool)> = cuts.iter().zip(&flow.entry).map(|(c, e)| (c.walk.as_slice(), e.0)).collect();
    flow.lanes.liveness(p, &entries);
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let replaced = flow.replaced(b, i).is_some();
            if replaced {
                flow.walk_vgprs.extend(inst.writes.iter().map(|w| w.0).filter(|&r| per_lane(r)));
            }
            flow.lds_write_only &=
                replaced || !matches!(inst.fields, Fields::Ds { .. }) || inst.name().starts_with("ds_write");
        }
    }
    let input = flow.solve()?;
    for (b, block) in p.blocks.iter().enumerate() {
        let Some(mut state) = input[b].clone() else { continue };
        for (i, inst) in block.insts.iter().enumerate() {
            flow.step(&mut state, b, i, inst, true)?;
        }
    }
    // What each query reads at E: what comes from outside its walk.
    for (k, c) in cuts.iter().enumerate() {
        let e = block_at(p, c.site.entry).ok_or("no block at E")?;
        let mut at_e = State::new();
        for &q in p.blocks[e].preds.iter().filter(|&&q| !c.walk[q]) {
            let Some(state) = input[q].clone() else { continue };
            let state = flow.after(q, state);
            flow.carry(&mut at_e, &state, q, e);
        }
        let entry = flow.entry[k].0;
        for r in c.site.inputs() {
            let Some(hazards) = at_e.get(&r).cloned() else { continue };
            for (kind, lanes) in hazards {
                if matches!(kind, Kind::Dead | Kind::Candidate(_)) && flow.lanes.and(lanes, entry) != Bool::FALSE {
                    return Err(format!("site {k}: the query reads {r:?} at E, which an earlier walk wrote"));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagated_unknown_tracks_shift_and_mask_precisely() {
        // v_lshrrev_b32 v1, 23, v1 (shifts 0xFF00_0000 -> 0x0000_01FE)
        // v_and_b32 v1, 1, v1 (0x01FE & 1 == 0: clears all unknown bits)
        // v_and_b32 v1, 2, v1 (0x01FE & 2 == 2: still unknown!)
        let words: [u32; 4] = [
            0x2C02_0297, // v_lshrrev_b32 v1, 23, v1
            0x3602_0281, // v_and_b32 v1, 1, v1
            0x3602_0282, // v_and_b32 v1, 2, v1
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("builds");
        let insts = &p.blocks[0].insts;
        let shifted = propagated_unknown(&insts[0], Reg::V(1), 0xFF00_0000);
        assert_eq!(shifted, Some(0x0000_01FE));
        assert_eq!(propagated_unknown(&insts[1], Reg::V(1), shifted.unwrap()), Some(0));
        assert_eq!(propagated_unknown(&insts[2], Reg::V(1), shifted.unwrap()), Some(2));
    }
}
