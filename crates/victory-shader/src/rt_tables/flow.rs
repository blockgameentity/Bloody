//! What the code kept outside the walks may read, as one forward pass over registers.
//!
//! With every walk a query, a register a walk wrote holds nothing unless the table lists
//! it, so no kept instruction may read it (in a candidate body: only that site's candidate
//! registers). A node pointer, and the structure's address, may only feed the committed
//! status test, address arithmetic and the listed loads; a listed field load's unknown bits
//! must be dropped by each use. Weaker than vodka's lane-condition analysis: it knows only
//! how lane masks are made from one another (copy, narrow, join), not that two branches are
//! disjoint, so a read it cannot follow refuses the program. One assumption it does not
//! prove: inside a loop outside the walks, a mask's later turns hold no lane its earlier
//! turns did not.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::body::{Range, constant};
use super::types::{Field, Site};
use super::walk::{block_at, inst_at, reads_of, regs_of, status_test};
use crate::gfx10::{Fields, Operand};
use crate::ir::{self, EXEC, Inst, Program, Reg, Value};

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
}

/// What may be wrong with a register's content.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// The walk would have written it and the query does not.
    Dead,
    /// A candidate register: what [`Kind::Dead`] is, except in this site's body.
    Candidate(usize),
    /// A node pointer or the structure's address, or arithmetic on one.
    Address,
    /// A field load: the query does not give these bits.
    Unknown(u32),
}

/// Where a hazard lives: the lanes that wrote it, less those written over since. It is
/// gone once those cover the lanes that wrote it.
#[derive(Clone, PartialEq, Eq)]
struct Lanes {
    /// The writer's lane mask; `None`: any lane.
    born: Option<Value>,
    fresh: BTreeSet<Value>,
}

impl Lanes {
    fn of(born: Option<Value>) -> Self {
        Self { born, fresh: BTreeSet::new() }
    }
}

type Taint = BTreeMap<Kind, Lanes>;
type State = BTreeMap<Reg, Taint>;

fn join(into: &mut State, from: &State) {
    for (r, hazards) in from {
        let into = into.entry(*r).or_default();
        for (kind, lanes) in hazards {
            match into.get_mut(kind) {
                Some(have) => {
                    have.fresh.retain(|v| lanes.fresh.contains(v));
                    if have.born != lanes.born {
                        have.born = None;
                    }
                }
                None => {
                    into.insert(*kind, lanes.clone());
                }
            }
        }
    }
}

/// How a lane mask relates to others.
enum Mask {
    /// The same lanes: a move, or the old EXEC a `saveexec` keeps.
    Copy(Value),
    /// Inside each of these.
    Within(Vec<Value>),
    /// The union of these.
    Union(Vec<Value>),
}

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
    masks: HashMap<Value, Mask>,
    /// Per site, the lanes that enter its walk.
    entry: Vec<Option<Value>>,
    /// No kept instruction reads LDS: what kept code writes there (a walk stack's first
    /// entry) is dead.
    lds_write_only: bool,
}

impl Flow<'_> {
    /// The mask `v` is a copy of, through every move.
    fn origin(&self, mut v: Value) -> Value {
        for _ in 0..64 {
            let Some(&Mask::Copy(w)) = self.masks.get(&v) else { break };
            v = w;
        }
        v
    }

    /// Whether every lane of mask `v` is in one of `fresh` (which holds origins).
    fn covered(&self, v: Value, fresh: &BTreeSet<Value>) -> bool {
        !fresh.is_empty() && self.inside(v, fresh, &mut Vec::new())
    }

    /// `covered`, where a mask met again inside its own derivation (a loop's EXEC, joined
    /// at the header from its back edge) is taken as covered: by induction over the loop's
    /// turns it is, if the masks that enter are.
    fn inside(&self, v: Value, fresh: &BTreeSet<Value>, path: &mut Vec<Value>) -> bool {
        let v = self.origin(v);
        if fresh.contains(&v) || path.contains(&v) {
            return true;
        }
        if path.len() >= 64 {
            return false;
        }
        path.push(v);
        let covered = match self.masks.get(&v) {
            Some(&Mask::Copy(w)) => self.inside(w, fresh, path),
            Some(Mask::Within(of)) => of.iter().any(|&w| self.inside(w, fresh, path)),
            Some(Mask::Union(of)) => !of.is_empty() && of.iter().all(|&w| self.inside(w, fresh, path)),
            None => false,
        };
        path.pop();
        covered
    }

    /// Whether a hazard reaches a lane of `exec` (`None`: a scalar read, every lane's).
    fn live(&self, exec: Option<Value>, fresh: &BTreeSet<Value>) -> bool {
        !exec.is_some_and(|e| self.covered(e, fresh))
    }

    /// The site whose walk code (not body) instruction `(b, i)` is.
    fn replaced(&self, b: usize, i: usize) -> Option<usize> {
        self.cuts.iter().position(|c| c.walk[b] && !c.in_body(b, i))
    }

    fn step(&self, state: &mut State, b: usize, i: usize, inst: &Inst, check: bool) -> Result<(), String> {
        let exec = inst.read(Reg::S(EXEC));
        if let Some(k) = self.replaced(b, i) {
            let site = self.cuts[k].site;
            let born = Lanes::of(self.entry[k]);
            for &(r, _) in &inst.writes {
                if r == Reg::S(EXEC) {
                    continue;
                }
                let mut t = Taint::new();
                if let Some(m) = site.meaning(r) {
                    if m.pointer() {
                        t.insert(Kind::Address, born.clone());
                    }
                } else if site.candidate(r) {
                    t.insert(Kind::Candidate(k), born.clone());
                    let pointer = site.body.as_ref().is_some_and(|body| {
                        body.candidates.iter().any(|c| Reg::V(c.0) == r && c.1.pointer())
                    });
                    if pointer {
                        t.insert(Kind::Address, born.clone());
                    }
                } else {
                    t.insert(Kind::Dead, born.clone());
                }
                state.insert(r, t);
            }
            return Ok(());
        }
        let body = self.cuts.iter().position(|c| c.in_body(b, i));
        let at = inst.machine.offset;
        let listed = self.listed.get(&at).copied();
        let alu = matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_));
        let dead_store = self.lds_write_only && matches!(inst.fields, Fields::Ds { .. });
        let mut address = false;
        for r in reads_of(inst) {
            if r == Reg::S(EXEC) {
                continue;
            }
            let Some(hazards) = state.get(&r) else { continue };
            for (&kind, lanes) in hazards {
                if !self.live(exec, &lanes.fresh) {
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
                            address = true;
                            None
                        }
                        _ => Some("the structure's address"),
                    },
                    Kind::Unknown(bits) if drops(inst, r, bits) => None,
                    Kind::Unknown(_) => Some("with bits the query does not give"),
                };
                if let Some(wrong) = wrong
                    && check
                {
                    return Err(format!("{at:#x} ({}) reads {r:?}, {wrong}", inst.name()));
                }
            }
        }
        let (mut gives_address, mut gives_unknown) = (address, 0);
        match listed {
            Some(Listed::View) => gives_address = true,
            Some(Listed::Root) => gives_address = false,
            Some(Listed::Field(f)) => {
                gives_address = f == Field::Base;
                gives_unknown = f.unknown();
            }
            None => {}
        }
        for &(r, _) in &inst.writes {
            if r == Reg::S(EXEC) {
                continue;
            }
            // Lanes outside EXEC keep a VGPR's old value.
            let mut t = match (r, exec) {
                (Reg::V(_), Some(e)) => {
                    let mut old = state.get(&r).cloned().unwrap_or_default();
                    let e = self.origin(e);
                    old.retain(|_, lanes| {
                        lanes.fresh.insert(e);
                        !lanes.born.is_some_and(|born| self.covered(born, &lanes.fresh))
                    });
                    old
                }
                _ => Taint::new(),
            };
            let born = Lanes::of(exec.filter(|_| matches!(r, Reg::V(_))).map(|e| self.origin(e)));
            if gives_address {
                t.insert(Kind::Address, born.clone());
            }
            if gives_unknown != 0 {
                t.insert(Kind::Unknown(gives_unknown), born);
            }
            if t.is_empty() {
                state.remove(&r);
            } else {
                state.insert(r, t);
            }
        }
        Ok(())
    }

    /// The state at each block's start.
    fn solve(&self) -> Vec<Option<State>> {
        let order = ir::reverse_postorder(&self.p.blocks);
        let mut input: Vec<Option<State>> = vec![None; self.p.blocks.len()];
        let mut out: Vec<Option<State>> = vec![None; self.p.blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order {
                let mut state = State::new();
                for &q in &self.p.blocks[b].preds {
                    if let Some(o) = &out[q] {
                        join(&mut state, o);
                    }
                }
                input[b] = Some(state.clone());
                for (i, inst) in self.p.blocks[b].insts.iter().enumerate() {
                    // Errors are reported by the final pass, on the fixed point.
                    let _ = self.step(&mut state, b, i, inst, false);
                }
                if out[b].as_ref() != Some(&state) {
                    out[b] = Some(state);
                    changed = true;
                }
            }
        }
        input
    }
}

/// Whether `inst` removes every bit of `unknown` from `r`.
fn drops(inst: &Inst, r: Reg, unknown: u32) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.sdwa.is_some() || v.dpp.is_some() {
        return false;
    }
    let this = |op: &Operand| regs_of(op).first() == Some(&r);
    let k = |n: usize| v.src.get(n).and_then(constant);
    match (inst.name(), &v.src[..]) {
        ("v_and_b32", [a, c]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
        ("v_and_b32", [c, a]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
        ("v_lshrrev_b32", [_, a]) if this(a) => k(0).is_some_and(|s| s < 32 && unknown >> s == 0),
        ("v_bfe_u32", [a, _, _]) if this(a) => match (k(1), k(2)) {
            (Some(off), Some(width)) if off < 32 && width < 32 => (unknown >> off) & ((1u32 << width) - 1) == 0,
            _ => false,
        },
        _ => false,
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

/// What each instruction says of the lane masks it writes.
fn masks(p: &Program) -> HashMap<Value, Mask> {
    let mut masks = HashMap::new();
    // A mask joined from several paths is one of them: covered where all are.
    for phi in p.blocks.iter().flat_map(|b| &b.phis) {
        if matches!(phi.reg, Reg::S(_)) {
            masks.insert(phi.value, Mask::Union(phi.args.clone()));
        }
    }
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        let own = &inst.reads[..inst.src_reads];
        let sgprs = || own.iter().filter(|(r, _)| matches!(r, Reg::S(c) if *c != EXEC)).map(|r| r.1);
        let exec = inst.read(Reg::S(EXEC));
        // `a & !b` is inside `a`, its first operand.
        if name.starts_with("s_andn2")
            && let Fields::Sop { src, .. } = &inst.fields
            && let Some(first) = src.first().and_then(|s| regs_of(s).first().copied())
            && let Some(from) = inst.read(first)
        {
            for &(r, w) in &inst.writes {
                if r == Reg::S(EXEC) || (!name.ends_with("saveexec_b32") && matches!(r, Reg::S(_))) {
                    masks.insert(w, Mask::Within(vec![from]));
                }
            }
            if name.ends_with("saveexec_b32") {
                for &(r, w) in &inst.writes {
                    if let (Reg::S(c), Some(e)) = (r, exec)
                        && c != EXEC
                    {
                        masks.insert(w, Mask::Copy(e));
                    }
                }
            }
            continue;
        }
        if name.ends_with("saveexec_b32") {
            // The destination keeps EXEC; the new EXEC is its AND (or OR) with the source.
            for &(r, w) in &inst.writes {
                match r {
                    Reg::S(EXEC) if name.starts_with("s_and_saveexec") => {
                        masks.insert(w, Mask::Within(exec.into_iter().chain(sgprs()).collect()));
                    }
                    Reg::S(EXEC) if name.starts_with("s_or_saveexec") => {
                        masks.insert(w, Mask::Union(exec.into_iter().chain(sgprs()).collect()));
                    }
                    Reg::S(_) => {
                        if let Some(e) = exec {
                            masks.insert(w, Mask::Copy(e));
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }
        let from: Vec<Value> = if name == "s_mov_b32" || name == "s_and_b32" || name == "s_or_b32" {
            // (EXEC as a source is its first read where the instruction names it)
            let named_exec = matches!(&inst.fields, Fields::Sop { src, .. }
                if src.iter().any(|s| regs_of(s).contains(&Reg::S(EXEC))));
            exec.into_iter().filter(|_| named_exec).chain(sgprs()).collect()
        } else {
            Vec::new()
        };
        for &(r, w) in &inst.writes {
            if !matches!(r, Reg::S(_)) {
                continue;
            }
            match name {
                "s_mov_b32" => {
                    if let [from] = from[..] {
                        masks.insert(w, Mask::Copy(from));
                    }
                }
                "s_and_b32" => {
                    masks.insert(w, Mask::Within(from.clone()));
                }
                // Only where both operands are masks: an immediate would be left out.
                "s_or_b32" if from.len() == 2 => {
                    masks.insert(w, Mask::Union(from.clone()));
                }
                _ if name.starts_with("v_cmpx") && r == Reg::S(EXEC) => {
                    masks.insert(w, Mask::Within(exec.into_iter().collect()));
                }
                _ => {}
            }
        }
    }
    masks
}

/// The check over the whole program.
pub(super) fn check(p: &Program, cuts: &[Cut]) -> Result<(), String> {
    let mut flow = Flow { p, cuts, listed: listed(p, cuts)?, masks: masks(p), entry: Vec::new(), lds_write_only: true };
    flow.entry = cuts
        .iter()
        .map(|c| {
            let e = block_at(p, c.site.entry)?;
            let block = &p.blocks[e];
            // E heads the walk's loop: the entering lanes are what comes from outside it.
            let exec = match block.phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                Some(ph) => {
                    let mut outside = block.preds.iter().zip(&ph.args).filter(|(q, _)| !c.walk[**q]).map(|p| *p.1);
                    let first = outside.next()?;
                    outside.all(|v| flow.origin(v) == flow.origin(first)).then_some(first)?
                }
                None => block.insts.iter().find_map(|i| i.read(Reg::S(EXEC)))?,
            };
            Some(flow.origin(exec))
        })
        .collect();
    flow.lds_write_only = p.blocks.iter().enumerate().all(|(b, block)| {
        block.insts.iter().enumerate().all(|(i, inst)| {
            !matches!(inst.fields, Fields::Ds { .. })
                || inst.name().starts_with("ds_write")
                || flow.replaced(b, i).is_some()
        })
    });
    let input = flow.solve();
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
            let Some(mut state) = input[q].clone() else { continue };
            for (i, inst) in p.blocks[q].insts.iter().enumerate() {
                flow.step(&mut state, q, i, inst, false)?;
            }
            join(&mut at_e, &state);
        }
        let exec = flow.entry[k];
        for r in c.site.inputs() {
            let dead = at_e.get(&r).is_some_and(|hazards| {
                hazards.iter().any(|(kind, lanes)| {
                    matches!(kind, Kind::Dead | Kind::Candidate(_)) && flow.live(exec, &lanes.fresh)
                })
            });
            if dead {
                return Err(format!("site {k}: the query reads {r:?} at E, which an earlier walk wrote"));
            }
        }
    }
    Ok(())
}
