//! Alpha-killed pixels that run on for their quad (`VICTORY_QUAD_KILL`): which branches of a pixel
//! program are kills, and the proof that a pixel past one changes nothing.
//!
//! The console's compiler keeps the live pixels in an SGPR mask. A `discard` takes the failing lanes
//! out of it and leaves the program only when the *wave* has none left; otherwise it widens the mask
//! to whole quads and goes on under that:
//!
//! ```text
//! s_andn2_b64 live, live, exec        ; exec = the lanes that failed
//! s_cbranch_scc0 EXIT                 ; no lane of the wave is live
//! s_wqm_b64   tmp, live
//! s_and_b64   exec, saved, tmp        ; dead lanes beside a live one stay on
//! ...
//! s_and_b64   exec, exec, live        ; exact again, for the exports
//! ```
//!
//! Taken as the lane's own bit ([`super`]) the branch ends every dead lane at once, and the live
//! ones of its quad sample with a neighbour missing. [`plan`] finds such a branch by its form: SCC
//! of the operation that made a mask an `s_wqm` widens (it, or a mask made of it), whose other side
//! only ends the program. Past it a lane goes on when some lane of its quad is live
//! ([`super::Atom::QuadLive`], [`Exit::Ask`]) or always ([`Exit::GoOn`]).
//!
//! **Silence.** `s_wqm` of the live mask is then "all lanes here", so EXEC holds dead lanes until the
//! program narrows it by the live mask. A kill is planned only if every store, atomic and
//! valid-mask export it leads to runs under an EXEC that *descends* from its live mask: made from it
//! by AND, by ANDN2 with it on the left, by a compare under it, or joined from such masks only. A
//! lane that is dead at the kill has 0 in every descendant, whatever way it goes on.
//!
//! The rule (a kill asks the quad, and past it the live mask's `s_wqm` is implied) is vodka's
//! (skuza-oss/vodka, GPL-3.0, a fork of larp: `larp-shader/src/structure.rs`, `live_quad_sources`,
//! `Atom::QuadLive`); the search by descent and the proof are ours.

use victory_spirv::det::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit as IrExit, Inst, Program, Reg, Value};

/// `VICTORY_QUAD_KILL` (keyed): `1`, the default, asks the quad where its lanes are together; `0` = every killed
/// pixel ends at once, `all` never leaves early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    Ask,
    GoOn,
}

pub fn mode() -> Mode {
    match std::env::var("VICTORY_QUAD_KILL").as_deref().map(str::trim) {
        Ok("0" | "off") => Mode::Off,
        Ok("all") => Mode::GoOn,
        _ => Mode::Ask,
    }
}

/// How a lane passes a kill's branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// It leaves when no lane of its quad is live.
    Ask,
    /// It never leaves there.
    GoOn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kill {
    /// The live mask the kill makes (its low dword).
    pub live: Value,
    pub exit: Exit,
}

/// What [`super::structure_kills`] does differently.
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// By the block the kill's branch closes.
    pub kills: HashMap<usize, Kill>,
    /// The live masks past them: the kills' own and their joins. `s_wqm` of one is "every lane here".
    pub live: HashSet<Value>,
}

/// Why a program with kills keeps them per lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// A store, atomic or valid-mask export at this offset is not under a descendant of the live mask.
    NotSilent(usize),
    /// The kill is in a loop that makes the live mask anew.
    LiveMadeAnew(usize),
}

/// The value of a lane-mask source operand's low dword.
fn source(inst: &Inst, op: Option<&Operand>) -> Option<Value> {
    match op? {
        Operand::Scalar { code, .. } if *code != NULL => inst.read(Reg::S(*code)),
        _ => None,
    }
}

fn mask_name(p: &Program, inst: &Inst) -> Option<&'static str> {
    inst.name().strip_prefix("s_")?.strip_suffix(if p.wave64 { "_b64" } else { "_b32" })
}

/// Whether the mask `inst` writes as `v` is 0 wherever one of `off` is.
fn descends(p: &Program, inst: &Inst, v: Value, off: &HashSet<Value>) -> bool {
    let is_off = |v: Option<Value>| v.is_some_and(|v| off.contains(&v));
    match &inst.fields {
        // A compare's mask holds lanes of EXEC only.
        Fields::Valu(_) => inst.name().starts_with("v_cmp") && is_off(inst.read(Reg::S(EXEC))),
        Fields::Sop { src, .. } => {
            let Some(name) = mask_name(p, inst) else { return false };
            let (a, b) = (is_off(source(inst, src.first())), is_off(source(inst, src.get(1))));
            let exec = is_off(inst.read(Reg::S(EXEC)));
            if let Some(f) = name.strip_suffix("_saveexec") {
                return if inst.write(Reg::S(EXEC)) == Some(v) {
                    match f {
                        "and" => a || exec,
                        "andn2" => a,
                        "andn1" => exec,
                        _ => false,
                    }
                } else {
                    exec
                };
            }
            match name {
                "mov" => a,
                "and" => a || b,
                "andn2" => a,
                "or" | "xor" | "cselect" => a && b,
                _ => false,
            }
        }
        _ => false,
    }
}

/// Blocks reached from `from`, itself only when on a cycle.
fn reached(p: &Program, from: usize) -> Vec<bool> {
    let mut seen = vec![false; p.blocks.len()];
    let mut work = vec![from];
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut seen[b], true) {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    seen
}

/// The blocks the live side of the kill that closes `block` reaches (none if it is no kill).
pub fn past(p: &Program, block: usize) -> Vec<bool> {
    kill_at(p, block).map_or_else(|| vec![false; p.blocks.len()], |(_, on)| reached(p, on))
}

/// The masks a lane dead at the kill in `block` has 0 in, past it (`past`: the blocks the live side
/// reaches): the largest set in which each is made of others. `None`: the kill's own mask is not one
/// when the kill comes round again.
fn descendants(p: &Program, block: usize, live: Value, past: &[bool]) -> Option<HashSet<Value>> {
    let mut off: HashSet<Value> = HashSet::default();
    off.insert(live);
    let inside = |b: usize| past[b];
    for (_, block) in p.blocks.iter().enumerate().filter(|(b, _)| inside(*b)) {
        off.extend(block.phis.iter().filter(|f| matches!(f.reg, Reg::S(_))).map(|f| f.value));
        off.extend(block.insts.iter().flat_map(|i| &i.writes).filter(|w| matches!(w.0, Reg::S(_))).map(|w| w.1));
    }
    loop {
        let mut wrong = Vec::new();
        for (_, k) in p.blocks.iter().enumerate().filter(|(b, _)| inside(*b)) {
            for phi in &k.phis {
                // An edge no dead lane comes over says nothing.
                let ok = k.preds.iter().zip(&phi.args).all(|(&q, a)| !(past[q] || q == block) || off.contains(a));
                if off.contains(&phi.value) && !ok {
                    wrong.push(phi.value);
                }
            }
            for inst in &k.insts {
                wrong.extend(inst.writes.iter().map(|w| w.1).filter(|v| off.contains(v) && !descends(p, inst, *v, &off)));
            }
        }
        if wrong.is_empty() {
            return Some(off);
        }
        if wrong.contains(&live) {
            return None;
        }
        wrong.iter().for_each(|v| {
            off.remove(v);
        });
    }
}

/// Whether a lane that runs `inst` changes something outside itself.
pub fn has_effect(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Exp { vm, .. } => *vm,
        Fields::Valu(_) | Fields::Sop { .. } | Fields::Sopp { .. } => false,
        _ => {
            let n = inst.name();
            n.contains("store") || n.contains("atomic") || (n.starts_with("ds_") && !n.starts_with("ds_read") && !n.starts_with("ds_load") && !n.contains("swizzle") && !n.contains("permute"))
        }
    }
}

/// Whether block `b` leads only to the end, changing nothing but a null export.
fn only_ends(p: &Program, mut b: usize) -> bool {
    for _ in 0..8 {
        let quiet = p.blocks[b].insts.iter().all(|i| match &i.fields {
            Fields::Exp { target, .. } => *target == 9,
            Fields::Sop { .. } | Fields::Sopp { .. } => true,
            _ => false,
        });
        match p.blocks[b].exit {
            _ if !quiet => return false,
            IrExit::End => return true,
            IrExit::Jump(t) => b = t,
            _ => return false,
        }
    }
    false
}

/// `(live mask, side the live lanes take)` if block `b` closes with a branch on "no lane is left in the
/// mask", over a side that only ends.
fn kill_at(p: &Program, b: usize) -> Option<(Value, usize)> {
    let IrExit::Branch { taken, not_taken } = p.blocks[b].exit else { return None };
    let last = p.blocks[b].insts.last()?;
    let (out, on) = match last.name() {
        "s_cbranch_scc0" => (taken, not_taken),
        "s_cbranch_scc1" => (not_taken, taken),
        _ => return None,
    };
    if out == on || !only_ends(p, out) {
        return None;
    }
    let scc = last.read(Reg::Scc)?;
    let made = p.blocks[b].insts.iter().find(|i| i.write(Reg::Scc) == Some(scc))?;
    let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } = &made.fields else { return None };
    let masks = matches!(mask_name(p, made)?, "and" | "andn2");
    (masks && *code != EXEC && *code != NULL).then_some(())?;
    Some((made.write(Reg::S(*code))?, on))
}

/// The kills of `p`, each leaving as `exit` says for its block, or why they stay per lane. `Ok(None)`:
/// the program has none.
pub fn plan(p: &Program, exit: impl Fn(usize) -> Exit) -> Result<Option<Plan>, Refusal> {
    let mut plan = Plan::default();
    for b in 0..p.blocks.len() {
        let Some((live, on)) = kill_at(p, b) else { continue };
        let past = reached(p, on);
        let Some(off) = descendants(p, b, live, &past) else {
            // Not a live mask that only shrinks: a loop's own mask, or a kill we cannot follow.
            let widened = p.blocks.iter().flat_map(|k| &k.insts).any(|i| widens(i, |v| v == live));
            if widened {
                return Err(Refusal::LiveMadeAnew(p.blocks[b].offset));
            }
            continue;
        };
        let seen = |b: &usize| past[*b];
        let insts = || (0..p.blocks.len()).filter(seen).flat_map(|b| &p.blocks[b].insts);
        // No `s_wqm` of it: nothing after needs the neighbours, and the console masks them off.
        if !insts().any(|i| widens(i, |v| off.contains(&v))) {
            continue;
        }
        if let Some(loud) = insts().find(|i| has_effect(i) && !i.read(Reg::S(EXEC)).is_some_and(|e| off.contains(&e))) {
            return Err(Refusal::NotSilent(loud.machine.offset));
        }
        plan.kills.insert(b, Kill { live, exit: exit(b) });
    }
    plan.live = live_masks(p, plan.kills.values().map(|k| k.live));
    Ok((!plan.kills.is_empty()).then_some(plan))
}

/// `kills` and the phis that join only them and copies of the EXEC the program starts with.
fn live_masks(p: &Program, kills: impl Iterator<Item = Value>) -> HashSet<Value> {
    let own: HashSet<Value> = kills.collect();
    let mut start: HashSet<Value> = p.inputs.iter().filter(|i| i.0 == Reg::S(EXEC)).map(|i| i.1).collect();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        if mask_name(p, inst) == Some("mov") && widened(inst).is_some_and(|v| start.contains(&v)) {
            start.extend(inst.writes.iter().map(|w| w.1));
        }
    }
    let phis = || p.blocks.iter().flat_map(|b| &b.phis).filter(|f| matches!(f.reg, Reg::S(_)));
    let mut live = own.clone();
    live.extend(phis().map(|f| f.value));
    loop {
        let wrong: Vec<Value> = phis()
            .filter(|f| live.contains(&f.value) && !f.args.iter().all(|a| live.contains(a) || start.contains(a)))
            .map(|f| f.value)
            .collect();
        if wrong.is_empty() {
            return live;
        }
        wrong.iter().for_each(|v| {
            live.remove(v);
        });
    }
}

/// Whether `inst` is an `s_wqm` of a mask `of` accepts.
fn widens(inst: &Inst, of: impl Fn(Value) -> bool) -> bool {
    inst.name().starts_with("s_wqm_b") && widened(inst).is_some_and(of)
}

/// The mask an `s_wqm` (or a mask move) reads: its low dword.
pub fn widened(inst: &Inst) -> Option<Value> {
    let Fields::Sop { src, .. } = &inst.fields else { return None };
    source(inst, src.first())
}
