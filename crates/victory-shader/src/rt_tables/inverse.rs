//! The ray query computes the inverse of its direction itself; the console hands its node
//! test three registers for it. At every node test of the walk, of either level, those must
//! hold the reciprocal of the direction the same test names.
//!
//! One lane is run over the straight code before E and then over the walk, to a fixed point.
//! A register carries a name for its value:
//!
//! - a copy (`v_mov_b32`, `s_mov_b32`, `v_cndmask_b32` of a known mask) carries the name;
//! - `v_rcp_f32` of a value named n gives "reciprocal of n", of a constant the constant;
//! - any other write in a lane of EXEC gives the name of that instruction's result, which
//!   first ends the name in every register still holding its last result;
//! - an unknown bit of EXEC forks the run, and ways into a block keep what they agree on.
//!
//! So a saved and restored inverse stays the inverse of the saved and restored direction,
//! and anything else (a clamped or otherwise changed inverse) refuses the site.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::entry_values::{Root, at_entry};

use super::stop::{Known, step, successors};
use super::types::Site;
use super::walk::address;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg};

/// A value's name. Below [`CONSTANT`]: a result of an instruction, or what a register held
/// before the run, [`RECIPROCAL`] set for its reciprocal.
type Name = u64;
const CONSTANT: Name = 1 << 62;
const RECIPROCAL: Name = 1 << 63;
const RESULT: Name = 1 << 61;
/// A name given where ways meet: bits 16 and up say which join.
const JOINED: Name = 1 << 60;
/// A root read off the SSA form at E.
const ROOT: Name = 1 << 59;
const SLOTS: u64 = (1 << 40) - 1;

type Names = BTreeMap<Reg, Name>;

fn key(r: Reg) -> u64 {
    match r {
        Reg::S(n) => u64::from(n),
        Reg::V(n) => 512 + u64::from(n),
        Reg::Scc => 1024,
    }
}

/// The name of the reciprocal of `n`; of a reciprocal there is none.
fn reciprocal(n: Name) -> Option<Name> {
    if n & CONSTANT != 0 {
        return Some(CONSTANT | u64::from((1.0 / f32::from_bits(n as u32)).to_bits()));
    }
    (n & RECIPROCAL == 0).then_some(n | RECIPROCAL)
}

/// Ends the name `result` (and its reciprocal) wherever it is held.
fn end(names: &mut Names, result: Name) {
    names.retain(|_, n| *n & !RECIPROCAL != result);
}

/// The name of an operand's value, where the operand is plain.
fn source(names: &mut Names, op: &Operand, at: usize) -> Option<Name> {
    if let Some(c) = super::body::constant(op).or_else(|| float_constant(op)) {
        return Some(CONSTANT | u64::from(c));
    }
    let r = match *op {
        Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
        Operand::Scalar { code, dwords: 1 } => Reg::S(code),
        _ => return None,
    };
    // (a register without a name gets one of this read, so that a copy of it stays equal)
    let fresh = RESULT | (at as u64) << 12 | 1 << 11 | key(r);
    if !names.contains_key(&r) {
        end(names, fresh);
    }
    Some(*names.entry(r).or_insert(fresh))
}

fn float_constant(op: &Operand) -> Option<u32> {
    let Operand::Const(c @ 240..=247) = *op else { return None };
    let floats = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
    Some(floats[usize::from(c - 240)].to_bits())
}

/// The sources of an unmodified copy, select or reciprocal.
fn plain(inst: &Inst) -> Option<(&str, &[Operand])> {
    match &inst.fields {
        Fields::Valu(v) => {
            let plain = v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0;
            (plain && v.sdwa.is_none() && v.dpp.is_none()).then(|| (inst.name(), &v.src[..]))
        }
        Fields::Sop { src, .. } => Some((inst.name(), &src[..])),
        _ => None,
    }
}

/// What `inst` leaves in the names of this lane, run with `known`.
fn carry(known: &Known, names: &mut Names, inst: &Inst) {
    let at = inst.machine.offset;
    // (a relative move writes a register nobody names)
    if inst.name().starts_with("v_movreld") || inst.name().starts_with("v_movrelsd") {
        names.clear();
        return;
    }
    let value = match plain(inst) {
        Some(("v_mov_b32" | "s_mov_b32", [a, ..])) => source(names, a, at),
        Some(("v_rcp_f32" | "v_rcp_iflag_f32", [a, ..])) => source(names, a, at).and_then(reciprocal),
        Some(("v_cndmask_b32", [a, b, rest @ ..])) => {
            let mask = match rest.first() {
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => Reg::S(crate::ir::VCC),
            };
            match known.get(&mask) {
                Some(1) => source(names, b, at),
                Some(_) => source(names, a, at),
                None => source(names, a, at).filter(|&a| source(names, b, at) == Some(a)),
            }
        }
        _ => None,
    };
    // (a lane write and a scalar write are not masked by EXEC)
    let exec = known.get(&Reg::S(EXEC)).copied();
    for &(r, _) in &inst.writes {
        let lane = inst.name() == "v_writelane_b32";
        match r {
            Reg::V(_) if !lane && exec == Some(0) => continue,
            Reg::V(_) if lane || exec.is_none() => {
                names.remove(&r);
                continue;
            }
            _ => {}
        }
        let name = match value {
            Some(value) => value,
            None => {
                let result = RESULT | (at as u64) << 12 | key(r);
                end(names, result);
                result
            }
        };
        names.insert(r, name);
    }
}

/// `n` as the value it is the plain (`false`) or reciprocal (`true`) of: a constant is
/// either, where its reciprocal's reciprocal is it.
fn read_as(n: Name, reciprocal_of: bool) -> Option<Name> {
    if n & CONSTANT != 0 {
        if !reciprocal_of {
            return Some(n);
        }
        let other = reciprocal(n)?;
        return (reciprocal(other) == Some(n)).then_some(other);
    }
    ((n & RECIPROCAL != 0) == reciprocal_of).then_some(n & !RECIPROCAL)
}

/// Makes `at` what holds both there and in `other`, at the join `slot`; whether that changed
/// it. Names only say which registers hold equal values, or one the reciprocal of another's,
/// so the join keeps those relations: registers that held one value `a` there and one value
/// `b` in `other` get one name of this join, their reciprocals its reciprocal. Every name
/// this join gave earlier is given anew, so it cannot meet an old one.
fn join((known, names): &mut (Known, Names), other: &(Known, Names), slot: u64) -> bool {
    let before = (known.len(), names.clone());
    known.retain(|r, v| other.0.get(r) == Some(v));
    let minted = |n: Name| n & (CONSTANT | RESULT | JOINED) == JOINED && (n >> 16) & SLOTS == slot;
    let mut classes: HashMap<(Name, Name), Name> = HashMap::new();
    let mut joined = Names::new();
    // (plain names first, so a reciprocal finds the class of what it is the reciprocal of)
    for flag in [false, true] {
        for (&r, &a) in names.iter() {
            let Some(&b) = other.1.get(&r) else { continue };
            if joined.contains_key(&r) {
                continue;
            }
            if a == b && !minted(a) {
                joined.insert(r, a);
                continue;
            }
            let (Some(a), Some(b)) = (read_as(a, flag), read_as(b, flag)) else { continue };
            let name = match classes.get(&(a, b)) {
                Some(&name) => name,
                None if !flag => {
                    let name = JOINED | slot << 16 | key(r);
                    classes.insert((a, b), name);
                    name
                }
                None => {
                    let name = JOINED | slot << 16 | 1 << 11 | key(r);
                    classes.insert((a, b), name);
                    name
                }
            };
            joined.insert(r, if flag { name | RECIPROCAL } else { name });
        }
    }
    *names = joined;
    before.0 != known.len() || before.1 != *names
}

/// The direction and inverse-direction registers of the node test `inst`.
fn ray_of(inst: &Inst, node_dwords: usize) -> Option<([Reg; 3], [Reg; 3])> {
    let regs = address(inst)?;
    (regs.len() == node_dwords + 10).then(|| {
        let at = |first: usize| std::array::from_fn(|k| Reg::V(regs[first + k]));
        (at(node_dwords + 4), at(node_dwords + 7))
    })
}

/// Refuses a walk `w` entered at block `e` with a node test whose inverse direction may not
/// be that of its direction. `before` is the straight code run last before E. Where that
/// code alone does not show it, the run starts again from what the SSA form says the
/// registers hold at E ([`super::entry_values`]).
pub(super) fn check(site: &Site, p: &Program, w: &[bool], e: usize, before: &[usize]) -> Result<(), String> {
    let exec = Reg::S(EXEC);
    let mut known = Known::from([(exec, 1)]);
    let mut names = Names::new();
    for &b in before {
        for inst in &p.blocks[b].insts {
            carry(&known, &mut names, inst);
            step(p.wave64, &mut known, inst);
            if inst.writes.iter().any(|x| x.0 == exec) {
                let narrows = inst.name().starts_with("v_cmpx") || inst.name().starts_with("s_and_saveexec");
                if !narrows {
                    // Lanes it adds were not written by the code before it.
                    known.clear();
                    names.clear();
                }
                known.insert(exec, 1);
            }
        }
    }
    known.insert(exec, 1);
    let Err(refused) = walk(site, p, w, e, known.clone(), names) else { return Ok(()) };
    let names: Names = at_entry(p, w, e)
        .into_iter()
        .map(|(r, (root, inverted))| {
            let name = match root {
                Root::Constant(c) => CONSTANT | u64::from(c),
                Root::Value(v) => ROOT | u64::from(v.0),
            };
            (r, if inverted { reciprocal(name).unwrap_or(name) } else { name })
        })
        .collect();
    walk(site, p, w, e, known, names).map_err(|_| refused)
}

/// The run over the walk, from `known` and `names` at E.
fn walk(site: &Site, p: &Program, w: &[bool], e: usize, known: Known, names: Names) -> Result<(), String> {
    let exec = Reg::S(EXEC);
    let node_dwords = if site.bottom.is_some() { 1 } else { 2 };
    // Per block and per bit of the lane's EXEC there: what every way in knows.
    let mut entered: HashMap<(usize, Option<u32>), (Known, Names)> = HashMap::new();
    // Forked runs, then the joins that changed, each once.
    let mut work = vec![(e, 0, known, names)];
    let mut dirty: BTreeSet<(usize, Option<u32>)> = BTreeSet::new();
    'paths: while let Some((b, from, mut known, mut names)) = work.pop().or_else(|| {
        let slot = dirty.pop_first()?;
        let (known, names) = entered[&slot].clone();
        Some((slot.0, 0, known, names))
    }) {
        for (i, inst) in p.blocks[b].insts.iter().enumerate().skip(from) {
            let test = inst.machine.offset == site.test || Some(inst.machine.offset) == site.bottom;
            if test && known.get(&exec) != Some(&0) {
                let Some((direction, inverse)) = ray_of(inst, node_dwords) else {
                    return Err("inverse direction: a node test without the ten ray registers".into());
                };
                for k in 0..3 {
                    let want = names.get(&direction[k]).copied().and_then(reciprocal);
                    if want.is_none() || names.get(&inverse[k]).copied() != want {
                        let (Reg::V(d), Reg::V(r)) = (direction[k], inverse[k]) else { unreachable!() };
                        return Err(format!(
                            "inverse direction: at the node test {:#x} v{r} may not be 1 / v{d}",
                            inst.machine.offset
                        ));
                    }
                }
            }
            carry(&known, &mut names, inst);
            step(p.wave64, &mut known, inst);
            if !known.contains_key(&exec) {
                for bit in [0, 1] {
                    let mut known = known.clone();
                    known.insert(exec, bit);
                    // (a mask moved into EXEC is EXEC)
                    if let Fields::Sop { src, .. } = &inst.fields
                        && inst.name().starts_with("s_mov")
                        && let Some(&Operand::Scalar { code, .. }) = src.first()
                    {
                        known.insert(Reg::S(code), bit);
                    }
                    work.push((b, i + 1, known, names.clone()));
                }
                continue 'paths;
            }
        }
        for s in successors(&p.blocks[b], &known) {
            if !w[s] {
                continue;
            }
            let slot = (s, known.get(&exec).copied());
            let state = (known.clone(), names.clone());
            let changed = match entered.entry(slot) {
                Entry::Vacant(at) => {
                    at.insert(state);
                    true
                }
                Entry::Occupied(mut at) => {
                    let id = (s as u64) << 2 | known.get(&exec).map_or(2, |&bit| u64::from(bit & 1));
                    join(at.get_mut(), &state, id)
                }
            };
            if changed {
                dirty.insert(slot);
            }
        }
    }
    Ok(())
}
