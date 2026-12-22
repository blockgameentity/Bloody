//! Whether a commit ends the lane's walk: the console's accept-first-hit.
//!
//! One committing lane is run on from the instruction that makes the mask of a commit
//! select. Of a VGPR its word is kept where known, of a scalar register the lane's bit of it
//! as a mask; everything else is unknown. The walk ends at the commit where no node test can
//! run with the lane in EXEC afterwards. An unknown never proves that, so a walk this pass
//! cannot follow reads as one that goes on.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg, VCC};

/// For each scalar mask register, those that hold a superset of it.
type Within = BTreeMap<u8, BTreeSet<u8>>;

/// The mask registers `inst` leaves within others.
fn within(sets: &mut Within, inst: &Inst) {
    let name = inst.name();
    let scalar = |op: Option<&Operand>| match op {
        Some(&Operand::Scalar { code, .. }) => Some(code),
        _ => None,
    };
    let above = |sets: &Within, r: Option<u8>| {
        r.map_or_else(BTreeSet::new, |r| {
            let mut up = sets.get(&r).cloned().unwrap_or_default();
            up.insert(r);
            up
        })
    };
    let forget = |sets: &mut Within, r: u8| {
        sets.remove(&r);
        sets.values_mut().for_each(|up| {
            up.remove(&r);
        });
    };
    // Gives `d` the registers `up`, and itself to those already within `equals`.
    let define = |sets: &mut Within, d: u8, mut up: BTreeSet<u8>, equals: Option<u8>| {
        forget(sets, d);
        up.remove(&d);
        if let Some(e) = equals.filter(|&e| e != d) {
            sets.values_mut().filter(|u| u.contains(&e)).for_each(|u| {
                u.insert(d);
            });
            sets.entry(e).or_default().insert(d);
        }
        sets.insert(d, up);
    };
    let written: Vec<u8> =
        inst.writes.iter().filter_map(|w| if let Reg::S(r) = w.0 { Some(r) } else { None }).collect();
    let Fields::Sop { src, dst, .. } = &inst.fields else {
        for d in written {
            // (a compare's mask lies within EXEC, and `v_cmpx` only narrows EXEC)
            if name.starts_with("v_cmpx") && d == EXEC {
                let up = sets.get(&EXEC).cloned().unwrap_or_default();
                define(sets, EXEC, up, None);
            } else if name.starts_with("v_cmp") {
                let up = above(sets, Some(EXEC));
                define(sets, d, up, None);
            } else {
                forget(sets, d);
            }
        }
        return;
    };
    let (a, b) = (scalar(src.first()), scalar(src.get(1)));
    let d = scalar(dst.as_ref());
    if let Some(op) = name.strip_suffix("_saveexec_b32") {
        let mut new = match op {
            "s_and" => &above(sets, a) | &above(sets, Some(EXEC)),
            "s_andn1" => above(sets, Some(EXEC)),
            "s_andn2" => above(sets, a),
            _ => BTreeSet::new(),
        };
        if let Some(d) = d {
            let up = sets.get(&EXEC).cloned().unwrap_or_default();
            define(sets, d, up, Some(EXEC));
            // (the new EXEC lies within the saved one where it narrows)
            if op == "s_and" || op == "s_andn1" {
                new.insert(d);
            } else {
                new.remove(&d);
            }
        }
        new.remove(&EXEC);
        define(sets, EXEC, new, None);
        return;
    }
    for w in written {
        if Some(w) != d {
            forget(sets, w);
            continue;
        }
        match name {
            "s_mov_b32" => {
                let up = above(sets, a);
                define(sets, w, up, a);
            }
            "s_and_b32" => {
                let up = &above(sets, a) | &above(sets, b);
                define(sets, w, up, None);
            }
            "s_andn2_b32" => {
                let up = above(sets, a);
                define(sets, w, up, None);
            }
            "s_or_b32" => {
                let up = &above(sets, a) & &above(sets, b);
                let under: Vec<u8> = [a, b].into_iter().flatten().filter(|&x| x != w).collect();
                define(sets, w, up, None);
                for x in under {
                    sets.entry(x).or_default().insert(w);
                }
            }
            _ => forget(sets, w),
        }
    }
}

/// The registers that hold every lane EXEC holds before instruction `(b, i)`, on every way
/// there from the walk's entry `e`.
fn holding_exec(p: &Program, w: &[bool], e: usize, (b, i): (usize, usize)) -> BTreeSet<u8> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    // `None`: not reached yet (every relation).
    let mut out: Vec<Option<Within>> = vec![None; p.blocks.len()];
    let entry = |out: &[Option<Within>], k: usize| {
        let mut at: Option<Within> = (k == e).then(Within::new);
        for &q in p.blocks[k].preds.iter().filter(|&&q| w[q]) {
            let Some(o) = &out[q] else { continue };
            at = Some(match at {
                None => o.clone(),
                Some(h) => h
                    .into_iter()
                    .filter_map(|(r, up)| Some((r, &up & o.get(&r)?)))
                    .collect(),
            });
        }
        at
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &k in order.iter().filter(|&&k| w[k]) {
            let Some(mut at) = entry(&out, k) else { continue };
            for inst in &p.blocks[k].insts {
                within(&mut at, inst);
            }
            if out[k].as_ref() != Some(&at) {
                out[k] = Some(at);
                changed = true;
            }
        }
    }
    let mut at = entry(&out, b).unwrap_or_default();
    for inst in &p.blocks[b].insts[..i] {
        within(&mut at, inst);
    }
    at.remove(&EXEC).unwrap_or_default()
}

/// What is known of the lane: a VGPR's word, a scalar register's bit of this lane (0 or 1).
type Known = BTreeMap<Reg, u32>;

/// The operand as a constant word.
fn word(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// A VALU source's word for this lane.
fn lane_word(known: &Known, op: &Operand) -> Option<u32> {
    match *op {
        Operand::Vector { reg, dwords: 1 } => known.get(&Reg::V(reg)).copied(),
        _ => word(op),
    }
}

/// This lane's bit of a mask operand.
fn lane_bit(known: &Known, op: &Operand) -> Option<u32> {
    match *op {
        Operand::Scalar { code, .. } => known.get(&Reg::S(code)).copied(),
        // (of a constant only all and none say the same for every lane)
        _ => match word(op)? {
            0 => Some(0),
            u32::MAX => Some(1),
            _ => None,
        },
    }
}

fn set(known: &mut Known, r: Reg, value: Option<u32>) {
    match value {
        Some(v) => known.insert(r, v),
        None => known.remove(&r),
    };
}

fn compare(name: &str, a: u32, b: u32) -> Option<bool> {
    let name = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_"))?;
    let (op, ty) = name.split_once('_')?;
    let (x, y) = match ty {
        "u32" => (i64::from(a), i64::from(b)),
        "i32" => (i64::from(a as i32), i64::from(b as i32)),
        _ => return None,
    };
    Some(match op {
        "eq" => x == y,
        "ne" | "lg" => x != y,
        "lt" => x < y,
        "le" => x <= y,
        "gt" => x > y,
        "ge" => x >= y,
        _ => return None,
    })
}

/// Both of two bits, where either being 0 is enough.
fn and(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(0), _) | (_, Some(0)) => Some(0),
        (Some(1), Some(1)) => Some(1),
        _ => None,
    }
}

fn or(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    not(and(not(a), not(b)))
}

fn not(a: Option<u32>) -> Option<u32> {
    a.map(|x| x ^ 1)
}

fn step(known: &mut Known, inst: &Inst) {
    let name = inst.name();
    let exec = Reg::S(EXEC);
    let live = known.get(&exec).copied();
    match &inst.fields {
        Fields::Valu(v) if name.starts_with("v_cmp") => {
            let plain = v.abs == 0 && v.neg == 0 && v.sdwa.is_none() && v.dpp.is_none();
            let bit = match (v.src.first(), v.src.get(1)) {
                (Some(a), Some(b)) if plain => lane_word(known, a)
                    .zip(lane_word(known, b))
                    .and_then(|(a, b)| compare(name, a, b))
                    .map(u32::from),
                _ => None,
            };
            // (a lane outside EXEC gets 0)
            let bit = and(live, bit);
            for &(r, _) in &inst.writes {
                set(known, r, bit);
            }
        }
        Fields::Valu(v) => {
            let plain = v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none();
            let value = match (name, &v.src[..]) {
                ("v_mov_b32", [a, ..]) if plain => lane_word(known, a),
                ("v_cndmask_b32", [a, b, rest @ ..]) if plain => {
                    let mask = match rest.first() {
                        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                        _ => Reg::S(VCC),
                    };
                    let (a, b) = (lane_word(known, a), lane_word(known, b));
                    match known.get(&mask) {
                        Some(1) => b,
                        Some(_) => a,
                        None => a.filter(|_| a == b),
                    }
                }
                _ => None,
            };
            for &(r, _) in &inst.writes {
                match r {
                    Reg::V(_) => match live {
                        Some(1) => set(known, r, value),
                        Some(_) => {}
                        None => {
                            let kept = known.get(&r).copied().filter(|&old| Some(old) == value);
                            set(known, r, kept);
                        }
                    },
                    // (a carry, or a lane read into a scalar register)
                    Reg::S(_) | Reg::Scc => set(known, r, None),
                }
            }
        }
        Fields::Sop { src, .. } => {
            let a = src.first().and_then(|o| lane_bit(known, o));
            let b = src.get(1).and_then(|o| lane_bit(known, o));
            let dst = inst.writes.iter().map(|w| w.0).filter(|&r| r != exec).collect::<Vec<_>>();
            if let Some(op) = name.strip_suffix("_saveexec_b32") {
                let new = match op {
                    "s_and" => and(live, a),
                    "s_or" => or(live, a),
                    "s_andn1" => and(not(a), live),
                    "s_andn2" => and(a, not(live)),
                    _ => None,
                };
                for r in dst {
                    set(known, r, live);
                }
                set(known, exec, new);
                return;
            }
            let value = match name {
                "s_mov_b32" => a,
                "s_not_b32" => not(a),
                "s_and_b32" => and(a, b),
                "s_or_b32" => or(a, b),
                "s_andn2_b32" => and(a, not(b)),
                "s_xor_b32" => a.zip(b).map(|(a, b)| a ^ b),
                _ => None,
            };
            for &(r, _) in &inst.writes {
                set(known, r, value.filter(|_| name != "s_cmp_lg_u32"));
            }
        }
        _ => {
            for &(r, _) in &inst.writes {
                match r {
                    Reg::V(_) if live == Some(0) => {}
                    _ => set(known, r, None),
                }
            }
        }
    }
}

/// The successors the lane's state allows: a branch on EXEC being empty is not taken while
/// the lane is in it.
fn successors(block: &Block, known: &Known) -> Vec<usize> {
    let all = block.exit.successors();
    if known.get(&Reg::S(EXEC)) == Some(&1)
        && let Exit::Branch { taken, not_taken } = &block.exit
        && let Some(branch) = block.insts.last()
    {
        match branch.name() {
            "s_cbranch_execz" => return vec![*not_taken],
            "s_cbranch_execnz" => return vec![*taken],
            _ => {}
        }
    }
    all
}

/// The most states of one block the run follows.
const STATES: usize = 512;

/// Runs the lane from after instruction `(b, i)` with `known`; whether a node test can
/// still run with it in EXEC, inside the walk.
fn goes_on(p: &Program, w: &[bool], (b, i): (usize, usize), known: Known, tests: &HashSet<usize>) -> bool {
    // The states each block has been entered in. They are kept apart: a lane that left
    // and one that has not yet differ in the very masks the walk runs under.
    let mut entered: HashMap<usize, HashSet<Known>> = HashMap::new();
    let mut work = vec![(b, i + 1, known)];
    while let Some((b, from, mut known)) = work.pop() {
        for inst in &p.blocks[b].insts[from..] {
            if tests.contains(&inst.machine.offset) && known.get(&Reg::S(EXEC)) != Some(&0) {
                return true;
            }
            step(&mut known, inst);
        }
        for s in successors(&p.blocks[b], &known) {
            if !w[s] {
                continue;
            }
            let seen = entered.entry(s).or_default();
            // (too many states to follow: nothing is proven)
            if seen.len() > STATES {
                return true;
            }
            if seen.insert(known.clone()) {
                work.push((s, 0, known.clone()));
            }
        }
    }
    false
}

/// Whether every commit of the walk ends the lane's walk. `commits`: each as the
/// instruction that makes the commit select's mask, the mask and its bit of a committing
/// lane. No commit at all proves nothing.
pub(super) fn ends_at_commit(
    p: &Program,
    w: &[bool],
    e: usize,
    tests: &HashSet<usize>,
    commits: &[((usize, usize), Reg, bool)],
) -> bool {
    !commits.is_empty()
        && commits.iter().all(|&(at, mask, bit)| {
            if at.0 >= p.blocks.len() {
                return false;
            }
            // (a lane that commits is in EXEC, and so in every mask that holds EXEC there)
            let mut known: Known = holding_exec(p, w, e, at).into_iter().map(|r| (Reg::S(r), 1)).collect();
            known.insert(Reg::S(EXEC), 1);
            known.insert(mask, u32::from(bit));
            !goes_on(p, w, at, known, tests)
        })
}
