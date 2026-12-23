//! The ray query reads its ray at E; the walk's first node test must read the same words.
//!
//! One lane is run from E, path by path, to the first node test it runs. A VGPR carries the
//! set of ray elements whose value at E it holds, in this lane:
//!
//! - at E, the listed register and every register the straight code before E copied it to
//!   or from (`v_mov_b32`, with no way from there that adds lanes to EXEC);
//! - where that value is a constant (a fixed direction), the constant holds it too;
//! - `v_mov_b32` carries the set, `v_cndmask_b32` that of the source taken (both sources'
//!   common part where the mask is unknown): the walk restoring the world ray;
//! - any other write of the register in a lane of EXEC ends it, and where the lane's bit of
//!   EXEC is unknown the run forks, so a write under an empty mask is not held against it.
//!
//! A test the lane runs with an element's register not holding that element refuses the
//! site. t min is a constant, or a register the walk does not write at all ([`super::walk`]).

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};

use super::stop::{Known, step, successors};
use super::types::Site;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC};

/// Per VGPR, the ray elements (bit per element) whose value at E it holds.
type Tags = BTreeMap<u8, u8>;

const NAMES: [&str; 7] =
    ["t max", "origin x", "origin y", "origin z", "direction x", "direction y", "direction z"];

/// The word of an inline or literal constant, the float ones included.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 240..=247) => {
            let floats = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
            Some(floats[usize::from(c - 240)].to_bits())
        }
        _ => super::body::constant(op),
    }
}

/// The VGPR source of an unmodified operand.
fn vgpr(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Vector { reg, dwords: 1 } => Some(reg),
        _ => None,
    }
}

/// The sources of an unmodified `v_mov_b32` or `v_cndmask_b32`.
fn plain<'a>(inst: &'a Inst, name: &str) -> Option<&'a [Operand]> {
    let Fields::Valu(v) = &inst.fields else { return None };
    let plain = v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0;
    (inst.name() == name && plain && v.sdwa.is_none() && v.dpp.is_none()).then_some(&v.src[..])
}

/// Per ray element, the constant it is at E.
type Constants = [Option<u32>; 7];

/// What `inst` leaves in the tags of this lane, run with `known`.
fn carry(known: &Known, constants: &Constants, tags: &mut Tags, inst: &Inst) {
    let of = |tags: &Tags, op: &Operand| match constant(op) {
        Some(c) => mask_of(|n| constants[n] == Some(c)),
        None => vgpr(op).and_then(|r| tags.get(&r).copied()).unwrap_or(0),
    };
    let new = if let Some([a, ..]) = plain(inst, "v_mov_b32") {
        of(tags, a)
    } else if let Some([a, b, rest @ ..]) = plain(inst, "v_cndmask_b32") {
        let mask = match rest.first() {
            Some(&Operand::Scalar { code, .. }) => Reg::S(code),
            _ => Reg::S(VCC),
        };
        match known.get(&mask) {
            Some(1) => of(tags, b),
            Some(_) => of(tags, a),
            None => of(tags, a) & of(tags, b),
        }
    } else {
        0
    };
    // (a lane write is not masked by EXEC)
    let live = match inst.name() {
        "v_writelane_b32" => None,
        _ => known.get(&Reg::S(EXEC)).copied(),
    };
    // (a relative move writes a register nobody names)
    if inst.name().starts_with("v_movreld") || inst.name().starts_with("v_movrelsd") {
        tags.clear();
    }
    for &(r, _) in &inst.writes {
        let Reg::V(r) = r else { continue };
        let value = match live {
            Some(1) => new,
            Some(_) => continue,
            None => new & tags.get(&r).copied().unwrap_or(0),
        };
        if value == 0 {
            tags.remove(&r);
        } else {
            tags.insert(r, value);
        }
    }
}

/// The ray elements for which `holds`.
fn mask_of(holds: impl Fn(usize) -> bool) -> u8 {
    (0..7).filter(|&n| holds(n)).fold(0, |m, n| m | 1u8 << n)
}

/// The straight code every way into E runs last, first block first.
pub(super) fn before(p: &Program, w: &[bool], e: usize) -> Vec<usize> {
    let mut chain = Vec::new();
    let mut at: Vec<usize> = p.blocks[e].preds.iter().copied().filter(|&q| !w[q]).collect();
    while let [b] = at[..] {
        if chain.contains(&b) {
            break;
        }
        chain.push(b);
        at = p.blocks[b].preds.clone();
    }
    chain.reverse();
    chain
}

/// What a lane in EXEC at E is known to hold there.
fn at_entry(p: &Program, w: &[bool], e: usize, ray: &[u8; 7]) -> (Known, Tags, Constants) {
    let exec = Reg::S(EXEC);
    let mut known = Known::from([(exec, 1)]);
    // Equal numbers, equal values. Below 256: what a register held before the straight
    // code; from 1 << 32: a constant word.
    const CONSTANT: u64 = 1 << 32;
    let mut values: HashMap<u8, u64> = HashMap::new();
    let mut fresh = 256u64;
    for b in before(p, w, e) {
        for inst in &p.blocks[b].insts {
            step(p.wave64, &mut known, inst);
            if inst.writes.iter().any(|x| x.0 == exec) {
                let narrows = inst.name().starts_with("v_cmpx") || inst.name().starts_with("s_and_saveexec");
                if !narrows {
                    // Lanes it adds were not written by the copies before it.
                    known.clear();
                    for r in 0..=255u8 {
                        values.insert(r, fresh);
                        fresh += 1;
                    }
                }
                known.insert(exec, 1);
            }
            let source = plain(inst, "v_mov_b32").and_then(|s| s.first());
            for &(r, _) in &inst.writes {
                let Reg::V(r) = r else { continue };
                let copied = source.and_then(|s| match constant(s) {
                    Some(c) => Some(CONSTANT | u64::from(c)),
                    None => vgpr(s).map(|from| values.get(&from).copied().unwrap_or(u64::from(from))),
                });
                let value = match copied {
                    Some(value) => value,
                    None => {
                        fresh += 1;
                        fresh
                    }
                };
                values.insert(r, value);
            }
        }
    }
    known.insert(exec, 1);
    let value = |r: u8| values.get(&r).copied().unwrap_or(u64::from(r));
    let constants: Constants =
        std::array::from_fn(|n| value(ray[n]).checked_sub(CONSTANT).and_then(|c| u32::try_from(c).ok()));
    let mut tags = Tags::new();
    for r in 0..=255u8 {
        let held = mask_of(|n| value(ray[n]) == value(r));
        if held != 0 {
            tags.insert(r, held);
        }
    }
    (known, tags, constants)
}

/// Makes `at` what holds both there and in `other`; whether that changed it.
fn join((known, tags): &mut (Known, Tags), other: &(Known, Tags)) -> bool {
    let before = (known.len(), tags.clone());
    known.retain(|r, v| other.0.get(r) == Some(v));
    tags.retain(|r, t| {
        *t &= other.1.get(r).copied().unwrap_or(0);
        *t != 0
    });
    before.0 != known.len() || before.1 != *tags
}

/// Refuses a walk `w` entered at block `e` whose first node test can read another ray than
/// the one at E.
pub(super) fn check(site: &Site, p: &Program, w: &[bool], e: usize) -> Result<(), String> {
    let exec = Reg::S(EXEC);
    let (known, tags, constants) = at_entry(p, w, e, &site.ray);
    // Per block and per bit of the lane's EXEC there: what every way in knows.
    let mut entered: HashMap<(usize, Option<u32>), (Known, Tags)> = HashMap::new();
    let mut work = vec![(e, 0, known, tags)];
    'paths: while let Some((b, from, mut known, mut tags)) = work.pop() {
        for (i, inst) in p.blocks[b].insts.iter().enumerate().skip(from) {
            let test = inst.machine.offset == site.test || Some(inst.machine.offset) == site.bottom;
            if test && known.get(&exec) != Some(&0) {
                let lost = site.ray.iter().enumerate().find(|x| tags.get(x.1).is_none_or(|t| t & (1 << x.0) == 0));
                if let Some((n, r)) = lost {
                    return Err(format!(
                        "ray: at the first node test v{r} may not hold the {} it had at E",
                        NAMES[n]
                    ));
                }
                // This lane has run its test; the others come by with EXEC empty.
                if known.get(&exec) == Some(&1) {
                    continue 'paths;
                }
                known.insert(exec, 0);
            }
            carry(&known, &constants, &mut tags, inst);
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
                    work.push((b, i + 1, known, tags.clone()));
                }
                continue 'paths;
            }
        }
        for s in successors(&p.blocks[b], &known) {
            if !w[s] {
                continue;
            }
            let state = (known.clone(), tags.clone());
            let changed = match entered.entry((s, known.get(&exec).copied())) {
                Entry::Vacant(at) => {
                    at.insert(state);
                    true
                }
                Entry::Occupied(mut at) => join(at.get_mut(), &state),
            };
            if changed {
                let (known, tags) = entered[&(s, known.get(&exec).copied())].clone();
                work.push((s, 0, known, tags));
            }
        }
    }
    Ok(())
}
