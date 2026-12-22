//! A site's instance mask, culling, opacity and t min as the walk's own code has them,
//! compared with the table. The console's walk does these itself, so each is an
//! instruction of one of a few shapes:
//!
//! - mask: the instance's +48 word, mask in bits 24-31, tested by
//!   `v_and_b32` with `mask << 24`, by `v_cmp_lt_u32` of `2^n - 1` (any bit from `n` up) or
//!   by a right shift by 30 or 31 (that bit), or `s_cmp_lt_i32` against 0 (bit 31);
//! - culling: `v_mul_i32_i24 x, m, x` with m 0, 1 or -1 (none, back, front), whose result
//!   `v_and_or_b32 y, x, 3, opacity` merges with the opacity bits, 4 forcing opaque, 8
//!   forcing not, a register leaving it to the instance;
//! - t min: what the walk orders a t against besides its t max, the ray's or a register a
//!   commit puts that t in ([`lower_bounds`]).

use std::collections::{BTreeSet, HashMap};

use super::types::{Meaning, Site, Tmin};
use super::{flags, stop};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, VCC, Value};

/// The operand as a constant word.
fn word(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn register(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        Operand::Scalar { code, .. } => Some(Reg::S(code)),
        _ => None,
    }
}

fn vgpr(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Vector { reg, .. } => Some(reg),
        _ => None,
    }
}

fn operands(inst: &Inst) -> &[Operand] {
    match &inst.fields {
        Fields::Valu(v) => &v.src,
        Fields::Sop { src, .. } => src,
        _ => &[],
    }
}

struct Defs<'a> {
    defs: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a [Value]>,
}

impl Defs<'_> {
    fn def(&self, inst: &Inst, op: &Operand) -> Option<&Inst> {
        let v = inst.read(register(op)?)?;
        self.defs.get(&v).copied()
    }

    /// The constant first factor of `mul`, a `v_mul_i32_i24`.
    fn multiplier(&self, mul: Option<&Inst>) -> Option<u32> {
        mul.filter(|i| i.name() == "v_mul_i32_i24").and_then(|i| operands(i).first().and_then(word))
    }

    /// The operand's constant word: its own, or one a move or a bit reversal put in the
    /// register it reads.
    fn constant(&self, inst: &Inst, op: &Operand) -> Option<u32> {
        if let Some(k) = word(op) {
            return Some(k);
        }
        let d = self.def(inst, op)?;
        let k = operands(d).first().and_then(word)?;
        match d.name() {
            "s_mov_b32" | "v_mov_b32" => Some(k),
            "s_brev_b32" => Some(k.reverse_bits()),
            _ => None,
        }
    }

    /// Whether the operand is the instance's +48 word: the first dword of a load from an
    /// address with 48 or-ed in, through copies, joins and first lanes.
    fn instance_word(&self, inst: &Inst, op: &Operand) -> bool {
        let Some(v) = register(op).and_then(|r| inst.read(r)) else { return false };
        self.any_def(v, &[], |load, v| {
            let at = match load.fields {
                Fields::Flat { addr: Some(Operand::Vector { reg, .. }), .. } => Reg::V(reg),
                Fields::Smem { base: Operand::Scalar { code, .. }, .. } => Reg::S(code),
                _ => return false,
            };
            let at_48 = |i: &Inst, _| {
                matches!(i.name(), "v_or_b32" | "s_or_b32") && operands(i).iter().any(|o| word(o) == Some(48))
            };
            // (the address may be a select's, between the word's and the node's)
            load.writes.first().is_some_and(|w| w.1 == v)
                && load.read(at).is_some_and(|a| self.any_def(a, &["v_cndmask_b32"], at_48))
        })
    }

    /// Whether the operand is a word a load gave, through copies, joins and first lanes.
    fn loaded(&self, inst: &Inst, op: &Operand) -> bool {
        let Some(v) = register(op).and_then(|r| inst.read(r)) else { return false };
        self.any_def(v, &[], |i, _| i.name().contains("_load"))
    }

    /// Whether `is` holds of a definition `v` comes from through copies, joins and first
    /// lanes, and through the operands of the instructions `also` names.
    fn any_def(&self, v: Value, also: &[&str], is: impl Fn(&Inst, Value) -> bool) -> bool {
        let mut work = vec![v];
        let mut seen = BTreeSet::new();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(args) = self.phis.get(&v) {
                work.extend(args.iter().copied());
            }
            let Some(&inst) = self.defs.get(&v) else { continue };
            if is(inst, v) {
                return true;
            }
            let name = inst.name();
            if matches!(name, "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") || also.contains(&name) {
                work.extend(inst.reads[..inst.src_reads].iter().map(|r| r.1));
            }
        }
        false
    }
}

/// What the walk's code says.
#[derive(Debug, Default, PartialEq)]
struct Found {
    masks: BTreeSet<u32>,
    culls: BTreeSet<u32>,
    /// `Some`: the constant opacity bits; `None`: a register's.
    opacity: BTreeSet<Option<u32>>,
    /// `Ok`: a constant's bits; `Err`: a VGPR.
    tmins: BTreeSet<Result<u32, u8>>,
}

fn find(p: &Program, insts: &[&Inst], tmax: u8) -> Found {
    let mut d = Defs { defs: HashMap::new(), phis: HashMap::new() };
    for block in &p.blocks {
        d.phis.extend(block.phis.iter().map(|ph| (ph.value, ph.args.as_slice())));
        for inst in &block.insts {
            d.defs.extend(inst.writes.iter().map(|w| (w.1, inst)));
        }
    }
    let mut found = Found::default();
    for &inst in insts {
        let src = operands(inst);
        let (Some(a), Some(b)) = (src.first(), src.get(1)) else { continue };
        match inst.name() {
            "v_and_b32" | "s_and_b32" => {
                for (k, r) in [(a, b), (b, a)] {
                    if let Some(k) = d.constant(inst, k)
                        && k & 0x00FF_FFFF == 0
                        && k != 0
                        && d.loaded(inst, r)
                    {
                        found.masks.insert(k >> 24);
                    }
                }
            }
            "v_cmp_lt_u32" | "v_cmpx_lt_u32" | "s_cmp_lt_u32" => {
                if let Some(k) = d.constant(inst, a)
                    && k >= 0x00FF_FFFF
                    && k != u32::MAX
                    && (k + 1).is_power_of_two()
                    && d.loaded(inst, b)
                {
                    found.masks.insert((!k) >> 24);
                }
            }
            // Bit 31 alone, as a sign test.
            "s_cmp_lt_i32" => {
                // (a sign test says bit 31 of any word, so the word must be the instance's)
                if d.constant(inst, b) == Some(0) && d.instance_word(inst, a) {
                    found.masks.insert(0x80);
                }
            }
            "s_lshr_b32" => {
                if let Some(n @ (30 | 31)) = d.constant(inst, b)
                    && d.loaded(inst, a)
                {
                    found.masks.insert(1 << (n - 24));
                }
            }
            "v_lshrrev_b32" => {
                if let Some(n @ (30 | 31)) = d.constant(inst, a)
                    && d.loaded(inst, b)
                {
                    found.masks.insert(1 << (n - 24));
                }
            }
            "v_and_or_b32" if word(b) == Some(3) => {
                if let (Some(m), Some(o)) = (d.multiplier(d.def(inst, a)), src.get(2)) {
                    found.culls.insert(m);
                    found.opacity.insert(word(o));
                }
            }
            // The same in two instructions: `v_and_b32 x, 3, c` then `v_or_b32 y, opacity, x`.
            "v_or_b32" => {
                // A constant, or the instance's two opacity bits (`and x, 12`).
                let opacity = match word(a) {
                    Some(o @ (4 | 8)) => Some(Some(o)),
                    Some(_) => None,
                    None => d
                        .def(inst, a)
                        .filter(|i| matches!(i.name(), "v_and_b32" | "s_and_b32"))
                        .filter(|i| operands(i).iter().any(|x| word(x) == Some(12)))
                        .map(|_| None),
                };
                if let Some(o) = opacity
                    && let Some(and) = d.def(inst, b).filter(|i| i.name() == "v_and_b32")
                    && operands(and).first().and_then(word) == Some(3)
                    && let Some(m) = operands(and).get(1).and_then(|x| d.multiplier(d.def(and, x)))
                {
                    found.culls.insert(m);
                    found.opacity.insert(o);
                }
            }
            _ => {}
        }
    }
    found.tmins = lower_bounds(insts, tmax);
    found
}

/// The two sides of a float order compare, the lower one first as the opcode reads where
/// true (`a < b` and `b > a` both give `(a, b)`).
fn ordered(inst: &Inst) -> Option<(&Operand, &Operand)> {
    let (a, b) = (operands(inst).first()?, operands(inst).get(1)?);
    match inst.name().trim_start_matches("v_cmpx").trim_start_matches("v_cmp") {
        "_lt_f32" | "_le_f32" => Some((a, b)),
        "_gt_f32" | "_ge_f32" => Some((b, a)),
        _ => None,
    }
}

/// The t mins of the walk: what a `t` is ordered against besides its t max. The t max side
/// is the ray's (`tmax`) or a register a commit puts that t in (`x = cndmask(x, t)`): the
/// compares alone do not tell the two bounds apart, a walk accepting `min <= t < max` or
/// rejecting `t < min` and `t >= max`.
fn lower_bounds(insts: &[&Inst], tmax: u8) -> BTreeSet<Result<u32, u8>> {
    let mut selects = BTreeSet::new();
    for inst in insts.iter().filter(|i| i.name() == "v_cndmask_b32") {
        let src = operands(inst);
        let Fields::Valu(v) = &inst.fields else { continue };
        let Some(Operand::Vector { reg: dst, .. }) = v.dst else { continue };
        if src.first().and_then(vgpr) == Some(dst)
            && let Some(value) = src.get(1).and_then(vgpr).and_then(|r| inst.read(Reg::V(r)))
        {
            selects.insert((dst, value));
        }
    }
    // Each compare as (t, the other operand).
    let sides: Vec<(Value, &Operand, &Inst)> = insts
        .iter()
        .filter_map(|&inst| Some((inst, ordered(inst)?)))
        .flat_map(|(inst, (a, b))| [(a, b, inst), (b, a, inst)])
        .filter_map(|(t, other, inst)| Some((inst.read(Reg::V(vgpr(t)?))?, other, inst)))
        .collect();
    let is_max = |t: Value, op: &Operand| vgpr(op).is_some_and(|r| r == tmax || selects.contains(&(r, t)));
    let bounded: BTreeSet<Value> = sides.iter().filter(|s| is_max(s.0, s.1)).map(|s| s.0).collect();
    sides
        .iter()
        .filter(|s| bounded.contains(&s.0) && !is_max(s.0, s.1))
        .filter_map(|&(_, other, _)| match (word(other), vgpr(other)) {
            (Some(k), _) => Some(Ok(k)),
            (None, r) => r.map(Err),
        })
        .collect()
}

/// The walk's commit selects: a `v_cndmask_b32` that keeps a committed output or takes the
/// committing triangle's value, as (the instruction making its mask, the mask, the mask's
/// bit of a lane that commits). A mask no instruction makes is given as never proven.
fn commits(site: &Site, p: &Program, insts: &[&Inst]) -> Vec<((usize, usize), Reg, bool)> {
    let all = || {
        p.blocks.iter().enumerate().flat_map(|(b, k)| k.insts.iter().enumerate().map(move |(i, x)| ((b, i), x)))
    };
    let mut found = Vec::new();
    for inst in insts.iter().filter(|i| i.name() == "v_cndmask_b32") {
        let Fields::Valu(v) = &inst.fields else { continue };
        let Some(Operand::Vector { reg: dst, .. }) = v.dst else { continue };
        let kept = matches!(site.meaning(Reg::V(dst)), Some(Meaning::Hit | Meaning::CommittedTOrEntry));
        let (Some(a), Some(b)) = (v.src.first().and_then(vgpr), v.src.get(1).and_then(vgpr)) else { continue };
        if !kept || (a == dst) == (b == dst) {
            continue;
        }
        let mask = match v.src.get(2) {
            Some(&Operand::Scalar { code, .. }) => Reg::S(code),
            _ => Reg::S(VCC),
        };
        let at = inst.read(mask).and_then(|m| all().find(|(_, x)| x.writes.iter().any(|w| w.1 == m)));
        // (a mask from a join: nothing to run the lane from, so the walk's own end, which
        // goes on)
        found.push((at.map_or((usize::MAX, 0), |x| x.0), mask, a == dst));
    }
    found
}

/// Compares `site`'s flags, mask and t min with the code of its walk `insts` (its body
/// left out). What the code does not say in these shapes is refused too.
pub(super) fn check(site: &Site, p: &Program, w: &[bool], insts: &[&Inst]) -> Result<(), String> {
    let found = find(p, insts, site.ray[0]);
    if found.masks != BTreeSet::from([site.mask]) {
        return Err(format!("instance mask {:#x}: the walk tests {:x?}", site.mask, found.masks));
    }
    let cull = match (
        site.flags & flags::CULL_BACK_FACING_TRIANGLES != 0,
        site.flags & flags::CULL_FRONT_FACING_TRIANGLES != 0,
    ) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => u32::MAX,
        (true, true) => return Err("both faces culled".into()),
    };
    if found.culls != BTreeSet::from([cull]) {
        return Err(format!("culling: the table says {cull:#x}, the walk multiplies by {:x?}", found.culls));
    }
    let (opaque, not) = (site.flags & flags::FORCE_OPAQUE != 0, site.flags & flags::FORCE_NON_OPAQUE != 0);
    let agrees = match found.opacity.iter().collect::<Vec<_>>()[..] {
        [Some(4)] => opaque && !not,
        [Some(8)] => not && !opaque,
        // The instance's: the walk's opaque test is its candidate body; a walk without one
        // commits every triangle, which is forced opaque.
        [None] => !not && opaque == site.body.is_none(),
        _ => false,
    };
    if !agrees {
        return Err(format!("opacity: flags {:#x}, the walk's bits are {:?}", site.flags, found.opacity));
    }
    if not && site.body.is_none() {
        return Err(format!("opacity: flags {:#x} and no candidate body to commit a triangle", site.flags));
    }
    let first = site.flags & flags::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0;
    let tests = insts.iter().filter(|i| i.name().starts_with("image_bvh")).map(|i| i.machine.offset).collect();
    let ends = super::walk::block_at(p, site.entry)
        .is_some_and(|e| stop::ends_at_commit(p, w, e, &tests, &commits(site, p, insts)));
    if first != ends {
        return Err(format!("accept first hit: flags {:#x}, a commit {} the walk", site.flags, if first { "does not end" } else { "ends" }));
    }
    let tmin = match site.tmin {
        Tmin::Const(x) => Ok(x.to_bits()),
        Tmin::Reg { reg, .. } => Err(reg),
    };
    if found.tmins != BTreeSet::from([tmin]) {
        return Err(format!("t min {:?}: the walk compares against {:x?}", site.tmin, found.tmins));
    }
    Ok(())
}
