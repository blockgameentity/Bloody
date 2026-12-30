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

use super::body::Range;
use super::goes_on::Commits;
use super::types::{Ends, HitRead, Body, Meaning, Site, Tmin};
use super::{flags, stop};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};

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
    mask_regs: BTreeSet<Reg>,
    culls: BTreeSet<u32>,
    /// `Some`: the constant opacity bits; `None`: a register's.
    opacity: BTreeSet<Option<u32>>,
    /// `Ok`: a constant's bits; `Err`: a VGPR.
    tmins: BTreeSet<Result<u32, u8>>,
}

impl Defs<'_> {
    /// If `op` is a dynamic instance mask shifted left by 24 (`s_lshl_b32 tmp, s_mask, 24`),
    /// returns `Some(Reg::S(s_mask))` (walking through plain scalar moves).
    fn mask_reg_shifted24(&self, inst: &Inst, op: &Operand) -> Option<Reg> {
        let mut d = self.def(inst, op)?;
        for _ in 0..4 {
            match d.name() {
                "s_mov_b32" => {
                    d = self.def(d, operands(d).first()?)?;
                }
                "s_lshl_b32" => {
                    let src = operands(d);
                    if word(src.get(1)?) == Some(24) {
                        return match src.first()? {
                            Operand::Scalar { code, dwords: 1 } => Some(Reg::S(*code)),
                            _ => None,
                        };
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }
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
                    } else if let Some(reg) = d.mask_reg_shifted24(inst, k)
                        && d.loaded(inst, r)
                    {
                        found.mask_regs.insert(reg);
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
            "v_cmp_gt_u32" | "v_cmpx_gt_u32" | "s_cmp_gt_u32" => {
                if let Some(k) = d.constant(inst, b)
                    && k >= 0x00FF_FFFF
                    && k != u32::MAX
                    && (k + 1).is_power_of_two()
                    && d.loaded(inst, a)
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
/// A body's commit: the compare at J, and what J's block selects by it from the candidate's
/// t.
fn at_j(body: &Body, p: &Program, range: &Range) -> Commits {
    let (cb, ci) = range.compare;
    let mask: Vec<Value> = p.blocks[cb].insts[ci].writes.iter().map(|w| w.1).collect();
    let t: Vec<u8> = body.candidates.iter().filter(|c| c.1 == Meaning::T).map(|c| c.0).collect();
    let selects = p.blocks[range.j.0].insts[range.j.1..].iter().filter(|i| {
        i.name() == "v_cndmask_b32" && i.reads[..i.src_reads].iter().any(|r| mask.contains(&r.1))
    });
    let distances = selects
        .filter(|i| {
            let Fields::Valu(v) = &i.fields else { return false };
            v.src.iter().take(2).any(|o| vgpr(o).is_some_and(|r| t.contains(&r)))
        })
        .flat_map(|i| i.writes.iter().map(|w| w.1))
        .collect();
    Commits { masks: [range.compare].into(), distances }
}

/// The commits made by EXEC: an instruction of the walk that narrows EXEC, followed by a
/// write of the committed pointer or t under it. Narrowing that is none of a commit's is
/// taken along, which only asks more of the walk.
fn masked_writes(site: &Site, p: &Program, w: &[bool]) -> Result<Commits, String> {
    let mut found = Commits::default();
    let walk = || p.blocks.iter().enumerate().filter(|(b, _)| w[*b]);
    for (_, block) in walk() {
        for inst in &block.insts {
            let kept = inst.writes.iter().find_map(|&(r, v)| match (r, site.meaning(r)) {
                (Reg::V(_), Some(m @ (Meaning::Hit | Meaning::CommittedTOrEntry))) => Some((m, v)),
                _ => None,
            });
            let Some((meaning, value)) = kept else { continue };
            // (a select that keeps the register decides by its mask: a commit select)
            if inst.name() == "v_cndmask_b32"
                && inst.reads[..inst.src_reads].iter().any(|r| inst.write(r.0).is_some())
            {
                continue;
            }
            let Some(exec) = inst.read(Reg::S(EXEC)) else { continue };
            let narrowed = walk().find_map(|(b, k)| {
                let i = k.insts.iter().position(|i| i.write(Reg::S(EXEC)) == Some(exec))?;
                Some((b, i))
            });
            // (an EXEC from before the walk or from a join narrows nothing here)
            let Some(at) = narrowed else { continue };
            let by = p.blocks[at.0].insts[at.1].name();
            if by.starts_with("s_mov") || by.starts_with("s_or") {
                continue;
            }
            found.masks.insert(at);
            if meaning == Meaning::CommittedTOrEntry {
                found.distances.insert(value);
            }
        }
    }
    Ok(found)
}

/// Each commit select: its mask's maker (`usize::MAX`: a join), the mask register, its bit
/// of a committing lane, and the committed t where that is what it writes.
#[allow(clippy::type_complexity)]
fn commits(site: &Site, p: &Program, insts: &[&Inst]) -> Vec<((usize, usize), Reg, bool, Option<Value>)> {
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
        let at = super::body::mask_maker(p, inst, mask);
        // (a mask from a join: nothing to run the lane from, so the walk's own end, which
        // goes on)
        let distance = site.meaning(Reg::V(dst)) == Some(Meaning::CommittedTOrEntry);
        let distance = distance.then(|| inst.write(Reg::V(dst))).flatten();
        found.push((at.map_or((usize::MAX, 0), |(b, i, _)| (b, i)), mask, a == dst, distance));
    }
    found
}

/// Compares `site`'s flags, mask and t min with the code of its walk `insts` (its body
/// left out). What the code does not say in these shapes is refused too.
pub(super) fn check(
    site: &Site,
    p: &Program,
    w: &[bool],
    insts: &[&Inst],
    body: Option<&Range>,
) -> Result<(), String> {
    let found = find(p, insts, site.ray[0]);
    match site.mask_reg {
        Some(s) => {
            if site.mask != 0
                || !found.masks.is_empty()
                || found.mask_regs != BTreeSet::from([Reg::S(s)])
            {
                return Err(format!(
                    "instance mask reg s{s} (mask {:#x}): the walk tests const={:x?} regs={:?}",
                    site.mask, found.masks, found.mask_regs
                ));
            }
            if insts.iter().any(|i| i.write(Reg::S(s)).is_some()) {
                return Err(format!("instance mask reg s{s}: the walk writes it"));
            }
        }
        None => {
            if !found.mask_regs.is_empty() || found.masks != BTreeSet::from([site.mask]) {
                return Err(format!(
                    "instance mask {:#x}: the walk tests {:x?} regs={:?}",
                    site.mask, found.masks, found.mask_regs
                ));
            }
        }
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
    let e = super::walk::block_at(p, site.entry).ok_or("accept first hit: no block at the walk's entry")?;
    let found_commits = commits(site, p, insts);
    let stops: Vec<_> = found_commits.iter().map(|c| (c.0, c.1, c.2)).collect();
    let ends = stop::ends_at_commit(p, w, e, &tests, &stops);
    if let Ends::Approximate(reads) = site.ends {
        // (neither proof may hold, else the site is one of the proven class)
        if first {
            return Err("end: an approximate site asks for a closest hit".into());
        }
        if ends {
            return Err("end: a commit ends the walk: a proven accept-first site".into());
        }
        let record = !site.loads.is_empty() || site.outputs.iter().any(|o| o.1 == Meaning::Instance);
        if (reads == HitRead::InstanceRecord) != record || site.needs_t() {
            return Err(format!("end: the kept code does not read {reads:?} of the hit"));
        }
        let mut followed = masked_writes(site, p, w)?;
        followed.masks.extend(found_commits.iter().map(|c| c.0));
        followed.distances.extend(found_commits.iter().filter_map(|c| c.3));
        if super::goes_on::independent(p, w, e, &followed).is_ok() {
            return Err("end: the walk goes on after a commit: a proven closest-hit site".into());
        }
        let x = super::walk::block_at(p, site.exit).ok_or("end: no block at X")?;
        let Some(bottom) = site.bottom else { return Err("end: the exit rule is of the 32-bit walk".into()) };
        super::exits::check(p, w, (e, x), (site.test, bottom), &stops)?;
    } else if first && !ends {
        return Err(format!("accept first hit: flags {:#x}, a commit does not end the walk", site.flags));
    }
    // (a walk this check cannot follow reads as one that goes on: that it does is proven
    // apart)
    if !first && site.ends == Ends::Proven {
        let followed = match (&site.body, body) {
            (Some(table), Some(range)) => at_j(table, p, range),
            _ => {
                let mut followed = masked_writes(site, p, w)?;
                followed.masks.extend(found_commits.iter().map(|c| c.0));
                followed.distances.extend(found_commits.iter().filter_map(|c| c.3));
                followed
            }
        };
        super::goes_on::independent(p, w, e, &followed).map_err(|why| format!("accept first hit: unknown, {why}"))?;
        if ends {
            return Err(format!("accept first hit: flags {:#x}, a commit ends the walk", site.flags));
        }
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
