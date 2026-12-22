//! Walk sites of the title's ray-tracing programs: where a console BVH walk
//! starts and ends, what it traces and what the code after it reads
//! (`docs/rt-plan.md` 2.5 (A), steps 7 and 8). A site is the input of the
//! walk substitution: the region E..X becomes one ray query
//! (`victory_spirv_emit::rt_walk`), and each register the code after X reads
//! is set by its [`Meaning`].
//!
//! The first table is the sun-shadow family, the 20
//! `rtdirectionalshadows:CS_RTShadowTrace32*` programs (256 sites), from the
//! site tables in the headers of vodka's replacements of them
//! (`shaders/replace/<theirs>.compute.hlsl`, <https://github.com/skuza-oss/vodka>,
//! GPL-3.0 like this project; theirs -> ours from `docs/vodka-map.md`). Our
//! containers are byte-identical to theirs, so the console offsets apply to
//! our decode unchanged; [`check`] proves that per site before anything is
//! substituted, and a site that fails keeps its walk.
//!
//! What a site's header row gives: the form (a *near* site traces the first
//! structure with constant flags, accept-first, mask 0xE5; a *far* site the
//! second with the flags a per-lane register holds, `0x204 | cull | 0x80?`,
//! mask 0xA0), E and X, the structure view (the program's `views` entry:
//! the root dword its address is read from), t min's register, t max, the
//! walk's pass count register and the address of its stop compare
//! (`v_cmp_gt_u32 vcc, 0xffff, vC`), the registers read after X with their
//! meaning, and which committed fields are loaded after X.

pub mod cut;
mod region;
use crate::gfx10::{Fields, Instruction, Operand};
use crate::ir::{self, Reg};

/// What a register read after the walk means (vodka's `Meaning`); the value
/// each takes is `victory_spirv_emit::rt_walk::output`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meaning {
    /// The committed triangle's node pointer: 1 on a hit, else 0.
    Hit,
    /// The committed instance's node pointer: 1 on a hit, else 0.
    Instance,
    /// The committed t on a hit, else the value at E (the walk's t max).
    CommittedTOrEntry,
    BaryI,
    BaryJ,
    /// 0xFE front, 0xFF back on a hit, else the value at E.
    HitKind,
    /// The walk's pass count (past 0xfffe: shadowed).
    Count,
    /// Carried through the walk: the value at E.
    Scratch,
    /// 0: a counter or flag the query has none of. No shadow walk has one.
    Zero,
    /// The candidate's t, not a value after the walk. No shadow walk has one.
    T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Near,
    Far,
}

/// A site's ray flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteFlags {
    /// Near: `ACCEPT_FIRST_HIT_AND_END_SEARCH`, no cull.
    Const,
    /// Far: the flags a VGPR holds at E.
    Reg(u8),
}

/// Committed fields loaded after X (bits of [`Site::fields`]).
pub mod field {
    pub const CONTRIBUTION: u8 = 1;
    pub const BASE: u8 = 2;
    pub const GEOMETRY: u8 = 4;
    pub const PRIMITIVE: u8 = 8;
}

/// One walk of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub form: Form,
    /// Console byte offsets: the walk's entry E and exit X.
    pub entry: u32,
    pub exit: u32,
    /// Index into the program's `views`.
    pub view: u8,
    pub flags: SiteFlags,
    /// t min's VGPR (taken as `max(t min, 0)`).
    pub tmin: u8,
    /// t max, as float bits (4096.0 in every shadow site).
    pub tmax: u32,
    /// The walk's pass-count VGPR, and the offset of its stop compare.
    pub count: u8,
    pub stop: u32,
    /// VGPRs read after X, by meaning (registers carried through unread by
    /// meaning are not listed: they keep their value at E).
    pub outputs: &'static [(u8, Meaning)],
    pub fields: u8,
}

impl Site {
    /// The ray flags of a near site and the masks of both forms.
    pub const NEAR_FLAGS: u32 = 0x4;
    pub const NEAR_MASK: u32 = 0xe5;
    pub const FAR_MASK: u32 = 0xa0;

    pub fn mask(&self) -> u32 {
        match self.form {
            Form::Near => Self::NEAR_MASK,
            Form::Far => Self::FAR_MASK,
        }
    }
}

/// One program's sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    /// `victory_shaders::names::hash16`.
    pub ours: u64,
    /// vodka's (BLAKE3 of the container, first 8 bytes).
    pub theirs: u64,
    pub name: &'static str,
    /// Per structure view: the dword of root parameter 1 its address is read
    /// from (the `.views` file).
    pub views: &'static [u8],
    pub sites: &'static [Site],
}

#[allow(clippy::too_many_arguments)]
const fn s(
    form: Form,
    entry: u32,
    exit: u32,
    view: u8,
    flags: SiteFlags,
    tmin: u8,
    tmax: u32,
    count: u8,
    stop: u32,
    outputs: &'static [(u8, Meaning)],
    fields: u8,
) -> Site {
    Site { form, entry, exit, view, flags, tmin, tmax, count, stop, outputs, fields }
}

use Form::{Far, Near};
use Meaning::{BaryI as BI, BaryJ as BJ, CommittedTOrEntry as T, Count as N, Hit as H, HitKind as K, Instance as I};
use SiteFlags::{Const as C, Reg as R};

/// The sun-shadow family.
#[rustfmt::skip]
pub static SHADOW32: &[Program] = include!("rt_sites/shadow32.rs");

/// Per program of [`SHADOW32`], per site: the candidate body `C .. J`.
#[rustfmt::skip]
pub static BODIES: &[&[(u32, u32)]] = include!("rt_sites/shadow32_bodies.rs");

/// Per program of [`SHADOW32`]: [`cut::key`] of its code.
#[rustfmt::skip]
pub static CODE_KEYS: &[(usize, u64)] = include!("rt_sites/shadow32_keys.rs");

/// The sites of the program with our hash `ours`, if it is in a table.
pub fn of(ours: u64) -> Option<&'static Program> {
    SHADOW32.iter().find(|p| p.ours == ours)
}

/// What [`check`] found of a site in the program's code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    /// The instruction at E (vodka's E is where the walk's loop is entered).
    pub entry_op: &'static str,
    /// The first node test after E, and its address VGPRs (node pointer, t
    /// max, origin, direction, inverse direction, as the instruction names
    /// them): the ray the query traces.
    pub test: usize,
    pub ray: Vec<u8>,
    /// Branches from the root check into the miss epilogue, which must survive a walk substitution.
    pub bypass: Vec<(usize, usize)>,
}

/// The program's instructions in code order, once each (a block's copies
/// share its offset).
fn in_order(program: &ir::Program) -> Vec<&ir::Inst> {
    let mut all: Vec<&ir::Inst> = program.blocks.iter().flat_map(|b| &b.insts).collect();
    all.sort_by_key(|i| i.machine.offset);
    all.dedup_by_key(|i| i.machine.offset);
    all
}

fn reads(i: &ir::Inst, v: u8) -> bool {
    i.reads.iter().any(|r| r.0 == Reg::V(v))
}

fn writes(i: &ir::Inst, v: u8) -> bool {
    i.writes.iter().any(|w| w.0 == Reg::V(v))
}

/// Checks `site` against the program's code: E, X and the stop are
/// instruction boundaries in that order; the stop is `v_cmp_gt_u32` of the
/// literal 0xffff and the count register; a node test lies in E..X; t min's
/// register (and a far site's flags register) is read in the walk; every
/// listed output is written in it.
pub fn check_site(site: &Site, program: &ir::Program, raw: &[Instruction]) -> Result<Checked, String> {
    let boundary = |o: u32| raw.iter().find(|i| i.offset == o as usize);
    let missing: Vec<String> = [site.entry, site.exit, site.stop]
        .iter()
        .filter(|&&o| boundary(o).is_none())
        .map(|o| format!("{o:#x}"))
        .collect();
    if !missing.is_empty() {
        return Err(format!("not an instruction: {}", missing.join(", ")));
    }
    if !(site.entry < site.stop && site.stop < site.exit) {
        return Err("E < stop < X does not hold".into());
    }
    let bypass = region::check(site, raw)?;
    let entry_op = boundary(site.entry).and_then(Instruction::name).unwrap_or("?");
    let all = in_order(program);
    let (from, to) = (site.entry as usize, site.exit as usize);
    let walk: Vec<&ir::Inst> = all.iter().copied().filter(|i| (from..to).contains(&i.machine.offset)).collect();
    let Some(cmp) = walk.iter().copied().find(|i| i.machine.offset == site.stop as usize) else {
        return Err(format!("the stop {:#x} is not in the IR", site.stop));
    };
    if cmp.name() != "v_cmp_gt_u32" || !cmp.machine.words.contains(&0xffff) || !reads(cmp, site.count) {
        return Err(format!("the stop at {:#x} is {} not v_cmp_gt_u32 0xffff, v{}", site.stop, cmp.name(), site.count));
    }
    let Some(test) = walk.iter().find(|i| matches!(i.name(), "image_bvh_intersect_ray" | "image_bvh64_intersect_ray")) else {
        return Err("no node test in E..X".into());
    };
    let ray = match &test.fields {
        Fields::Image { addr, .. } => addr
            .iter()
            .flat_map(|a| match *a {
                Operand::Vector { reg, dwords } => (reg..reg.saturating_add(dwords.max(1))).collect::<Vec<u8>>(),
                _ => Vec::new(),
            })
            .collect(),
        _ => return Err("the node test has no image fields".into()),
    };
    if !walk.iter().any(|i| reads(i, site.tmin)) {
        return Err(format!("t min v{} is not read in the walk", site.tmin));
    }
    if let SiteFlags::Reg(r) = site.flags
        && !walk.iter().any(|i| reads(i, r))
    {
        return Err(format!("the flags v{r} are not read in the walk"));
    }
    for &(reg, m) in site.outputs {
        if !walk.iter().any(|i| writes(i, reg)) {
            return Err(format!("output v{reg} ({m:?}) is not written in the walk"));
        }
    }
    Ok(Checked { entry_op, test: test.machine.offset, ray, bypass })
}

/// [`check_site`] for every site of `table`.
pub fn check(table: &Program, program: &ir::Program, raw: &[Instruction]) -> Vec<Result<Checked, String>> {
    table.sites.iter().map(|s| check_site(s, program, raw)).collect()
}

#[cfg(test)]
#[path = "rt_sites_tests.rs"]
mod tests;
