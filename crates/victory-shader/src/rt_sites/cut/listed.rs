//! The walks `rt_tables` proves, cut. The proof runs on the code at translation
//! time ([`rt_tables::walks`]); what is left here is what placing the query loop
//! over [E, X) takes: room, branches that stay where they are, free registers
//! and a view address that is still there. Anything else is refused by name.
//!
//! ```text
//!        keep EXEC; BEGIN
//! LOOP:  PROCEED; leave lanes with no candidate; keep EXEC of the body
//!        set the body's candidate registers
//!   C:   the title's body, its node loads answered by the query
//!   J:   CONFIRM where the decision commits; EXEC of the body; branch LOOP
//! OUT:   EXEC of E; every listed output; COMMIT; branch X
//! ```

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use super::asm::{self, EXEC};
use super::input::{Bound, Commit};
use super::listed_extra;
use super::{Cut, Flags, Op, Ray, Word, matcher};
use crate::gfx10::{self, Instruction};
use crate::ir::{self, Inst, Reg};
use crate::native::{NativeProgram, RootType};
use crate::rt_sites::cut::flow::{Defs, Leaf};
use crate::rt_tables::{self, Field, Meaning, Tmin};
use crate::rt_sites;

/// D3D12 `RAY_FLAG_FORCE_OPAQUE`: a walk with no body has no candidate to give.
const FORCE_OPAQUE: u32 = 0x1;
/// The `ttmp` SGPR keeping EXEC of the body (`free_registers` checks the rest).
const BODY: u8 = 114;

fn said(m: Meaning) -> rt_sites::Meaning {
    match m {
        Meaning::Hit => rt_sites::Meaning::Hit,
        Meaning::Instance => rt_sites::Meaning::Instance,
        Meaning::Zero => rt_sites::Meaning::Zero,
        Meaning::CommittedTOrEntry => rt_sites::Meaning::CommittedTOrEntry,
        Meaning::T => rt_sites::Meaning::T,
        Meaning::HitKind => rt_sites::Meaning::HitKind,
        Meaning::BaryI => rt_sites::Meaning::BaryI,
        Meaning::BaryJ => rt_sites::Meaning::BaryJ,
    }
}

fn word(field: Field) -> Word {
    match field {
        Field::InstanceId => Word::CustomIndex,
        Field::Contribution => Word::Contribution,
        Field::Base | Field::Zero => Word::Zero,
        Field::InstanceIndex => Word::InstanceIndex,
        Field::Geometry => Word::Geometry,
        Field::Primitive => Word::Primitive,
        Field::VertexPos(k) => Word::VertexPos(k),
        Field::WorldToObjectCol(k) => Word::WorldToObjectCol(k),
    }
}

/// One walk, ready to be written.
struct Found {
    entry: usize,
    exit: usize,
    /// Where the code of the walk that goes ends ([`Ctx::end`]).
    end: usize,
    /// C, J, the decision register and what of it commits.
    body: Option<(usize, usize, u8, Commit)>,
    ray: Ray,
    candidates: Vec<(u8, Meaning)>,
    outputs: Vec<(u8, Meaning)>,
    /// Root pointer loads: forced non-zero, by the move placed per dword.
    roots: Vec<(usize, Vec<u32>)>,
    loads: Vec<(usize, Word, bool)>,
    /// Hoisted scalar constants, wave32 instance SGPRs, and optional NOP'd HitKind select.
    pre_consts: Vec<(u8, u32)>,
    pre_inst_sgprs: Vec<u8>,
    kind_nop: Option<usize>,
    /// Whether committed fields are read after X, so the walk keeps them.
    commits: bool,
}

struct Ctx<'a> {
    p: &'a ir::Program,
    raw: &'a [Instruction],
    insts: Vec<&'a Inst>,
    defs: Defs<'a>,
    /// `(user SGPR, layout index)` of the root tables.
    tables: Vec<(u8, u16)>,
}

impl<'a> Ctx<'a> {
    fn at(&self, offset: usize) -> Result<&'a Inst, String> {
        self.insts
            .binary_search_by_key(&offset, |i| i.machine.offset)
            .map(|k| self.insts[k])
            .map_err(|_| format!("no instruction at {offset:#x}"))
    }

    /// Whether control may go from `from` to `to` without passing `avoid`. The
    /// scalar program's paths hold every lane's; an unknown jump reaches all.
    fn reaches(&self, from: usize, to: usize, avoid: usize) -> bool {
        let mut seen = vec![false; self.raw.len()];
        let mut work = vec![from];
        while let Some(at) = work.pop() {
            if at == to {
                return true;
            }
            let Ok(k) = self.raw.binary_search_by_key(&at, |i| i.offset) else {
                continue;
            };
            if at == avoid || std::mem::replace(&mut seen[k], true) {
                continue;
            }
            let i = &self.raw[k];
            let name = i.name().unwrap_or("");
            if name.starts_with("s_setpc") || name.starts_with("s_swappc") {
                return true;
            }
            if name.starts_with("s_cbranch") || name == "s_branch" {
                work.push((at as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16)) as usize);
            }
            if name != "s_branch" && name != "s_endpgm" {
                work.push(at + 4 * i.words.len());
            }
        }
        false
    }

    /// Where the walk's replacement must end: X, or the miss epilogue the
    /// console's "no lanes" branches from before E jump into, which stays.
    /// Nothing else from outside [E, X) may enter it, and a branch of the kept
    /// body stays inside the body.
    fn end(&self, entry: usize, exit: usize, body: Option<(usize, usize)>) -> Result<usize, String> {
        let mut end = None;
        for i in self.raw {
            if !i.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch") {
                continue;
            }
            let target = i.offset as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16);
            let crosses = || format!("the branch at {:#x} crosses the walk", i.offset);
            if let Some((c, j)) = body {
                let (c, j) = (c as i64, j as i64);
                let inside = (c..j).contains(&(i.offset as i64));
                if (inside && !(c..=j).contains(&target)) || (!inside && target > c && target < j) {
                    return Err(crosses());
                }
            }
            if !(entry..exit).contains(&i.offset) && target > entry as i64 && target < exit as i64 {
                let bypass = i.offset < entry && i.name() != Some("s_branch");
                if !bypass || end.replace(target as usize).is_some_and(|t| t != target as usize) {
                    return Err(crosses());
                }
            }
        }
        Ok(end.unwrap_or(exit))
    }

    /// The root table the structure view is loaded from: its index in the
    /// layout. The lowering reads the view through it, so nothing of the walk's
    /// own registers has to hold at the head.
    fn view(&self, walk: &rt_tables::Walk) -> Result<u16, String> {
        let load = self.at(walk.site.view)?;
        let lo = load.read(Reg::S(walk.view_base)).and_then(|v| self.defs.leaf(v));
        let param = match lo {
            Some(Leaf::Input(Reg::S(user))) => self.tables.iter().find(|t| t.0 == user).map(|t| t.1),
            _ => None,
        };
        param.ok_or_else(|| format!("the view at {:#x} is not loaded from a root table", walk.site.view))
    }

    fn walk(&self, walks: &[rt_tables::Walk], k: usize) -> Result<Found, String> {
        let w = &walks[k];
        let site = w.site;
        let (entry, exit) = (site.entry, site.exit);
        let body = match &site.body {
            None => None,
            Some(b) => {
                if !(entry < b.c && b.c < b.j && b.j < exit) {
                    return Err("the body is not inside the walk".into());
                }
                let commit = match b.commit {
                    rt_tables::Commit::Eq(v) => Commit::Eq(v),
                    rt_tables::Commit::Ne(v) => Commit::Ne(v),
                };
                Some((b.c, b.j, b.decision, commit))
            }
        };
        let span_end = listed_extra::span_end(self.p, self.raw, entry, exit);
        let end = self.end(entry, span_end, body.map(|(c, j, ..)| (c, j)))?;
        if body.is_some_and(|(_, j, ..)| j >= end) {
            return Err("the body reaches the miss epilogue".into());
        }
        let candidates = site.body.as_ref().map_or(Vec::new(), |b| b.candidates.to_vec());
        for &(v, m) in &candidates {
            if m == Meaning::CommittedTOrEntry {
                return Err(format!("candidate v{v} means {m:?}"));
            }
            let entry_read = |m| {
                matches!(m, Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ)
            };
            if site.outputs.iter().any(|o| o.0 == v && entry_read(o.1)) {
                return Err(format!("candidate v{v} holds an entry value a miss keeps"));
            }
        }
        if let Some((v, m)) = site.outputs.iter().find(|o| o.1 == Meaning::T) {
            return Err(format!("output v{v} means {m:?}"));
        }
        let mut roots = Vec::new();
        for &at in site.roots {
            if (entry..span_end).contains(&at) {
                continue;
            }
            let load = self.at(at)?;
            let size = 4 * self.raw.iter().find(|i| i.offset == at).map_or(0, |i| i.words.len());
            let moves = load
                .writes
                .iter()
                .filter_map(|w| match w.0 {
                    Reg::S(s) => Some(asm::s_mov(u32::from(s), asm::int(1))),
                    Reg::V(v) => Some(asm::v_mov(v, asm::int(1))),
                    Reg::Scc => None,
                })
                .collect::<Vec<_>>();
            if moves.is_empty() || 4 * moves.len() > size {
                return Err(format!("the root load at {at:#x} writes {} registers", moves.len()));
            }
            let mut words = vec![asm::S_NOP; size / 4];
            words[..moves.len()].copy_from_slice(&moves);
            roots.push((at, words));
        }
        let mut loads = Vec::new();
        let body_loads = site.body.iter().flat_map(|b| b.loads);
        for (&(at, field), inside) in body_loads.map(|l| (l, true)).chain(site.loads.iter().map(|l| (l, false))) {
            let writes = self.at(at)?.writes.len();
            if writes != field.dwords() {
                return Err(format!("the field load at {at:#x} writes {writes} dwords, expected {}", field.dwords()));
            }
            // After X: on no path from here to the load may another walk, of
            // another pair, have run since this one. Only a walk that keeps
            // fields takes this one's from the query.
            let between = |(n, o): (usize, &rt_tables::Walk)| {
                n != k
                    && site.pair != Some(n)
                    && commits(walks, n)
                    && self.reaches(exit, o.site.entry, entry)
                    && self.reaches(o.site.exit, at, entry)
            };
            if !inside && (at < exit || walks.iter().enumerate().any(between)) {
                return Err(format!("the field load at {at:#x} is not this walk's alone"));
            }
            loads.push((at, word(field), inside));
        }
        let (pre_consts, pre_inst_sgprs, kind_nop) = listed_extra::body_extras(self.p, site);
        let table = (self.view(w)?, w.view_offset);
        let flags = if body.is_some() { site.flags } else { site.flags | FORCE_OPAQUE };
        let [tmax, ox, oy, oz, dx, dy, dz] = site.ray;
        let tmin = match site.tmin {
            Tmin::Const(t) => Bound::Const(t.to_bits()),
            Tmin::Reg { reg, .. } => Bound::Reg(reg),
        };
        Ok(Found {
            entry,
            exit,
            end,
            body,
            ray: Ray {
                origin: [ox, oy, oz],
                direction: [dx, dy, dz],
                tmin,
                tmax: Bound::Reg(tmax),
                flags: Flags::Fixed(flags),
                mask: site.mask,
                mask_reg: site.mask_reg,
                slot: 0,
                table: Some(table),
            },
            candidates,
            outputs: site.outputs.to_vec(),
            roots,
            loads,
            pre_consts,
            pre_inst_sgprs,
            kind_nop,
            commits: commits(walks, k),
        })
    }
}

/// Whether walk `k` or its pair lists a load after X.
fn commits(walks: &[rt_tables::Walk], k: usize) -> bool {
    let site = walks[k].site;
    !site.loads.is_empty() || site.pair.and_then(|m| walks.get(m)).is_some_and(|o| !o.site.loads.is_empty())
}

/// Instructions placed at a byte offset, with the carriers among them.
struct Block {
    at: usize,
    words: Vec<u32>,
    ops: Vec<(usize, Op)>,
}

impl Block {
    fn here(&self) -> usize {
        self.at + 4 * self.words.len()
    }

    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    fn carry(&mut self, dst: u8, src: u8, op: Op) {
        self.ops.push((self.here(), op));
        self.words.extend(asm::carrier(dst, src, 0x5254_0000));
    }

    fn branch(&mut self, to: usize, encode: fn(i32) -> u32) {
        let next = self.here() + 4;
        self.push(encode(((to as i64 - next as i64) / 4) as i32));
    }
}

/// The registers the cut takes for itself.
#[derive(Clone, Copy)]
struct Free {
    temp: u8,
    save: u8,
}

/// The head and tail of one walk.
fn blocks(f: &Found, free: Free, wave64: bool) -> Result<(Block, Block), String> {
    let (temp, src) = (free.temp, f.ray.origin[0]);
    let save = u32::from(free.save);
    let mov_exec = if wave64 { asm::s_mov_b64 } else { asm::s_mov };
    let top_of = |at: usize, out: usize, done: usize| {
        let mut b = Block { at, words: Vec::new(), ops: Vec::new() };
        b.push(mov_exec(save, EXEC));
        b.branch(done, asm::s_cbranch_execz);
        b.carry(temp, src, Op::Begin(f.ray.clone()));
        let top = b.here();
        b.carry(temp, src, Op::Proceed { capped: false });
        if f.body.is_some() {
            // `v_cmpx` writes EXEC and neither VCC nor SCC.
            b.push(asm::v_cmpx_ne_u32(asm::int(0), temp));
            b.branch(out, asm::s_cbranch_execz);
            b.push(mov_exec(u32::from(BODY), EXEC));
            for &(v, m) in &f.candidates {
                match m {
                    Meaning::T => b.carry(v, src, Op::CandidateT),
                    Meaning::HitKind => b.carry(v, src, Op::CandidateHitKind),
                    Meaning::BaryI => b.carry(v, src, Op::CandidateBary(0)),
                    Meaning::BaryJ => b.carry(v, src, Op::CandidateBary(1)),
                    Meaning::Hit | Meaning::Instance => b.push(asm::v_mov(v, asm::int(1))),
                    Meaning::Zero | Meaning::CommittedTOrEntry => b.push(asm::v_mov(v, asm::int(0))),
                }
            }
            for &(s, val) in &f.pre_consts {
                b.words.extend(listed_extra::s_mov_const(s, val));
            }
            for &s in &f.pre_inst_sgprs {
                b.push(asm::s_mov(u32::from(s), asm::int(1)));
            }
        }
        (b, top)
    };
    // With a body the head ends at C, so its length is found first.
    let (start, body_end) = match f.body {
        Some((c, j, ..)) => {
            let length = 4 * top_of(0, 0, 0).0.words.len();
            (c.checked_sub(length).filter(|&at| at >= f.entry).ok_or("no room before the body")?, Some(j))
        }
        None => (f.entry, None),
    };
    let (head, top) = top_of(start, 0, 0);
    let mut tail = Block { at: body_end.unwrap_or(head.here()), words: Vec::new(), ops: Vec::new() };
    if let Some((_, _, decision, commit)) = f.body {
        tail.carry(temp, src, Op::Confirm { decision, commit, terminate: false });
        tail.push(mov_exec(EXEC, u32::from(BODY)));
        tail.branch(top, asm::s_branch);
    }
    let out = tail.here();
    tail.push(mov_exec(EXEC, save));
    for &(reg, meaning) in &f.outputs {
        tail.carry(reg, reg, Op::Output(said(meaning)));
    }
    if f.commits {
        tail.carry(temp, src, Op::Commit);
    }
    let done = tail.here();
    tail.push(mov_exec(EXEC, save));
    if done + 4 < f.exit {
        tail.branch(f.exit, asm::s_branch);
    }
    if tail.here() > f.end {
        return Err("no room after the body".into());
    }
    let (head, _) = top_of(start, out, done);
    Ok((head, tail))
}

/// The cut of the program `rt_tables` knows as `ours`: every walk it proves.
pub fn of_listed(native: &NativeProgram, ours: u64) -> Result<Cut, String> {
    let raw = gfx10::decode(&native.code).map_err(|e| e.to_string())?;
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let walks = rt_tables::walks(ours, &p).ok_or("rt_tables does not prove it")?;
    let mut insts: Vec<&Inst> = p.blocks.iter().flat_map(|b| &b.insts).collect();
    insts.sort_by_key(|i| i.machine.offset);
    insts.dedup_by_key(|i| i.machine.offset);
    let tables = native.layout.iter().enumerate().filter(|(_, e)| e.root == RootType::Table);
    let tables = tables
        .filter_map(|(n, e)| Some((native.stage.user_sgpr(e.user_data), u16::try_from(n).ok()?)))
        .collect();
    let cx = Ctx { p: &p, raw: &raw, insts, defs: Defs::new(&p), tables };
    let (temp, (_, save, _)) = matcher::free_registers(&p, native)?;
    let body_top = if native.wave64 { BODY + 1 } else { BODY };
    let body_used = p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        i.reads
            .iter()
            .chain(&i.writes)
            .any(|r| matches!(r.0, Reg::S(s) if (BODY..=body_top).contains(&s)))
    });
    if body_used {
        return Err("the program uses the trap registers".into());
    }
    let free = Free { temp, save };
    let mut cut = Cut { code: native.code.clone(), ..Cut::default() };
    let put = |code: &mut Vec<u8>, at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    };
    for (k, _) in walks.iter().enumerate() {
        let made = cx.walk(&walks, k).and_then(|f| {
            Ok((blocks(&f, free, native.wave64)?, f))
        });
        let ((head, tail), f) = match made {
            Ok(x) => x,
            Err(why) => {
                cut.refused.push((k, why));
                continue;
            }
        };
        let nops = |from: usize, to: usize| vec![asm::S_NOP; (to - from) / 4];
        put(&mut cut.code, f.entry, &nops(f.entry, head.at));
        for b in [&head, &tail] {
            put(&mut cut.code, b.at, &b.words);
            cut.ops.extend(b.ops.iter().cloned());
        }
        put(&mut cut.code, tail.here(), &nops(tail.here(), f.end));
        for (at, words) in &f.roots {
            put(&mut cut.code, *at, words);
        }
        for &(at, w, inside) in &f.loads {
            cut.ops.insert(at, if inside { Op::Candidate(w) } else { Op::Committed(w) });
        }
        if let Some(at) = f.kind_nop {
            let n = raw.iter().find(|i| i.offset == at).map_or(1, |i| i.words.len());
            put(&mut cut.code, at, &vec![asm::S_NOP; n]);
        }
        if let Some((c, j, ..)) = f.body {
            for (at, source) in listed_extra::bare_body_rfl(&p, c, j) {
                cut.ops.insert(at, Op::OwnLane { source });
            }
            cut.bodies.push((c, j));
        }
        cut.wired.push(k);
    }
    ir::build(&cut.code, native.wave64, native.vgprs).map_err(|e| format!("the cut code: {e}"))?;
    Ok(cut)
}

/// The programs that may be cut, by [`super::key`] of their code, with their
/// hash in [`rt_tables`]: `rt_tables::check` proves them, every walk is wired,
/// and every walk matched the console in the simulator with hits, in every
/// output register and field load (`archdiff/tests_rt_listed.rs`). Not here:
/// `f5af2ebd` (no walk reached in the simulator), and what [`rt_tables`] does not prove.
#[rustfmt::skip]
pub static VERIFIED: &[(usize, u64, u64)] = &[
    (3520, 0x0487af5cd93b33bd, 0xde0eb52020a91f2c), // laser light shadows
    (8256, 0xe2a1ba293f52ab54, 0xb47b61cb1b4c8e68), // deferred gather, shared
    (7232, 0x064087e236e74606, 0x85ee1ebe7d661c9c), // deferred gather, mixed
    (14528, 0xb347a4c97bd784f1, 0x255698e5040c2a83), // screen probe trace rays
    (20864, 0xead38add9ea85e08, 0x7de70a3e90f83bf1), // screen probe trace rays, far
    (22080, 0xe8d385cdf8fb78ab, 0xf3a1c3c9830e2787), // primary gather
    (19968, 0x62fbe7701a01fb09, 0xc11626a61b410465), // irradiance gather
    (3008, 0x71890bf32d815b9e, 0xb758a019905d347c), // irradiance shadow trace
    (5120, 0x8ea4b86caa7ff0dd, 0x09db0e75428b19ee), // irradiance shadow trace, far
    (39552, 0xdae50fc2de7a7f82, 0xf5ee6f5f09a0dc08), // primary gather, far
    (37440, 0xf3eb404aec0602bc, 0x3e239f114a2f73bf), // irradiance gather, far
    (11072, 0xf884e1fcbb829b5d, 0x00b3ee0fa98c633d), // alpha gather
    (17728, 0x1019ec4379655f45, 0x7a724c7f8a44d26b), // alpha gather, far
    (7872, 0x002257ff129096eb, 0xb999ee057cd4a480), // ray traced shadows, mixed
    // Wave64 GI (`indirect_diffuse_lighting`): proven by `rt_tables::check`, wired whole, validated by `spirv-val`.
    (7232, 0xf1b5911f97f25707, 0x3e54d9b3c89aef72), // deferred gather, shared (wave64)
    (7232, 0x6b83ee2f6e828464, 0xe3d916972ca8df18), // deferred gather, mixed (wave64)
    (13952, 0x3734e88d71fdbd53, 0x89590f78dc0951e7), // screen probe trace rays, shared (wave64)
    (20416, 0xaa3327d059fcb72b, 0xf0a713eea3d09ecc), // screen probe trace rays, shared, far (wave64)
    (13952, 0x4614d406cb59f17d, 0xb68b1bac3d480403), // screen probe trace rays, mixed (wave64)
    (20416, 0x29b800db7652fcf4, 0x7767aa7d17415862), // screen probe trace rays, mixed, far (wave64)
    (12224, 0x2c4a6d2bbb4db241, 0xf5af2ebda10653e9), // ppr raytrace (wave32)
];

/// Whether `VICTORY_RT_REFLECTIONS_V2` is enabled (default OFF for A/B testing).
pub fn reflections_v2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_RT_REFLECTIONS_V2").ok().as_deref().map(str::trim),
            Some("1" | "on" | "ON" | "true" | "TRUE")
        )
    })
}

/// Whether `VK_KHR_ray_tracing_position_fetch` is available for ray-query cuts.
/// Can be disabled by the backend via [`set_position_fetch`] or `VICTORY_RAY_QUERY_POSITION_FETCH=0`.
static POSITION_FETCH: AtomicBool = AtomicBool::new(true);

pub fn set_position_fetch(supported: bool) {
    POSITION_FETCH.store(supported, Ordering::Relaxed);
}

pub fn position_fetch_enabled() -> bool {
    POSITION_FETCH.load(Ordering::Relaxed)
        && !matches!(
            std::env::var("VICTORY_RAY_QUERY_POSITION_FETCH").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE")
        )
}

/// Reflection programs gated behind `VICTORY_RT_REFLECTIONS_V2=1` and position fetch support.
#[rustfmt::skip]
pub static REFLECTIONS_V2: &[(usize, u64, u64)] = &[
    (57152, 0x819b5549368af520, 0x0f82c70098f4c4df), // sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
    (30464, 0xc46ae4d2728f03c6, 0x3af674742c912c95), // sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
    (34048, 0x1e7759296a0c3ea4, 0xdfead47ca98a2025), // sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared
    (34240, 0xb45b79d06f097bca, 0xfb9cb39dee4f4d33), // sr_tracing:CS_RaytraceVBuffer_ShaderBinning
    (65216, 0x4c0445eed7734714, 0x3bcd4237acc7f032), // sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
    (65472, 0xb1ff1c277dc854c6, 0xe68ea90fe4be3c5b), // sr_tracing:CS_RaytraceVBuffer_ShaderBinning_WithFar
];

/// The index in [`VERIFIED`] of `native`'s code.
pub fn verified(native: &NativeProgram) -> Option<usize> {
    let (len, fnv) = super::key(&native.code);
    VERIFIED.iter().position(|v| v.0 == len && v.1 == fnv)
}

/// The cut of a program of [`VERIFIED`] (or [`REFLECTIONS_V2`] when
/// `VICTORY_RT_REFLECTIONS_V2=1` and `position_fetch_enabled()`), made once: whole or not at all.
pub(super) fn wanted(native: &NativeProgram) -> Option<Arc<Cut>> {
    if let Some(index) = verified(native) {
        static MADE: [OnceLock<Option<Arc<Cut>>>; VERIFIED.len()] = [const { OnceLock::new() }; VERIFIED.len()];
        return MADE[index]
            .get_or_init(|| make_cut(VERIFIED[index].2, native))
            .clone();
    }
    if reflections_v2() && position_fetch_enabled() {
        static MADE: [OnceLock<Option<Arc<Cut>>>; REFLECTIONS_V2.len()] = [const { OnceLock::new() }; REFLECTIONS_V2.len()];
        let (len, fnv) = super::key(&native.code);
        if let Some(index) = REFLECTIONS_V2.iter().position(|v| v.0 == len && v.1 == fnv) {
            return MADE[index]
                .get_or_init(|| make_cut(REFLECTIONS_V2[index].2, native))
                .clone();
        }
    }
    None
}

fn make_cut(ours: u64, native: &NativeProgram) -> Option<Arc<Cut>> {
    match of_listed(native, ours) {
        Ok(cut) if cut.refused.is_empty() => {
            super::WIRED.fetch_add(cut.wired.len() as u64, Ordering::Relaxed);
            eprintln!("rt_cut: {ours:016x}: {} walks cut, 0 left", cut.wired.len());
            Some(Arc::new(cut))
        }
        made => {
            let why = made.map_or_else(|why| why, |cut| format!("walks left: {:?}", cut.refused));
            super::REFUSED.fetch_add(1, Ordering::Relaxed);
            eprintln!("rt_cut: {ours:016x}: not cut: {why}");
            None
        }
    }
}
