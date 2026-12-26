//! Whole-wave reductions: the compiler's `WaveActiveMin`/`Max`/`BitOr`... as
//! one `OpGroupNonUniform<op>` Reduce.
//!
//! The console compiler writes a wave reduction as a butterfly over *every*
//! lane of the wave, masked off or not:
//!
//! ```text
//! s_or_saveexec_b32 s2, -1                      ; EXEC := all lanes, s2 := old EXEC
//! v_cndmask_b32     v0, -1, v46, s2             ; lanes outside old EXEC: the identity
//! v_min_u32         v0, v0, v0 dpp8:[1,0,3,2,5,4,7,6]
//! v_min_u32         v0, v0, v0 dpp8:[2,2,0,0,6,6,4,4]
//! v_min_u32         v0, v0, v0 dpp8:[4,4,4,4,0,0,0,0]
//! v_min_u32         v0, v0, v0 row_mirror bound_ctrl:1
//! v_permlanex16_b32 v1, v0, 0, 0
//! v_min_u32         v0, v1, v0
//! v_readlane_b32    s1, v0, 0                   ; the wave's minimum
//! s_mov_b32         exec_lo, s2
//! ```
//!
//! On the host, the lanes outside the old EXEC are not in the same control flow
//! (`structure` turned EXEC into per-lane branches), so each DPP and permlane
//! shuffle above reads lanes that do not take part. That is undefined behaviour in SPIR-V,
//! and so is the read of lane 0 when lane 0 is masked off. `TL_PS_*` (tiled
//! lighting) computes its light range and light mask this way for every tile.
//!
//! The console's result is the op over the lanes of the old EXEC, each counted
//! once, the others adding the identity. That is exactly
//! `OpGroupNonUniform<op> Reduce` of the `v_cndmask` result over the active
//! invocations: lanes that reach the block but are outside EXEC hold the
//! identity, and lanes that do not reach it are not active. So the plan proves the butterfly
//! symbolically (per lane, which source lanes reached it and how often), and only an
//! exact match is replaced. Integer ops only: a float reduction's order and
//! NaN rules differ. A wave64 program on a 32-lane host is two subgroups and
//! is left to `lane_exact`. `VICTORY_WAVE_REDUCE=0` turns the plan off;
//! `wave_small.rs` has the groups of one subgroup.

use std::collections::HashSet;

use victory_shader::gfx10::{Dpp, Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_spirv::builder::Builder;
use victory_spirv::det::HashMap;
use victory_spirv::module::Id;
use victory_spirv::ops::Op;

use super::Emitter;

/// The reduction a butterfly computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    UMin,
    UMax,
    SMin,
    SMax,
    Or,
    And,
    Xor,
    IAdd,
}

impl ReduceOp {
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "v_min_u32" => Self::UMin,
            "v_max_u32" => Self::UMax,
            "v_min_i32" => Self::SMin,
            "v_max_i32" => Self::SMax,
            "v_or_b32" => Self::Or,
            "v_and_b32" => Self::And,
            "v_xor_b32" => Self::Xor,
            "v_add_nc_u32" | "v_add_u32" => Self::IAdd,
            _ => return None,
        })
    }

    fn identity(self) -> u32 {
        match self {
            Self::UMin | Self::And => u32::MAX,
            Self::UMax | Self::Or | Self::Xor | Self::IAdd => 0,
            Self::SMin => i32::MAX as u32,
            Self::SMax => i32::MIN as u32,
        }
    }

    /// Whether counting a lane twice changes nothing.
    fn idempotent(self) -> bool {
        !matches!(self, Self::Xor | Self::IAdd)
    }

    pub(crate) fn spirv(self) -> Op {
        match self {
            Self::UMin => Op::GroupNonUniformUMin,
            Self::UMax => Op::GroupNonUniformUMax,
            Self::SMin => Op::GroupNonUniformSMin,
            Self::SMax => Op::GroupNonUniformSMax,
            Self::Or => Op::GroupNonUniformBitwiseOr,
            Self::And => Op::GroupNonUniformBitwiseAnd,
            Self::Xor => Op::GroupNonUniformBitwiseXor,
            Self::IAdd => Op::GroupNonUniformIAdd,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StartItem {
    pub(crate) op: ReduceOp,
    pub(crate) reg: u8,
    pub(crate) src_reg: u8,
    pub(crate) ident: u32,
    pub(crate) index: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct StartBatch {
    pub(crate) saved: u8,
    pub(crate) items: Vec<StartItem>,
}

/// Where the reductions start and are read, by `(block, instruction)`.
#[derive(Default, Debug)]
pub(crate) struct WaveReduce {
    /// At the `v_cndmask_b32` of a batch's first reduction: the saved-EXEC SGPR
    /// and the reduction items evaluated together.
    pub(crate) starts: HashMap<(usize, usize), StartBatch>,
    /// The lane reads that take a reduction's result.
    pub(crate) reads: HashMap<(usize, usize), usize>,
    /// The `s_or_saveexec` of each replaced reduction (`whole_wave.rs` leaves its region per lane).
    pub(crate) saves: Vec<(usize, usize)>,
    /// One function variable per reduction, made at its start.
    vars: Vec<Option<Id>>,
}

/// The value of an inline constant or literal operand.
fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn vgpr(op: Operand) -> Option<u8> {
    match op {
        Operand::Vector { reg, dwords: 1 } => Some(reg),
        _ => None,
    }
}

fn sgpr(op: Option<Operand>) -> Option<u8> {
    match op {
        Some(Operand::Scalar { code, .. }) if code <= 105 => Some(code),
        _ => None,
    }
}

/// Per lane, how often each source lane's value is in it (capped at 2).
type Counts = Vec<Vec<u8>>;

/// The lane DPP16 control `ctrl` reads in lane `l`, for the permutations that
/// never leave the row (shifts with a bound control are scans, not a butterfly).
fn dpp16_source(ctrl: u16, l: usize) -> Option<usize> {
    let (row, within) = (l & !15, l & 15);
    let c = usize::from(ctrl);
    Some(match ctrl {
        0x000..=0x0FF => (l & !3) | ((c >> ((l & 3) * 2)) & 3),
        0x121..=0x12F => row | ((within + 16 - (c & 15)) & 15),
        0x140 => row | (15 - within),
        0x141 => row | (within & 8) | (7 - (within & 7)),
        0x150..=0x15F => row | (c & 15),
        0x160..=0x16F => row | (within ^ (c & 15)),
        _ => return None,
    })
}

fn permute_counts(c: &Counts, dpp: Option<Dpp>, lanes: usize) -> Option<Counts> {
    let source = |l: usize| -> Option<usize> {
        match dpp {
            None => Some(l),
            Some(Dpp::Lanes { sel, .. }) => Some((l & !7) | ((sel as usize >> ((l & 7) * 3)) & 7)),
            Some(Dpp::Row { ctrl, row_mask: 0xF, bank_mask: 0xF, .. }) => dpp16_source(ctrl, l),
            Some(Dpp::Row { .. }) => None,
        }
    };
    (0..lanes).map(|l| source(l).map(|s| c[s].clone())).collect()
}

fn add(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().zip(b).map(|(x, y)| x.saturating_add(*y).min(2)).collect()
}

struct ParsedItem {
    start_k: usize,
    ident: u32,
    reg: u8,
    src_reg: u8,
    cond: u8,
    op: Option<ReduceOp>,
    reads: Vec<usize>,
    mid_values: Vec<Value>,
}

struct ParsedRegion {
    saved: u8,
    close_k: usize,
    items: Vec<ParsedItem>,
    written_before: Vec<HashSet<u8>>,
}

/// One `s_or_saveexec ..., -1` region starting at instruction `at` of `insts`.
fn region(insts: &[Inst], at: usize, lanes: usize) -> Option<ParsedRegion> {
    let Fields::Sop { dst, src, .. } = &insts[at].fields else { return None };
    if src.first().copied() != Some(Operand::Const(193)) {
        return None;
    }
    let saved = sgpr(*dst)?;
    let mut masks: HashSet<u8> = [saved].into_iter().collect();
    let mut vstates: HashMap<u8, (usize, Option<ReduceOp>, Counts)> = HashMap::default();
    let mut sstates: HashMap<u8, (usize, ReduceOp, Vec<u8>)> = HashMap::default();
    let mut items: Vec<ParsedItem> = Vec::new();
    let mut written_before: Vec<HashSet<u8>> = Vec::new();
    let mut written_vgprs: HashSet<u8> = HashSet::new();

    for (k, inst) in insts.iter().enumerate().skip(at + 1) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { .. } if name == "s_nop" || name.starts_with("s_waitcnt") => continue,
            Fields::Sop { dst, src, .. } if name.starts_with("s_mov_b") => {
                let restores = matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                    && sgpr(src.first().copied()) == Some(saved);
                if !restores || items.is_empty() {
                    return None;
                }
                if !items.iter().all(|it| {
                    it.op.is_some_and(|op| it.ident == op.identity()) && !it.reads.is_empty()
                }) {
                    return None;
                }
                return Some(ParsedRegion { saved, close_k: k, items, written_before });
            }
            Fields::Sop { dst, src, .. }
                if name == if lanes == 64 { "s_and_b64" } else { "s_and_b32" } =>
            {
                let (d, a, c) = (sgpr(*dst)?, sgpr(src.first().copied())?, sgpr(src.get(1).copied())?);
                if d == saved || (lanes == 64 && (d >= 105 || d == saved + 1 || d + 1 == saved)) {
                    return None;
                }
                if !masks.contains(&a) && !masks.contains(&c) {
                    return None;
                }
                // A readlane may hold only half the reduction. Replacing it with
                // the whole wave must never change a subsequent scalar mask.
                let overlaps = |r| sstates.contains_key(&r) || (lanes == 64 && sstates.contains_key(&(r + 1)));
                if overlaps(a) || overlaps(c) { return None; }
                masks.retain(|&m| m != d && !(lanes == 64 && (m == d + 1 || m + 1 == d)));
                masks.insert(d);
                sstates.remove(&d);
                if lanes == 64 { sstates.remove(&(d + 1)); }
                continue;
            }
            Fields::Valu(v) => {
                if name == "v_nop" { continue; }
                let plain = v.neg == 0 && v.abs == 0 && v.sdwa.is_none() && !v.clamp && v.omod == 0;
                let dst = v.dst.and_then(vgpr);
                if name == "v_cndmask_b32" && plain && v.dpp.is_none() {
                    let (d, ident, value, cond) =
                        (dst?, *v.src.first()?, *v.src.get(1)?, *v.src.get(2)?);
                    let cond = sgpr(Some(cond))?;
                    if !masks.contains(&cond) { return None; }
                    let (src_reg, ident) = (vgpr(value)?, constant(ident)?);
                    let own = (0..lanes).map(|l| (0..lanes).map(|s| u8::from(s == l)).collect()).collect();
                    let idx = items.len();
                    written_before.push(written_vgprs.clone());
                    written_vgprs.insert(d);
                    items.push(ParsedItem {
                        start_k: k, ident, reg: d, src_reg, cond,
                        op: None, reads: Vec::new(), mid_values: Vec::new(),
                    });
                    vstates.insert(d, (idx, None, own));
                    continue;
                }
                if items.is_empty() {
                    return None;
                }
                if let Some(d) = dst {
                    written_vgprs.insert(d);
                }
                if let Some(this) = ReduceOp::of(name) {
                    if !plain || v.src.len() != 2 {
                        return None;
                    }
                    let d = dst?;
                    let resolve = |op: Operand, dpp: Option<Dpp>| -> Option<(usize, Option<ReduceOp>, Counts)> {
                        if let Some(vr) = vgpr(op) {
                            let (idx, o, c) = vstates.get(&vr)?;
                            Some((*idx, *o, permute_counts(c, dpp, lanes)?))
                        } else if dpp.is_none()
                            && let Some(sr) = sgpr(Some(op))
                        {
                            let (idx, o, c1d) = sstates.get(&sr)?;
                            Some((*idx, Some(*o), vec![c1d.clone(); lanes]))
                        } else {
                            None
                        }
                    };
                    let (idx_a, op_a, a) = resolve(v.src[0], v.dpp)?;
                    let (idx_b, op_b, b) = resolve(v.src[1], None)?;
                    if idx_a != idx_b
                        || op_a.is_some_and(|o| o != this)
                        || op_b.is_some_and(|o| o != this)
                        || items[idx_a].op.is_some_and(|o| o != this)
                    {
                        return None;
                    }
                    items[idx_a].op = Some(this);
                    let sum = a.iter().zip(&b).map(|(x, y)| add(x, y)).collect();
                    vstates.insert(d, (idx_a, Some(this), sum));
                } else if name == "v_permlanex16_b32" {
                    if !plain {
                        return None;
                    }
                    let d = dst?;
                    let (idx, o, src) = vstates.get(&vgpr(v.src[0])?)?.clone();
                    let (lo, hi) = (constant(*v.src.get(1)?)?, constant(*v.src.get(2)?)?);
                    let moved = (0..lanes)
                        .map(|l| {
                            let word = if l & 8 == 0 { lo } else { hi };
                            let nibble = (word >> ((l & 7) * 4)) as usize & 15;
                            src[((l ^ 16) & !15) | nibble].clone()
                        })
                        .collect();
                    vstates.insert(d, (idx, o, moved));
                } else if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                    if !plain {
                        return None;
                    }
                    let lane = match name {
                        "v_readfirstlane_b32" => 0,
                        _ => constant(*v.src.get(1)?)? as usize,
                    };
                    let &(idx, o_opt, ref c) = vstates.get(&vgpr(v.src[0])?)?;
                    let o = o_opt?;
                    let lane_c = c.get(lane)?;
                    let whole = lane_c.iter().all(|&n| if o.idempotent() { n >= 1 } else { n == 1 });
                    if !(whole || (lanes == 64 && name == "v_readlane_b32")) {
                        return None;
                    }
                    let sd = sgpr(v.dst);
                    if (!whole && sd.is_none()) || sd.is_some_and(|s| s == saved || (lanes == 64 && s == saved + 1)) {
                        return None;
                    }
                    items[idx].reads.push(k);
                    if !whole {
                        items[idx].mid_values.extend(inst.writes.iter().map(|&(_, val)| val));
                    }
                    if let Some(sd) = sd {
                        masks.retain(|&m| m != sd && !(lanes == 64 && m + 1 == sd));
                        sstates.insert(sd, (idx, o, lane_c.clone()));
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

impl WaveReduce {
    /// Every exact reduction of `ir`; empty when turned off, or on a split wave
    /// restricted to `exact_uniform` blocks (empty when `exact_uniform` is `None`).
    pub(crate) fn plan(ir: &Program, split: bool, exact_uniform: Option<&[bool]>) -> Self {
        let mut plan = Self::default();
        if std::env::var_os("VICTORY_WAVE_REDUCE").is_some_and(|v| v == "0") {
            return plan;
        }
        if split && exact_uniform.is_none() {
            return plan;
        }
        let lanes = if ir.wave64 { 64 } else { 32 };
        let mut candidates: Vec<(usize, usize, ParsedRegion)> = Vec::new();
        let mut mid_val_set: HashSet<Value> = HashSet::new();
        for (bi, block) in ir.blocks.iter().enumerate() {
            if split && !exact_uniform.and_then(|u| u.get(bi).copied()).unwrap_or(false) {
                continue;
            }
            for at in 0..block.insts.len() {
                if !block.insts[at].name().starts_with("s_or_saveexec_b") {
                    continue;
                }
                let Some(parsed) = region(&block.insts, at, lanes) else { continue };
                for it in &parsed.items {
                    mid_val_set.extend(it.mid_values.iter().copied());
                }
                candidates.push((bi, at, parsed));
            }
        }
        let mut mid_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::default();
        if !mid_val_set.is_empty() {
            for (bi, block) in ir.blocks.iter().enumerate() {
                for phi in &block.phis {
                    for arg in &phi.args {
                        if mid_val_set.contains(arg) {
                            mid_uses.entry(*arg).or_default().push((usize::MAX, 0));
                        }
                    }
                }
                for (ki, inst) in block.insts.iter().enumerate() {
                    for &(_, val) in &inst.reads {
                        if mid_val_set.contains(&val) {
                            mid_uses.entry(val).or_default().push((bi, ki));
                        }
                    }
                }
            }
        }
        for (bi, at, parsed) in candidates {
            let close_k = parsed.close_k;
            let safe_mids = parsed.items.iter().all(|it| {
                it.mid_values.iter().all(|v| {
                    mid_uses.get(v).is_none_or(|locs| {
                        locs.iter().all(|&(ub, uk)| ub == bi && uk > at && uk < close_k)
                    })
                })
            });
            if !safe_mids {
                continue;
            }
            plan.saves.push((bi, at));
            let batchable = split && exact_uniform.is_some();
            let mut batch_items: Vec<StartItem> = Vec::new();
            let mut batch_start_k = 0usize;
            let mut batch_written: HashSet<u8> = HashSet::new();
            for (idx, it) in parsed.items.into_iter().enumerate() {
                let op = it.op.expect("checked in region");
                let index = plan.vars.len();
                plan.vars.push(None);
                for r in it.reads {
                    plan.reads.insert((bi, r), index);
                }
                let entry = StartItem { op, reg: it.reg, src_reg: it.src_reg, ident: it.ident, index };
                if batchable && !batch_items.is_empty() && batch_items.len() < 32 && it.cond == parsed.saved {
                    // Track VGPRs written since `batch_start_k` (approx via all writes before this item
                    // minus those before `batch_start_k`). Safe even conservatively using `written_before`.
                    let conflict = parsed.written_before[idx].contains(&it.src_reg)
                        || batch_written.contains(&it.src_reg);
                    if !conflict {
                        batch_items.push(entry);
                        batch_written.insert(it.reg);
                        continue;
                    }
                }
                if !batch_items.is_empty() {
                    plan.starts.insert(
                        (bi, batch_start_k),
                        StartBatch { saved: parsed.saved, items: std::mem::take(&mut batch_items) },
                    );
                }
                batch_start_k = it.start_k;
                batch_written.clear();
                batch_written.insert(it.reg);
                batch_items.push(entry);
            }
            if !batch_items.is_empty() {
                plan.starts.insert(
                    (bi, batch_start_k),
                    StartBatch { saved: parsed.saved, items: batch_items },
                );
            }
        }
        plan
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub(crate) fn restrict_to_block0(&mut self) {
        self.starts.retain(|&(b, _), _| b == 0);
        self.reads.retain(|&(b, _), _| b == 0);
        self.saves.retain(|&(b, _)| b == 0);
    }
}

impl Emitter<'_> {
    fn combine_reduce(&self, b: &mut Builder, op: ReduceOp, a: Id, c: Id) -> Id {
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        match op {
            ReduceOp::UMin => { let lt = b.ult(bool_, a, c); b.select(u32_, lt, a, c) }
            ReduceOp::UMax => { let gt = b.ugt(bool_, a, c); b.select(u32_, gt, a, c) }
            ReduceOp::SMin | ReduceOp::SMax => {
                let (ai, ci) = (b.bitcast(i32_, a), b.bitcast(i32_, c));
                let cmp = if matches!(op, ReduceOp::SMin) { b.slt(bool_, ai, ci) } else { b.sgt(bool_, ai, ci) };
                let picked = b.select(i32_, cmp, ai, ci);
                b.bitcast(u32_, picked)
            }
            ReduceOp::Or => b.bitwise_or(u32_, a, c),
            ReduceOp::And => b.bitwise_and(u32_, a, c),
            ReduceOp::Xor => b.bitwise_xor(u32_, a, c),
            ReduceOp::IAdd => b.iadd(u32_, a, c),
        }
    }

    /// After the `v_cndmask` of a reduction: the reduction of its result over
    /// the active invocations, kept for the lane reads.
    pub(crate) fn wave_reduce_start(&mut self, b: &mut Builder, site: (usize, usize)) {
        let Some(batch) = self.wave_reduce.starts.get(&site).cloned() else { return };
        self.close_guard(b);
        let (i32_, u32_, bool_) = (self.types.i32_, self.types.u32_, self.types.bool_);
        let group = b.constant_u32(3);
        if batch.items.len() == 1 {
            let item = &batch.items[0];
            let value = self.load_reg_i32(b, Reg::V(item.reg));
            let value = b.bitcast(u32_, value);
            let reduced = if self.split_wave() && self.can_exchange() {
                let sub = b.group_reduce(u32_, item.op.spirv(), group, value);
                if let Some((index, _, _)) = self.wave_slots(b)
                    && let Some(bank) = self.publish_exact(b, sub)
                {
                    let c32 = b.constant_u32(32);
                    let from = b.bitwise_xor(u32_, index, c32);
                    let partner = self.read_exact(b, bank, from);
                    self.finish_exact(b);
                    self.combine_reduce(b, item.op, sub, partner)
                } else {
                    sub
                }
            } else if self.packed_wave32() && let Ok(id) = self.lane_index(b) {
                let lane = b.bitcast(u32_, id);
                let half = b.constant_u32(32);
                let lower = b.ult(bool_, lane, half);
                let identity = b.constant_u32(item.op.identity());
                let lo = b.select(u32_, lower, value, identity);
                let hi = b.select(u32_, lower, identity, value);
                let lo = b.group_reduce(u32_, item.op.spirv(), group, lo);
                let hi = b.group_reduce(u32_, item.op.spirv(), group, hi);
                b.select(u32_, lower, lo, hi)
            } else {
                b.group_reduce(u32_, item.op.spirv(), group, value)
            };
            let reduced = b.bitcast(i32_, reduced);
            let var = self.new_variable(b, i32_);
            b.store(var, reduced);
            self.wave_reduce.vars[item.index] = Some(var);
            return;
        }
        let Some((index, base, _)) = self.wave_slots(b) else { return };
        let c31 = b.constant_u32(31);
        let c32 = b.constant_u32(32);
        let zero_u = b.constant_u32(0);
        let zero_i = b.constant_i32(0);
        let sub_lane = b.bitwise_and(u32_, index, c31);
        let own_half = b.bitwise_and(u32_, index, c32);
        let partner_half = b.bitwise_xor(u32_, own_half, c32);
        let partner_base = b.iadd(u32_, base, partner_half);
        let cond_bits = self.load_reg_i32(b, Reg::S(batch.saved));
        let cond = b.inotequal(bool_, cond_bits, zero_i);
        let mut subs = Vec::with_capacity(batch.items.len());
        let mut payload = zero_u;
        for (slot, item) in batch.items.iter().enumerate() {
            let val_i = if slot == 0 {
                self.load_reg_i32(b, Reg::V(item.reg))
            } else {
                let src_i = self.load_reg_i32(b, Reg::V(item.src_reg));
                let id_i = b.constant_i32(item.ident as i32);
                b.select(i32_, cond, src_i, id_i)
            };
            let val_u = b.bitcast(u32_, val_i);
            let sub = b.group_reduce(u32_, item.op.spirv(), group, val_u);
            subs.push(sub);
            let slot_id = b.constant_u32(slot as u32);
            let mine = b.iequal(bool_, sub_lane, slot_id);
            payload = b.select(u32_, mine, sub, payload);
        }
        let Some(bank) = self.publish_exact(b, payload) else { return };
        let mut partners = Vec::with_capacity(batch.items.len());
        for slot in 0..batch.items.len() {
            let slot_id = b.constant_u32(slot as u32);
            let from = b.iadd(u32_, partner_base, slot_id);
            partners.push(self.read_exact(b, bank, from));
        }
        self.finish_exact(b);
        for (item, (sub, partner)) in batch.items.iter().zip(subs.into_iter().zip(partners)) {
            let reduced = self.combine_reduce(b, item.op, sub, partner);
            let reduced_i = b.bitcast(i32_, reduced);
            let var = self.new_variable(b, i32_);
            b.store(var, reduced_i);
            self.wave_reduce.vars[item.index] = Some(var);
        }
    }

    /// The reduction a lane read at the current site takes, if it is one.
    pub(crate) fn take_wave_reduce(&mut self, b: &mut Builder) -> Option<Id> {
        let index = *self.wave_reduce.reads.get(&self.site)?;
        let var = self.wave_reduce.vars.get(index).copied().flatten()?;
        Some(b.load(self.types.i32_, var))
    }
}
