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
//! is left to `lane_exact`. `VICTORY_WAVE_REDUCE=0` turns the plan off.

use victory_shader::gfx10::{Dpp, Fields, Operand};
use victory_shader::ir::{Inst, Program};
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

/// Where the reductions start and are read, by `(block, instruction)`.
#[derive(Default, Debug)]
pub(crate) struct WaveReduce {
    /// The `v_cndmask_b32` that fills the identity: the op, the VGPR it
    /// writes and the reduction's index.
    pub(crate) starts: HashMap<(usize, usize), (ReduceOp, u8, usize)>,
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
        Some(Operand::Scalar { code, .. }) => Some(code),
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

/// The chain register a source operand names, with the permutation applied.
fn permuted(counts: &HashMap<u8, Counts>, op: Operand, dpp: Option<Dpp>, lanes: usize) -> Option<Counts> {
    let c = counts.get(&vgpr(op)?)?;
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

/// One `s_or_saveexec ..., -1` region starting at instruction `at` of `insts`.
fn region(insts: &[Inst], at: usize, lanes: usize) -> Option<(usize, ReduceOp, u8, Vec<usize>)> {
    let Fields::Sop { dst, src, .. } = &insts[at].fields else { return None };
    if src.first().copied() != Some(Operand::Const(193)) {
        return None;
    }
    let saved = sgpr(*dst)?;
    let mut counts: HashMap<u8, Counts> = HashMap::default();
    let mut start: Option<(usize, u32, u8)> = None;
    let mut op: Option<ReduceOp> = None;
    let mut reads = Vec::new();
    for (k, inst) in insts.iter().enumerate().skip(at + 1) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { .. } if name == "s_nop" || name.starts_with("s_waitcnt") => continue,
            Fields::Sop { dst, src, .. } if name.starts_with("s_mov_b") => {
                let restores = matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                    && sgpr(src.first().copied()) == Some(saved);
                if !restores {
                    return None;
                }
                let (s, _, reg) = start?;
                let op = op?;
                return (!reads.is_empty()).then_some((s, op, reg, reads));
            }
            Fields::Valu(v) => {
                let plain = v.neg == 0 && v.abs == 0 && v.sdwa.is_none() && !v.clamp && v.omod == 0;
                let dst = v.dst.and_then(vgpr);
                if name == "v_cndmask_b32" && start.is_none() && plain && v.dpp.is_none() {
                    let (Some(d), Some(&ident), Some(&value), Some(&cond)) =
                        (dst, v.src.first(), v.src.get(1), v.src.get(2))
                    else {
                        return None;
                    };
                    if sgpr(Some(cond)) != Some(saved) || vgpr(value).is_none() {
                        return None;
                    }
                    let ident = constant(ident)?;
                    let own = (0..lanes).map(|l| (0..lanes).map(|s| u8::from(s == l)).collect()).collect();
                    counts.insert(d, own);
                    start = Some((k, ident, d));
                    continue;
                }
                start?;
                if let Some(this) = ReduceOp::of(name) {
                    if !plain || op.is_some_and(|o| o != this) || v.src.len() != 2 {
                        return None;
                    }
                    op = Some(this);
                    let a = permuted(&counts, v.src[0], v.dpp, lanes)?;
                    let b = permuted(&counts, v.src[1], None, lanes)?;
                    let sum = a.iter().zip(&b).map(|(x, y)| add(x, y)).collect();
                    counts.insert(dst?, sum);
                } else if name == "v_permlanex16_b32" && lanes == 32 {
                    let src = counts.get(&vgpr(v.src[0])?)?.clone();
                    let (lo, hi) = (constant(*v.src.get(1)?)?, constant(*v.src.get(2)?)?);
                    let moved = (0..lanes)
                        .map(|l| {
                            let word = if l & 8 == 0 { lo } else { hi };
                            let nibble = (word >> ((l & 7) * 4)) as usize & 15;
                            src[((l ^ 16) & !15) | nibble].clone()
                        })
                        .collect();
                    counts.insert(dst?, moved);
                } else if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                    let lane = match name {
                        "v_readfirstlane_b32" => 0,
                        _ => constant(*v.src.get(1)?)? as usize,
                    };
                    let c = counts.get(&vgpr(v.src[0])?)?;
                    let o = op?;
                    let whole = c.get(lane)?.iter().all(|&n| if o.idempotent() { n >= 1 } else { n == 1 });
                    if !whole {
                        return None;
                    }
                    reads.push(k);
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
    /// Every exact reduction of `ir`; empty for a split wave or when turned off.
    pub(crate) fn plan(ir: &Program, split: bool) -> Self {
        let mut plan = Self::default();
        if split || std::env::var_os("VICTORY_WAVE_REDUCE").is_some_and(|v| v == "0") {
            return plan;
        }
        let lanes = if ir.wave64 { 64 } else { 32 };
        for (bi, block) in ir.blocks.iter().enumerate() {
            for at in 0..block.insts.len() {
                if !block.insts[at].name().starts_with("s_or_saveexec_b") {
                    continue;
                }
                let Some((start, op, reg, reads)) = region(&block.insts, at, lanes) else { continue };
                // The identity the `v_cndmask` fills must be the op's own.
                let Fields::Valu(v) = &block.insts[start].fields else { continue };
                if v.src.first().copied().and_then(constant) != Some(op.identity()) {
                    continue;
                }
                let index = plan.vars.len();
                plan.vars.push(None);
                plan.starts.insert((bi, start), (op, reg, index));
                plan.saves.push((bi, at));
                for r in reads {
                    plan.reads.insert((bi, r), index);
                }
            }
        }
        plan
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }
}

impl Emitter<'_> {
    /// After the `v_cndmask` of a reduction: the reduction of its result over
    /// the active invocations, kept for the lane reads.
    pub(crate) fn wave_reduce_start(&mut self, b: &mut Builder, site: (usize, usize)) {
        let Some(&(op, reg, index)) = self.wave_reduce.starts.get(&site) else { return };
        self.close_guard(b);
        let (i32_, u32_) = (self.types.i32_, self.types.u32_);
        let value = self.load_reg_i32(b, victory_shader::ir::Reg::V(reg));
        let value = b.bitcast(u32_, value);
        let group = b.constant_u32(3);
        // Reduce covers the physical subgroup. Feed the identity from
        // the other wave32 so its lights cannot widen this tile's range.
        let reduced = if self.packed_wave32() && let Ok(id) = self.lane_index(b) {
            let lane = b.bitcast(u32_, id);
            let half = b.constant_u32(32);
            let lower = b.ult(self.types.bool_, lane, half);
            let identity = b.constant_u32(op.identity());
            let lo = b.select(u32_, lower, value, identity);
            let hi = b.select(u32_, lower, identity, value);
            let lo = b.group_reduce(u32_, op.spirv(), group, lo);
            let hi = b.group_reduce(u32_, op.spirv(), group, hi);
            b.select(u32_, lower, lo, hi)
        } else {
            b.group_reduce(u32_, op.spirv(), group, value)
        };
        let reduced = b.bitcast(i32_, reduced);
        let var = self.new_variable(b, i32_);
        b.store(var, reduced);
        self.wave_reduce.vars[index] = Some(var);
    }

    /// The reduction a lane read at the current site takes, if it is one.
    pub(crate) fn take_wave_reduce(&mut self, b: &mut Builder) -> Option<Id> {
        let index = *self.wave_reduce.reads.get(&self.site)?;
        let var = self.wave_reduce.vars.get(index).copied().flatten()?;
        Some(b.load(self.types.i32_, var))
    }
}
