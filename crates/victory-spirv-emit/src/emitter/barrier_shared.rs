//! What every lane of a workgroup knows alike although a VGPR holds it: for `barrier_flow::classify` with control
//! dependence closed (`VICTORY_BARRIER_CLOSED=1`). Without it nine programs of the archive whose barriers all lanes do
//! reach went to the per-lane state machine (`w362`: `2b1c3480` 0.04 -> 1.0 ms a bind). No code is emitted for it.
//!
//! * **An LDS word read back behind a barrier** ([`Shared::word_of_all`]): `ds_or_b32; s_barrier; ds_read_b32` at one
//!   address, how `CS_BatchCullPreSkinnedMeshlets*` ask "did any lane see it". No lane writes the word between the
//!   barrier and the read, nor between the read and the next barrier, so all read the same bytes. A write in between
//!   is let through where its address cannot be the word's ([`apart`]: `lds[12 * lane + 4..16]` against `lds[0]`).
//! * **A texel at one coordinate** through a descriptor the program does not store through ([`one_texel`]), as
//!   `barrier_uniform` has it for a buffer load.
//! * **The mask a `s_*_saveexec` keeps** is the EXEC before it, whatever its operand is ([`kept_mask`]).
//! * **A scalar load in a group of several console waves** ([`Shared::waves_load_alike`]). `scalar_alias` fears a store
//!   between the loads of the two halves. Each console wave makes the load itself too, at the same address and in no
//!   order with the other waves' stores: were the word to change there, the title's own `s_barrier` would hang on the
//!   console. Only a wave that reads back its own store is ordered there and not here, and a scalar load sees a vector
//!   store only behind a cache invalidation: a program with one keeps the suspicion, and so does a group of one wave.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::native::{NativeProgram, StageIo};

use super::barrier_uniform::Ctx;
use super::lds_barrier::{LdsAccess, lds_access};

pub(super) struct Shared {
    preds: Vec<Vec<usize>>,
    /// The thread ids v0, v1 and v2 hold at the start, and the most each can be.
    ids: Vec<(Value, u32)>,
    waves_load_alike: bool,
}

fn writes_lds(inst: &Inst) -> bool {
    lds_access(inst).is_some_and(|a| a != LdsAccess::Read)
}

impl Shared {
    pub(super) fn of(program: &NativeProgram, p: &Program) -> Self {
        let invalidates = |i: &Inst| matches!(i.name(), "s_dcache_inv" | "s_gl1_inv");
        let waves_load_alike = super::lane_exact::several_waves(program)
            && !p.blocks.iter().flat_map(|b| &b.insts).any(invalidates);
        let threads = if let StageIo::Cs(cs) = &program.io { cs.threads } else { [0; 3] };
        let id = |&(reg, v): &(Reg, Value)| match reg {
            Reg::V(n @ 0..3) if threads[usize::from(n)] > 0 => Some((v, threads[usize::from(n)] - 1)),
            _ => None,
        };
        Self {
            preds: p.blocks.iter().map(|b| b.preds.clone()).collect(),
            ids: p.inputs.iter().filter_map(id).collect(),
            waves_load_alike,
        }
    }

    /// Whether all lanes that make the `ds_read*` at `k` of block `b` at one address get one word. The caller knows
    /// that the block is reached by the whole workgroup.
    pub(super) fn word_of_all(&self, u: &Ctx<'_>, p: &Program, succ: &[Vec<usize>], b: usize, k: usize) -> bool {
        let read = &p.blocks[b].insts[k];
        if lds_access(read) != Some(LdsAccess::Read) {
            return false;
        }
        let end = self.read_end(u, read);
        let clear = |i: &Inst| end.is_some_and(|end| self.apart(u, i, end));
        // The start of the program is no barrier: what an earlier group left there is not asked about.
        quiet(p, &self.preds, b, p.blocks[b].insts[..k].iter().rev(), true, &clear)
            && quiet(p, succ, b, p.blocks[b].insts[k + 1..].iter(), false, &clear)
    }

    /// The end of the dwords a single-address `ds_read` at a constant address reads.
    fn read_end(&self, u: &Ctx<'_>, read: &Inst) -> Option<u32> {
        let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0, offset1, gds: false, .. } = &read.fields else {
            return None;
        };
        if read.name() != "ds_read_b32" {
            return None;
        }
        let at = u.def(read.read(Reg::V(*reg))?)?;
        let Fields::Valu(v) = &at.fields else { return None };
        let at = (at.name() == "v_mov_b32" && u.every_lane(at)).then(|| constant(v.src[0]))??;
        at.checked_add(u32::from(u16::from_le_bytes([*offset0, *offset1])))?.checked_add(4)?.checked_next_multiple_of(4)
    }

    /// Whether the dwords the plain write `inst` stores to all lie at `end` or above.
    fn apart(&self, u: &Ctx<'_>, inst: &Inst, end: u32) -> bool {
        let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0, offset1, gds: false, .. } = &inst.fields else {
            return false;
        };
        let (low, high) = match inst.name() {
            "ds_write_b32" => {
                let at = u32::from(u16::from_le_bytes([*offset0, *offset1]));
                (at, at)
            }
            "ds_write2_b32" => (4 * u32::from(*offset0.min(offset1)), 4 * u32::from(*offset0.max(offset1))),
            _ => return false,
        };
        // Without a wrap the address register only adds to the offset.
        let most = inst.read(Reg::V(*reg)).and_then(|v| self.most(u, v, 8));
        low & !3 >= end && most.is_some_and(|m| m.checked_add(high).is_some())
    }

    /// The most the unsigned word `v` can be in a lane, where a chain of moves, shifts and sums from the thread id
    /// says so.
    fn most(&self, u: &Ctx<'_>, v: Value, depth: u32) -> Option<u32> {
        if let Some((_, most)) = self.ids.iter().find(|id| id.0 == v) {
            return Some(*most);
        }
        let inst = u.def(v).filter(|i| u.every_lane(i))?;
        let Fields::Valu(valu) = &inst.fields else { return None };
        if depth == 0 || valu.dpp.is_some() || valu.sdwa.is_some() || valu.clamp {
            return None;
        }
        let of = |k: usize| match valu.src[k] {
            Operand::Vector { reg, .. } => self.most(u, inst.read(Reg::V(reg))?, depth - 1),
            other => constant(other),
        };
        let shifted = |v: u32, by: u32| v.checked_mul(1u32.checked_shl(by)?);
        match inst.name() {
            "v_mov_b32" => of(0),
            "v_lshlrev_b32" => shifted(of(1)?, constant(valu.src[0])?),
            "v_lshl_add_u32" => shifted(of(0)?, constant(valu.src[1])?)?.checked_add(of(2)?),
            "v_add_nc_u32" => of(0)?.checked_add(of(1)?),
            "v_mul_u32_u24" => of(0)?.checked_mul(of(1)?),
            _ => None,
        }
    }

    pub(super) fn waves_load_alike(&self) -> bool {
        self.waves_load_alike
    }
}

/// The word of an integer constant operand.
fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(code @ 128..=192) => Some(u32::from(code) - 128),
        Operand::Literal(word) => Some(word),
        _ => None,
    }
}

/// Whether every way along `next` from a point in block `b`, whose instructions that way are `rest`, meets an
/// `s_barrier` before an LDS write that is not `clear`. `backwards`: the program's start counts as such a write.
fn quiet<'a>(
    p: &'a Program,
    next: &[Vec<usize>],
    b: usize,
    rest: impl Iterator<Item = &'a Inst>,
    backwards: bool,
    clear: &impl Fn(&Inst) -> bool,
) -> bool {
    let stops = |i: &&Inst| i.name() == "s_barrier" || writes_lds(i) && !clear(i);
    let is_barrier = |i: &Inst| i.name() == "s_barrier";
    let mut rest = rest;
    match rest.find(stops) {
        Some(i) => return is_barrier(i),
        None if backwards && b == 0 => return false,
        None => {}
    }
    let mut seen = vec![false; p.blocks.len()];
    let mut work = next[b].clone();
    while let Some(x) = work.pop() {
        if std::mem::replace(&mut seen[x], true) {
            continue;
        }
        let mut insts = p.blocks[x].insts.iter();
        match if backwards { insts.rfind(stops) } else { insts.find(stops) }.map(is_barrier) {
            Some(true) => {}
            Some(false) => return false,
            None if backwards && x == 0 => return false,
            None => work.extend(&next[x]),
        }
    }
    true
}

/// Whether `inst` reads texels its coordinate and descriptors alone name: no level taken from the neighbours.
pub(super) fn one_texel(inst: &Inst) -> bool {
    let name = inst.name();
    let level = || name.split('_').any(|part| matches!(part, "l" | "lz"));
    matches!(inst.fields, Fields::Image { tfe: false, lwe: false, .. })
        && (name == "image_load"
            || name == "image_load_mip"
            || (name.starts_with("image_sample") || name.starts_with("image_gather4")) && level())
}

/// For the old mask `s_*_saveexec_b64` writes to `reg`: whether the EXEC it copies is tainted. `None`: any other
/// instruction or register.
pub(super) fn kept_mask(inst: &Inst, reg: Reg, tainted: &[bool]) -> Option<bool> {
    let is_exec = |r: Reg| matches!(r, Reg::S(s) if s == EXEC || s == EXEC + 1);
    if !saves_exec(inst) || is_exec(reg) || !matches!(reg, Reg::S(_)) {
        return None;
    }
    // EXEC as an operand of the new mask counts too: the safe side.
    Some(inst.reads.iter().any(|r| is_exec(r.0) && tainted[r.1.0 as usize]))
}

/// `s_and_saveexec_b64` and its kind (not `_wrexec_`, whose destination is the new mask).
pub(super) fn saves_exec(inst: &Inst) -> bool {
    inst.name().starts_with("s_") && inst.name().contains("_saveexec_")
}
