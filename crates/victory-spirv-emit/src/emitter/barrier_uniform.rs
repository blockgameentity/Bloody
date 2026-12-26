//! Workgroup-uniform *vector* values for the barrier classification (`barrier_flow`).
//!
//! `barrier_flow` taints every vector write: a VGPR may hold a lane id. That is right for the thread id and
//! wrong for the console's habit of loading a loop count with a **uniform** address (`v_mov_b32 v0, s1;
//! buffer_load_format_d16_xyzw v[1:2], v0, s[8:11]`): every lane reads the same words, the loop around an
//! `s_barrier` runs the same number of trips in every invocation, and the program was still sent to the
//! per-lane state machine because the loop test `v_cmp_eq_u32 vcc, s56, v2` has a VGPR operand
//! (`compute_graph_ops:CS_FormulaOperation`, `2b1c348041e3c771`: 493 console instructions, 24,680 SPIR-V
//! instructions in two machine copies, 50x).
//!
//! `VICTORY_BARRIER_UNIFORM_VALU` (keyed, default on, `=0` = the old taint rule) lets a vector instruction
//! keep its inputs' taint instead of always adding its own:
//!
//! * a **lane-pure VALU** op (no DPP, not `v_mbcnt*`/`v_writelane*`/`v_permlane*`) whose operands are all
//!   untainted is untainted;
//! * a **buffer load** whose address, descriptor and offset are untainted is untainted, provided its
//!   descriptor is a dword of an `s_load` the program does not also store through (descriptors are keyed
//!   by their `s_load`: base value, offset, dword; a store or atomic through an unknown descriptor, or any
//!   flat/global store, rules every load out). Two descriptors of different table slots could still point at the same
//!   memory at run time; the console has the same hazard, a barrier loop whose trip count another wave
//!   rewrites hangs there too, and SMEM loads (`s_buffer_load`) are already taken as uniform;
//! * the **entry EXEC** is all ones when the workgroup is a whole number of console waves;
//! * a write to a VGPR also reads its old value (lanes outside EXEC keep it). That old value only matters
//!   when EXEC is not known to be all ones ([`Ctx::full`]: the entry EXEC and `s_mov` copies of it), so the
//!   first load into `v1`/`v2` (thread-id inputs) is not tainted by them.

use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::Fields;
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::native::{NativeProgram, StageIo};

use super::barrier_shared::saves_exec;

/// `VICTORY_BARRIER_UNIFORM_VALU` (keyed; `=0` restores the old classification).
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_BARRIER_UNIFORM_VALU").is_none_or(|v| v != "0")
}

/// What the taint pass needs beyond the taint vector.
pub(super) struct Ctx<'a> {
    /// Values known to be all ones in every invocation (the entry EXEC and copies of it).
    full: Vec<bool>,
    defs: HashMap<Value, &'a Inst>,
    /// Descriptors some store or atomic goes through.
    stores: HashSet<Key>,
    /// A store whose descriptor is unknown, or a flat/global store.
    stores_unknown: bool,
}

/// Where a descriptor dword came from: an `s_load`'s source values, its offset and the dword of its result.
type Key = (Vec<u32>, i32, usize);

impl<'a> Ctx<'a> {
    /// `saves`: the mask a `s_*_saveexec` keeps counts as a copy too (`barrier_shared`).
    pub(super) fn new(program: &NativeProgram, p: &'a Program, values: usize, saves: bool) -> Self {
        let copies = |inst: &Inst| is_mov(inst) || saves && saves_exec(inst);
        let wave = if p.wave64 { 64 } else { 32 };
        let whole_waves = matches!(&program.io, StageIo::Cs(cs)
            if cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() % wave == 0);
        let defs: HashMap<Value, &Inst> = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .flat_map(|i| i.writes.iter().map(move |w| (w.1, i)))
            .collect();
        let mut full = vec![false; values + 1];
        if whole_waves {
            for &(reg, v) in &p.inputs {
                if matches!(reg, Reg::S(s) if s == EXEC || s == EXEC + 1) {
                    full[v.0 as usize] = true;
                }
            }
        }
        // Copies and phis of an all-ones value, as a greatest fixpoint (a loop's phi is justified by itself).
        for blk in &p.blocks {
            for phi in &blk.phis {
                full[phi.value.0 as usize] = true;
            }
            for inst in &blk.insts {
                if copies(inst) {
                    for w in &inst.writes {
                        full[w.1.0 as usize] = true;
                    }
                }
            }
        }
        let mut moved = true;
        while moved {
            moved = false;
            for blk in &p.blocks {
                for phi in &blk.phis {
                    let v = phi.value.0 as usize;
                    if full[v] && !phi.args.iter().all(|a| full[a.0 as usize]) {
                        full[v] = false;
                        moved = true;
                    }
                }
                for inst in blk.insts.iter().filter(|i| copies(i)) {
                    for (i, w) in inst.writes.iter().enumerate() {
                        let ok = if is_mov(inst) {
                            let from = inst.reads.get(i).filter(|r| i < inst.src_reads && matches!(r.0, Reg::S(_)));
                            from.is_some_and(|r| full[r.1.0 as usize])
                        } else {
                            old_exec_full(inst, w.0, &full)
                        };
                        if full[w.1.0 as usize] && !ok {
                            full[w.1.0 as usize] = false;
                            moved = true;
                        }
                    }
                }
            }
        }
        let mut me = Self { full, defs, stores: HashSet::new(), stores_unknown: false };
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            let name = inst.name();
            let writes_memory = name.contains("_store") || name.contains("_atomic");
            match &inst.fields {
                Fields::Buffer { rsrc, .. } | Fields::Image { rsrc, .. } if writes_memory => {
                    match me.descriptor(inst, rsrc) {
                        Some(k) => {
                            me.stores.insert(k);
                        }
                        None => me.stores_unknown = true,
                    }
                }
                Fields::Flat { .. } if writes_memory => me.stores_unknown = true,
                _ => {}
            }
        }
        me
    }

    /// The key of `rsrc`'s first dword, when it was loaded by an `s_load`.
    fn descriptor(&self, inst: &Inst, rsrc: &victory_shader::gfx10::Operand) -> Option<Key> {
        let victory_shader::gfx10::Operand::Scalar { code, .. } = rsrc else { return None };
        let (_, v) = inst.reads.iter().find(|r| r.0 == Reg::S(*code))?;
        let def = self.defs.get(v)?;
        let Fields::Smem { offset, .. } = &def.fields else { return None };
        if !def.name().starts_with("s_load") && !def.name().starts_with("s_buffer_load") {
            return None;
        }
        let at = def.writes.iter().position(|w| w.1 == *v)?;
        let src = def.reads[..def.src_reads].iter().map(|r| r.1.0).collect();
        Some((src, *offset, at))
    }

    pub(super) fn def(&self, v: Value) -> Option<&'a Inst> {
        self.defs.get(&v).copied()
    }

    /// Whether the vector instruction `inst` runs in every lane: it leaves no old value anywhere.
    pub(super) fn every_lane(&self, inst: &Inst) -> bool {
        let tail = &inst.reads[inst.src_reads.min(inst.reads.len())..];
        let mut exec = tail.iter().filter(|r| matches!(r.0, Reg::S(_))).peekable();
        exec.peek().is_some() && exec.all(|r| self.is_full(r.1))
    }

    /// Whether `v` is known to be all ones in every invocation (the entry EXEC of a whole-wave workgroup).
    pub(super) fn is_full(&self, v: Value) -> bool {
        self.full.get(v.0 as usize).copied().unwrap_or(false)
    }

    /// Whether a vector instruction's results can differ between invocations of a workgroup, given
    /// the taint of its inputs. Anything this pass does not model is tainted.
    pub(super) fn vector_hot(&self, inst: &Inst, tainted: &[bool]) -> bool {
        let name = inst.name();
        match &inst.fields {
            Fields::Valu(v) => {
                if v.dpp.is_some()
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_writelane")
                    || name.starts_with("v_permlane")
                {
                    return true;
                }
            }
            Fields::Buffer { rsrc, lds, tfe, .. } if name.contains("_load_") => {
                if *lds || *tfe || self.stores_unknown {
                    return true;
                }
                match self.descriptor(inst, rsrc) {
                    Some(k) if !self.stores.contains(&k) => {}
                    _ => return true,
                }
            }
            _ => return true,
        }
        self.operands_hot(inst, tainted)
    }

    /// Whether an LDS or texel read [`Self::vector_hot`] knows nothing of gives every lane one word
    /// (`barrier_shared`). `lds`: the read is one where all lanes find the same bytes.
    pub(super) fn shared_word(&self, inst: &Inst, tainted: &[bool], lds: bool) -> bool {
        let same = match &inst.fields {
            Fields::Ds { .. } => lds,
            Fields::Image { rsrc, .. } => {
                super::barrier_shared::one_texel(inst)
                    && !self.stores_unknown
                    && self.descriptor(inst, rsrc).is_some_and(|k| !self.stores.contains(&k))
            }
            _ => false,
        };
        same && !self.operands_hot(inst, tainted)
    }

    /// Whether an operand, EXEC or a kept old value of a vector instruction may differ between lanes.
    fn operands_hot(&self, inst: &Inst, tainted: &[bool]) -> bool {
        let (src, tail) = inst.reads.split_at(inst.src_reads.min(inst.reads.len()));
        if src.iter().any(|r| tainted[r.1.0 as usize]) {
            return true;
        }
        // The implicit EXEC (all lanes of a workgroup agree) and, when it is not known to be all ones, the
        // old values the disabled lanes keep.
        let mut all_ones = true;
        for r in tail.iter().filter(|r| matches!(r.0, Reg::S(_))) {
            if tainted[r.1.0 as usize] {
                return true;
            }
            all_ones &= self.full[r.1.0 as usize];
        }
        !all_ones && tail.iter().any(|r| matches!(r.0, Reg::V(_)) && tainted[r.1.0 as usize])
    }
}

/// Whether half `reg` of the mask a `s_*_saveexec_b64` keeps is all ones: the EXEC read is, and `reg` is no part of
/// the new one.
fn old_exec_full(inst: &Inst, reg: Reg, full: &[bool]) -> bool {
    let is_exec = |r: Reg| matches!(r, Reg::S(s) if s == EXEC || s == EXEC + 1);
    matches!(reg, Reg::S(_)) && !is_exec(reg) && inst.reads.iter().filter(|r| is_exec(r.0)).all(|r| full[r.1.0 as usize])
}

/// `s_mov_b32` / `s_mov_b64`: a plain copy of a scalar register.
fn is_mov(inst: &Inst) -> bool {
    matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
}
