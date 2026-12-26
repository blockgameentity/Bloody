//! Per-instruction lane guards: the EXEC narrowing a block does without a
//! branch.
//!
//! The console narrows EXEC inside a block all the time -- `v_cmpx` then the
//! `pow` half of an sRGB encode, `s_andn2_b64 exec` then the linear half,
//! `s_mov_b64 exec` back -- and structurisation gives every vector
//! instruction the condition, beyond reaching its block, under which a lane
//! runs it ([`Structured::guards`]). Without these guards both halves wrote
//! every lane, and the second write always won.
//!
//! Three shapes, by what the instruction does:
//!
//! * most instructions run inside `if (guard) { ... }`; a run of neighbours
//!   with the same guard shares one selection, and a register a skipped lane
//!   does not write keeps its old value because it is a function variable;
//! * an image instruction runs in every lane and its results are selected
//!   back, since an implicit-LOD sample inside divergent control flow has no
//!   defined derivatives in Vulkan, and an image read is bounds-checked
//!   anyway;
//! * a pixel export with the valid-mask bit kills the lanes outside the
//!   guard, which is what the console does to a pixel whose EXEC bit is
//!   clear at its `exp ... vm`.
//!
//! A guard's atoms are read from their own variables
//! ([`Emitter::capture_atoms`]), not from the registers that held them:
//! `v_cmpx` writes EXEC and the next `s_andn2_b64 exec` overwrites it, so a
//! condition that names the compare must see the compare's value.
//!
//! [`Structured::guards`]: victory_shader::structure::Structured

use victory_spirv::det::{HashMap, HashSet};

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::structure::{Atom, Bool, Structured};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::module::Stage;

/// The guard state of one translation.
#[derive(Default)]
pub(crate) struct Guards {
    /// The values some diagram tests: each gets a `bool` variable written
    /// where the value is made.
    atoms: HashSet<Value>,
    /// The variable of each atom value made so far.
    vars: HashMap<Value, Id>,
    /// The selection open now: its guard and its merge label.
    open: Option<(Bool, Id)>,
    /// Guards with no lane value, run unguarded as before (counted, so a
    /// shader that needs one is visible).
    pub(crate) unevaluated: usize,
    /// While a cross-lane instruction runs in every lane ([`cross_lane`]): its guard, so a
    /// DPP read of a lane outside it gives 0 as the console does without `fi`.
    pub(crate) cross_condition: Option<Id>,
    /// The block of an instruction being emitted with no guard at all: every lane that reached the block runs it.
    pub(crate) every_lane: Option<usize>,
}

/// A VALU instruction that reads other lanes' registers (DPP, `v_permlane16/x16`) and writes
/// only vector registers. Under a guard it runs in every lane and keeps its result where the
/// guard holds: inside an `if (guard)` the lanes it reads are not in the subgroup operation
/// (undefined in SPIR-V; the console reads them, `fi:1`). The second half of a wave64 scan,
/// `s_mov_b32 exec_lo/exec_hi, 0xffff0000` then `v_permlanex16_b32 v4, v3, -1, -1 fi:1`, reads
/// lane 15 and 47 from lanes 16-31 and 48-63 (`DepthOfField:CS_TileClassificationNeighborhood3x3`).
pub(crate) fn cross_lane(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    (v.dpp.is_some() || inst.name().starts_with("v_permlane"))
        && !inst.writes.is_empty()
        && inst.writes.iter().all(|(r, _)| matches!(r, Reg::V(_)))
}

/// A `v_cmp_*` / `v_cmpx_*` that writes a scalar lane mask (VCC, an SGPR pair or EXEC).
/// `VICTORY_CMP_MASK_ZERO=0` keeps the old guarded form (inactive lanes keep the old bit).
pub(crate) fn mask_compare(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Valu(_))
        && super::compare::is_compare(inst.name())
        && inst.writes.iter().any(|(r, _)| matches!(r, Reg::S(_)))
        && std::env::var("VICTORY_CMP_MASK_ZERO").map_or(true, |v| v != "0")
}

/// `v_writelane_b32`: "Write value into one lane [...] Ignores exec mask." (RDNA2 ISA, VOP3 opcode 865). Under an
/// `if (guard)` a lane outside EXEC did not store the SGPR it spills, which each lane keeps for itself: `ptfx_CS_FarScatter*`
/// spill the EXEC to come back to where every lane is off, came back to 0 and lost the group's stores.
/// `VICTORY_WRITELANE_NO_EXEC=0` keeps the guarded form.
pub(crate) fn ignores_exec(inst: &Inst) -> bool {
    inst.name() == "v_writelane_b32" && super::switch::default_on("VICTORY_WRITELANE_NO_EXEC")
}

/// The lane-mask register of a VOP3b carry-out (`v_add_co_u32`, `v_sub_co_u32`,
/// `v_subrev_co_u32`, the `_co_ci_u32` forms, `v_mad_u64_u32` / `v_mad_i64_i32`), the one
/// register its per-lane bit goes to (`valu_more.rs::store_carry`). The console writes that mask
/// whole, 0 in the lanes EXEC leaves out, as it does a compare's ([`mask_compare`]).
/// `VICTORY_CARRY_MASK_ZERO=0` keeps the old guarded form (inactive lanes keep the old bit).
pub(crate) fn mask_carry(inst: &Inst) -> Option<Reg> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let reg = super::operands::register_of(v.carry?);
    (matches!(reg, Reg::S(_))
        && !super::compare::is_compare(inst.name())
        && std::env::var("VICTORY_CARRY_MASK_ZERO").map_or(true, |v| v != "0"))
    .then_some(reg)
}

impl Guards {
    pub(crate) fn new(st: &Structured) -> Self {
        let atoms = st
            .bools
            .atoms()
            .iter()
            .filter_map(|atom| match *atom {
                Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Opaque(v) => Some(v),
                Atom::Quad(_) | Atom::QuadLive(_) | Atom::Constant(_) | Atom::WaveNone(_) => None,
            })
            .collect();
        Guards {
            atoms,
            ..Guards::default()
        }
    }
}

/// What a guarded instruction needs.
enum Shape {
    Branch,
    Select,
    Kill,
}

impl<'a> Emitter<'a> {
    /// The variable holding an atom value's lane bit, once its maker ran.
    pub(crate) fn atom_var(&self, value: Value) -> Option<Id> {
        self.guards.vars.get(&value).copied()
    }

    /// Copies the lane bit of every atom value `writes` made into its own
    /// variable, so a later guard reads the value and not whatever its
    /// register holds by then.
    pub(crate) fn capture_atoms(&mut self, b: &mut Builder, writes: &[(Reg, Value)]) {
        for &(_, value) in writes {
            if !self.guards.atoms.contains(&value) {
                continue;
            }
            let Some(bit) = self.load_bit(b, value) else {
                continue;
            };
            let var = match self.guards.vars.get(&value) {
                Some(&var) => var,
                None => {
                    let var = self.new_variable(b, self.types.bool_);
                    self.guards.vars.insert(value, var);
                    var
                }
            };
            b.store(var, bit);
        }
    }

    /// Runs one instruction of block `i` under its guard.
    pub(crate) fn guarded(&mut self, b: &mut Builder, i: usize, at: usize, inst: &Inst) {
        self.lane_xchg.site_ok = self.exact_site(i);
        // A barrier is **never** per-lane, whatever guard the lane analysis
        // put on it.
        //
        // `OpControlBarrier` executes in uniform control flow or it hangs the
        // wave: every lane of the workgroup must reach the same barrier. A
        // guard opens an `if (lane in EXEC) { ... }`, so a barrier inside one
        // is reached by some invocations and not others -- on the console a
        // wave-wide barrier under a divergence is a documented no-op for the
        // lanes outside it, on the card it is a wait nothing will release.
        // That is the shape of `Xid 109 CTX SWITCH TIMEOUT`, and it is why a
        // barrier is closed out of any guard it inherits: what follows the
        // barrier is deliberately in every lane's control flow, which is what
        // an LDS handshake means.
        if inst.name() == "s_barrier" {
            self.close_guard(b);
            self.instruction(b, inst);
            self.lds_barrier_after_inst(i, inst);
            return;
        }
        let guard = self
            .st
            .guards
            .get(i)
            .and_then(|g| g.get(at))
            .copied()
            .flatten();
        let guard = guard.filter(|_| !ignores_exec(inst));
        // A collective instruction (a lane read, the first active lane, a
        // mask's prefix count) needs *every* invocation of its console wave,
        // masked off or not: the owner of a lane the program reads publishes
        // its register whether or not EXEC has it, and a half with no active
        // lane still takes part. It runs unguarded, and keeps its lane's old
        // vector result where the guard says the lane is off
        // (`lane_rendezvous.rs`).
        //
        // A compare into a scalar lane mask runs the same way: the console writes
        // its *whole* mask, 0 in the lanes EXEC leaves out. Under an `if (guard)`
        // a skipped lane kept the register's old bit, so the VCC of an earlier
        // compare survived into `s_and_saveexec_b64 s[2:3], vcc` and switched
        // lanes on that the console has off (3ae8718a13806677: an out-of-bounds
        // lane joined the wave sum with an unwritten VGPR and won the election).
        if guard.is_some()
            && (self.is_collective(inst) || self.uniform_sgpr_write(inst) || mask_compare(inst))
        {
            self.close_guard(b);
            self.lds_barrier_before_inst(b, i, inst);
            self.lane_xchg.active = guard.and_then(|g| self.lane_bit(b, g));
            self.lane_xchg.collective = true;
            self.instruction(b, inst);
            self.lane_xchg.collective = false;
            self.lane_xchg.active = None;
            self.lds_barrier_after_inst(i, inst);
            return;
        }
        // A carry-out into a lane mask: the lanes outside the guard write 0 to it, in an `else`
        // (no lane outside runs the arithmetic or reads a register it never wrote).
        if let (Some(g), Some(mask)) = (guard, mask_carry(inst)) {
            self.close_guard(b);
            self.lds_barrier_before_inst(b, i, inst);
            match self.lane_bit(b, g) {
                Some(condition) => self.carry_else_zero(b, inst, condition, mask),
                None => {
                    self.guards.unevaluated += 1;
                    self.instruction(b, inst);
                }
            }
            self.lds_barrier_after_inst(i, inst);
            return;
        }
        let Some(guard) = guard else {
            self.close_guard(b);
            self.lds_barrier_before_inst(b, i, inst);
            self.lane_xchg_before_inst(b, i, inst);
            self.lane_xchg.collective = self.is_collective(inst);
            self.guards.every_lane = Some(i);
            self.instruction(b, inst);
            self.guards.every_lane = None;
            self.lane_xchg.collective = false;
            self.lds_barrier_after_inst(i, inst);
            return;
        };
        let shape = match &inst.fields {
            Fields::Exp { vm: true, .. } if self.stage() == Stage::Pixel => Shape::Kill,
            Fields::Image { .. } if !super::body::has_store(inst) => Shape::Select,
            _ if cross_lane(inst) => Shape::Select,
            // A lane-free chain runs in every lane, its word kept in a shadow (`lane_free.rs`).
            Fields::Valu(_) | Fields::Buffer { .. } if inst.lane_free => Shape::Select,
            _ => Shape::Branch,
        };
        // Not when an LDS barrier is due here: it goes between two selections, never inside one.
        if matches!(shape, Shape::Branch)
            && self.guards.open.is_some_and(|(g, _)| g == guard)
            && !self.lds_barrier_splits_guard(i, inst)
        {
            self.instruction(b, inst);
            self.lds_barrier_after_inst(i, inst);
            return;
        }
        self.close_guard(b);
        self.lds_barrier_before_inst(b, i, inst);
        let Some(condition) = self.lane_bit(b, guard) else {
            self.guards.unevaluated += 1;
            self.instruction(b, inst);
            self.lds_barrier_after_inst(i, inst);
            return;
        };
        match shape {
            Shape::Branch => {
                self.open_guard(b, guard, condition);
                self.instruction(b, inst);
                self.lds_barrier_after_inst(i, inst);
            }
            Shape::Select => {
                let cross = cross_lane(inst);
                self.guards.cross_condition = cross.then_some(condition);
                self.select_writes(b, inst, condition);
                self.guards.cross_condition = None;
                self.lds_barrier_after_inst(i, inst);
            }
            Shape::Kill => {
                // `if (!guard) kill;`, then the export for the lanes left.
                self.flush_and_clear_ssa(b);
                let alive = b.reserve_label().label;
                let dead = b.reserve_label().label;
                let (alive_at, dead_at) = (b.at(alive), b.at(dead));
                b.selection_merge(alive_at, 0);
                b.branch_conditional(condition, alive_at, dead_at);
                b.label(dead);
                b.kill();
                b.label(alive);
                self.block = alive;
                self.instruction(b, inst);
            }
        }
    }

    /// Ends the open selection, if any: the code after it runs in every lane
    /// that reached the block.
    pub(crate) fn close_guard(&mut self, b: &mut Builder) {
        let Some((_, merge)) = self.guards.open.take() else {
            return;
        };
        self.flush_and_clear_ssa(b);
        let at = b.at(merge);
        b.branch(at);
        b.label(merge);
        self.block = merge;
        self.lds_barrier_on_guard_close();
    }

    fn open_guard(&mut self, b: &mut Builder, guard: Bool, condition: Id) {
        self.flush_and_clear_ssa(b);
        let then = b.reserve_label().label;
        let merge = b.reserve_label().label;
        let (then_at, merge_at) = (b.at(then), b.at(merge));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(condition, then_at, merge_at);
        b.label(then);
        self.block = then;
        self.guards.open = Some((guard, merge));
    }

    /// `if (condition) { inst } else { mask = 0 }`: [`mask_carry`]'s whole-mask write.
    fn carry_else_zero(&mut self, b: &mut Builder, inst: &Inst, condition: Id, mask: Reg) {
        self.flush_and_clear_ssa(b);
        let (then, other, merge) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (then_at, other_at, merge_at) = (b.at(then), b.at(other), b.at(merge));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(condition, then_at, other_at);
        b.label(then);
        self.block = then;
        self.hold_mask_words(true);
        self.instruction(b, inst);
        self.hold_mask_words(false);
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);
        b.label(other);
        self.block = other;
        let off = b.constant_bool(false);
        self.store_bit(b, mask, off);
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);
        b.label(merge);
        self.block = merge;
        self.mask_words_after(b, inst);
    }

    /// Runs `inst` in every lane and keeps its vector results only where
    /// `condition` holds.
    fn select_writes(&mut self, b: &mut Builder, inst: &Inst, condition: Id) {
        let i32_ = self.types.i32_;
        let olds: Vec<(Reg, Id)> = inst
            .writes
            .iter()
            .filter(|(reg, _)| matches!(reg, Reg::V(_)))
            .map(|&(reg, _)| (reg, self.load_reg_i32(b, reg)))
            .collect();
        self.instruction(b, inst);
        for (reg, old) in olds {
            let new = self.load_reg_i32(b, reg);
            let kept = b.select(i32_, condition, new, old);
            self.store_i32(b, reg, kept);
        }
    }
}
