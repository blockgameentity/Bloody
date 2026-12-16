//! `v_readlane_b32` of a lane in the other host subgroup, where no workgroup
//! barrier is uniform: a rendezvous of the console wave's two halves.
//!
//! How a wave64 runs on a 32-lane host (`wave.rs`, `mbcnt`, `lane_index`): one
//! *invocation* per console lane, the console lane being
//! `LocalInvocationIndex & 63`, and the console wave `LocalInvocationIndex >> 6`
//! is two adjacent host subgroups of one workgroup. Lane 63 is therefore not a
//! value in this subgroup's registers: it is a register of an invocation in the
//! *other* subgroup, which runs when its scheduler says. SPIR-V has no
//! operation across subgroups; shared memory is the only road.
//!
//! `lane_xchg.rs` covers the points where an `OpControlBarrier` is uniform.
//! `CS_DefragHeap_ComputeRelocations` reads lane 63 inside a look-back loop
//! whose back edge depends on the value read, so each console wave iterates its
//! own number of times and a *workgroup* barrier there is a hang. What is
//! needed is a barrier of the *console wave only*: the two subgroups that make
//! it up do execute the same dynamic sequence of readlanes (a console wave's
//! scalar control flow is wave-uniform, and the value read is the same in
//! both), so a two-party rendezvous is exact. It is built from atomics:
//!
//! * `xchg[LocalInvocationIndex]` holds each invocation's word;
//! * `count[wave base index]` counts arrivals, one per *subgroup* (its elected
//!   lane adds one), monotonically: instance `n` (the `n`th exchange the
//!   invocation has made, a private counter) is published at `4n+2` arrivals
//!   (both halves stored) and consumed at `4n+4` (both halves read, so the slot
//!   may be overwritten by instance `n+1`: no lane runs ahead of a slow reader);
//! * a waiter spins on an acquire load, **bounded** ([`SPIN_LIMIT`]): if the
//!   other half never comes (its lanes were all masked off, so it never runs
//!   the instruction) the spin ends and the stale word is read. That is a wrong
//!   value instead of a refusal, but never a lock-up: a loop with no exit is
//!   `Xid 109` on the card.
//!
//! The counters and the private instance counter start at zero at entry,
//! followed by one workgroup barrier (the entry block precedes every guard and
//! exit, so it is uniform). A lane masked off at the instruction does not store
//! its own word, so reading *its* lane gives the slot's older word, where the
//! console reads the register's old value as well.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::module::Id;

use super::{Emitter, wave};

const WORKGROUP: u32 = 2;
/// `AcquireRelease | WorkgroupMemory`.
const ACQ_REL: u32 = 0x108;
/// `Acquire | WorkgroupMemory`.
const ACQUIRE: u32 = 0x102;
/// Polls of the counter before one wait gives up.
pub(crate) const SPIN_LIMIT: u32 = 1 << 12;
/// Polls an invocation may spend in *all* its waits together. A wait whose
/// partner never comes leaves the arrival counter behind for good, so every
/// later wait times out too: inside a look-back loop of up to 65,535 trips a
/// per-wait bound alone was 2 x 2^20 x 65,535 polls (hours; `Xid 109`). Once
/// the budget is spent a wait does not wait and the stale word is read.
pub(crate) const TOTAL_SPIN_LIMIT: u32 = 1 << 18;

/// Arrivals that complete the publish and the read of exchange `n`.
pub(crate) const fn targets(n: u32) -> (u32, u32) {
    (4 * n + 2, 4 * n + 4)
}

/// Whether `inst` is an instruction whose answer depends on the *other* half of
/// the console wave: a lane read, the first active lane, a prefix count of a
/// mask, a count of a ballot. Used by the plan to declare the exchange.
pub(crate) fn is_collective_kind(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return match inst.name() {
            "s_bcnt1_i32_b64" => true,
            // The console wave's first active lane: the election before a once-per-wave
            // atomic (`Emitter::wave_first_set`).
            "s_ff1_i32_b64" => reads_exec(inst),
            _ => false,
        };
    };
    let vector = matches!(v.src[0], Operand::Vector { .. });
    match inst.name() {
        "v_readlane_b32" | "v_readfirstlane_b32" => vector,
        "v_mbcnt_lo_u32_b32" => {
            !matches!(v.src[0], Operand::Const(193) | Operand::Literal(0xffff_ffff))
        }
        _ => false,
    }
}

/// Whether a scalar instruction's first source is `EXEC`.
pub(crate) fn reads_exec(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Sop { src, .. } if matches!(src.first(), Some(Operand::Scalar { code: 126, .. })))
}

/// Whether `inst` is a `v_readlane_b32` of a vector register, constant lane or
/// not, that goes through the rendezvous (a spilled lane is a variable).
pub(crate) fn wants_rendezvous(e: &Emitter<'_>, inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if inst.name() != "v_readlane_b32" || !matches!(v.src[0], Operand::Vector { .. }) {
        return false;
    }
    let spilled = |lane| {
        matches!(v.src[0], Operand::Vector { reg, .. } if e.hi_lane_keys.contains(&(reg, lane)))
    };
    !wave::constant_lane(v.src[1]).is_some_and(spilled)
}

impl Emitter<'_> {
    /// Entry: the counters and the private instance counter start at zero, and
    /// every invocation waits for that.
    pub(crate) fn init_lane_rendezvous(&mut self, b: &mut Builder) {
        let (Some(count), true) = (self.lane_xchg.counters, self.lane_xchg.spin) else {
            return;
        };
        let Some(index_var) = self.index_var() else {
            self.lane_xchg.spin = false;
            return;
        };
        let u32_ = self.types.u32_;
        let phase = self.new_variable(b, u32_);
        let zero = b.constant_u32(0);
        b.store(phase, zero);
        self.lane_xchg.phase = Some(phase);
        let spent = self.new_variable(b, u32_);
        b.store(spent, zero);
        self.lane_xchg.spent = Some(spent);
        let ptr = b.pointer(StorageClass::Workgroup, u32_);
        let index = b.load(u32_, index_var);
        let mine = b.access_chain(ptr, count, &[index]);
        b.store(mine, zero);
        self.emit_workgroup_lds_barrier(b);
    }

    fn index_var(&self) -> Option<Id> {
        self.interface
            .builtin(BuiltIn::LocalInvocationIndex)
            .copied()
            .map(|r| r.variable.id)
    }
    /// Whether the exchange is declared and initialised for this program.
    pub(crate) fn can_exchange(&self) -> bool {
        if self.lane_xchg.exact {
            return self.lane_xchg.site_ok && self.split_wave();
        }
        self.lane_xchg.spin && self.lane_xchg.phase.is_some() && self.split_wave()
    }

    /// This invocation's `(index, first invocation of its console wave, half)`.
    fn wave_slots(&mut self, b: &mut Builder) -> Option<(Id, Id, Id)> {
        let u32_ = self.types.u32_;
        let index = b.load(u32_, self.index_var()?);
        let not63 = b.constant_u32(!63);
        let base = b.bitwise_and(u32_, index, not63);
        let five = b.constant_u32(5);
        let shifted = b.shift_right_logical(u32_, index, five);
        let one = b.constant_u32(1);
        let half = b.bitwise_and(u32_, shifted, one);
        Some((index, base, half))
    }

    /// Both words of invocation `from` of this console wave (an index in the
    /// workgroup), after every invocation of the wave has published its own
    /// `mine` (`[xchg, aux]`) and before any may publish again.
    pub(crate) fn wave_exchange(
        &mut self,
        b: &mut Builder,
        mine: [Id; 2],
        from: Id,
    ) -> Option<[Id; 2]> {
        if self.lane_xchg.exact {
            return self.wave_exchange_exact(b, mine, from);
        }
        let (Some(xchg), Some(aux), Some(count), Some(phase)) = (
            self.lane_xchg.var,
            self.lane_xchg.aux,
            self.lane_xchg.counters,
            self.lane_xchg.phase,
        ) else {
            return None;
        };
        let u32_ = self.types.u32_;
        let ptr = b.pointer(StorageClass::Workgroup, u32_);
        let (index, base, _) = self.wave_slots(b)?;
        for (array, word) in [(xchg, mine[0]), (aux, mine[1])] {
            let slot = b.access_chain(ptr, array, &[index]);
            b.store(slot, word);
        }
        // This wave's counter lives at its first invocation's slot.
        let counter = b.access_chain(ptr, count, &[base]);
        let n = b.load(u32_, phase);
        let (c4, c2) = (b.constant_u32(4), b.constant_u32(2));
        let four_n = b.imul(u32_, n, c4);
        let published = b.iadd(u32_, four_n, c2);
        let consumed = b.iadd(u32_, four_n, c4);
        self.rendezvous_wait(b, counter, published)?;
        let holds = [self.new_variable(b, u32_), self.new_variable(b, u32_)];
        for (array, hold) in [xchg, aux].into_iter().zip(holds) {
            let theirs = b.access_chain(ptr, array, &[from]);
            let got = b.load(u32_, theirs);
            b.store(hold, got);
        }
        self.rendezvous_wait(b, counter, consumed)?;
        let one = b.constant_u32(1);
        let next = b.iadd(u32_, n, one);
        b.store(phase, next);
        Some([b.load(u32_, holds[0]), b.load(u32_, holds[1])])
    }

    /// The word of lane `v.src[1]` of this invocation's console wave, through
    /// the rendezvous; `None` when this instruction is not one it covers.
    pub(crate) fn lane_rendezvous(&mut self, b: &mut Builder, inst: &Inst) -> Option<Id> {
        if !self.can_exchange() || !wants_rendezvous(self, inst) {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let word = self.bits_of(b, inst, v.src[0]);
        let word = b.bitcast(u32_, word);
        let (_, base, _) = self.wave_slots(b)?;
        let lane = match wave::constant_lane(v.src[1]) {
            Some(l) => b.constant_u32(l & 63),
            None => {
                let raw = self.bits_of(b, inst, v.src[1]);
                let raw = b.bitcast(u32_, raw);
                let c63 = b.constant_u32(63);
                b.bitwise_and(u32_, raw, c63)
            }
        };
        let from = b.iadd(u32_, base, lane);
        let [got, _] = self.wave_exchange(b, [word, word], from)?;
        Some(b.bitcast(i32_, got))
    }

    /// `own` (a subgroup's count) plus the other half's: the console wave's.
    pub(crate) fn wave_count_total(&mut self, b: &mut Builder, own: Id) -> Id {
        if !self.can_exchange() {
            self.split_hazard("lane-count", false);
            return own;
        }
        let u32_ = self.types.u32_;
        let Some((index, _, _)) = self.wave_slots(b) else {
            return own;
        };
        let c32 = b.constant_u32(32);
        let partner = b.bitwise_xor(u32_, index, c32);
        match self.wave_exchange(b, [own, own], partner) {
            Some([other, _]) => b.iadd(u32_, own, other),
            None => own,
        }
    }

    /// The other half's word of a mask, `None` where the halves cannot meet (a recorded hazard).
    pub(crate) fn wave_other_word(&mut self, b: &mut Builder, own: Id) -> Option<Id> {
        if !self.can_exchange() {
            self.split_hazard("lane-count", false);
            return None;
        }
        let u32_ = self.types.u32_;
        let (index, _, _) = self.wave_slots(b)?;
        let c32 = b.constant_u32(32);
        let partner = b.bitwise_xor(u32_, index, c32);
        self.wave_exchange(b, [own, own], partner).map(|[other, _]| other)
    }

    /// `s_ff1_i32_b64 s, exec` of the console wave: `own` is this half's first active lane as a
    /// console lane (`0..63`, -1 when the half has none). The answer is the lower half's when
    /// it has one, else the upper half's. Each half alone answered its own first lane, so the
    /// "first lane does the wave's atomic" idiom ran once per *half*:
    /// `DepthOfField:CS_TileClassificationNeighborhood3x3` added its wave-wide tile sum twice
    /// to the heat-haze dispatch record (`archdiff::tests_heat_haze`).
    pub(crate) fn wave_first_set(&mut self, b: &mut Builder, own: Id) -> Id {
        if !self.can_exchange() {
            self.split_hazard("lane-count", false);
            return own;
        }
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let Some((index, _, half)) = self.wave_slots(b) else {
            return own;
        };
        let c32 = b.constant_u32(32);
        let partner = b.bitwise_xor(u32_, index, c32);
        let word = b.bitcast(u32_, own);
        let Some([other, _]) = self.wave_exchange(b, [word, word], partner) else {
            return own;
        };
        let zero = b.constant_u32(0);
        let lower = b.iequal(bool_, half, zero);
        let lower_word = b.select(u32_, lower, word, other);
        let upper_word = b.select(u32_, lower, other, word);
        let none = b.constant_u32(u32::MAX);
        let lower_has = b.inotequal(bool_, lower_word, none);
        let picked = b.select(u32_, lower_has, lower_word, upper_word);
        b.bitcast(i32_, picked)
    }

    /// The count of the lower half's set bits when this invocation is in the
    /// upper half, else zero: what the upper half's prefix count starts from.
    pub(crate) fn lower_half_count(&mut self, b: &mut Builder, own: Id) -> Id {
        let u32_ = self.types.u32_;
        let zero = b.constant_u32(0);
        if !self.can_exchange() {
            return zero;
        }
        let Some((_, base, half)) = self.wave_slots(b) else {
            return zero;
        };
        let Some([lower, _]) = self.wave_exchange(b, [own, own], base) else {
            return zero;
        };
        let one = b.constant_u32(1);
        let upper = b.iequal(self.types.bool_, half, one);
        b.select(u32_, upper, lower, zero)
    }

    /// `v_readfirstlane_b32` of a console wave: the word of the first *active*
    /// lane, which is in the lower half when that half has any active lane and
    /// in the upper half otherwise. Each half summarises itself (whether it has
    /// an active lane, and the word of its first one) and the halves swap the
    /// summaries through the rendezvous. Every invocation runs this, active or
    /// not (`guard.rs` does not guard a collective instruction).
    pub(crate) fn wave_first_lane(&mut self, b: &mut Builder, value: Id) -> Option<Id> {
        if !self.can_exchange() {
            return None;
        }
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let active = match self.lane_xchg.active {
            Some(a) => a,
            None => b.constant_bool(true),
        };
        let group = b.constant_u32(super::dpp::SUBGROUP);
        let uvec4 = b.vector(u32_, 4);
        let ballot = b.group_ballot(uvec4, group, active);
        let low = b.composite_extract(u32_, ballot, 0);
        let count = b.group_ballot_bit_count(u32_, group, 0, ballot);
        let zero = b.constant_u32(0);
        let any = b.inotequal(bool_, count, zero);
        let first = self.glsl(b, u32_, super::trans::Glsl::FindILsb, &[low]);
        let first = b.select(u32_, any, first, zero);
        let word = b.group_shuffle(i32_, group, value, first);
        let word = b.bitcast(u32_, word);
        let one = b.constant_u32(1);
        let any_word = b.select(u32_, any, one, zero);
        let (index, _, half) = self.wave_slots(b)?;
        let c32 = b.constant_u32(32);
        let partner = b.bitwise_xor(u32_, index, c32);
        let [other_word, other_any] = self.wave_exchange(b, [word, any_word], partner)?;
        let lower = b.iequal(bool_, half, zero);
        let lower_any = b.select(u32_, lower, any_word, other_any);
        let lower_word = b.select(u32_, lower, word, other_word);
        let upper_word = b.select(u32_, lower, other_word, word);
        let lower_has = b.inotequal(bool_, lower_any, zero);
        let picked = b.select(u32_, lower_has, lower_word, upper_word);
        Some(b.bitcast(i32_, picked))
    }

    /// Whether `inst` runs unguarded on every invocation of its console wave
    /// because its answer needs the other half: a lane read, `v_readfirstlane`,
    /// the prefix count `v_mbcnt_lo` of a mask, and a `v_cmp` into an SGPR pair
    /// whose population count is tracked (`masks.rs`).
    pub(crate) fn is_collective(&self, inst: &Inst) -> bool {
        if !self.can_exchange() {
            return false;
        }
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        if is_collective_kind(inst) {
            return true;
        }
        inst.name().starts_with("v_cmp_")
            && matches!(v.dst, Some(Operand::Scalar { code, .. }) if self.keeps_mask_words(inst, code))
    }

    /// A collective instruction's vector result for the lanes that are active,
    /// and the destination's old word for the others. A compare's lane mask
    /// (`v_cmp_*` into VCC or an SGPR pair, `v_cmpx_*` into EXEC) is 0 for the
    /// others: the console writes the whole mask, inactive lanes' bits clear.
    pub(crate) fn collective_keep(
        &mut self,
        b: &mut Builder,
        name: &str,
        dst: victory_shader::ir::Reg,
        result: Id,
    ) -> Id {
        let Some(active) = self.lane_xchg.active.filter(|_| self.lane_xchg.collective) else {
            return result;
        };
        let other = match dst {
            victory_shader::ir::Reg::S(_) if !super::compare::is_compare(name) => return result,
            victory_shader::ir::Reg::S(_) => b.constant_i32(0),
            _ => self.load_reg_i32(b, dst),
        };
        b.select(self.types.i32_, active, result, other)
    }

    /// `pred` for the active lanes only (a collective compare ran in all).
    pub(crate) fn collective_pred(&mut self, b: &mut Builder, pred: Id) -> Id {
        match self.lane_xchg.active.filter(|_| self.lane_xchg.collective) {
            Some(active) => b.logical_and(self.types.bool_, pred, active),
            None => pred,
        }
    }

    /// This subgroup arrives once (its elected lane), then every active lane
    /// polls the wave's counter until it reaches `target` or [`SPIN_LIMIT`].
    fn rendezvous_wait(&mut self, b: &mut Builder, counter: Id, target: Id) -> Option<()> {
        let (u32_, bool_, i32_) = (self.types.u32_, self.types.bool_, self.types.i32_);
        let group = b.constant_u32(super::dpp::SUBGROUP);
        // Elected lane: the one whose lane id is the first active lane's.
        let me = self.lane_index(b).ok()?;
        let first = b.group_broadcast_first(i32_, group, me);
        let elected = b.iequal(bool_, me, first);
        let arrive = b.reserve_label().label;
        let joined = b.reserve_label().label;
        let (arrive_block, joined_block) = (b.at(arrive), b.at(joined));
        b.selection_merge(joined_block, 0);
        b.branch_conditional(elected, arrive_block, joined_block);
        b.label(arrive);
        self.block = arrive;
        let one = b.constant_u32(1);
        let (scope, acq_rel) = (b.constant_u32(WORKGROUP).0, b.constant_u32(ACQ_REL).0);
        b.atomic_iadd(u32_, counter, scope, acq_rel, one);
        b.branch(joined_block);
        b.label(joined);
        self.block = joined;
        // The bounded poll.
        let spins = self.new_variable(b, u32_);
        let zero = b.constant_u32(0);
        b.store(spins, zero);
        let header = b.reserve_label().label;
        let body = b.reserve_label().label;
        let cont = b.reserve_label().label;
        let exit = b.reserve_label().label;
        let (header_block, body_block, cont_block, exit_block) =
            (b.at(header), b.at(body), b.at(cont), b.at(exit));
        b.branch(header_block);
        b.label(header);
        self.block = header;
        let (scope, acquire) = (b.constant_u32(WORKGROUP).0, b.constant_u32(ACQUIRE).0);
        let seen = b.atomic_load(u32_, counter, scope, acquire);
        let arrived = b.uge(bool_, seen, target);
        let waited = b.load(u32_, spins);
        let limit = b.constant_u32(SPIN_LIMIT);
        let patient = b.ult(bool_, waited, limit);
        let patient = match self.lane_xchg.spent {
            Some(spent) => {
                let all = b.load(u32_, spent);
                let cap = b.constant_u32(TOTAL_SPIN_LIMIT);
                let frugal = b.ult(bool_, all, cap);
                b.logical_and(bool_, patient, frugal)
            }
            None => patient,
        };
        let pending = b.logical_not(bool_, arrived);
        let go = b.logical_and(bool_, pending, patient);
        b.loop_merge(exit_block, cont_block, 0);
        b.branch_conditional(go, body_block, exit_block);
        b.label(body);
        self.block = body;
        let again = b.load(u32_, spins);
        let step = b.constant_u32(1);
        let again = b.iadd(u32_, again, step);
        b.store(spins, again);
        if let Some(spent) = self.lane_xchg.spent {
            let all = b.load(u32_, spent);
            let all = b.iadd(u32_, all, step);
            b.store(spent, all);
        }
        b.branch(cont_block);
        b.label(cont);
        self.block = cont;
        b.branch(header_block);
        b.label(exit);
        self.block = exit;
        Some(())
    }
}
