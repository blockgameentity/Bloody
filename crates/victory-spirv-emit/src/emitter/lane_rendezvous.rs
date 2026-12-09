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
/// Polls of the counter before a waiter gives up (about a millisecond).
pub(crate) const SPIN_LIMIT: u32 = 1 << 20;

/// Arrivals that complete the publish and the read of exchange `n`.
pub(crate) const fn targets(n: u32) -> (u32, u32) {
    (4 * n + 2, 4 * n + 4)
}

/// Whether `inst` is a `v_readlane_b32` of a constant lane past the host wave
/// that the old translation refused (lanes `host` and `host + 4` have their own
/// documented answers and stay as they are; a spilled lane is a variable).
pub(crate) fn wants_rendezvous(e: &Emitter<'_>, inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    if inst.name() != "v_readlane_b32" || !matches!(v.src[0], Operand::Vector { .. }) {
        return false;
    }
    let Some(lane) = wave::constant_lane(v.src[1]) else {
        return false;
    };
    if lane < e.host_lanes || lane == e.host_lanes || lane == e.host_lanes + 4 {
        return false;
    }
    !matches!(v.src[0], Operand::Vector { reg, .. } if e.hi_lane_keys.contains(&(reg, lane)))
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

    /// The word of lane `v.src[1]` of this invocation's console wave, through
    /// the rendezvous; `None` when this instruction is not one it covers.
    pub(crate) fn lane_rendezvous(&mut self, b: &mut Builder, inst: &Inst) -> Option<Id> {
        let (Some(xchg), Some(count), Some(phase), true) = (
            self.lane_xchg.var,
            self.lane_xchg.counters,
            self.lane_xchg.phase,
            self.lane_xchg.spin,
        ) else {
            return None;
        };
        if !wants_rendezvous(self, inst) {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let lane = wave::constant_lane(v.src[1])? & 63;
        let index_var = self.index_var()?;
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let ptr = b.pointer(StorageClass::Workgroup, u32_);
        let word = self.bits_of(b, inst, v.src[0]);
        let word = b.bitcast(u32_, word);
        let index = b.load(u32_, index_var);
        let mine = b.access_chain(ptr, xchg, &[index]);
        b.store(mine, word);
        // This wave's counter lives at its first invocation's slot.
        let not63 = b.constant_u32(!63);
        let base = b.bitwise_and(u32_, index, not63);
        let counter = b.access_chain(ptr, count, &[base]);
        let n = b.load(u32_, phase);
        let (c4, c2) = (b.constant_u32(4), b.constant_u32(2));
        let four_n = b.imul(u32_, n, c4);
        let published = b.iadd(u32_, four_n, c2);
        let consumed = b.iadd(u32_, four_n, c4);
        self.rendezvous_wait(b, counter, published)?;
        let lane_c = b.constant_u32(lane);
        let from = b.iadd(u32_, base, lane_c);
        let theirs = b.access_chain(ptr, xchg, &[from]);
        let got = b.load(u32_, theirs);
        let got = b.bitcast(i32_, got);
        let hold = self.new_variable(b, i32_);
        b.store(hold, got);
        self.rendezvous_wait(b, counter, consumed)?;
        let one = b.constant_u32(1);
        let next = b.iadd(u32_, n, one);
        b.store(phase, next);
        Some(b.load(i32_, hold))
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
        b.branch(cont_block);
        b.label(cont);
        self.block = cont;
        b.branch(header_block);
        b.label(exit);
        self.block = exit;
        Some(())
    }
}
