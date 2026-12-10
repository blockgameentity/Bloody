//! `VICTORY_MESH_PROBE=naninit`, the readfirstlane half: does a host
//! subgroup's `v_readfirstlane_b32` agree with the workgroup's lane 0?
//!
//! A console wave64 is two host subgroups here, and `OpGroupNonUniform-
//! BroadcastFirst` takes the first active lane of the *host* subgroup: lanes
//! 32 and 96 answer for subgroups 1 and 3 where the console would answer from
//! lanes 0 and 64. For the first [`SITES`] vector readfirstlanes of a mesh
//! program (by IR position) each invocation keeps its last result, whether it
//! ran the site, and whether its own operand ever differed from the broadcast
//! (the operand varies within the subgroup). At the alloc point, which every
//! invocation reaches in uniform flow behind a workgroup barrier, lane 0
//! publishes its results, a second barrier orders them, and every invocation
//! adds to its host subgroup's counters (words of [`super::mesh_probe`]):
//! `32 + 4 i + k` result differs from lane 0's, `48 + 4 i + k` operand varied.
//! The pointer guard counts its refusals by subgroup in `64 + k` (a live
//! address outside every admitted range) and `68 + k` (below the minimum
//! device address).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::resource::Site;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::mesh_probe::{Word, counting};

/// Readfirstlane sites watched per program.
pub const SITES: usize = 4;

/// One watched site's per-invocation state.
#[derive(Clone, Copy)]
pub(crate) struct SiteVars {
    pub site: Site,
    /// The last broadcast result (`i32`).
    pub result: Id,
    /// The site ran in this invocation.
    pub seen: Id,
    /// This invocation's operand differed from the broadcast at least once.
    pub varied: Id,
}

impl<'a> Emitter<'a> {
    /// In the entry block: picks the sites and zeroes their state.
    pub(crate) fn mesh_probe_plan_sites(&mut self, b: &mut Builder) {
        if !counting() || self.mesh_probe_firsts.is_none() {
            return;
        }
        let mut sites = Vec::new();
        for (bi, blk) in self.ir.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if inst.name() == "v_readfirstlane_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && matches!(v.src[0], Operand::Vector { .. })
                {
                    sites.push((bi, ii));
                }
            }
        }
        sites.truncate(SITES);
        let f = b.constant_bool(false);
        let zero = b.constant_i32(0);
        for site in sites {
            let result = self.new_variable(b, self.types.i32_);
            b.store(result, zero);
            let seen = self.new_variable(b, self.types.bool_);
            b.store(seen, f);
            let varied = self.new_variable(b, self.types.bool_);
            b.store(varied, f);
            self.mesh_probe_sites.push(SiteVars { site, result, seen, varied });
        }
        self.mesh_probe_plan_seeds(b);
    }

    /// At a readfirstlane: records `first` (the broadcast of `value`).
    pub(crate) fn mesh_probe_first_lane(&mut self, b: &mut Builder, value: Id, first: Id) {
        let Some(s) = self.mesh_probe_sites.iter().find(|s| s.site == self.site).copied() else {
            return;
        };
        let bool_ = self.types.bool_;
        b.store(s.result, first);
        let t = b.constant_bool(true);
        b.store(s.seen, t);
        let differs = b.inotequal(bool_, value, first);
        let before = b.load(bool_, s.varied);
        let varied = b.logical_or(bool_, before, differs);
        b.store(s.varied, varied);
    }

    /// At the alloc point (uniform flow, after its workgroup barrier): lane 0
    /// publishes, a barrier, and every invocation counts its disagreements.
    pub(crate) fn mesh_probe_compare_sites(&mut self, b: &mut Builder) {
        let (Some(firsts), false) = (self.mesh_probe_firsts, self.mesh_probe_sites.is_empty() && self.mesh_probe_seeds.is_empty()) else {
            return;
        };
        let Some(row) = self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied() else {
            return;
        };
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let sites = self.mesh_probe_sites.clone();
        self.flush_and_clear_ssa(b);
        let wg = b.pointer(StorageClass::Workgroup, u32_);
        let (zero, one) = (b.constant_u32(0), b.constant_u32(1));
        let lid = b.load(u32_, row.variable.id);
        let is0 = b.iequal(bool_, lid, zero);
        self.mesh_probe_if(b, is0, |b, e| {
            for (i, s) in sites.iter().enumerate() {
                let r = b.load(e.types.i32_, s.result);
                let r = b.bitcast(u32_, r);
                let at = b.constant_u32(i as u32);
                let p = b.access_chain(wg, firsts, &[at]);
                b.store(p, r);
                let seen = b.load(bool_, s.seen);
                let n = b.select(u32_, seen, one, zero);
                let at = b.constant_u32((SITES + i) as u32);
                let p = b.access_chain(wg, firsts, &[at]);
                b.store(p, n);
            }
            e.mesh_probe_publish_seeds(b, firsts);
        });
        let scope = b.constant_u32(2); // Workgroup
        let sem = b.constant_u32(0x108); // WorkgroupMemory | AcquireRelease
        b.control_barrier(scope, scope, sem);
        self.mesh_probe_compare_seeds(b, firsts, lid);
        let mut adds = Vec::new();
        let mut any = b.constant_bool(false);
        for (i, s) in sites.iter().enumerate() {
            let at = b.constant_u32(i as u32);
            let p = b.access_chain(wg, firsts, &[at]);
            let theirs = b.load(u32_, p);
            let at = b.constant_u32((SITES + i) as u32);
            let p = b.access_chain(wg, firsts, &[at]);
            let their_seen = b.load(u32_, p);
            let their_seen = b.inotequal(bool_, their_seen, zero);
            let mine = b.load(self.types.i32_, s.result);
            let mine = b.bitcast(u32_, mine);
            let seen = b.load(bool_, s.seen);
            let both = b.logical_and(bool_, seen, their_seen);
            let other = b.inotequal(bool_, mine, theirs);
            let differs = b.logical_and(bool_, both, other);
            let varied = b.load(bool_, s.varied);
            any = b.logical_or(bool_, any, differs);
            any = b.logical_or(bool_, any, varied);
            let d = b.select(u32_, differs, one, zero);
            let v = b.select(u32_, varied, one, zero);
            adds.push((32 + 4 * i as u32, d));
            adds.push((48 + 4 * i as u32, v));
        }
        self.mesh_probe_if(b, any, move |b, e| {
            let Some(k) = e.mesh_probe_subgroup(b) else { return };
            let words: Vec<(Word, Id)> = adds
                .iter()
                .map(|&(w, n)| {
                    let w = b.constant_u32(w);
                    (Word::Dyn(b.iadd(u32_, w, k)), n)
                })
                .collect();
            e.mesh_probe_add(b, &words);
        });
        self.flush_and_clear_ssa(b);
    }

    /// In the pointer guard's refusal branch: one refusal by this
    /// invocation's host subgroup (`live`: the address was a device address),
    /// and the first [`REFUSED_KEPT`] live refused addresses (`base + offset`) with the
    /// invocation that asked: word [`REFUSED_CURSOR`] counts them, `REFUSED_AT + 2 i` holds the
    /// low dword, `+ 1` the high 16 address bits | `LocalInvocationIndex << 16` | `0x8000_0000`.
    pub(crate) fn mesh_probe_refused(&mut self, b: &mut Builder, live: Id, base_u64: Id, offset: Id) {
        if !counting() || !matches!(self.stage(), super::Stage::Mesh | super::Stage::Compute) {
            return;
        }
        let Some(k) = self.mesh_probe_subgroup(b) else { return };
        let u32_ = self.types.u32_;
        let (inside, below) = (b.constant_u32(64), b.constant_u32(68));
        let base = b.select(u32_, live, inside, below);
        let at = b.iadd(u32_, base, k);
        let one = b.constant_u32(1);
        self.mesh_probe_add(b, &[(Word::Dyn(at), one)]);
        let Some(row) = self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied() else { return };
        let lid = b.load(u32_, row.variable.id);
        let u64_ = b.int(64, false);
        let off64 = b.uconvert(u64_, offset);
        let address = b.iadd(u64_, base_u64, off64);
        self.mesh_probe_if(b, live, move |b, e| {
            e.mesh_probe_buffer(b, move |b, e, dwords, first| {
                let (u32_, bool_) = (e.types.u32_, e.types.bool_);
                let word_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
                let scope = b.constant_u32(1).0;
                let relaxed = b.constant_u32(0).0;
                let cursor_at = b.constant_u32(first + REFUSED_CURSOR);
                let cursor = b.access_chain(word_ptr, dwords, &[cursor_at]);
                let one = b.constant_u32(1);
                let slot = b.atomic_iadd(u32_, cursor, scope, relaxed, one);
                let kept = b.constant_u32(REFUSED_KEPT);
                let room = b.ult(bool_, slot, kept);
                e.mesh_probe_if(b, room, move |b, e| {
                    let u32_ = e.types.u32_;
                    let u64_ = b.int(64, false);
                    let two = b.constant_u32(2);
                    let rel = b.imul(u32_, slot, two);
                    let start = b.constant_u32(first + REFUSED_AT);
                    let lo_at = b.iadd(u32_, start, rel);
                    let hi_at = b.iadd(u32_, lo_at, one);
                    let lo = b.uconvert(u32_, address);
                    let thirty_two = b.constant_u32(32);
                    let shifted = b.shift_right_logical(u64_, address, thirty_two);
                    let hi = b.uconvert(u32_, shifted);
                    let mask = b.constant_u32(0xffff);
                    let hi = b.bitwise_and(u32_, hi, mask);
                    let sixteen = b.constant_u32(16);
                    let lane = b.shift_left(u32_, lid, sixteen);
                    let tag = b.constant_u32(0x8000_0000);
                    let hi = b.bitwise_or(u32_, hi, lane);
                    let hi = b.bitwise_or(u32_, hi, tag);
                    let p = b.access_chain(word_ptr, dwords, &[lo_at]);
                    b.store_aligned(p, lo, 4);
                    let p = b.access_chain(word_ptr, dwords, &[hi_at]);
                    b.store_aligned(p, hi, 4);
                });
            });
        });
    }
}

/// Word counting the refused addresses an invocation recorded (bucket-relative).
pub const REFUSED_CURSOR: u32 = 72;
/// The first refused-address pair.
pub const REFUSED_AT: u32 = 80;
/// Refused addresses kept per program.
pub const REFUSED_KEPT: u32 = 16;
