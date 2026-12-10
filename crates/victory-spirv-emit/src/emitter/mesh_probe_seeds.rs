//! `VICTORY_MESH_PROBE=count|naninit`, the seed half: do the host subgroups of one mesh
//! workgroup start from the same root values?
//!
//! In the entry block every invocation keeps [`SEEDS`] values: root slots 1 to 4 of its
//! parameter block (low and high dword each: the Table / Descriptor / Constants roots a
//! program's user SGPRs come from, `memory::parameter_value`), then the address word (+16, low
//! and high) of the first view record of slot 1's table, read through the pointer guard as the
//! program's own table reads are. At the alloc point (uniform flow, behind the sites' barrier,
//! [`super::mesh_probe_sites`]) lane 0 publishes its values and every invocation compares:
//! word `112 + 4 i + k` counts invocations of host subgroup k whose seed i differs from lane 0's,
//! `152 + k` the workgroups' subgroups that compared (one per subgroup: its lane `lid & 31 == 0`);
//! the first [`SEED_KEPT`] differing invocations record `lid | 0x8000_0000`, the seed index,
//! their value and lane 0's at [`SEED_AT`] (cursor [`SEED_CURSOR`]).

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use super::mesh_probe::Word;
use super::mesh_probe_sites::SITES;

/// Values kept per invocation.
pub const SEEDS: usize = 10;
/// Differing invocations by seed and subgroup: `SEED_DIFFERS + 4 i + k`.
pub const SEED_DIFFERS: u32 = 112;
/// Subgroups that compared: `SEED_RAN + k`.
pub const SEED_RAN: u32 = 152;
/// Records written.
pub const SEED_CURSOR: u32 = 156;
/// First record (4 words: `lid | 0x8000_0000`, seed, mine, lane 0's).
pub const SEED_AT: u32 = 160;
pub const SEED_KEPT: u32 = 8;

impl Emitter<'_> {
    /// In the entry block: keeps the seeds in Function variables.
    pub(crate) fn mesh_probe_plan_seeds(&mut self, b: &mut Builder) {
        let Some(block) = self.parameters else { return };
        let (u32_, i32_) = (self.types.u32_, self.types.i32_);
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let thirty_two = b.constant_u32(32);
        let mut values = Vec::with_capacity(SEEDS);
        let mut slot1 = None;
        for slot in 1..=4u32 {
            let index = b.constant_u32(slot);
            let at = b.access_chain(ptr_ty, array, &[index]);
            let v = b.load(u64_, at);
            slot1.get_or_insert(v);
            let lo = b.uconvert(u32_, v);
            let shifted = b.shift_right_logical(u64_, v, thirty_two);
            let hi = b.uconvert(u32_, shifted);
            values.extend([lo, hi]);
        }
        let ret_ty = self.guarded_load_ret_ty(b, 4);
        let fn_id = *self.helpers.guarded_load[3].get_or_insert_with(|| b.id());
        let sixteen = b.constant_u32(16);
        let record = b.call(ret_ty, fn_id, &[slot1.expect("four slots"), sixteen]);
        for k in 0..2 {
            let w = b.composite_extract(i32_, record, k);
            values.push(b.bitcast(u32_, w));
        }
        for v in values {
            let var = self.new_variable(b, u32_);
            b.store(var, v);
            self.mesh_probe_seeds.push(var);
        }
    }

    /// Lane 0's half, before the barrier: its seeds into `firsts[2 SITES ..]`.
    pub(crate) fn mesh_probe_publish_seeds(&mut self, b: &mut Builder, firsts: Id) {
        let u32_ = self.types.u32_;
        let wg = b.pointer(StorageClass::Workgroup, u32_);
        for (i, &var) in self.mesh_probe_seeds.clone().iter().enumerate() {
            let v = b.load(u32_, var);
            let at = b.constant_u32((2 * SITES + i) as u32);
            let p = b.access_chain(wg, firsts, &[at]);
            b.store(p, v);
        }
    }

    /// Every invocation's half, after the barrier: counts and records its differences.
    pub(crate) fn mesh_probe_compare_seeds(&mut self, b: &mut Builder, firsts: Id, lid: Id) {
        if self.mesh_probe_seeds.is_empty() {
            return;
        }
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let wg = b.pointer(StorageClass::Workgroup, u32_);
        let (zero, one) = (b.constant_u32(0), b.constant_u32(1));
        let mut any = b.constant_bool(false);
        let mut adds = Vec::new();
        let (mut first_i, mut first_mine, mut first_theirs) = (zero, zero, zero);
        for (i, &var) in self.mesh_probe_seeds.clone().iter().enumerate().rev() {
            let at = b.constant_u32((2 * SITES + i) as u32);
            let p = b.access_chain(wg, firsts, &[at]);
            let theirs = b.load(u32_, p);
            let mine = b.load(u32_, var);
            let differs = b.inotequal(bool_, mine, theirs);
            any = b.logical_or(bool_, any, differs);
            adds.push((SEED_DIFFERS + 4 * i as u32, b.select(u32_, differs, one, zero)));
            let ic = b.constant_u32(i as u32);
            first_i = b.select(u32_, differs, ic, first_i);
            first_mine = b.select(u32_, differs, mine, first_mine);
            first_theirs = b.select(u32_, differs, theirs, first_theirs);
        }
        let lane_mask = b.constant_u32(31);
        let lane = b.bitwise_and(u32_, lid, lane_mask);
        let leads = b.iequal(bool_, lane, zero);
        self.mesh_probe_if(b, leads, |b, e| {
            let Some(k) = e.mesh_probe_subgroup(b) else { return };
            let ran = b.constant_u32(SEED_RAN);
            let at = b.iadd(e.types.u32_, ran, k);
            let one = b.constant_u32(1);
            e.mesh_probe_add(b, &[(Word::Dyn(at), one)]);
        });
        self.mesh_probe_if(b, any, move |b, e| {
            let Some(k) = e.mesh_probe_subgroup(b) else { return };
            let u32_ = e.types.u32_;
            let words: Vec<(Word, Id)> = adds
                .iter()
                .map(|&(w, n)| {
                    let w = b.constant_u32(w);
                    (Word::Dyn(b.iadd(u32_, w, k)), n)
                })
                .collect();
            e.mesh_probe_add(b, &words);
            e.mesh_probe_buffer(b, move |b, e, dwords, base| {
                let (u32_, bool_) = (e.types.u32_, e.types.bool_);
                let word_ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
                let scope = b.constant_u32(1).0;
                let relaxed = b.constant_u32(0).0;
                let cursor_at = b.constant_u32(base + SEED_CURSOR);
                let cursor = b.access_chain(word_ptr, dwords, &[cursor_at]);
                let one = b.constant_u32(1);
                let slot = b.atomic_iadd(u32_, cursor, scope, relaxed, one);
                let kept = b.constant_u32(SEED_KEPT);
                let room = b.ult(bool_, slot, kept);
                e.mesh_probe_if(b, room, move |b, e| {
                    let u32_ = e.types.u32_;
                    let four = b.constant_u32(4);
                    let rel = b.imul(u32_, slot, four);
                    let start = b.constant_u32(base + SEED_AT);
                    let at0 = b.iadd(u32_, start, rel);
                    let tag = b.constant_u32(0x8000_0000);
                    let who = b.bitwise_or(u32_, lid, tag);
                    for (j, v) in [who, first_i, first_mine, first_theirs].into_iter().enumerate() {
                        let d = b.constant_u32(j as u32);
                        let at = b.iadd(u32_, at0, d);
                        let p = b.access_chain(word_ptr, dwords, &[at]);
                        b.store_aligned(p, v, 4);
                    }
                });
            });
        });
    }
}
