//! Host structures keyed by title address (`docs/rt-plan.md` 2.3, phase A)
//! and what a build, rehydrate or copy of the title's does to them.
//!
//! [`Store`] is the CPU half, with no device: it decides, per call, whether a
//! structure is built, updated in place or built again in full (vodka's
//! `update_compatible` rule), places each structure's storage on 256 bytes
//! in 4 MiB slabs ([`victory_vulkan::suballoc::Suballoc`], vodka's `Slab`),
//! decides what a copy is (a clone, or a compaction of a structure built
//! with `ALLOW_COMPACTION`), and gives storage back only after every
//! submission that named it has retired (the queue's timeline value).
//!
//! Hook calls append requests to the title list. Submission resolves those
//! requests against the scene in queue order. The live path uses reference-
//! counted slab ranges to retain the BLAS generation visible to each TLAS.
mod cells;
mod inputs;
mod storage;
mod tally;
pub(crate) mod submit;

use std::collections::BTreeMap;

use ash::vk;

use victory_vulkan::accel::Geometry;
use victory_vulkan::suballoc::Suballoc;

use crate::dxr::{self, Element};
use crate::dxr_host::{count, CopyMode, Job, C};
use crate::dxr_vk::{BuildPlan, GeometryPlan};

/// A slab of structure storage (vodka's `Slab`).
pub const SLAB: u64 = 4 << 20;
/// Vulkan's acceleration-structure offset alignment.
pub const ALIGN: u64 = 256;

/// A non-zero stand-in address: a size query reads no address, except that a
/// transform's being null or not is part of the geometry.
const STAND_IN: u64 = 0x1000;

/// Writes `plan`'s geometries with stand-in addresses and their primitive
/// counts into reusable buffers (zero per-build allocation after warmup).
pub fn stand_in_geometries_into(
    plan: &BuildPlan,
    geometries: &mut Vec<Geometry>,
    counts: &mut Vec<u32>,
) {
    geometries.clear();
    counts.clear();
    host_geometries_into(plan, |title| (title != 0).then_some(STAND_IN), STAND_IN, geometries);
    plan.write_primitive_counts(counts);
}

/// `plan`'s geometries with stand-in addresses, and their primitive counts:
/// what `vkGetAccelerationStructureBuildSizesKHR` takes.
pub fn stand_in_geometries(plan: &BuildPlan) -> (Vec<Geometry>, Vec<u32>) {
    let mut geometries = Vec::new();
    let mut counts = Vec::new();
    stand_in_geometries_into(plan, &mut geometries, &mut counts);
    (geometries, counts)
}

/// Appends `plan`'s geometries at device addresses into `out`.
pub fn host_geometries_into(
    plan: &BuildPlan,
    address: impl Fn(u64) -> Option<u64>,
    instances: u64,
    out: &mut Vec<Geometry>,
) {
    let at = |title: u64| if title == 0 { 0 } else { address(title).unwrap_or(0) };
    if plan.top {
        out.push(Geometry::Instances { flags: vk::GeometryFlagsKHR::empty(), data: instances });
        return;
    }
    out.extend(plan.geometries.iter().map(|g| match g {
        GeometryPlan::Triangles(t) => Geometry::Triangles {
            flags: t.flags,
            vertex_format: t.vertex_format,
            vertex_data: at(t.vertex_buffer),
            vertex_stride: t.vertex_stride,
            max_vertex: t.max_vertex,
            index_type: t.index_type,
            index_data: at(t.index_buffer),
            transform_data: t.transform.map_or(0, at),
        },
        GeometryPlan::Aabbs(a) => Geometry::Aabbs { flags: a.flags, data: at(a.data), stride: a.stride },
    }));
}

/// `plan`'s geometries at device addresses: `address` maps a title address
/// (vertex, index, transform; 0 stays 0), `instances` is the device address
/// of the patched instance array of a top level.
pub fn host_geometries(plan: &BuildPlan, address: impl Fn(u64) -> Option<u64>, instances: u64) -> Vec<Geometry> {
    let mut out = Vec::with_capacity(if plan.top { 1 } else { plan.geometries.len() });
    host_geometries_into(plan, address, instances, &mut out);
    out
}

/// Where a structure's storage lies: slab index and byte offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub slab: usize,
    pub offset: u64,
    pub size: u64,
}

/// One host structure, at the title address the title built it at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Structure {
    pub plan: BuildPlan,
    pub place: Place,
    pub compactable: bool,
    /// The host's compacted size, once read back (a copy compacts to it).
    pub compacted: Option<u64>,
    /// The last timeline value of a submission that named it.
    pub used_at: u64,
    /// `vkGetAccelerationStructureDeviceAddressKHR` of its Vulkan object, once the
    /// recorder made one (0 until then: views of it stamp 0, a miss).
    pub device: u64,
}

/// What a build of a job is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildKind {
    Build,
    /// In place over the structure there (Vulkan update mode).
    Update,
    /// Asked as an update, made in full: no structure there, or one that
    /// does not take this update (counted).
    UpdateAsBuild,
}

/// What a copy is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    /// A clone of the source, `size` bytes.
    Clone { size: u64 },
    /// A compaction to the source's compacted size.
    Compact { size: u64 },
    /// No host structure at the source: the destination is forgotten.
    Nothing,
}

/// Phase A's map and storage.
#[derive(Default)]
pub struct Store {
    pub structures: BTreeMap<u64, Structure>,
    slabs: Vec<Suballoc>,
    /// Storage given back, free once the timeline passes the value.
    retiring: Vec<(u64, Place)>,
}

impl Store {
    fn take(&mut self, size: u64) -> Option<Place> {
        let size = size.next_multiple_of(ALIGN);
        if size == 0 || size > SLAB {
            return None;
        }
        for (slab, s) in self.slabs.iter_mut().enumerate() {
            if let Some(offset) = s.allocate(size, ALIGN) {
                return Some(Place { slab, offset, size });
            }
        }
        let mut s = Suballoc::new(SLAB);
        let offset = s.allocate(size, ALIGN)?;
        self.slabs.push(s);
        Some(Place { slab: self.slabs.len() - 1, offset, size })
    }

    fn give_back(&mut self, place: Place, used_at: u64) {
        self.retiring.push((used_at, place));
    }

    /// The timeline reached `value`: storage last named before it is free.
    pub fn retire(&mut self, value: u64) {
        let slabs = &mut self.slabs;
        self.retiring.retain(|&(at, p)| {
            if at > value {
                return true;
            }
            slabs[p.slab].free(p.offset, p.size);
            false
        });
    }

    /// The top level the title built at `title`, if the host holds one.
    pub fn top_level(&self, title: u64) -> Option<&Structure> {
        self.structures.get(&title).filter(|s| s.plan.top)
    }

    /// Bytes of storage in use (live and retiring).
    pub fn used(&self) -> u64 {
        self.slabs.iter().map(Suballoc::used).sum()
    }

    /// Removes the structure at `title` and retires its storage after `at` (or
    /// its last recorded use, whichever is later).
    pub fn release(&mut self, title: u64, at: u64) -> bool {
        let Some(old) = self.structures.remove(&title) else { return false };
        self.give_back(old.place, old.used_at.max(at));
        true
    }

    /// Removes every structure whose title address lies in `start..end` and
    /// retires its storage after `at` (or its last recorded use).
    pub fn release_range(&mut self, start: u64, end: u64, at: u64) -> usize {
        if start >= end {
            return 0;
        }
        let keys: Vec<u64> = self.structures.range(start..end).map(|(&k, _)| k).collect();
        for &k in &keys {
            if let Some(old) = self.structures.remove(&k) {
                self.give_back(old.place, old.used_at.max(at));
            }
        }
        keys.len()
    }

    /// Removes every structure whose title address is no longer live according
    /// to `is_live` and retires its storage after `at`.
    pub fn release_stale(&mut self, is_live: impl Fn(u64) -> bool, at: u64) -> usize {
        let keys: Vec<u64> = self.structures.keys().copied().filter(|&k| !is_live(k)).collect();
        for &k in &keys {
            if let Some(old) = self.structures.remove(&k) {
                self.give_back(old.place, old.used_at.max(at));
            }
        }
        keys.len()
    }

    /// Decides and places the build of `job` (its host result size `size`),
    /// recorded under timeline value `at`.
    pub fn build(&mut self, job: &Job, size: u64, at: u64) -> Option<(BuildKind, Place)> {
        let asked_update = job.plan.mode == vk::BuildAccelerationStructureModeKHR::UPDATE;
        let from = if job.source != 0 { job.source } else { job.dest };
        let kind = match (asked_update, self.structures.get(&from)) {
            (false, _) => BuildKind::Build,
            (true, Some(prev)) if from == job.dest && crate::dxr_vk::update_compatible(&prev.plan, &job.plan) => {
                BuildKind::Update
            }
            (true, _) => BuildKind::UpdateAsBuild,
        };
        if kind == BuildKind::Update {
            let s = self.structures.get_mut(&job.dest)?;
            s.used_at = at;
            return Some((kind, s.place));
        }
        let place = self.take(size)?;
        let mut plan = job.plan.clone();
        plan.mode = vk::BuildAccelerationStructureModeKHR::BUILD;
        let compactable = plan.d3d12_flags & 2 != 0;
        let made = Structure { plan, place, compactable, compacted: None, used_at: at, device: 0 };
        if let Some(old) = self.structures.insert(job.dest, made) {
            self.give_back(old.place, old.used_at.max(at));
        }
        Some((kind, place))
    }

    /// Decides and places a copy from `source` to `dest` under value `at`.
    pub fn copy(&mut self, dest: u64, source: u64, mode: CopyMode, at: u64) -> (CopyKind, Option<Place>) {
        let Some(from) = self.structures.get(&source).cloned() else {
            if let Some(old) = self.structures.remove(&dest) {
                self.give_back(old.place, old.used_at.max(at));
            }
            return (CopyKind::Nothing, None);
        };
        if dest == source {
            return (CopyKind::Clone { size: from.place.size }, Some(from.place));
        }
        let kind = match (mode, from.compactable, from.compacted) {
            (CopyMode::Compact, true, Some(size)) => CopyKind::Compact { size },
            _ => CopyKind::Clone { size: from.place.size },
        };
        let size = match kind {
            CopyKind::Compact { size } | CopyKind::Clone { size } => size,
            CopyKind::Nothing => 0,
        };
        let Some(place) = self.take(size) else { return (CopyKind::Nothing, None) };
        let compacted = matches!(kind, CopyKind::Compact { .. });
        let made = Structure {
            plan: from.plan.clone(),
            place,
            compactable: from.compactable && !compacted,
            compacted: if compacted { None } else { from.compacted },
            used_at: at,
            device: 0,
        };
        if let Some(src) = self.structures.get_mut(&source) {
            src.used_at = at;
        }
        if let Some(old) = self.structures.insert(dest, made) {
            self.give_back(old.place, old.used_at.max(at));
        }
        (kind, Some(place))
    }
}

/// Why the call for a structure at `title` asks for none (`tally`).
pub(crate) fn refused(title: u64, why: impl Into<String>) {
    tally::REASONS.lock().refused(title, why);
}

/// Range-aware acceleration-structure op (`(addr, size)` half-open intervals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchOp {
    Build { top: bool, update: bool, dst: (u64, u64), src: (u64, u64), scratch: (u64, u64) },
    Copy { dst: (u64, u64), src: (u64, u64) },
    Publish { key: u64 },
    CompactedSizes,
}
/// One step of a batched recording plan produced by [`plan_op_batches`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlannedBatch { Builds(Vec<usize>), Copy(usize), Publish(usize), CompactedSizes(usize) }

fn build_op_conflicts(a: &BatchOp, b: &BatchOp) -> bool {
    use victory_vulkan::accel::ranges_overlap as ov;
    let (BatchOp::Build { top: ta, dst: da, src: sa, scratch: sca, .. },
         BatchOp::Build { top: tb, dst: db, src: sb, scratch: scb, .. }) = (a, b) else { return true };
    *ta || *tb || ov(*da, *db) || ov(*da, *sb) || ov(*sa, *db) || ov(*sca, *scb)
}
/// Groups consecutive independent BLAS builds (including disjoint `UPDATE`s);
/// breaks before/after every TLAS, on overlapping `dst`/`src`/`scratch` byte
/// ranges, and at every `Copy`, `Publish`, or `CompactedSizes`.
pub fn plan_op_batches(ops: &[BatchOp]) -> Vec<PlannedBatch> {
    if ops.len() >= 16 && victory_blood::dxr_fast_v2::enabled() {
        type S = (Vec<u8>, [Vec<u64>; 6], Vec<u32>);
        std::thread_local! { static SC: std::cell::RefCell<S> = const { std::cell::RefCell::new((Vec::new(), [const { Vec::new() }; 6], Vec::new())) }; }
        if let Some(plan) = SC.with(|c| {
            let ((k, r, out), n) = (&mut *c.borrow_mut(), ops.len());
            k.clear(); r.iter_mut().for_each(Vec::clear);
            for op in ops {
                let (kind, d, s, sc) = match *op {
                    BatchOp::Build { top: false, dst, src, scratch, .. } => (0, dst, src, scratch),
                    BatchOp::Build { top: true, .. } => (1, (0, 0), (0, 0), (0, 0)),
                    BatchOp::Copy { .. } => (2, (0, 0), (0, 0), (0, 0)),
                    BatchOp::Publish { .. } => (3, (0, 0), (0, 0), (0, 0)),
                    BatchOp::CompactedSizes => (4, (0, 0), (0, 0), (0, 0)),
                };
                k.push(kind);
                for (v, x) in r.iter_mut().zip([d.0, d.0.saturating_add(d.1), s.0, s.0.saturating_add(s.1), sc.0, sc.0.saturating_add(sc.1)]) { v.push(x); }
            }
            if out.len() < n { out.resize(n, 0); }
            let nb = victory_blood::dxr_fast_v2::plan_op_batches(k, &r[0], &r[1], &r[2], &r[3], &r[4], &r[5], n, out)?;
            Some((0..nb).map(|b| {
                let (st, en) = (out[b] as usize, if b + 1 < nb { out[b + 1] as usize } else { n });
                match ops[st] { BatchOp::Build { .. } => PlannedBatch::Builds((st..en).collect()), BatchOp::Copy { .. } => PlannedBatch::Copy(st), BatchOp::Publish { .. } => PlannedBatch::Publish(st), BatchOp::CompactedSizes => PlannedBatch::CompactedSizes(st) }
            }).collect())
        }) { return plan; }
    }
    let (mut plan, mut cur) = (Vec::new(), Vec::<usize>::new());
    let flush = |cur: &mut Vec<usize>, out: &mut Vec<PlannedBatch>| {
        if !cur.is_empty() { out.push(PlannedBatch::Builds(std::mem::take(cur))); }
    };
    for (i, op) in ops.iter().enumerate() {
        match op {
            BatchOp::Build { top: true, .. } => { flush(&mut cur, &mut plan); plan.push(PlannedBatch::Builds(vec![i])); }
            BatchOp::Build { .. } => {
                if cur.iter().any(|&j| build_op_conflicts(&ops[j], op)) { flush(&mut cur, &mut plan); }
                cur.push(i);
            }
            BatchOp::Copy { .. } => { flush(&mut cur, &mut plan); plan.push(PlannedBatch::Copy(i)); }
            BatchOp::Publish { .. } => { flush(&mut cur, &mut plan); plan.push(PlannedBatch::Publish(i)); }
            BatchOp::CompactedSizes => { flush(&mut cur, &mut plan); plan.push(PlannedBatch::CompactedSizes(i)); }
        }
    }
    flush(&mut cur, &mut plan);
    plan
}
/// `(barriers, vk_cmd_calls)` emitted for `plan` (`BEFORE`, narrow `BETWEEN_BUILDS`, `AFTER`).
pub fn barrier_and_call_counts(plan: &[PlannedBatch]) -> (usize, usize) {
    let (mut barriers, mut calls, mut prev_build) = (0, 0, false);
    for step in plan {
        match step {
            PlannedBatch::Builds(_) => { barriers += if prev_build { 1 } else { 2 }; calls += 1; prev_build = true; }
            _ => { barriers += 2; calls += 1; prev_build = false; }
        }
    }
    (barriers, calls)
}

std::thread_local! {
    static SIZE_SCRATCH: std::cell::RefCell<(Vec<Geometry>, Vec<u32>, Vec<(u64, u64)>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Snapshot transforms at the call. Geometry and instance data stay on
/// the GPU and are resolved when the list is actually issued.
pub(crate) fn builds(list: usize, jobs: Vec<(u64, Option<Job>)>, elements: &[Element]) {
    let Some(shared) = crate::record::shared() else { return };
    if victory_vulkan::accel::batch_enabled() {
        SIZE_SCRATCH.with(|cell| {
            let (geoms, counts, sizes) = &mut *cell.borrow_mut();
            sizes.clear();
            let mut requests = Vec::with_capacity(jobs.len());
            for (dest, job) in jobs {
                let Some(job) = job else { requests.push((dest, None)); sizes.push((dest, 0)); continue };
                stand_in_geometries_into(&job.plan, geoms, counts);
                let size = victory_vulkan::accel::build_sizes(shared.device(), job.plan.top, job.plan.flags, geoms, counts);
                sizes.push((dest, size.map_or(0, |s| s.result)));
                let req = size.and_then(|s| inputs::Request::capture(job, s));
                if req.is_none() {
                    refused(dest, if size.is_none() { "the driver gave no build size" } else { "its transforms could not be read" });
                }
                requests.push((dest, req));
            }
            if !requests.is_empty() { submit::Pending::Builds(requests).enqueue(list); }
            for e in elements {
                answer_compacted(e, sizes.iter().find(|&&(k, _)| k == e.desc.dest).map_or(0, |&(_, v)| v));
            }
        });
        return;
    }
    let mut sizes = BTreeMap::new();
    let mut requests = Vec::with_capacity(jobs.len());
    for (dest, job) in jobs {
        // A failed replacement must also retire the previous mapping. Keep
        // its position in the batch, since a later TLAS may consume it.
        let Some(job) = job else {
            requests.push((dest, None));
            sizes.insert(dest, 0);
            continue;
        };
        let (geometry, counts) = stand_in_geometries(&job.plan);
        let size = victory_vulkan::accel::build_sizes(shared.device(), job.plan.top,
            job.plan.flags, &geometry, &counts);
        sizes.insert(dest, size.map_or(0, |s| s.result));
        let request = size.and_then(|s| inputs::Request::capture(job, s));
        if request.is_none() {
            refused(dest, if size.is_none() { "the driver gave no build size" } else { "its transforms could not be read" });
        }
        requests.push((dest, request));
    }
    if !requests.is_empty() {
        submit::Pending::Builds(requests).enqueue(list);
    }
    for e in elements {
        answer_compacted(e, sizes.get(&e.desc.dest).copied().unwrap_or(0));
    }
}

/// Writes `size` into each compacted-size slot `element` asks for.
fn answer_compacted(element: &Element, size: u64) {
    let n = element.postbuilds as usize;
    if n == 0 || n > 8 {
        return;
    }
    let Some(posts) = dxr::title_bytes(element.postbuild_descs, dxr::POSTBUILD_DESC_BYTES * n) else { return };
    for post in posts.as_chunks::<{ dxr::POSTBUILD_DESC_BYTES }>().0 {
        let slot = u64::from_le_bytes(post[0..8].try_into().unwrap());
        let kind = u32::from_le_bytes(post[8..12].try_into().unwrap());
        if kind == dxr::COMPACTED_SIZE && dxr::title_bytes(slot, 8).is_some() {
            dxr::write_title(slot, &size.to_le_bytes());
        }
    }
}

/// A copy call on the title's `list`.
pub(crate) fn copy(list: usize, dest: u64, source: u64, mode: CopyMode) {
    submit::Pending::Copy {dest,source,mode}.enqueue(list);
}

#[cfg(test)]
#[path = "dxr_record_tests.rs"]
mod tests;

#[cfg(test)]
mod batch_tests {
    use super::*;
    use ash::vk::Handle;
    use crate::dxr::{Geometry as Desc, Inputs};
    use crate::dxr_vk::{plan as vk_plan, Options};
    use std::time::Instant;
    use victory_vulkan::accel::{
        batch_enabled, parse_batch_switch, plan_build_batches, plan_build_batches_into,
        push_vk_geometries, ranges_overlap, vk_geometries, Build, BETWEEN_BUILDS,
    };

    fn mk(top: bool, dst: u64, src: u64, scratch: u64) -> Build {
        let mode = if src == 0 { vk::BuildAccelerationStructureModeKHR::BUILD } else { vk::BuildAccelerationStructureModeKHR::UPDATE };
        let g = if top {
            Geometry::Instances { flags: vk::GeometryFlagsKHR::empty(), data: 0x30_0000 }
        } else {
            Geometry::Triangles {
                flags: vk::GeometryFlagsKHR::OPAQUE, vertex_format: vk::Format::R32G32B32_SFLOAT,
                vertex_data: 0x10_0000, vertex_stride: 12, max_vertex: 31,
                index_type: vk::IndexType::UINT16, index_data: 0x20_0000, transform_data: 0,
            }
        };
        Build {
            top, flags: if top { vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE } else { vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD },
            mode, src: vk::AccelerationStructureKHR::from_raw(src), dst: vk::AccelerationStructureKHR::from_raw(dst),
            scratch, geometries: vec![g], primitives: vec![if top { 64 } else { 16 }],
        }
    }
    fn blas(d: u64, s: u64, sc: u64) -> Build { mk(false, d, s, sc) }
    fn tlas(d: u64, sc: u64) -> Build { mk(true, d, 0, sc) }

    #[test]
    fn switch_overlap_and_barrier_masks() {
        assert!(!batch_enabled());
        for on in ["1", "on", "ON", "true", "True", " 1 ", " true "] { assert!(parse_batch_switch(Some(on)), "{on:?}"); }
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("yes")] { assert!(!parse_batch_switch(off), "{off:?}"); }
        assert!(ranges_overlap((0x1000, 0x400), (0x1200, 0x400)) && ranges_overlap((0x1000, 0x400), (0x13ff, 1)));
        assert!(!ranges_overlap((0x1000, 0x400), (0x1400, 0x400)) && !ranges_overlap((0x1000, 0), (0x1000, 0x400)));
        assert!(ranges_overlap((u64::MAX - 8, 16), (u64::MAX - 4, 8)));
        let victory_vulkan::command::Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = BETWEEN_BUILDS else { panic!() };
        assert_eq!((src_stage, dst_stage, src_access), (vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR));
        assert!(dst_access.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR));
    }

    #[test]
    fn build_batches_split_on_tlas_and_handle_or_scratch_hazards() {
        assert!(plan_build_batches(&[]).is_empty());
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100)]), vec![0..1]);
        assert_eq!(plan_build_batches(&(0..8).map(|i| blas(10 + i, 0, 0x1000 + i * 0x100)).collect::<Vec<_>>()), vec![0..8]);
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100), blas(2, 0, 0x200), tlas(10, 0x300), blas(3, 0, 0x400), tlas(11, 0x500)]), vec![0..2, 2..3, 3..4, 4..5]);
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100), blas(1, 0, 0x200)]), vec![0..1, 1..2]); // WAW
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100), blas(2, 1, 0x200)]), vec![0..1, 1..2]); // RAW
        assert_eq!(plan_build_batches(&[blas(2, 1, 0x100), blas(1, 0, 0x200)]), vec![0..1, 1..2]); // WAR
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100), blas(2, 0, 0x200), blas(3, 0, 0x100)]), vec![0..2, 2..3]); // non-adjacent scratch
        assert_eq!(plan_build_batches(&[blas(1, 0, 0x100), blas(2, 9, 0x200), blas(3, 10, 0x300)]), vec![0..3]); // disjoint updates
        assert_eq!(plan_build_batches(&[blas(0, 0, 0), blas(0, 0, 0)]), vec![0..2]); // null/0 ignored
    }

    #[test]
    fn op_batches_enforce_byte_ranges_tlas_and_copy_ordering() {
        let b = |dst, src: (u64, u64), scratch| BatchOp::Build { top: false, update: src.1 != 0, dst, src, scratch };
        let t = |dst, scratch| BatchOp::Build { top: true, update: false, dst, src: (0, 0), scratch };
        let ops = [
            b((0x1000, 0x400), (0, 0), (0x5000, 0x200)),
            b((0x1400, 0x400), (0, 0), (0x5200, 0x200)), // adjacent -> batched
            BatchOp::Copy { dst: (0x2000, 0x400), src: (0x1000, 0x400) },
            b((0x3000, 0x400), (0, 0), (0x6000, 0x200)),
            b((0x3200, 0x400), (0, 0), (0x6400, 0x200)), // dst overlap
            b((0x4000, 0x400), (0, 0), (0x6300, 0x200)), // scratch overlap
            t((0x8000, 0x800), (0x9000, 0x400)),
            BatchOp::Publish { key: 0x8000 },
            BatchOp::CompactedSizes,
        ];
        assert_eq!(plan_op_batches(&ops), vec![
            PlannedBatch::Builds(vec![0, 1]), PlannedBatch::Copy(2), PlannedBatch::Builds(vec![3]),
            PlannedBatch::Builds(vec![4]), PlannedBatch::Builds(vec![5]), PlannedBatch::Builds(vec![6]),
            PlannedBatch::Publish(7), PlannedBatch::CompactedSizes(8),
        ]);
        let many: Vec<_> = (0..32u64).map(|i| b((i * 0x1000, 0x400), (0, 0), (0x10_0000 + i * 0x400, 0x200))).collect();
        assert_eq!(barrier_and_call_counts(&plan_op_batches(&many)), (2, 1));
    }

    #[test]
    fn zero_alloc_helpers_and_cpu_bench() {
        let tri = Desc::Triangles {
            flags: 1, transform: 0x4000, index_format: 57, vertex_format: 6,
            indices: 18, vertices: 6, index_buffer: 0x2000, vertex_buffer: 0x1000, vertex_stride: 12,
        };
        let p = vk_plan(&Inputs { top: false, flags: 0, count: 2, pointers: false, descs: 0 }, &[tri, tri], &Options::default()).unwrap();
        let (mut g, mut c) = (Vec::new(), Vec::new());
        stand_in_geometries_into(&p, &mut g, &mut c);
        let (eg, ec) = stand_in_geometries(&p);
        assert_eq!((g.as_slice(), c.as_slice()), (eg.as_slice(), ec.as_slice()));
        let mut vk_g = Vec::new();
        push_vk_geometries(&g, &mut vk_g);
        assert_eq!(vk_g.len(), vk_geometries(&g).len());

        let mut frame = Vec::with_capacity(27);
        for i in 0..22u64 {
            frame.push(blas(1 + i, 0, 0x1000 + i * 0x400));
            if matches!(i, 4 | 9 | 14 | 18 | 21) { frame.push(tlas(100 + i, 0x1_0000 + i * 0x400)); }
        }
        let iters = 2000usize;
        let (t0, mut unbatched_sum) = (Instant::now(), 0usize);
        for _ in 0..iters {
            for b in &frame {
                let g = vk_geometries(&b.geometries);
                let r: Vec<_> = b.primitives.iter().map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)).collect();
                unbatched_sum = unbatched_sum.wrapping_add(g.len() + r.len());
            }
        }
        let unbatched_ns = t0.elapsed().as_nanos() / iters as u128;
        let (t1, mut batched_sum) = (Instant::now(), 0usize);
        let (mut batches, mut geoms, mut ranges) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..iters {
            plan_build_batches_into(&frame, &mut batches);
            for range in &batches {
                geoms.clear();
                ranges.clear();
                for b in &frame[range.clone()] {
                    push_vk_geometries(&b.geometries, &mut geoms);
                    ranges.extend(b.primitives.iter().map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)));
                }
                batched_sum = batched_sum.wrapping_add(geoms.len() + ranges.len());
            }
        }
        let batched_ns = t1.elapsed().as_nanos() / iters as u128;
        assert_eq!(unbatched_sum, batched_sum);
        let (ub, bb) = (frame.len() * 2, batches.len() + 1);
        eprintln!("rt_build_batch bench (27 builds = 22 BLAS + 5 TLAS, {iters} iters): unbatched={unbatched_ns} ns/frame ({ub} barriers, {} calls) vs batched={batched_ns} ns/frame ({bb} barriers, {} calls)", frame.len(), batches.len());
        assert!(bb < ub && batches.len() < frame.len());
    }
}
