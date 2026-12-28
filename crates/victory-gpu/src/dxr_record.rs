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

/// `plan`'s geometries with stand-in addresses, and their primitive counts:
/// what `vkGetAccelerationStructureBuildSizesKHR` takes.
pub fn stand_in_geometries(plan: &BuildPlan) -> (Vec<Geometry>, Vec<u32>) {
    let geometries = host_geometries(plan, |title| (title != 0).then_some(STAND_IN), STAND_IN);
    (geometries, plan.primitive_counts())
}

/// `plan`'s geometries at device addresses: `address` maps a title address
/// (vertex, index, transform; 0 stays 0), `instances` is the device address
/// of the patched instance array of a top level.
pub fn host_geometries(plan: &BuildPlan, address: impl Fn(u64) -> Option<u64>, instances: u64) -> Vec<Geometry> {
    let at = |title: u64| if title == 0 { 0 } else { address(title).unwrap_or(0) };
    if plan.top {
        return vec![Geometry::Instances { flags: vk::GeometryFlagsKHR::empty(), data: instances }];
    }
    plan.geometries
        .iter()
        .map(|g| match g {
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
        })
        .collect()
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

/// Snapshot transforms at the call. Geometry and instance data stay on
/// the GPU and are resolved when the list is actually issued.
pub(crate) fn builds(list: usize, jobs: Vec<(u64, Option<Job>)>, elements: &[Element]) {
    let Some(shared) = crate::record::shared() else { return };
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
