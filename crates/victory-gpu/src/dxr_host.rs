//! Host ray tracing at the builder's API boundary (`docs/rt-plan.md` 2.1,
//! step 2): with `VICTORY_HOST_RT=1` the title's four calls into
//! `XboxBvhBuilder.dll` (prebuild, batched build, batched rehydrate, copy)
//! are bound to the wrappers here. The rule is vodka's: all four or none.
//!
//! The loader binds imports one at a time, so the decision is made at the
//! first call, not at binding: the host answers only when all four imports
//! were seen *and* the device has `VK_KHR_acceleration_structure` and
//! `VK_KHR_ray_query` ([`Mode`]). Otherwise every wrapper calls what the
//! import would have been bound to without this switch (the DLL's method,
//! or [`crate::dxr`]'s compacted-size wrapper), so a Pascal card or a build
//! with a missing symbol runs exactly as with the switch off.
//!
//! In host mode the prebuild is answered with the host device's sizes
//! (`vkGetAccelerationStructureBuildSizesKHR` of [`crate::dxr_vk::plan`]),
//! so the title sizes its arena, caps and scratch in host bytes; inputs the
//! host does not build are answered 0, the title's "no structure". Builds,
//! rehydrates and copies are parsed, planned and handed to
//! [`crate::dxr_record`]; the builder's compute programs never run.
//!
//! Ported in shape from vodka (<https://github.com/skuza-oss/vodka>, GPL-3.0
//! like this project): `apps/larp/src/run.rs` `bvh_builder` and
//! `crates/larp-gpu/src/bvh.rs` (the four entry points), `rt.rs` `prebuild`
//! (host sizes, scratch at least 256 bytes for a structure that is built).

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::dxr::{self, Inputs, INPUTS_BYTES};
use crate::dxr_vk::{self, Options};

/// D3D12 / Vulkan shared acceleration-structure build flag bits.
const AS_FLAG_ALLOW_UPDATE: u32 = 0x1;
const AS_FLAG_ALLOW_COMPACTION: u32 = 0x2;
const AS_FLAG_MINIMIZE_MEMORY: u32 = 0x10;

/// Whether `VICTORY_VRAM_COMPACT_4K=1` is active for host RT builds/copies.
pub fn compact_4k() -> bool {
    victory_vulkan::vram_ledger::compact_4k()
}

/// Under `compact`, static (non-updatable) bottom-level acceleration structures
/// are promoted with `ALLOW_COMPACTION | MINIMIZE_MEMORY` so the existing
/// query/copy compaction path in `dxr_record` shrinks BLAS storage and build
/// scratch without ever touching updatable BLASes or top-level structures.
pub fn compact_flags(inputs: &Inputs, compact: bool) -> (Inputs, bool) {
    if !compact || inputs.top || (inputs.flags & AS_FLAG_ALLOW_UPDATE) != 0 {
        return (*inputs, false);
    }
    let extra = AS_FLAG_ALLOW_COMPACTION | AS_FLAG_MINIMIZE_MEMORY;
    let changed = (inputs.flags & extra) != extra;
    let mut out = *inputs;
    out.flags |= extra;
    (out, changed)
}

/// Tracks title addresses holding static compactable BLASes so a later
/// `CopyRaytracingAccelerationStructure(..., Clone)` can be upgraded to
/// `CopyMode::Compact` safely under `VICTORY_VRAM_COMPACT_4K=1`.
#[derive(Default)]
struct CompactSet {
    static_blas: BTreeSet<u64>,
}

impl CompactSet {
    fn note_build(&mut self, dest: u64, inputs: &Inputs) {
        if dest == 0 {
            return;
        }
        if !inputs.top && (inputs.flags & AS_FLAG_ALLOW_UPDATE) == 0 && (inputs.flags & AS_FLAG_ALLOW_COMPACTION) != 0 {
            self.static_blas.insert(dest);
        } else {
            self.static_blas.remove(&dest);
        }
    }

    fn resolve_copy(&mut self, dest: u64, source: u64, mode: CopyMode, compact: bool) -> (CopyMode, bool) {
        if !compact {
            return (mode, false);
        }
        if mode == CopyMode::Clone && self.static_blas.contains(&source) {
            if dest != 0 {
                // Destination holds the compacted BLAS; do not re-compact it unnecessarily.
                self.static_blas.remove(&dest);
            }
            return (CopyMode::Compact, true);
        }
        if dest != 0 {
            self.static_blas.remove(&dest);
        }
        (mode, false)
    }
}

static COMPACT_SET: Mutex<Option<CompactSet>> = Mutex::new(None);

/// Records batch scratch demand (`sum` vs `max` single element) directly from
/// raw 80-byte element bytes via Blood `dxr_fast::scratch_stats` when enabled.
fn record_batch_scratch_stats(bytes: &[u8], n: usize) {
    let scalar = || {
        bytes.as_chunks::<{ dxr::ELEMENT_BYTES }>().0.iter().take(n).fold((0u64, 0u64), |(s, p), b| {
            let v = u64::from_le_bytes(b[40..48].try_into().unwrap());
            (s.saturating_add(v), p.max(v))
        })
    };
    let (sum, peak) = if n >= 8 && victory_blood::dxr_fast::enabled() {
        victory_blood::dxr_fast::scratch_stats(bytes, n).unwrap_or_else(scalar)
    } else {
        scalar()
    };
    if sum > peak {
        count(C::ScratchSumBytes, sum);
        count(C::ScratchPeakBytes, peak);
        count(C::ScratchSavedBytes, sum.saturating_sub(peak));
    }
}

/// `VICTORY_HOST_RT`'s meaning: default ON unless explicitly disabled
/// (`VICTORY_HOST_RT=0|off|false`) or ray tracing is off (`VICTORY_RAYTRACING=0|off|false`).
pub fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Whether the four builder calls are bound to the wrappers here.
/// Non-RT GPUs (e.g. Pascal) still fall back to passthrough in [`mode`].
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_enabled(std::env::var("VICTORY_HOST_RT").ok().as_deref())
            && parse_enabled(std::env::var("VICTORY_RAYTRACING").ok().as_deref())
    })
}

/// The four calls, by the prefix of their decorated names (the class and
/// method; the argument types follow).
pub const SYMBOLS: [&str; 4] = [
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@",
];
const PREBUILD: usize = 0;
const BUILD: usize = 1;
const REHYDRATE: usize = 2;
const COPY: usize = 3;

/// Which of [`SYMBOLS`] a decorated name is.
pub fn which(symbol: &str) -> Option<usize> {
    SYMBOLS.iter().position(|prefix| symbol.starts_with(prefix))
}

/// What each import would be bound to without host ray tracing.
static FALLBACK: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// Bytes of one rehydrate element: the destination, the 24-byte inputs at 8,
/// the dehydrated source at 0x20 (not read: the host builds from the
/// descriptions, as vodka does), 8 bytes more.
pub const REHYDRATE_BYTES: usize = 48;

/// One element of `RehydrateRaytracingAccelerationStructureBatched2X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rehydrate {
    pub dest: u64,
    pub inputs: Inputs,
    pub source: u64,
}

impl Rehydrate {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < REHYDRATE_BYTES {
            return None;
        }
        let q = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        Some(Self { dest: q(0), inputs: Inputs::parse(&bytes[8..8 + INPUTS_BYTES])?, source: q(0x20) })
    }
}

/// D3D12's copy modes the title uses: clone (0) and compact (1). Any other
/// is made a clone and counted (vodka's rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyMode {
    Clone,
    Compact,
    Other(u32),
}

impl CopyMode {
    pub fn of(mode: u32) -> Self {
        match mode {
            0 => Self::Clone,
            1 => Self::Compact,
            m => Self::Other(m),
        }
    }
}

/// The decision made at the first call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The host answers all four.
    Host,
    /// Not all four imports were bound to wrappers here.
    MissingSymbol,
    /// The device has no acceleration structure or no ray query (or no
    /// device): ray tracing is off, as on Pascal.
    NoDevice,
}

/// The decision for `seen` imports (a bit each) and the device's offer.
pub fn decide(seen: [bool; 4], structures: bool, ray_query: bool) -> Mode {
    if !seen.iter().all(|&s| s) {
        Mode::MissingSymbol
    } else if !(structures && ray_query) {
        Mode::NoDevice
    } else {
        Mode::Host
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let seen = std::array::from_fn(|k| FALLBACK[k].load(Ordering::Acquire) != 0);
        let rt = crate::record::shared().map(|q| q.device().extensions.ray_tracing);
        victory_shader::rt_sites::cut::listed::set_position_fetch(rt.is_some_and(|r| r.position_fetch));
        let mode = decide(seen, rt.is_some_and(|r| r.acceleration_structure), rt.is_some_and(|r| r.ray_query));
        match mode {
            Mode::Host => tracing::info!(
                "host ray tracing: the builder's prebuild, build, rehydrate and copy are answered by the host device"
            ),
            other => tracing::warn!(
                ?other,
                "host ray tracing asked for (VICTORY_HOST_RT=1) but not used: the builder's calls run as without it"
            ),
        }
        mode
    })
}

/// Options for the plans of this device.
fn options() -> Options {
    let fetch = crate::record::shared().is_some_and(|q| q.device().extensions.ray_tracing.position_fetch);
    Options { position_fetch: fetch, ..Options::default() }
}

/// Counters (`dxr.*` in `counters-*.json`).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    PrebuildTop,
    PrebuildBottom,
    PrebuildRefused,
    PrebuildStream,
    Builds,
    BuildElements,
    Rehydrates,
    RehydrateElements,
    Copies,
    CopyOtherMode,
    Refused,
    Unreadable,
    /// Counted after successful queue submission.
    Recorded,
    NotRecorded,
    /// Structure views stamped (`dxr_view`), those left without a cell (none free,
    /// no memory, or async compute), and structures the cell could not be made to name.
    ViewsStamped,
    ViewsNoCell,
    ViewsAsync,
    OverBudget,
    AllocFailed,
    Unpublished,
    /// Instance records of the top levels read back (`dxr_record::tally`):
    /// with a structure, without one, with a transform that has no inverse,
    /// and with address 0.
    InstancesResolved,
    InstancesMissed,
    InstancesDegenerate,
    InstancesEmpty,
    /// Top levels submitted with a count, those read back, the frames that
    /// had one of them, and counts the pass did not write.
    InstanceBuilds,
    InstanceBuildsRead,
    InstanceFrames,
    InstanceTallyBad,
    /// Host structures retired due to title allocation release tracking, and
    /// their storage bytes queued for reclamation.
    Released,
    ReleasedBytes,
    /// `VICTORY_VRAM_COMPACT_4K=1` BLAS compaction and scratch-reuse telemetry.
    Compact4kOn,
    CompactPromoted,
    CopyPromoted,
    PrebuildScratchBytes,
    ScratchSumBytes,
    ScratchPeakBytes,
    ScratchSavedBytes,
}
const NAMES: [&str; 37] = [
    "prebuild_top",
    "prebuild_bottom",
    "prebuild_refused",
    "prebuild_stream",
    "build_calls",
    "build_elements",
    "rehydrate_calls",
    "rehydrate_elements",
    "copy_calls",
    "copy_other_mode",
    "refused",
    "unreadable",
    "recorded",
    "not_recorded",
    "views_stamped",
    "views_no_cell",
    "views_async_compute",
    "over_budget",
    "alloc_failed",
    "unpublished",
    "instances_resolved",
    "instances_missed",
    "instances_degenerate",
    "instances_empty",
    "instance_builds",
    "instance_builds_read",
    "instance_frames",
    "instance_tally_bad",
    "released",
    "released_bytes",
    "compact_4k_on",
    "compact_promoted",
    "copy_promoted",
    "prebuild_scratch_bytes",
    "scratch_sum_bytes",
    "scratch_peak_bytes",
    "scratch_saved_bytes",
];
static COUNTS: [AtomicU64; 37] = [const { AtomicU64::new(0) }; 37];

pub(crate) fn count(c: C, n: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&COUNTS) {
        out.push((format!("dxr.{name}"), v.load(Ordering::Relaxed)));
    }
}

/// The host's answer for `inputs` and their geometry descriptions: (result,
/// scratch, update scratch). 0s for inputs that are not built. `sizes` is the
/// device query ([`victory_vulkan::accel::build_sizes`] in a run).
pub fn prebuild_answer(
    inputs: &Inputs,
    geometries: &[dxr::Geometry],
    options: &Options,
    sizes: impl FnOnce(&dxr_vk::BuildPlan) -> Option<victory_vulkan::accel::Sizes>,
) -> Result<[u64; 3], dxr_vk::Refusal> {
    let plan = dxr_vk::plan(inputs, geometries, options)?;
    let Some(s) = sizes(&plan) else { return Ok([0; 3]) };
    // A scratch of 0 is the title's word for no structure as much as a result
    // of 0: a structure the host builds is told at least 256 bytes.
    let scratch = if s.result > 0 { s.scratch.max(256) } else { s.scratch };
    Ok([s.result, scratch, s.update_scratch])
}

type PrebuildFn = extern "win64" fn(*mut c_void, *const c_void, *const c_void, *mut u64);
type BuildFn = extern "win64" fn(*mut c_void, *mut c_void, u32, *const c_void);
type RehydrateFn = extern "win64" fn(*mut c_void, *mut c_void, u32, *const c_void, *const u64) -> i32;
type CopyFn = extern "win64" fn(*mut c_void, *mut c_void, u64, u64, u32);

fn fallback<F: Copy>(k: usize) -> Option<F> {
    let at = FALLBACK[k].load(Ordering::Acquire);
    // SAFETY: what the title's import would have been bound to, of the
    // signature its symbol names.
    (at != 0).then(|| unsafe { std::mem::transmute_copy::<usize, F>(&at) })
}

/// `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info)`.
extern "win64" fn prebuild(this: *mut c_void, inputs: *const c_void, stream: *const c_void, info: *mut u64) {
    if mode() != Mode::Host {
        if let Some(f) = fallback::<PrebuildFn>(PREBUILD) {
            f(this, inputs, stream, info);
        }
        return;
    }
    if !stream.is_null() {
        count(C::PrebuildStream, 1);
    }
    let read = dxr::title_bytes(inputs as u64, INPUTS_BYTES).as_deref().and_then(Inputs::parse);
    let compact = compact_4k();
    let answer = read.and_then(|i| Some((i, dxr::geometries(&i)?))).map(|(i, g)| {
        let (i, promoted) = compact_flags(&i, compact);
        if promoted {
            count(C::CompactPromoted, 1);
        }
        let options = options();
        let sized = prebuild_answer(&i, &g, &options, |plan| {
            let device = crate::record::shared()?.device();
            let (geometries, primitives) = crate::dxr_record::stand_in_geometries(plan);
            victory_vulkan::accel::build_sizes(device, plan.top, plan.flags, &geometries, &primitives)
        });
        count(if i.top { C::PrebuildTop } else { C::PrebuildBottom }, 1);
        let out = sized.unwrap_or_else(|_| {
            count(C::PrebuildRefused, 1);
            [0; 3]
        });
        if out[1] > 0 {
            count(C::PrebuildScratchBytes, out[1]);
        }
        out
    });
    let answer = answer.unwrap_or_else(|| {
        count(C::Unreadable, 1);
        [0; 3]
    });
    if !info.is_null() {
        // SAFETY: the title's out-parameter, 24 bytes for the answer.
        unsafe { info.cast::<[u64; 3]>().write_unaligned(answer) };
    }
}

/// `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`.
extern "win64" fn build(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void) {
    if mode() != Mode::Host {
        if let Some(f) = fallback::<BuildFn>(BUILD) {
            f(this, list, n, descs);
        }
        return;
    }
    count(C::Builds, 1);
    let Some(bytes) = dxr::title_bytes(descs as u64, dxr::ELEMENT_BYTES * (n as usize).min(4096)) else {
        count(C::Unreadable, 1);
        return;
    };
    let raw_count = bytes.len() / dxr::ELEMENT_BYTES;
    record_batch_scratch_stats(&bytes, raw_count);
    let elements: Vec<dxr::Element> = bytes
        .as_chunks::<{ dxr::ELEMENT_BYTES }>()
        .0
        .iter()
        .filter_map(|b| dxr::Element::parse(b))
        .collect();
    count(C::BuildElements, elements.len() as u64);
    let jobs = elements
        .iter()
        .map(|e| (e.desc.dest, job(e.desc.dest, &e.desc.inputs, e.desc.source, e.desc.scratch, false)))
        .collect();
    crate::dxr_record::builds(list as usize, jobs, &elements);
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions (the DLL answers an HRESULT; the
/// host does not read the dehydrated source and answers S_OK).
extern "win64" fn rehydrate(this: *mut c_void, list: *mut c_void, n: u32, descs: *const c_void, cpu: *const u64) -> i32 {
    if mode() != Mode::Host {
        return fallback::<RehydrateFn>(REHYDRATE).map_or(0, |f| f(this, list, n, descs, cpu));
    }
    count(C::Rehydrates, 1);
    let Some(bytes) = dxr::title_bytes(descs as u64, REHYDRATE_BYTES * (n as usize).min(4096)) else {
        count(C::Unreadable, 1);
        return 0;
    };
    let elements: Vec<Rehydrate> = bytes
        .as_chunks::<REHYDRATE_BYTES>()
        .0
        .iter()
        .filter_map(|b| Rehydrate::parse(b))
        .collect();
    count(C::RehydrateElements, elements.len() as u64);
    let jobs = elements.iter().filter(|e| e.dest != 0).map(|e| (e.dest, job(e.dest, &e.inputs, 0, 0, true))).collect();
    crate::dxr_record::builds(list as usize, jobs, &[]);
    0
}

/// `CopyRaytracingAccelerationStructure(list, dest, source, mode)`.
extern "win64" fn copy(this: *mut c_void, list: *mut c_void, dest: u64, source: u64, mode_word: u32) {
    if mode() != Mode::Host {
        if let Some(f) = fallback::<CopyFn>(COPY) {
            f(this, list, dest, source, mode_word);
        }
        return;
    }
    count(C::Copies, 1);
    let raw_mode = CopyMode::of(mode_word);
    if matches!(raw_mode, CopyMode::Other(_)) {
        count(C::CopyOtherMode, 1);
    }
    let compact = compact_4k();
    let (mode, promoted) = COMPACT_SET
        .lock()
        .get_or_insert_with(CompactSet::default)
        .resolve_copy(dest, source, raw_mode, compact);
    if promoted {
        count(C::CopyPromoted, 1);
    }
    crate::dxr_record::copy(list as usize, dest, source, mode);
}

/// One structure to build: its plan, where, and from what.
#[derive(Clone, Debug)]
pub struct Job {
    pub dest: u64,
    pub plan: dxr_vk::BuildPlan,
    /// An update's source (title address), else 0.
    pub source: u64,
    /// The title's scratch (unused by phase A: the host has its own).
    pub scratch: u64,
    pub rehydrate: bool,
}

fn job(dest: u64, inputs: &Inputs, source: u64, scratch: u64, rehydrate: bool) -> Option<Job> {
    // The instance patch pass expects contiguous 64-byte records.
    if inputs.top && inputs.pointers {
        crate::dxr_record::refused(dest, "refused: instances given as pointers");
        count(C::Refused, 1);
        return None;
    }
    let mut inputs = *inputs;
    if rehydrate {
        // A rehydrate is a full build.
        inputs.flags &= !0x20;
    }
    let compact = compact_4k();
    if compact {
        COUNTS[C::Compact4kOn as usize].store(1, Ordering::Relaxed);
    }
    let (inputs, promoted) = compact_flags(&inputs, compact);
    if promoted {
        count(C::CompactPromoted, 1);
    }
    if compact {
        COMPACT_SET
            .lock()
            .get_or_insert_with(CompactSet::default)
            .note_build(dest, &inputs);
    }
    let Some(geometries) = dxr::geometries(&inputs) else {
        crate::dxr_record::refused(dest, "its geometry descriptions are unreadable");
        count(C::Unreadable, 1);
        return None;
    };
    match dxr_vk::plan(&inputs, &geometries, &options()) {
        Ok(plan) => Some(Job { dest, plan, source, scratch, rehydrate }),
        Err(why) => {
            crate::dxr_record::refused(dest, format!("refused: {why:?}"));
            count(C::Refused, 1);
            None
        }
    }
}

/// The address to bind for `symbol`, when host ray tracing is asked for and
/// it is one of the four. `bound` is what it is bound to without the switch
/// (the DLL's `real`, or [`crate::dxr`]'s wrapper of it).
pub fn hook(symbol: &str, bound: usize) -> Option<usize> {
    if !enabled() {
        return None;
    }
    let k = which(symbol)?;
    FALLBACK[k].store(bound, Ordering::Release);
    tracing::info!(symbol, "host ray tracing: the builder's method is bound to the host's");
    Some(match k {
        PREBUILD => prebuild as *const () as usize,
        BUILD => build as *const () as usize,
        REHYDRATE => rehydrate as *const () as usize,
        _ => copy as *const () as usize,
    })
}

#[cfg(test)]
#[path = "dxr_host_tests.rs"]
mod tests;
