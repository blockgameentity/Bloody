//! Who reads what the `bvh_skinning` kernels write? The safety net of `VICTORY_SKIP_BVH_SKINNING` (default `auto`).
//!
//! The `bvh_skinning:CSComputeSkinning*Velocity` kernels (w122: 14 ms of 102 ms GPU per frame, every input a
//! host-memory view read over PCIe) write the skinned float3 positions (stride 12, ~37.7 MB) and, through
//! bindless typed UAVs, packed normals that the title hands to `BuildRaytracingAccelerationStructure`. The
//! raster path skins in `ped_skinning_cs:*` (`skin_alloc.rs`) and in the vertex/mesh programs. With ray tracing
//! off nothing builds a BVH, so the kernels are dropped (`pipeline::pc_graphics::skip_bvh_skinning`).
//!
//! That conclusion rests on the title's data flow, which no existing dump covers for every program. This module
//! checks it on the run itself, on census frames (`placement`: one frame in 16, one draw in 8): every
//! `bvh_skinning` dispatch registers its written ranges (the views are resolved before the dispatch is dropped,
//! so a skipped producer still names its output), and every other dispatch or sampled draw is tested against
//! them. A consumer sets [`consumed`]; in `auto` mode the kernels then run again from the next bind on.
//! Not covered: vertex/index buffers bound through the input assembler, `CopyBufferRegion` sources and
//! the typed UAVs reached through the resource heap (they are written by the same dispatches as the positions).
//!
//! Counters `bvh_audit.{producer_dispatches,ranges,consumer_dispatches,consumer_draws,checked,consumed}`; log lines
//! `bvh-audit|consumer ...` (first [`LOGGED`] distinct consumers). `VICTORY_BVH_AUDIT=1` runs the audit with the
//! kernels left running (`VICTORY_SKIP_BVH_SKINNING=0`): the A/B side that proves "no consumer" with real data.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

/// Producer ranges kept (merged when they touch).
const KEEP: usize = 256;
/// A range not written for this many frames is dropped (the title reuses the memory for something else).
const STALE_FRAMES: u64 = 2400;
/// Distinct consumers logged.
const LOGGED: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    start: u64,
    end: u64,
    seen: u64,
}

static RANGES: Mutex<Vec<Range>> = Mutex::new(Vec::new());
static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static CONSUMED: AtomicBool = AtomicBool::new(false);
static PRODUCERS: AtomicU64 = AtomicU64::new(0);
static CONSUMER_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static CONSUMER_DRAWS: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// `(list, hash)` of the last compute bind on this thread: no lock and no allocation per bind.
    static COMPUTE: Cell<(usize, [u8; 16])> = const { Cell::new((0, [0; 16])) };
    /// `(list, vertex-or-mesh hash, pixel hash)` of the last graphics bind on this thread.
    static GRAPHICS: Cell<(usize, [u8; 16], [u8; 16])> = const { Cell::new((0, [0; 16], [0; 16])) };
}

fn hash16(hash: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    if hash.len() == 16 {
        out.copy_from_slice(hash.as_bytes());
    }
    out
}

fn hash_str(h: &[u8; 16]) -> &str {
    std::str::from_utf8(h).unwrap_or("")
}

/// How `VICTORY_SKIP_BVH_SKINNING` is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `0`: the kernels run.
    Off,
    /// `1`: always dropped with ray tracing off (the old opt-in).
    On,
    /// Unset or `auto`: dropped until the audit sees a consumer.
    Auto,
}

pub(crate) fn mode_from(v: Option<&str>) -> Mode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => Mode::Off,
        Some("1" | "on" | "true") => Mode::On,
        _ => Mode::Auto,
    }
}

pub(crate) fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| mode_from(std::env::var("VICTORY_SKIP_BVH_SKINNING").ok().as_deref()))
}

/// Whether a consumer of the kernels' output was seen.
pub(crate) fn consumed() -> bool {
    CONSUMED.load(Relaxed)
}

/// Whether the kernels are dropped now (ray tracing off is the caller's test).
pub(crate) fn skipping() -> bool {
    match mode() {
        Mode::Off => false,
        Mode::On => true,
        // No census, no net: `auto` then runs the kernels as before.
        Mode::Auto => crate::placement::census_enabled() && !consumed(),
    }
}

fn active() -> bool {
    static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *A.get_or_init(|| mode() != Mode::Off || std::env::var("VICTORY_BVH_AUDIT").is_ok_and(|v| v.trim() == "1"))
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("bvh_audit.producer_dispatches".into(), PRODUCERS.load(Relaxed)));
    out.push(("bvh_audit.ranges".into(), RANGES.lock().len() as u64));
    out.push(("bvh_audit.consumer_dispatches".into(), CONSUMER_DISPATCHES.load(Relaxed)));
    out.push(("bvh_audit.consumer_draws".into(), CONSUMER_DRAWS.load(Relaxed)));
    out.push(("bvh_audit.checked".into(), CHECKED.load(Relaxed)));
    out.push(("bvh_audit.consumed".into(), u64::from(consumed())));
}

/// A compute pipeline was bound on `list`.
#[inline]
pub(crate) fn note_compute_bind(list: usize, hash: &str) {
    if active() {
        COMPUTE.set((list, hash16(hash)));
    }
}

/// A graphics pipeline was bound on `list`.
#[inline]
pub(crate) fn note_graphics_bind<'a>(list: usize, stages: impl Iterator<Item = (&'a str, &'a str)>) {
    if !active() {
        return;
    }
    let (mut first, mut pixel) = ([0u8; 16], [0u8; 16]);
    for (stage, hash) in stages {
        match stage {
            "pixel" => pixel = hash16(hash),
            "mesh" | "vertex" => first = hash16(hash),
            _ => {}
        }
    }
    GRAPHICS.set((list, first, pixel));
}

/// Adds `[start, start + len)` seen at `frame`, merging what it touches; the oldest is dropped past [`KEEP`].
fn add_range(ranges: &mut Vec<Range>, start: u64, len: u64, frame: u64) {
    let (mut lo, mut hi) = (start, start.saturating_add(len));
    ranges.retain_mut(|r| {
        if r.start <= hi && lo <= r.end {
            lo = lo.min(r.start);
            hi = hi.max(r.end);
            false
        } else {
            frame.saturating_sub(r.seen) < STALE_FRAMES
        }
    });
    ranges.push(Range { start: lo, end: hi, seen: frame });
    if ranges.len() > KEEP {
        if let Some(old) = ranges.iter().enumerate().min_by_key(|(_, r)| r.seen).map(|(i, _)| i) {
            ranges.swap_remove(old);
        }
    }
}

/// The first view of `views` (address, bytes) that overlaps a range, with that range.
fn first_overlap(ranges: &[Range], views: &[(u64, u64)]) -> Option<((u64, u64), Range)> {
    views.iter().filter(|&&(a, n)| n != 0 && a >= 0x10000).find_map(|&(a, n)| {
        let end = a.saturating_add(n);
        ranges.iter().find(|r| a < r.end && r.start < end).map(|r| ((a, n), *r))
    })
}

/// A program that may legitimately read the kernels' output: the kernels themselves and ray tracing (BVH
/// builders have no name in the archive).
fn exempt(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(n) => crate::pipeline::pc_graphics::is_bvh_skinning_name(n) || crate::pipeline::pc_graphics::is_skipped_when_rt_off(n),
    }
}

fn note_consumer(kind: &str, what: String, view: (u64, u64), producer: Range) {
    CONSUMED.store(true, Relaxed);
    let mut said = SAID.lock();
    let said = said.get_or_insert_with(HashSet::new);
    if said.len() < LOGGED && said.insert(format!("{kind} {what}")) {
        tracing::warn!(
            "bvh-audit|consumer kind={kind} {what} view={:#x}+{} overlaps bvh_skinning output {:#x}..{:#x}: \
             VICTORY_SKIP_BVH_SKINNING=auto runs the kernels from now on",
            view.0,
            view.1,
            producer.start,
            producer.end
        );
    }
}

/// A compute dispatch of `list` on a census frame resolved these views.
pub(crate) fn on_dispatch(list: usize, writes: &[(u64, u64)], reads: &[(u64, u64)]) {
    if !active() {
        return;
    }
    let (bound, hash) = COMPUTE.get();
    if bound != list {
        return;
    }
    let hash = hash_str(&hash);
    let name = victory_shaders::names::name_of(hash);
    let frame = crate::frame::current();
    if name.as_deref().is_some_and(crate::pipeline::pc_graphics::is_bvh_skinning_name) {
        register();
        PRODUCERS.fetch_add(1, Relaxed);
        let mut ranges = RANGES.lock();
        for &(a, n) in writes.iter().filter(|&&(a, n)| n != 0 && a >= 0x10000) {
            add_range(&mut ranges, a, n, frame);
        }
        return;
    }
    if exempt(name.as_deref()) {
        return;
    }
    CHECKED.fetch_add(1, Relaxed);
    let hit = {
        let ranges = RANGES.lock();
        first_overlap(&ranges, writes).or_else(|| first_overlap(&ranges, reads))
    };
    if let Some((view, producer)) = hit {
        CONSUMER_DISPATCHES.fetch_add(1, Relaxed);
        note_consumer("dispatch", format!("{hash}({})", name.unwrap_or_default()), view, producer);
    }
}

/// A sampled draw of `list` on a census frame resolved these read views.
pub(crate) fn on_draw(list: usize, reads: &[(u64, u64)]) {
    if !active() {
        return;
    }
    CHECKED.fetch_add(1, Relaxed);
    let hit = first_overlap(&RANGES.lock(), reads);
    if let Some((view, producer)) = hit {
        let (bound, first, pixel) = GRAPHICS.get();
        let what = if bound == list {
            format!("{} + {}", label(&first), label(&pixel))
        } else {
            "list unknown".into()
        };
        CONSUMER_DRAWS.fetch_add(1, Relaxed);
        note_consumer("draw", what, view, producer);
    }
}

fn label(h: &[u8; 16]) -> String {
    victory_shaders::names::label(hash_str(h))
}

#[cfg(test)]
#[path = "bvh_audit_tests.rs"]
mod tests;
