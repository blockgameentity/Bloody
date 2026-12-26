//! Which `VkPipeline` objects are alive, by kind, and which handle replaced which.
//!
//! The NVIDIA driver keeps host memory per live pipeline: w116 (`VICTORY_PIPELINE_STORE=binary`)
//! grew the process's glibc `mmap` blocks (`mallinfo2.hblkhd`, which is the driver, our heap is
//! mimalloc) from 3.89 to 5.37 GB between 20 s and 60 s while `pipeline_binary.bytes_read` went
//! 1.72 -> 3.02 GB: about 1.13 bytes of host memory for each byte of imported binary, on top of
//! ~1.9 GB that is there from the start. This registry counts what is alive, so the next run
//! reads driver bytes per live pipeline (`pipelines.live.<kind>`, `pipelines.live.binary_bytes`,
//! `smaps.t<N>.own.*`) instead of inferring it.
//!
//! It also holds the *superseded* map: a fast-linked pipeline that an optimised relink replaced
//! is destroyed once no submission can name it (`victory_gpu::pipeline::vulkan::superseded`), and
//! a list recorded before that still names the old handle. [`redirect`] answers the replacement
//! at bind time, so such a list binds a live pipeline instead of a destroyed one.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use ash::vk;
use ash::vk::Handle;
use parking_lot::RwLock;

/// What a `VkPipeline` is, for the live counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LiveKind {
    /// GPL vertex-input interface.
    VertexInput,
    /// GPL pre-rasterization shaders (vertex / mesh).
    PreRaster,
    /// GPL fragment shader.
    Fragment,
    /// GPL fragment-output interface.
    Output,
    /// A fast link of library parts.
    Link,
    /// A link-time-optimised link (the relink).
    Optimized,
    /// A monolithic graphics pipeline (`VICTORY_GPL=0`, shapes that are not linked).
    Whole,
    /// A compute pipeline (plain, heap form included).
    Compute,
}

const KINDS: usize = 8;

impl LiveKind {
    pub const ALL: [LiveKind; KINDS] = [
        LiveKind::VertexInput,
        LiveKind::PreRaster,
        LiveKind::Fragment,
        LiveKind::Output,
        LiveKind::Link,
        LiveKind::Optimized,
        LiveKind::Whole,
        LiveKind::Compute,
    ];

    /// Its name in `pipelines.live.<name>`.
    pub fn name(self) -> &'static str {
        match self {
            LiveKind::VertexInput => "vertex_input",
            LiveKind::PreRaster => "pre_raster",
            LiveKind::Fragment => "fragment",
            LiveKind::Output => "output",
            LiveKind::Link => "link",
            LiveKind::Optimized => "optimized",
            LiveKind::Whole => "whole",
            LiveKind::Compute => "compute",
        }
    }
}

/// Per kind: made, destroyed, live pipelines that came from an imported binary, and the
/// imported binary bytes of the live ones.
static MADE: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static DESTROYED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static LIVE_BINARY: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static LIVE_BINARY_BYTES: AtomicU64 = AtomicU64::new(0);
static PEAK_LIVE: AtomicU64 = AtomicU64::new(0);

/// A pipeline of `kind` exists now. `binary_bytes` is what it was imported from (0: compiled or
/// made from the cache). `handle` takes over any redirect left for a destroyed pipeline that had
/// the same raw value: a driver reuses handles, and a stale redirect would send a bind of this
/// new pipeline somewhere else.
pub(crate) fn note_made(handle: vk::Pipeline, kind: LiveKind, binary_bytes: u64) {
    MADE[kind as usize].fetch_add(1, Relaxed);
    if binary_bytes > 0 {
        LIVE_BINARY[kind as usize].fetch_add(1, Relaxed);
        LIVE_BINARY_BYTES.fetch_add(binary_bytes, Relaxed);
    }
    PEAK_LIVE.fetch_max(live_total(), Relaxed);
    forget_redirect(handle.as_raw());
}

/// A pipeline of `kind` was destroyed.
pub(crate) fn note_destroyed(kind: LiveKind, binary_bytes: u64) {
    DESTROYED[kind as usize].fetch_add(1, Relaxed);
    if binary_bytes > 0 {
        LIVE_BINARY[kind as usize].fetch_sub(1, Relaxed);
        LIVE_BINARY_BYTES.fetch_sub(binary_bytes, Relaxed);
    }
}

/// Live pipelines of `kind` (made less destroyed).
pub fn live(kind: LiveKind) -> u64 {
    MADE[kind as usize].load(Relaxed).saturating_sub(DESTROYED[kind as usize].load(Relaxed))
}

fn live_total() -> u64 {
    LiveKind::ALL.iter().map(|k| live(*k)).sum()
}

/// `pipelines.*` counters: `live.<kind>`, `made.<kind>`, `destroyed.<kind>`, `live.binary.<kind>`
/// (live pipelines made from an imported binary), `live.binary_bytes`, `live.total`,
/// `live.peak`, `superseded.*`.
pub fn counts() -> Vec<(String, u64)> {
    let mut out = Vec::with_capacity(KINDS * 4 + 8);
    for kind in LiveKind::ALL {
        let name = kind.name();
        out.push((format!("pipelines.live.{name}"), live(kind)));
        out.push((format!("pipelines.made.{name}"), MADE[kind as usize].load(Relaxed)));
        out.push((format!("pipelines.destroyed.{name}"), DESTROYED[kind as usize].load(Relaxed)));
        out.push((format!("pipelines.live.binary.{name}"), LIVE_BINARY[kind as usize].load(Relaxed)));
    }
    out.push(("pipelines.live.binary_bytes".to_owned(), LIVE_BINARY_BYTES.load(Relaxed)));
    out.push(("pipelines.live.total".to_owned(), live_total()));
    out.push(("pipelines.live.peak".to_owned(), PEAK_LIVE.load(Relaxed)));
    out.push(("pipelines.superseded.entries".to_owned(), ENTRIES.load(Relaxed) as u64));
    out.push(("pipelines.superseded.redirected".to_owned(), REDIRECTED.load(Relaxed)));
    out
}

/// Old raw handle -> its replacement. Entries stay for the run (8 + 8 bytes each) and go when a
/// new pipeline gets the old raw value ([`note_made`]).
type SupersededMap = HashMap<u64, u64, crate::pipeline::U64BuildHasher>;
static SUPERSEDED: RwLock<Option<SupersededMap>> = RwLock::new(None);
/// `SUPERSEDED.len()`, so a bind with nothing superseded takes no lock.
static ENTRIES: AtomicUsize = AtomicUsize::new(0);
static REDIRECTED: AtomicU64 = AtomicU64::new(0);

/// `old` is being replaced by `new`: a bind of `old` from here on binds `new`. Chains collapse
/// (`a -> b`, then `b -> c` makes `a -> c`).
pub fn supersede(old: u64, new: u64) {
    if old == new || old == 0 || new == 0 {
        return;
    }
    let mut guard = SUPERSEDED.write();
    let map = guard.get_or_insert_with(|| HashMap::with_hasher(crate::pipeline::U64BuildHasher));
    for target in map.values_mut().filter(|t| **t == old) {
        *target = new;
    }
    map.insert(old, new);
    ENTRIES.store(map.len(), Relaxed);
    crate::target_layout::world_changed();
}

fn forget_redirect(raw: u64) {
    if ENTRIES.load(Relaxed) == 0 {
        return;
    }
    let mut guard = SUPERSEDED.write();
    if let Some(map) = guard.as_mut() {
        // Entries pointing *at* a reused value are stale too: whatever they meant is gone.
        let before = map.len();
        map.remove(&raw);
        map.retain(|_, target| *target != raw);
        if map.len() != before {
            ENTRIES.store(map.len(), Relaxed);
        }
    }
}

/// The pipeline a bind of `pipeline` should use: its replacement when it was superseded.
pub fn redirect(pipeline: vk::Pipeline) -> vk::Pipeline {
    if ENTRIES.load(Relaxed) == 0 {
        return pipeline;
    }
    match SUPERSEDED.read().as_ref().and_then(|m| m.get(&pipeline.as_raw())) {
        Some(&to) => {
            REDIRECTED.fetch_add(1, Relaxed);
            vk::Pipeline::from_raw(to)
        }
        None => pipeline,
    }
}

/// Clears the superseded map (test isolation: the statics are per process).
#[cfg(test)]
pub(crate) fn reset_for_test() {
    *SUPERSEDED.write() = None;
    ENTRIES.store(0, Relaxed);
    REDIRECTED.store(0, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    fn get(counts: &[(String, u64)], name: &str) -> u64 {
        counts.iter().find(|(n, _)| n == name).map(|(_, v)| *v).unwrap_or(u64::MAX)
    }

    #[test]
    fn live_is_made_less_destroyed_per_kind_and_binary_bytes_follow() {
        let _s = SERIAL.lock();
        let before = counts();
        note_made(vk::Pipeline::from_raw(0x1000), LiveKind::PreRaster, 1_400_000);
        note_made(vk::Pipeline::from_raw(0x2000), LiveKind::PreRaster, 0);
        note_made(vk::Pipeline::from_raw(0x3000), LiveKind::Compute, 2_000_000);
        let mid = counts();
        let d = |name: &str| get(&mid, name) - get(&before, name);
        assert_eq!(d("pipelines.live.pre_raster"), 2);
        assert_eq!(d("pipelines.live.binary.pre_raster"), 1);
        assert_eq!(d("pipelines.live.compute"), 1);
        assert_eq!(d("pipelines.live.binary_bytes"), 3_400_000);
        assert_eq!(d("pipelines.live.total"), 3);
        note_destroyed(LiveKind::PreRaster, 1_400_000);
        note_destroyed(LiveKind::Compute, 2_000_000);
        let end = counts();
        let d = |name: &str| get(&end, name) - get(&before, name);
        assert_eq!(d("pipelines.live.pre_raster"), 1);
        assert_eq!(d("pipelines.live.compute"), 0);
        assert_eq!(d("pipelines.live.binary_bytes"), 0);
        assert_eq!(d("pipelines.destroyed.compute"), 1);
        assert!(get(&end, "pipelines.live.peak") >= get(&end, "pipelines.live.total"));
        note_destroyed(LiveKind::PreRaster, 0);
    }

    #[test]
    fn a_bind_of_a_superseded_handle_gets_the_replacement_and_nothing_else_does() {
        let _s = SERIAL.lock();
        reset_for_test();
        let (fast, better, other) = (vk::Pipeline::from_raw(10), vk::Pipeline::from_raw(11), vk::Pipeline::from_raw(12));
        assert_eq!(redirect(fast), fast, "nothing superseded: no lock, same handle");
        supersede(fast.as_raw(), better.as_raw());
        assert_eq!(redirect(fast), better);
        assert_eq!(redirect(other), other);
        assert_eq!(redirect(vk::Pipeline::null()), vk::Pipeline::null());
        assert_eq!(get(&counts(), "pipelines.superseded.entries"), 1);
        reset_for_test();
    }

    #[test]
    fn a_chain_collapses_and_a_pipeline_that_reuses_a_dead_handle_is_not_redirected() {
        let _s = SERIAL.lock();
        reset_for_test();
        supersede(1, 2);
        supersede(2, 3);
        assert_eq!(redirect(vk::Pipeline::from_raw(1)), vk::Pipeline::from_raw(3), "a -> b -> c is a -> c");
        assert_eq!(redirect(vk::Pipeline::from_raw(2)), vk::Pipeline::from_raw(3));
        // The driver hands handle 1 to a new pipeline: binding it must bind it.
        note_made(vk::Pipeline::from_raw(1), LiveKind::Whole, 0);
        note_destroyed(LiveKind::Whole, 0);
        assert_eq!(redirect(vk::Pipeline::from_raw(1)), vk::Pipeline::from_raw(1));
        assert_eq!(redirect(vk::Pipeline::from_raw(2)), vk::Pipeline::from_raw(3), "unrelated entries stay");
        // A replacement whose raw value is reused loses the entries that pointed at it.
        note_made(vk::Pipeline::from_raw(3), LiveKind::Whole, 0);
        note_destroyed(LiveKind::Whole, 0);
        assert_eq!(redirect(vk::Pipeline::from_raw(2)), vk::Pipeline::from_raw(2));
        reset_for_test();
    }

    #[test]
    fn a_pipeline_is_never_superseded_by_itself_or_by_null() {
        let _s = SERIAL.lock();
        reset_for_test();
        supersede(5, 5);
        supersede(0, 5);
        supersede(5, 0);
        assert_eq!(get(&counts(), "pipelines.superseded.entries"), 0);
    }
}
