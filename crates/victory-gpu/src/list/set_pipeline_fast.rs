//! Thread-local graphics pipeline bind memoization for `VICTORY_RECORD_FAST_V3=1`.
//!
//! `pipeline/vulkan/kept.rs` (`VICTORY_BIND_KEY_CACHE=1`) is OFF by default, so
//! `set_pipeline.key` re-runs `graphics_key` (`xxh3_128` over a 512-byte buffer)
//! and looks up the global `MADE` map on every graphics bind (~1.1–1.9 ms/f on crit).
//!
//! When `VICTORY_RECORD_FAST_V3=1` is enabled, this cache memoizes:
//! `(shaders Arc ptr, formats Arc ptr, topology, depth_used, dual, int_inputs, elements_len)`
//! -> `Command::BindPipeline`, keeping `Arc` references alive in the slot so neither
//! address can be recycled while cached.
//!
//! Soundness invariants:
//! - Only caches `Some(Command::BindPipeline { .. })` when `!skipped`,
//!   `!ab::variants::on()`, `draw.quad_bits.is_none()`, and `formats.0.len() <= 8`.
//! - Refreshes entries after `max_ttl_frames()` (<= 64 frames, safely below
//!   `cold_evict`'s 300/600-frame thresholds) so optimised relinks are picked up and
//!   evicted pipelines reload through the normal `Slot::ready_command()` path.
//! - Callers already resolved vignette swaps (`effective_shaders`) and policy skips.
//! - Note: memo hits bypass `bind_command`, so `pipeline::counters::lookup()` is not
//!   incremented on hits (kept separate so `pipeline/*` stays untouched).

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use victory_vulkan::stream::Command;

use crate::pipeline::draw_state::{Formats, Shaders, State};

const CACHE_LEN: usize = 512;
const CACHE_MASK: usize = CACHE_LEN - 1;
const MAX_TARGETS: usize = 8;
const MAX_TTL_FRAMES: u64 = 64;

struct Entry {
    shaders: Shaders,
    formats: Arc<Formats>,
    topology: u32,
    int_inputs: u32,
    elements_len: usize,
    depth_used: bool,
    dual: bool,
    refreshed_frame: u64,
    command: Command,
}

type Table = Box<[Option<Entry>]>;

thread_local! {
    /// Heap-boxed direct-mapped cache (keeps `PT_TLS` at 8 bytes).
    static CACHE: RefCell<Option<Table>> = const { RefCell::new(None) };
}

/// Safe refresh TTL in frames, bounded below both steady and pressure cold-evict ages.
#[inline]
fn max_ttl_frames() -> u64 {
    static TTL: OnceLock<u64> = OnceLock::new();
    *TTL.get_or_init(|| {
        let parse = |name: &str, default: u64| -> u64 {
            match std::env::var(name).ok().as_deref().map(str::trim) {
                None | Some("") => default,
                Some(v) => v.parse::<u64>().unwrap_or(default),
            }
        };
        let steady = parse("VICTORY_PIPELINE_COLD_EVICT_FRAMES", 600);
        let pressure = parse("VICTORY_PIPELINE_COLD_EVICT_PRESSURE_FRAMES", 300);
        let min_evict = match (steady, pressure) {
            (0, 0) => return MAX_TTL_FRAMES,
            (0, p) => p,
            (s, 0) => s,
            (s, p) => s.min(p),
        };
        (min_evict / 4).clamp(1, MAX_TTL_FRAMES)
    })
}

#[inline]
fn slot_of(shaders_ptr: *const (), formats_ptr: *const (), topology: u32) -> usize {
    let h = (shaders_ptr as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (formats_ptr as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(topology).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h >> 32) ^ h) as usize & CACHE_MASK
}

#[derive(Clone, Copy)]
struct Probe {
    topology: u32,
    int_inputs: u32,
    elements_len: usize,
    depth_used: bool,
    dual: bool,
    idx: usize,
}

#[inline]
fn probe_of<'a>(
    draw: &'a State,
    shaders: &Shaders,
    skipped: bool,
) -> Option<(&'a Arc<Formats>, Probe)> {
    if !super::roots::fast_v3::enabled()
        || skipped
        || shaders.is_empty()
        || draw.quad_bits.is_some()
        || crate::ab::variants::on()
    {
        return None;
    }
    let formats = draw.formats.as_ref()?;
    if formats.0.len() > MAX_TARGETS {
        return None;
    }
    debug_assert!(
        crate::pipeline::pc_graphics::effective_shaders_opt(shaders).is_none(),
        "set_pipeline_fast caller must pass vignette-resolved shaders"
    );
    let topology = draw.topology_class();
    let depth_used = formats.1.is_some() && crate::pipeline::dynamic::uses_depth(draw);
    let dual = crate::pipeline::dual_source::wanted(draw);
    let idx = slot_of(
        Arc::as_ptr(shaders).cast::<()>(),
        Arc::as_ptr(formats).cast::<()>(),
        topology,
    );
    Some((
        formats,
        Probe {
            topology,
            int_inputs: draw.int_inputs,
            elements_len: draw.elements.len(),
            depth_used,
            dual,
            idx,
        },
    ))
}

#[inline]
fn matches_entry(e: &Entry, shaders: &Shaders, formats: &Arc<Formats>, p: &Probe, frame: u64, ttl: u64) -> bool {
    Arc::ptr_eq(&e.shaders, shaders)
        && Arc::ptr_eq(&e.formats, formats)
        && e.topology == p.topology
        && e.int_inputs == p.int_inputs
        && e.elements_len == p.elements_len
        && e.depth_used == p.depth_used
        && e.dual == p.dual
        && frame >= e.refreshed_frame
        && frame - e.refreshed_frame < ttl
}

/// Attempts a lock-free TLS memo hit for the graphics bind of `(shaders, draw)`.
#[inline]
pub(super) fn try_bind(draw: &State, shaders: &Shaders, skipped: bool) -> Option<Command> {
    try_bind_at(draw, shaders, skipped, crate::frame::current(), max_ttl_frames())
}

#[inline]
fn try_bind_at(draw: &State, shaders: &Shaders, skipped: bool, frame: u64, ttl: u64) -> Option<Command> {
    let (formats, probe) = probe_of(draw, shaders, skipped)?;
    CACHE.with(|cell| {
        let borrow = cell.borrow();
        let table = borrow.as_ref()?;
        let entry = table[probe.idx].as_ref()?;
        if matches_entry(entry, shaders, formats, &probe, frame, ttl) {
            Some(entry.command.clone())
        } else {
            None
        }
    })
}

/// Records a ready `Command::BindPipeline` returned by the slow path.
#[inline]
pub(super) fn remember(draw: &State, shaders: &Shaders, skipped: bool, command: &Command) {
    remember_at(draw, shaders, skipped, command, crate::frame::current());
}

#[inline]
fn remember_at(draw: &State, shaders: &Shaders, skipped: bool, command: &Command, frame: u64) {
    if !matches!(
        command,
        Command::BindPipeline { pipeline, .. } if *pipeline != ash::vk::Pipeline::null()
    ) {
        return;
    }
    let Some((formats, probe)) = probe_of(draw, shaders, skipped) else {
        return;
    };
    let entry = Entry {
        shaders: Arc::clone(shaders),
        formats: Arc::clone(formats),
        topology: probe.topology,
        int_inputs: probe.int_inputs,
        elements_len: probe.elements_len,
        depth_used: probe.depth_used,
        dual: probe.dual,
        refreshed_frame: frame,
        command: command.clone(),
    };
    CACHE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let table = borrow.get_or_insert_with(|| (0..CACHE_LEN).map(|_| None).collect());
        table[probe.idx] = Some(entry);
    });
}

#[cfg(test)]
pub(super) fn clear_for_test() {
    CACHE.with(|cell| *cell.borrow_mut() = None);
}

#[cfg(test)]
#[path = "set_pipeline_fast_tests.rs"]
mod tests;
