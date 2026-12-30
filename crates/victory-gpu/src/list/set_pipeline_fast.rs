//! Thread-local graphics pipeline bind memoization for `VICTORY_RECORD_FAST_V3=1`.
//!
//! `pipeline/vulkan/kept.rs` (`VICTORY_BIND_KEY_CACHE=1`) is OFF by default, so
//! `set_pipeline.key` re-runs `graphics_key` (`xxh3_128` over a 512-byte buffer)
//! and looks up the global `MADE` map on every graphics bind.
//!
//! When `VICTORY_RECORD_FAST_V3=1` is enabled, this 512-set x 2-way associative
//! LRU cache (1,024 entries per thread, lazily heap-boxed so `PT_TLS` stays 8 bytes)
//! memoizes `(shaders Arc ptr, formats Arc ptr, topology, depth_used, dual, int_inputs, elements_len)`
//! -> `Command::BindPipeline`, keeping `Arc` references alive in the slot so neither
//! address can be recycled while cached.
//!
//! Fast raw-field check: `Entry` also caches the raw `blend: Option<u32>` and
//! `depth_stencil: Option<[u32; 3]>`. When they match the incoming `State`,
//! `depth_used` and `dual` are guaranteed identical without decoding `gfx10_blend`,
//! `DepthStencil::from_words`, or querying `dual_source::supported()`.
//!
//! Note on live `r200-w11-rt-warm` stalls: the 8 critical-path stalls totaling
//! 696 ms (`hrtimer_nanosleep`, max 143 ms) charged to `list_record.set_pipeline.key`
//! come from `pipeline::bind_wait::wait`'s 200 us `thread::sleep` loop called inside
//! `compute::bind_command` / `vulkan::bind_command` before `FAM_PIPELINE_KEY` is
//! recorded (`compute_bind_wait.made=754`, `made_us=5,971,633`, `longest_us=115,067`),
//! not from this graphics memo. Those files are outside this module's ownership.
//!
//! Soundness invariants:
//! - Only caches `Some(Command::BindPipeline { .. })` when `!skipped`,
//!   `!ab::variants::on()`, `draw.quad_bits.is_none()`, and `formats.0.len() <= 8`.
//! - Refreshes entries after `max_ttl_frames()` (<= 64 frames, safely below
//!   `cold_evict`'s 300/600-frame thresholds) so optimised relinks are picked up and
//!   evicted pipelines reload through the normal `Slot::ready_command()` path.
//! - Callers already resolved vignette swaps (`effective_shaders`) and policy skips.

use std::cell::RefCell;
use std::sync::{Arc, Once, OnceLock};

use victory_vulkan::stream::Command;

use crate::pipeline::draw_state::{Formats, Shaders, State};
use crate::sharded::Sharded;

const SETS: usize = 512;
const SET_MASK: usize = SETS - 1;
const WAYS: usize = 2;
const MAX_TARGETS: usize = 8;
const MAX_TTL_FRAMES: u64 = 64;

static COUNTERS_ONCE: Once = Once::new();
static HITS: Sharded = Sharded::new();
static MISSES: Sharded = Sharded::new();
static RAW_HITS: Sharded = Sharded::new();
static WAY1_HITS: Sharded = Sharded::new();

fn counter_fields(out: &mut Vec<(String, u64)>) {
    for (name, c) in [
        ("set_pipeline_fast.hit", &HITS),
        ("set_pipeline_fast.miss", &MISSES),
        ("set_pipeline_fast.raw_hit", &RAW_HITS),
        ("set_pipeline_fast.way1_hit", &WAY1_HITS),
    ] {
        out.push((name.to_owned(), c.get()));
    }
}

#[inline]
fn ensure_counters() {
    COUNTERS_ONCE.call_once(|| crate::counters::register_provider(counter_fields));
}

struct Entry {
    shaders_ptr: usize,
    formats_ptr: usize,
    shaders: Shaders,
    formats: Arc<Formats>,
    topology: u32,
    int_inputs: u32,
    elements_len: usize,
    raw_blend: Option<u32>,
    raw_depth_stencil: Option<[u32; 3]>,
    depth_used: bool,
    dual: bool,
    refreshed_frame: u64,
    command: Command,
}

struct Set {
    ways: [Option<Entry>; WAYS],
    next_victim: u8,
}

impl Set {
    fn empty() -> Self {
        Self { ways: [None, None], next_victim: 0 }
    }
}

type Table = Box<[Set]>;

thread_local! {
    /// Heap-boxed 512x2-way set-associative cache (keeps `PT_TLS` at 8 bytes).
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
fn slot_of(shaders_ptr: usize, formats_ptr: usize, topology: u32) -> usize {
    let h = (shaders_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (formats_ptr as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(topology).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h >> 32) ^ h) as usize & SET_MASK
}

#[derive(Clone, Copy)]
struct BaseProbe {
    shaders_ptr: usize,
    formats_ptr: usize,
    topology: u32,
    int_inputs: u32,
    elements_len: usize,
    idx: usize,
}

#[inline]
fn base_probe<'a>(
    draw: &'a State,
    shaders: &Shaders,
    skipped: bool,
) -> Option<(&'a Arc<Formats>, BaseProbe)> {
    if !super::roots::fast_v3::enabled()
        || skipped
        || shaders.is_empty()
        || draw.quad_bits.is_some()
        || crate::ab::variants::on()
    {
        return None;
    }
    ensure_counters();
    let formats = draw.formats.as_ref()?;
    if formats.0.len() > MAX_TARGETS {
        return None;
    }
    debug_assert!(
        crate::pipeline::pc_graphics::effective_shaders_opt(shaders).is_none(),
        "set_pipeline_fast caller must pass vignette-resolved shaders"
    );
    let shaders_ptr = Arc::as_ptr(shaders).cast::<()>() as usize;
    let formats_ptr = Arc::as_ptr(formats).cast::<()>() as usize;
    let topology = draw.topology_class();
    Some((
        formats,
        BaseProbe {
            shaders_ptr,
            formats_ptr,
            topology,
            int_inputs: draw.int_inputs,
            elements_len: draw.elements.len(),
            idx: slot_of(shaders_ptr, formats_ptr, topology),
        },
    ))
}

#[inline]
fn matches_base(e: &Entry, p: &BaseProbe, frame: u64, ttl: u64) -> bool {
    e.shaders_ptr == p.shaders_ptr
        && e.formats_ptr == p.formats_ptr
        && e.topology == p.topology
        && e.int_inputs == p.int_inputs
        && e.elements_len == p.elements_len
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
    let (_, probe) = base_probe(draw, shaders, skipped)?;
    let hit = CACHE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let table = borrow.as_mut()?;
        let set = &mut table[probe.idx];
        let mut decoded: Option<(bool, bool)> = None;
        for way in 0..WAYS {
            let Some(e) = set.ways[way].as_ref() else {
                continue;
            };
            if !matches_base(e, &probe, frame, ttl) {
                continue;
            }
            let raw_match = e.raw_depth_stencil == draw.depth_stencil && e.raw_blend == draw.blend;
            if raw_match {
                RAW_HITS.add(1);
            } else {
                let (depth_used, dual) = *decoded.get_or_insert_with(|| {
                    let depth_used =
                        draw.formats.as_ref().is_some_and(|f| f.1.is_some()) && crate::pipeline::dynamic::uses_depth(draw);
                    let dual = crate::pipeline::dual_source::wanted(draw);
                    (depth_used, dual)
                });
                if e.depth_used != depth_used || e.dual != dual {
                    continue;
                }
            }
            let cmd = e.command.clone();
            set.next_victim = (way as u8) ^ 1;
            if way == 1 {
                WAY1_HITS.add(1);
            }
            return Some(cmd);
        }
        None
    });
    if hit.is_some() {
        HITS.add(1);
    } else {
        MISSES.add(1);
    }
    hit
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
    let Some((formats, probe)) = base_probe(draw, shaders, skipped) else {
        return;
    };
    let depth_used = formats.1.is_some() && crate::pipeline::dynamic::uses_depth(draw);
    let dual = crate::pipeline::dual_source::wanted(draw);
    let entry = Entry {
        shaders_ptr: probe.shaders_ptr,
        formats_ptr: probe.formats_ptr,
        shaders: Arc::clone(shaders),
        formats: Arc::clone(formats),
        topology: probe.topology,
        int_inputs: probe.int_inputs,
        elements_len: probe.elements_len,
        raw_blend: draw.blend,
        raw_depth_stencil: draw.depth_stencil,
        depth_used,
        dual,
        refreshed_frame: frame,
        command: command.clone(),
    };
    CACHE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let table = borrow.get_or_insert_with(|| (0..SETS).map(|_| Set::empty()).collect());
        let set = &mut table[probe.idx];
        // Update in-place on matching key (e.g. TTL refresh) to avoid occupying both ways.
        for way in 0..WAYS {
            if let Some(e) = set.ways[way].as_ref()
                && e.shaders_ptr == entry.shaders_ptr
                && e.formats_ptr == entry.formats_ptr
                && e.topology == entry.topology
                && e.int_inputs == entry.int_inputs
                && e.elements_len == entry.elements_len
                && e.depth_used == entry.depth_used
                && e.dual == entry.dual
            {
                set.ways[way] = Some(entry);
                set.next_victim = (way as u8) ^ 1;
                return;
            }
        }
        for way in 0..WAYS {
            if set.ways[way].is_none() {
                set.ways[way] = Some(entry);
                set.next_victim = (way as u8) ^ 1;
                return;
            }
        }
        let victim = usize::from(set.next_victim) & 1;
        set.ways[victim] = Some(entry);
        set.next_victim = (victim as u8) ^ 1;
    });
}

#[cfg(test)]
pub(super) fn counters_for_test() -> (u64, u64, u64, u64) {
    (HITS.get(), MISSES.get(), RAW_HITS.get(), WAY1_HITS.get())
}

#[cfg(test)]
pub(super) fn clear_for_test() {
    CACHE.with(|cell| *cell.borrow_mut() = None);
}

#[cfg(test)]
#[path = "set_pipeline_fast_tests.rs"]
mod tests;