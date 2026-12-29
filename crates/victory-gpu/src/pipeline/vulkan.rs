//! A title pipeline on this target's Vulkan device: what a console
//! `SetPipelineState` is worth here.
//!
//! Without this, a bind was a counter: `list/state.rs` records how many times
//! the title *asked* to bind a pipeline, and `CommandBuffer::can_draw` refuses
//! every draw because no `vkCmdBindPipeline` was ever recorded. The frame line
//! said so -- "0 rendering passes opened, 0 pipelines bound (a draw needs one
//! of each)" -- and named only the half it could not fix.
//!
//! This is that half. A title pipeline's containers are translated to SPIR-V
//! by the emitter every host already has, made into modules on the recorder's
//! own device, and fixed into a `victory_vulkan::pipeline::Pipeline` against
//! the layout every emitted module declares. Doing it on the first *bind*
//! rather than at creation is decision 0007's: the title creates tens of
//! thousands of pipelines while it loads and draws with a few thousand. Each
//! is kept for the life of the process (a bound pipeline's handle is named by
//! streams still in flight, so it is never destroyed), which leaks one
//! `VkPipeline` per pipeline the title ever binds and nothing else.
//!
//! What this does not do yet: the rendering pass. A bind is legal outside one,
//! and the counter it moves is the half of the blocked reason this module owns.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHasher;

use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Bound, Graphics, Layout, Pipeline, Stage};
use victory_vulkan::stream::Command;
use victory_vulkan::stream::handles::Point;

use super::Shader;
use super::draw_state::State;
use crate::object::This;

/// Every pipeline made so far, by the stages and hashes it is built from.
/// An entry with `None` is a pipeline that was asked for and refused, kept so
/// that a title binding it every frame costs one lookup and no second warning.
static MADE: OnceLock<Mutex<HashMap<u128, Made, BuildHasherDefault<FxHasher>>>> = OnceLock::new();

/// One pipeline's slot: the map is locked to find or add it and not while it
/// is built, so a compile blocks only the lookups of that same pipeline.
type Made = Arc<Slot>;

/// `VICTORY_PIPELINE_MADE_CACHE=0` disables the per-thread `MADE` cache and
/// locks the global map on every bind.
#[inline]
fn made_cache_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_made_cache_enabled(&ON),
    }
}

#[cold]
fn init_made_cache_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var("VICTORY_PIPELINE_MADE_CACHE").map_or(true, |v| v.trim() != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

const MADE_CACHE_SLOTS: usize = 512;

thread_local! {
    /// Per-thread direct-mapped cache of append-only `MADE` slots (`(key, slot)`).
    static MADE_CACHE: std::cell::RefCell<Box<[Option<(u128, Made)>; MADE_CACHE_SLOTS]>> =
        std::cell::RefCell::new(Box::new([const { None }; MADE_CACHE_SLOTS]));
}

#[inline]
fn made_cache_idx(key: u128) -> usize {
    let h = (key as u64) ^ ((key >> 64) as u64);
    (h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MADE_CACHE_SLOTS.trailing_zeros())) as usize
}

/// Returns the append-only `Slot` for `key`, hitting the per-thread cache before locking `MADE`.
fn slot_for(key: u128) -> Made {
    if !made_cache_enabled() {
        return MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(key).or_default().clone();
    }
    let idx = made_cache_idx(key);
    if let Some(slot) = MADE_CACHE.with(|c| {
        c.borrow()[idx].as_ref().and_then(|(k, s)| (*k == key).then(|| Arc::clone(s)))
    }) {
        return slot;
    }
    let slot = MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(key).or_default().clone();
    MADE_CACHE.with(|c| {
        c.borrow_mut()[idx] = Some((key, Arc::clone(&slot)));
    });
    slot
}

/// Returns the existing `Slot` for `key` without inserting, hitting the per-thread cache first.
fn existing_slot_for(key: u128) -> Option<Made> {
    if made_cache_enabled() {
        let idx = made_cache_idx(key);
        if let Some(slot) = MADE_CACHE.with(|c| {
            c.borrow()[idx].as_ref().and_then(|(k, s)| (*k == key).then(|| Arc::clone(s)))
        }) {
            return Some(slot);
        }
    }
    let slot = MADE.get()?.lock().get(&key).cloned()?;
    if made_cache_enabled() {
        let idx = made_cache_idx(key);
        MADE_CACHE.with(|c| {
            c.borrow_mut()[idx] = Some((key, Arc::clone(&slot)));
        });
    }
    Some(slot)
}

/// Returns the ready bind command directly from the thread-local cache without
/// cloning `Arc<Slot>` or locking `MADE`. Returns `None` on cache miss or while
/// the pipeline is still compiling.
#[inline]
fn try_ready_command(key: u128) -> Option<Option<Command>> {
    if !made_cache_enabled() {
        return None;
    }
    let idx = made_cache_idx(key);
    MADE_CACHE.with(|c| {
        let borrow = c.borrow();
        let (k, slot) = borrow[idx].as_ref()?;
        if *k != key {
            return None;
        }
        slot.ready_command()
    })
}

mod ab_arm;
pub(crate) mod kept;
mod made;
mod once;
pub(crate) mod superseded;
pub(crate) use made::stranded;
use made::{Built, Slot, made_ok, settle};

/// The layout every emitted module is written against.
static LAYOUT: OnceLock<Option<Layout>> = OnceLock::new();

/// The descriptor sets every pipeline binds, and the parameters block they
/// point at: one per process, alongside [`MADE`], so a set outlives every
/// stream still in flight that names it.
///
/// It is one `Bound` for all pipelines because they share one `Layout`, and a
/// descriptor set is compatible with exactly the layout it was allocated from.
/// The parameters block inside it is zeroed and nothing writes it yet, which
/// is the whole of what this change claims: the draw is no longer refused for
/// having no set bound.
pub(super) static BOUND: OnceLock<Option<Arc<Bound>>> = OnceLock::new();

/// Compact `Copy` descriptor-bind template populated once when [`BOUND`] is
/// created against [`LAYOUT`], avoiding repeated `OnceLock`/`Arc` indirections
/// on the `sets_command_for` hot path.
static SETS_TEMPLATE: OnceLock<victory_vulkan::pipeline::SetsTemplate> = OnceLock::new();

/// Graphics pipelines made, and refused, since the start: what a report says
/// instead of leaving a pipeline that never appeared to be guessed at.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Compute pipelines refused since the start, tracked separately from graphics
/// [`COUNTS`] so `keys = made + refused + in_flight` compares like with like.
static COMPUTE_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Pipelines asked for before any pass existed: not failures, but not
/// pipelines either. A report distinguishes the two.
static WITHOUT_FORMATS: AtomicU64 = AtomicU64::new(0);

/// Microseconds spent making pipelines, in all and the longest one: what a
/// report says a cold driver cache costs.
static MADE_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `(total, longest)` milliseconds of pipeline creation.
pub(crate) fn made_ms() -> (u64, u64) {
    (MADE_US[0].load(Ordering::Relaxed) / 1000, MADE_US[1].load(Ordering::Relaxed) / 1000)
}

/// Number of title graphics pipelines compiled on Vulkan so far.
pub(crate) fn made_count() -> u64 {
    COUNTS[0].load(Ordering::Relaxed)
}

/// Binds answered "not yet" because a worker was still making the pipeline.
static PENDING: AtomicU64 = AtomicU64::new(0);

/// How many binds waited for a worker's pipeline (async compiling, the default).
pub(crate) fn pending() -> u64 {
    PENDING.load(Ordering::Relaxed)
}

/// How many binds arrived before a pass existed, so a report can say the
/// difference between "refused" and "not yet".
pub(crate) fn waiting() -> u64 {
    WITHOUT_FORMATS.load(Ordering::Relaxed)
}

/// `(made, graphics_refused)`.
pub(crate) fn counts() -> (u64, u64) {
    (
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
    )
}

/// Compute pipelines refused so far.
pub(crate) fn compute_refused_count() -> u64 {
    COMPUTE_REFUSED.load(Ordering::Relaxed)
}

/// Remembers `command` as the bind in force on list `this`, and the shaders it
/// was made from.
///
/// A console title's pipeline state belongs to the list it was set on, and each
/// list here becomes its own Vulkan command buffer. The bind is kept as that
/// list's state ([`super::draw_state`]) and re-emitted into the list's passes
/// when it is submitted, which is the only place that can still change the
/// buffer. The shaders travel with it, not just the command: a pipeline is
/// fixed to the attachment formats of the pass it was made for under dynamic
/// rendering, and a pass with a depth attachment will not take one made
/// without it (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`). The
/// list a bind is re-inserted into knows those formats; the remembered command
/// does not.
pub(crate) fn remember_bind(this: This, shaders: &super::draw_state::Shaders, command: Command) {
    super::draw_state::set_bind(this, command, shaders);
}

/// One warning per distinct refusal: a title that binds a pipeline it cannot
/// have does so every frame.
pub(super) fn refused(shaders: &[Arc<Shader>], why: &str) {
    super::compute::dump_refused(shaders);
    // `VK_ERROR_UNKNOWN` is asked again (`made::retry_after_refusal`).
    super::driver_retry::note(why);
    let n = COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(stages = ?shaders, why, "no Vulkan pipeline for a title pipeline");
    }
}

/// Refusal path for compute pipelines (`super::compute`), counted separately
/// from graphics refusals.
pub(super) fn compute_refused(shaders: &[Arc<Shader>], why: &str) {
    super::compute::dump_refused(shaders);
    let n = COMPUTE_REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(stages = ?shaders, why, "no Vulkan pipeline for a title pipeline");
    }
}

/// The stream command that binds the pipeline standing for `shaders`, making
/// it on first use, or `None` where this target cannot make one.
///
/// Always on: a title pipeline that is not translated is a draw that never
/// happens, so the translation is part of the bind rather than a switch. It
/// was one while every pipeline the first frames bind was refused -- a
/// `VICTORY_VULKAN_PIPELINES=0` comparison was the only way to boot at all --
/// and now that the emitter gets through them the switch has nothing left to
/// compare.
///
/// The pass is part of the pipeline: under dynamic rendering a pipeline's
/// attachment formats are checked against the pass it is drawn in, so the
/// formats the title's last `OMSetRenderTargets` named are what this builds
/// it for, and two passes with different formats are two pipelines.
pub(crate) fn bind_command(draw: &State, shaders: &[Arc<Shader>]) -> Option<Command> {
    if shaders.is_empty() {
        return None;
    }
    // The formats of the pass this bind will be drawn in, which are the
    // target formats the title last set -- never the window's.
    //
    // There is no swapchain in this path: the title draws into its own
    // targets, and a pipeline whose colour attachment is the *window's*
    // format while the pass names `R32G32B32A32_SFLOAT` is exactly what
    // `vkCmdDraw-None-08600` and `-08910`/`-08914`
    // (`dynamicRenderingUnusedAttachments`) report. Measured: the first
    // pipeline a title binds is built with `formats=None` -- the window's
    // format -- and every draw in the pass it is bound into is refused.
    //
    // A title that binds before it has set any target has no pass to build
    // for, and a pipeline built against a guess is worse than none: the draw
    // is refused by name here rather than by the driver later.
    // No target formats yet: refused for now, and made for real when a pass
    // opens.
    //
    // The title binds its pipelines before its first `OMSetRenderTargets`, so
    // at that moment there is no pass to build for -- and a pipeline built for
    // the window's format instead is `vkCmdDraw-None-08600`, which is what the
    // first version did. The answer is neither: refuse *now* and let the next
    // bind that arrives after a pass opens build it, which is what `MADE`'s
    // "refused" entry has to stop being.
    let Some(formats) = &draw.formats else {
        // Not remembered as a refusal: this one is expected, and the same
        // pipeline is made on the next bind once a pass exists.
        static SAY: AtomicU8 = AtomicU8::new(0);
        let say = match SAY.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => init_pipeline_wait(&SAY),
        };
        if say {
            tracing::info!(shaders = ?shaders, "a pipeline waits for its first pass");
        }
        WITHOUT_FORMATS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let (color, depth) = (&formats.0, formats.1);
    bind_for(draw, shaders, color, depth, draw.topology_class())
}

#[cold]
fn init_pipeline_wait(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_PIPELINE_WAIT").is_some();
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// The stream command that binds the pipeline standing for `shaders` **in a
/// pass with these attachment formats**, making it on first use.
///
/// Separate from [`bind_command`] because the formats are the pass's, and a
/// caller that is inserting a bind into a list knows which pass it is inserting
/// into. Two passes of one title pipeline are two host pipelines.
pub(crate) fn bind_for(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Command> {
    let base = bind_base(draw, shaders, color, depth, topology)?;
    // An in-run A/B may bind another arm's pipeline in place of the one that is there.
    Some(match crate::ab::variants::plan() {
        Some(plan) => ab_arm::swap(plan, draw, shaders, color, depth, topology, base),
        None => base,
    })
}

/// [`bind_for`] of the run itself, whatever an in-run A/B compares.
fn bind_base(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Command> {
    let swapped = super::pc_graphics::effective_shaders_opt(shaders);
    let plain_shaders = swapped.as_deref().unwrap_or(shaders);
    if plain_shaders.is_empty() || super::skipped_among(plain_shaders).is_some() {
        return None;
    }
    // The depth format is part of the pipeline only when a draw under this
    // state touches the attachment: with the test and the stencil off the
    // pipeline is made without one and runs in a pass with or without depth
    // (`dynamicRenderingUnusedAttachments`).
    let depth = depth.filter(|_| super::dynamic::uses_depth(draw));
    // Target 0 blends with `SRC1_*`: the dual-source variant (`super::dual_source`), keyed below.
    let dual = super::dual_source::wanted(draw);
    // `OMSetSampleMaskX` in force: the pixel stage is its masked twin (`super::quad_mask`).
    let quad = super::quad_mask::apply(plain_shaders, draw);
    let shaders = quad.as_deref().unwrap_or(plain_shaders);
    let is_twin = quad.is_some();
    let key = graphics_key(
        shaders,
        color,
        depth,
        topology,
        draw.int_inputs,
        draw.elements.len(),
        dual,
    );
    let plain_key = if is_twin {
        graphics_key(
            plain_shaders,
            color,
            depth,
            topology,
            draw.int_inputs,
            draw.elements.len(),
            dual,
        )
    } else {
        key
    };
    super::counters::lookup();
    #[cfg(test)]
    if TestReady::on() {
        let _ = slot_for(key);
        return Some(Command::Barrier(Vec::new()));
    }
    if super::async_make::enabled() {
        if is_twin {
            let (twin_slot, twin_ready) = if let Some(cmd) = try_ready_command(key) {
                (None, Some(cmd))
            } else {
                let slot = slot_for(key);
                let ready = slot.ready_command();
                (Some(slot), ready)
            };
            return resolve_async_quad_bind(
                twin_ready,
                || twin_slot.and_then(|slot| queue_twin_if_first(&slot, draw, shaders, color, depth, topology, dual)),
                || bind_or_queue_plain(draw, plain_shaders, color, depth, topology, dual, plain_key),
            );
        }
        return bind_or_queue_plain(draw, plain_shaders, color, depth, topology, dual, key);
    }
    // The slot is initialised once per key: that is the miss.
    let slot = slot_for(key);
    slot.get_or_init_command(|| {
        super::counters::miss(draw, shaders, color, depth, topology);
        let spirv_bytes = combined_spirv_len(shaders);
        super::driver_retry::clear();
        let made = settle(&slot, topology, make(shaders, color, depth, topology, &draw.elements, spirv_bytes, dual));
        // The binding thread's build is not retried (`VICTORY_ASYNC_PIPELINES=0`).
        super::driver_retry::clear();
        super::counters::publish();
        made
    })
}

/// Resolves an async bind when `quad_mask::apply` admitted a masked twin:
/// - Ready twin -> returns `Some(twin_cmd)` immediately.
/// - A twin the boot prefetch linked -> bound at its first bind.
/// - Pending twin -> queues the twin compile (deprioritized, first bind only)
///   and falls back to `bind_or_queue_plain` so a ready plain pipeline is bound
///   with zero dropped draws (or queued at normal priority if not ready yet).
/// - Refused twin -> falls back to `bind_or_queue_plain` without re-queueing.
fn resolve_async_quad_bind<C>(
    twin_ready: Option<Option<C>>,
    queue_twin: impl FnOnce() -> Option<C>,
    bind_or_queue_plain: impl FnOnce() -> Option<C>,
) -> Option<C> {
    match twin_ready {
        Some(Some(cmd)) => Some(cmd),
        Some(None) => bind_or_queue_plain(),
        None => queue_twin().or_else(bind_or_queue_plain),
    }
}

fn queue_twin_if_first(
    slot: &Arc<Slot>,
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    dual: bool,
) -> Option<Command> {
    if !slot.begin() {
        return slot.join_first_bind().flatten();
    }
    super::counters::miss(draw, shaders, color, depth, topology);
    if let Some(command) = prelink::consume(slot, topology, shaders) {
        // No build will log its book line: the next run's prefetch reads it.
        let _ = super::hot_pipelines::Entry::graphics(shaders, color, depth, topology, &draw.elements, dual);
        return Some(command);
    }
    slot.hand_over();
    // Its warm-book line is logged by `Entry::graphics` when the build starts.
    let shaders = shaders.to_vec();
    let color = color.to_vec();
    let elements = draw.elements.clone();
    let slot_job = Arc::clone(slot);
    let shaders_bytes: usize = shaders.iter().map(|s| s.container().len()).sum();
    // Always deprioritize twins onto Lane::Graphics with DEFERRED_TIER priority
    // and cheap=false: never submit_front, never submit_link, never FastGraphics/Lighting,
    // so primary ped/world shaders like PS_DeferredPedTexturedNC are never starved.
    let priority = super::quad_mask::twin_priority(shaders_bytes);
    let blocked = Arc::clone(&slot.blocked);
    let job = Box::new(move || {
        let complete = slot_job.completion();
        build_async(
            slot_job,
            shaders,
            color,
            depth,
            topology,
            elements,
            dual,
            super::async_make::Lane::Graphics,
            complete,
        );
    });
    super::async_make::submit_graphics(super::async_make::Lane::Graphics, priority, blocked, false, job);
    None
}

fn bind_or_queue_plain(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    dual: bool,
    key: u128,
) -> Option<Command> {
    if let Some(cmd) = try_ready_command(key) {
        return cmd;
    }
    let slot = slot_for(key);
    match slot.ready_command() {
        Some(cmd) => cmd,
        None => {
            // The first bind starts the compile; every bind until it is
            // done is a bind of no pipeline, and its draws wait a frame.
            let first = slot.begin();
            if first {
                super::hot_pipelines::note_graphics(shaders, color, depth, topology, &draw.elements, dual);
                super::counters::miss(draw, shaders, color, depth, topology);
                if let Some(command) = prelink::consume(&slot, topology, shaders)
                    .or_else(|| inline_link::link(&slot, shaders, color, depth, topology, &draw.elements, dual))
                {
                    return Some(command);
                }
                slot.hand_over();
            } else if let Some(cmd) = slot.join_first_bind() {
                return cmd;
            }
            PENDING.fetch_add(1, Ordering::Relaxed);
            let non_mesh = shaders
                .iter()
                .all(|s| s.stage != "mesh" && s.stage != "amplification");
            let post_or_present = non_mesh && color.len() == 1 && depth.is_none();
            // Prioritize HDR scene lighting/sky (`R16G16B16A16_SFLOAT` = 97)
            // ahead of weathering/decal passes on `FastGraphics`.
            let lighting_or_sky = non_mesh && color.first() == Some(&97);
            // HDR scene lighting reaches the presented frame through the
            // composite, so its dropped draws weigh like a present pass.
            super::async_queue::note_blocked(&slot.blocked, post_or_present || lighting_or_sky);
            // A draw the title makes once: lost now is lost for good. Without target formats it is not the draw's own pipeline.
            let once = (!color.is_empty() || depth.is_some()) && super::bind_wait::drawn_once(shaders.iter().map(|s| s.hash()));
            if first {
                let (shaders, color, elements) = (shaders.to_vec(), color.to_vec(), draw.elements.clone());
                // In the warm book: a cache hit another lane may borrow (`lane_borrow`).
                let cheap = super::known_hot::graphics(&shaders, &color, depth, topology, &elements, dual);
                slot.set_known(cheap);
                let slot_job = slot.clone();
                let initial_lane = if non_mesh {
                    super::async_make::Lane::FastGraphics
                } else {
                    super::async_make::Lane::Graphics
                };
                let critical = is_critical_graphics_shaders(&shaders);
                let class = graphics_class_for_shaders(&shaders);
                let shaders_bytes: usize = shaders.iter().map(|s| s.container().len()).sum();
                // Its parts exist (a prefetch or an earlier pipeline made them): a link, so
                // it goes to the front of the fast lane (`VICTORY_STORE_FASTPATH=0` = off).
                let parts_ready = super::store_prefetch::fastpath()
                    && super::linked::parts_ready(&shaders, &super::topology::of(topology), &elements, dual);
                if parts_ready {
                    super::store_prefetch::note_front();
                }
                let job = Box::new(move || {
                    let complete = slot_job.completion();
                    build_async(slot_job, shaders, color, depth, topology, elements, dual, initial_lane, complete);
                });
                if parts_ready && !(post_or_present || lighting_or_sky) {
                    // Only a link is left: its own lane, never behind an import (`Lane::Link`).
                    super::async_make::submit_link(job);
                } else if post_or_present || lighting_or_sky || (non_mesh && critical) || parts_ready || once {
                    super::async_make::submit_front(job);
                } else {
                    // Scored by class and size, and by how many draws the
                    // frame has dropped for it meanwhile (`async_queue`).
                    let lane = if non_mesh {
                        super::async_make::Lane::FastGraphics
                    } else {
                        super::async_make::Lane::Graphics
                    };
                    let priority = super::async_make::graphics_priority(class, shaders_bytes);
                    super::async_make::submit_graphics(lane, priority, Arc::clone(&slot.blocked), cheap, job);
                }
            }
            if post_or_present {
                // Fullscreen post-process, tonemap, and present-composite passes
                // are small VS+PS compiles (~20-100 ms once) and are required to
                // turn the HDR 3D scene into a visible backbuffer image on the
                // very first 3D frame. Wait up to 500 ms on FastGraphics so the
                // presented frame is never dropped as pipe:0x0.
                slot.wait_for(std::time::Duration::from_millis(500));
                if let Some(cmd) = slot.bind_command() {
                    return Some(cmd);
                }
            }
            if once {
                let hash = shaders.last().map_or("", |s| s.hash());
                super::bind_wait::wait(hash, super::bind_wait::limit(), &slot.bind_waited, || slot.is_finished());
            }
            if let Some(cmd) = slot.ready_command() {
                return cmd;
            }
            let id = super::waits::id_of(&slot);
            let _ = super::waits::blocked(id, || {
                let entry = super::hot_pipelines::Entry::graphics(shaders, color, depth, topology, &draw.elements, dual);
                (entry.format(), super::waits::name_order(shaders))
            });
            // A concurrent first bind can finish while this wait is being registered.
            if let Some(cmd) = slot.ready_command() {
                super::waits::finished(id, cmd.is_some());
                return cmd;
            }
            None
        }
    }
}

/// Sums translated SPIR-V byte lengths across graphics stages (populates
/// `fast_cache` so subsequent `linked::make` / `make` calls hit the cache).
fn combined_spirv_len(shaders: &[Arc<Shader>]) -> usize {
    shaders
        .iter()
        .filter(|s| matches!(s.stage, "vertex" | "pixel" | "mesh"))
        .filter_map(|s| {
            s.translated().ok().map(|(t, _)| t.spirv.len())
        })
        .sum()
}

pub(super) fn graphics_class_for_shaders(shaders: &[Arc<Shader>]) -> super::async_make::GraphicsClass {
    shaders
        .iter()
        .map(|s| super::async_make::graphics_class_for_hash(s.hash()))
        .min()
        .unwrap_or(super::async_make::GraphicsClass::Secondary)
}

fn is_critical_graphics_shaders(shaders: &[Arc<Shader>]) -> bool {
    graphics_class_for_shaders(shaders) != super::async_make::GraphicsClass::Secondary
}

/// Worker half of an async graphics compile: measures combined SPIR-V size and
/// re-queues lighting/medium/giant pipelines onto `Lane::Lighting` / `Lane::Graphics` /
/// `Lane::GiantGraphics` so slow compiles never starve `FastGraphics` or lighting.
#[allow(clippy::too_many_arguments)]
fn build_async(
    slot: Arc<Slot>,
    shaders: Vec<Arc<Shader>>,
    color: Vec<i32>,
    depth: Option<i32>,
    topology: u32,
    elements: Arc<[(u32, u32, u32)]>,
    dual: bool,
    lane: super::async_make::Lane,
    complete: made::Complete,
) {
    // A worker has it: a submission may wait for it (`Slot::wait_for_mode`).
    slot.set_running(true);
    let _unwind = super::unwind::RefuseOnUnwind {
        id: super::waits::id_of(&slot),
        set_refused: { let s = Arc::clone(&slot); move || s.set_refused_if_empty() },
    };
    let picked_up = std::time::Instant::now();
    let spirv_bytes = combined_spirv_len(&shaders);
    let is_mesh = shaders
        .iter()
        .any(|s| s.stage == "mesh" || s.stage == "amplification");
    let class = graphics_class_for_shaders(&shaders);
    let entry = super::hot_pipelines::Entry::graphics(&shaders, &color, depth, topology, &elements, dual);
    let is_twin = super::quad_mask::any_twin(&shaders);
    let cheap = !is_twin && super::known_hot::contains(&entry);
    // Every part is made already: this build is a link, whatever the shaders weigh, so it stays
    // on the lane it is on instead of queueing again behind the compiles of a bigger tier.
    let parts_ready = !is_twin
        && super::store_prefetch::fastpath()
        && super::linked::parts_ready(&shaders, &super::topology::of(topology), &elements, dual);
    let next_lane = if is_twin {
        let giant = if is_mesh {
            super::async_make::GIANT_GRAPHICS_SPIRV
        } else {
            super::async_make::GIANT_NON_MESH_GRAPHICS_SPIRV
        };
        let target = if spirv_bytes < giant {
            super::async_make::Lane::Graphics
        } else {
            super::async_make::Lane::GiantGraphics
        };
        (target != lane).then_some(target)
    } else if !parts_ready {
        super::async_make::graphics_next_tier(lane, spirv_bytes, is_mesh, class)
    } else {
        None
    };
    if let Some(next_lane) = next_lane {
        let priority = if is_twin {
            super::quad_mask::twin_priority(spirv_bytes)
        } else {
            super::async_make::graphics_priority(class, spirv_bytes)
        };
        let blocked = Arc::clone(&slot.blocked);
        // Sizing it (the SPIR-V of every stage, from the cache) is work, not queue time.
        super::waits::worked(super::waits::id_of(&slot), picked_up.elapsed());
        slot.set_running(false);
        super::async_make::submit_graphics(
            next_lane,
            priority,
            blocked,
            cheap,
            Box::new(move || {
                build_async(slot, shaders, color, depth, topology, elements, dual, next_lane, complete);
            }),
        );
        return;
    }
    // One build at a time while the driver answers `VK_ERROR_UNKNOWN` (`driver_gate`).
    // Known hits get their own small gate while a storm lasts.
    let gate = super::driver_gate::enter(cheap);
    super::driver_retry::clear();
    let compile_began = std::time::Instant::now();
    // A store hit makes its two shader parts at the same time (`par_parts`).
    let parallel = super::par_parts::allow(cheap);
    let (made, store_backed) = settle(&slot, topology, make(&shaders, &color, depth, topology, &elements, spirv_bytes, dual));
    drop(parallel);
    drop(gate);
    let ok = made.is_some();
    if ok {
        // A compile that took seconds is not a cheap hit next run (`slow_list`).
        super::slow_list::note(&entry.format(), compile_began.elapsed());
        if parts_ready {
            inline_link::measured(compile_began.elapsed());
        }
    }
    super::waits::worked(super::waits::id_of(&slot), picked_up.elapsed());
    let mut complete = Some(complete);
    if !ok && made::retry_after_refusal(&slot, &shaders, || drop(complete.take())) {
        // Asked again by the first bind after the backoff (`Slot::begin`).
        super::counters::publish();
        return;
    }
    if ok && slot.attempts() > 0 {
        super::driver_retry::made_on_retry();
    }
    slot.set_result(made, store_backed);
    super::waits::finished(super::waits::id_of(&slot), ok);
    super::counters::publish();
}

/// The bind for the pass `command` opens, when `command` says what its
/// attachment formats are, or `None` when it does not.
///
/// `BeginTarget` names the images and their formats; `BeginRendering` names
/// views only. A caller inserting a bind into a list has the opening command in
/// hand and this is the whole of what it can say about which pipeline is legal
/// there.
pub(crate) fn bind_in(draw: &State, shaders: &[Arc<Shader>], command: &Command) -> Option<Command> {
    bind_in_inner(draw, shaders, command, false, false)
}

/// Submission-time form: waits for the compile this bind started instead of
/// emitting a second null bind into a one-shot stream. `once`: a draw the title does not make again (`super::once_draw`).
pub(crate) fn bind_in_at_submission(
    draw: &State,
    shaders: &[Arc<Shader>],
    command: &Command,
    once: bool,
) -> Option<Command> {
    bind_in_inner(draw, shaders, command, true, once)
}

fn bind_in_inner(
    draw: &State,
    shaders: &[Arc<Shader>],
    command: &Command,
    wait: bool,
    once: bool,
) -> Option<Command> {
    let Command::BeginTarget { color, depth, .. } = command else {
        return None;
    };
    // The arm the list was recorded with (`crate::ab`), also on the submitting thread.
    let _ab = crate::ab::frame_scope(draw.ab_frame);
    // `as_raw` rather than the type's name: this crate has no `ash`, and a
    // format is a word here for the same reason it is one in `key`.
    let color: smallvec::SmallVec<[i32; 8]> = color.iter().map(|(_, _, format)| format.as_raw()).collect();
    let depth = depth.map(|(_, _, format)| format.as_raw());
    let topology = draw.bind_topology.unwrap_or_else(|| draw.topology_class());
    let sync = made::sync_only(shaders);
    let wait = wait || sync.is_some();
    let hold = |slot: &Slot| match sync {
        Some(limit) => slot.wait_for(limit),
        // A bake by its name: its scratch target may be one that every frame draws, and its bind may have used the slot's one wait up.
        None if super::bind_wait::drawn_once(shaders.iter().map(|s| s.hash()))
            && slot.wait_baked(shaders.last().map_or("", |s| s.hash()), super::bind_wait::limit()) => {}
        None if once && slot.wait_once(shaders.last().map_or("", |s| s.hash()), super::bind_wait::limit()) => {}
        None => slot.wait(),
    };
    if wait
        && super::async_make::enabled()
        && let Some(slot) = pipeline_slot(draw, shaders, &color, depth, topology)
        && slot.is_empty()
    {
        hold(&slot);
    }
    let made = bind_for(draw, shaders, &color, depth, topology);
    if wait && super::async_make::enabled() && made.is_none() {
        // This may be the first call that had pass formats, and therefore the
        // call that started the compile. Waiting only for slots that already
        // existed above would still submit this one-shot list with a null.
        if let Some(slot) = pipeline_slot(draw, shaders, &color, depth, topology) {
            hold(&slot);
            return bind_for(draw, shaders, &color, depth, topology);
        }
    }
    made
}

fn pipeline_slot(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Made> {
    if shaders.is_empty() {
        return None;
    }
    let depth = depth.filter(|_| super::dynamic::uses_depth(draw));
    let key = key_with_vertex(shaders, color, depth, topology, draw);
    existing_slot_for(key)
}

/// The command that binds the descriptor sets every pipeline here uses, or
/// `None` where they could not be made.
///
/// It follows [`bind_command`]'s pipeline bind and goes nowhere without it: a
/// draw with a pipeline bound and none of its sets is
/// `VUID-vkCmdDraw-None-08600`, which is what every draw recorded before this
/// was. The layout is the same one for every pipeline ([`LAYOUT`]) and so are
/// the sets ([`BOUND`]), which is why this takes no arguments.
pub(crate) fn sets_command() -> Option<Command> {
    sets_command_at(victory_vulkan::pipeline::last_parameters_offset())
}

pub(crate) use super::textures::now::{remake_placed_now, remake_placed_shown};
#[cfg(test)]
pub(crate) use super::storage_textures::{test_seed_storage_placed_slot, test_seed_storage_slot};
#[cfg(test)]
pub(crate) use super::textures::{test_has_slots, test_seed_placed_slot, test_seed_sampled_slot_with};
pub(crate) use super::storage_textures::{
    bind_storage_placed, bind_storage_texture, clear_storage_slot_if, clear_storage_slot_retired_if,
};
pub(crate) use super::textures::{
    bind_placed_texture, bind_sampled_texture, clear_sampled_slot_if, clear_sampled_slot_retired_if,
    forget_texture_slots, make_placed_texture, placed_texture_cached, placed_texture_cached_job,
};

/// Same as [`sets_command`], binding the parameters ring at `offset`.
pub(crate) fn sets_command_at(offset: u32) -> Option<Command> {
    sets_command_for(offset, victory_vulkan::stream::handles::graphics())
}

/// [`sets_command_at`] at either bind point: a dispatch reads its sets from
/// the compute point, which a graphics bind does not touch.
#[inline]
pub(crate) fn sets_command_for(offset: u32, point: Point) -> Option<Command> {
    if let Some(template) = SETS_TEMPLATE.get() {
        if let Some(cmd) = template.push_command(offset, point) {
            return Some(cmd);
        }
        let bound = BOUND.get()?.as_ref()?;
        let layout = LAYOUT.get()?.as_ref()?;
        return Some(Command::BindDescriptorSets {
            point,
            layout: layout.handle(),
            first_set: bound.first_set(),
            sets: bound.all().to_vec(),
            dynamic_offsets: vec![offset],
        });
    }
    let bound = BOUND.get()?.as_ref()?;
    let layout = LAYOUT.get()?.as_ref()?;
    let template = victory_vulkan::pipeline::SetsTemplate::new(layout, bound);
    let _ = SETS_TEMPLATE.set(template);
    if let Some(cmd) = template.push_command(offset, point) {
        Some(cmd)
    } else {
        Some(Command::BindDescriptorSets {
            point,
            layout: layout.handle(),
            first_set: bound.first_set(),
            sets: bound.all().to_vec(),
            dynamic_offsets: vec![offset],
        })
    }
}

/// The layout and descriptor sets of every pipeline, made on first use: what a
/// frame replay builds its pipelines and binds against.
pub(crate) fn world(device: &Device) -> Option<(&'static Layout, Arc<Bound>)> {
    let layout = layout_with_sets(device, &[])?;
    let bound = bound(device, layout)?;
    Some((layout, bound))
}

/// The handle of the one layout, once a pipeline was made against it.
pub(crate) fn layout_handle() -> Option<ash::vk::PipelineLayout> {
    LAYOUT.get()?.as_ref().map(Layout::handle)
}

/// The one layout every pipeline here is made against, with its descriptor
/// sets made: a bind without them is a draw or dispatch the validator refuses.
pub(super) fn layout_with_sets(device: &Device, shaders: &[Arc<Shader>]) -> Option<&'static Layout> {
    let Some(layout) = LAYOUT.get_or_init(|| Layout::new(device).ok()).as_ref() else {
        refused(shaders, "vkCreatePipelineLayout refused the parameter block");
        return None;
    };
    if bound(device, layout).is_none() {
        refused(shaders, "no descriptor sets, so a draw would have none bound");
        return None;
    }
    Some(layout)
}

/// The sets every pipeline binds, made on first use against `layout`.
///
/// Made once, beside [`MADE`], because a set names its layout and there is one
/// layout: two would be two pools and two parameter blocks for the same
/// shaders. A refusal is remembered the same way a refused pipeline is.
fn bound(device: &Device, layout: &Layout) -> Option<Arc<Bound>> {
    let bound = BOUND
        .get_or_init(|| match Bound::new(device, layout) {
            Ok(bound) => {
                tracing::info!(
                    sets = bound.all().len(),
                    first_set = bound.first_set(),
                    "the descriptor sets a title pipeline binds"
                );
                let bound = Arc::new(bound);
                super::sampler_state::flush(&bound);
                let _ = SETS_TEMPLATE.set(victory_vulkan::pipeline::SetsTemplate::new(layout, &bound));
                Some(bound)
            }
            Err(why) => {
                tracing::warn!(why, "no descriptor sets for any title pipeline");
                None
            }
        })
        .clone();
    if let Some(ref b) = bound
        && SETS_TEMPLATE.get().is_none()
    {
        let _ = SETS_TEMPLATE.set(victory_vulkan::pipeline::SetsTemplate::new(layout, b));
    }
    bound
}

/// First graphics stage that Vulkan graphics does not translate yet.
fn unsupported_graphics_stage(shaders: &[Arc<Shader>], mesh_supported: bool) -> Option<&'static str> {
    shaders
        .iter()
        .find(|s| {
            !matches!(s.stage, "vertex" | "pixel") && !(mesh_supported && s.stage == "mesh")
        })
        .map(|s| s.stage)
}

/// Builds one graphics pipeline now, on the calling thread, into the run's
/// cache (`hot_pipelines::build`, the warm boot). `true` when it was made.
pub(super) fn warm(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> bool {
    make(shaders, color, depth, topology, elements, combined_spirv_len(shaders), dual).is_some()
}

mod whole;
mod inline_link;
mod prelink;
pub(super) use prelink::prefetch;

/// The pipeline a title pipeline's containers make, or `None`.
/// `elements` is the title's input layout, for the vertex attributes it fetches
/// as integers ([`super::integer_inputs`]).
/// `dual`: the dual-source variant, its pixel module rewritten ([`super::dual_source`]).
#[allow(clippy::too_many_arguments)]
fn make(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    spirv_bytes: usize,
    dual: bool,
) -> Option<Built> {
    let queue = crate::record::shared()?;
    let device = queue.device();
    let layout = layout_with_sets(device, shaders)?;
    // Refuse pipelines carrying stages Vulkan graphics does not translate yet
    // (amplification, domain, hull, geometry, or mesh when disabled via
    // VICTORY_MESH_SHADERS=0 or unsupported by the device) instead of skipping
    // the stage and compiling a broken fragment-only pipeline.
    // The compute mesh fallback takes the mesh stage as a pull vertex shader (`crate::mesh_fallback`).
    let fallback = victory_shader::emit::mesh_fallback();
    let mesh_enabled = fallback
        || (device.extensions.mesh_shader && !std::env::var_os("VICTORY_MESH_SHADERS").is_some_and(|v| v == "0"));
    if let Some(stage) = unsupported_graphics_stage(shaders, mesh_enabled) {
        refused(
            shaders,
            &format!("graphics pipeline stage {stage} is not translated yet"),
        );
        return None;
    }
    let shape = super::topology::of(topology);
    // Linked libraries (the default, `VICTORY_GPL=0` off): the vertex and pixel shader are each
    // compiled once however many keys they appear in, and the pipeline is the
    // link. A shape it cannot take (a stage other than VS and PS, a refused
    // part) falls through to the whole pipeline below.
    if super::linked::enabled() {
        let began = std::time::Instant::now();
        let (linked, transient) = super::driver_retry::scoped(|| {
            super::linked::make(device, layout, shaders, color, depth, &shape, elements, dual)
        });
        if let Some((pipeline, linked)) = linked {
            let store_backed = linked.store_backed;
            let pipeline = made_ok(pipeline, topology, linked.stages.clone(), shaders, spirv_bytes, began);
            return Some((pipeline, Some(linked), store_backed));
        }
        if transient && super::driver_retry::enabled() {
            // The driver refused a part or the link with VK_ERROR_UNKNOWN: the
            // whole pipeline would meet the same driver now. Asked again later.
            refused(shaders, "a GPL part or the link was refused with ERROR_UNKNOWN");
            return None;
        }
    }
    let (pipeline, stages, began, store_backed) = whole::build(device, layout, shaders, color, depth, topology, elements, dual, false)?;
    Some((made_ok(pipeline, topology, stages, shaders, spirv_bytes, began), None, store_backed))
}

/// Cold-evicts binary-store-backed graphics pipelines that meet `policy`,
/// retiring their handles through [`crate::remap::retire`]. `MADE_CACHE` keeps
/// `Arc<Slot>` intact so a subsequent bind reloads from the binary store.
pub(super) fn evict_cold(policy: super::cold_evict::Policy) -> u64 {
    let Some(map) = MADE.get() else {
        return 0;
    };
    let slots: Vec<Arc<Slot>> = map.lock().values().cloned().collect();
    let mut evicted = 0u64;
    let mut never_bound = 0u64;
    super::recent_book::note_kept(false, slots.iter().filter(|s| prelink::is_kept(s)).count() as u64);
    for slot in slots {
        if let Some((old, was_never_bound)) = slot.evict_if_cold(policy) {
            super::cold_evict::retire_pipeline(old);
            evicted += 1;
            if was_never_bound {
                never_bound += 1;
            }
        }
    }
    super::cold_evict::note_evicted_graphics(evicted);
    super::cold_evict::note_evicted_never_bound(never_bound);
    evicted
}

/// What makes two binds the same host pipeline: the stages and their hashes,
/// the pass's formats (a pipeline is fixed to them: two draws of one title
/// pipeline into two differently formatted targets are two host pipelines,
/// and sharing one would be the validation error dynamic rendering reports
/// rather than a wrong colour), the topology class (a rectangle list has its own
/// stage; see [`super::topology::key_class`]), and which vertex inputs are
/// integer-typed: the one thing about the input layout a shader module can
/// depend on. Stride, layout, blend, depth and stencil are dynamic state and
/// not here (`super::dynamic`).
///
/// A 128-bit XXH3 digest of those, streamed: this is asked on every pipeline
/// bind and every pass a list injects one into, and the string it used to be
/// (a dozen `format!`s, hashed with SipHash) was most of what a bind cost.
pub(super) fn key_with_vertex(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    draw: &State,
) -> u128 {
    graphics_key(shaders, color, depth, topology, draw.int_inputs, draw.elements.len(), super::dual_source::wanted(draw))
}

fn canonical_pair<'a>(shaders: &'a [Arc<Shader>]) -> Option<[&'a Arc<Shader>; 2]> {
    match shaders {
        [a, b] if super::hot_pipelines::is_reversed_pair(a.stage, b.stage) => Some([b, a]),
        _ => None,
    }
}

fn graphics_key(
    shaders: &[Arc<Shader>], color: &[i32], depth: Option<i32>, topology: u32,
    int_inputs: u32, element_count: usize, dual: bool,
) -> u128 {
    let mut buf = [0u8; 512];
    let mut len = 0usize;
    let push_bytes = |buf: &mut [u8; 512], len: &mut usize, src: &[u8]| -> bool {
        let Some(end) = len.checked_add(src.len()) else { return false };
        if end > buf.len() {
            return false;
        }
        buf[*len..end].copy_from_slice(src);
        *len = end;
        true
    };
    let push_shader = |buf: &mut [u8; 512], len: &mut usize, shader: &Shader| -> bool {
        push_bytes(buf, len, shader.stage.as_bytes())
            && push_bytes(buf, len, &[0])
            && push_bytes(buf, len, shader.hash().as_bytes())
            && push_bytes(buf, len, &[0])
    };
    let ok = (|| -> bool {
        if !push_bytes(&mut buf, &mut len, &(shaders.len() as u32).to_le_bytes()) {
            return false;
        }
        if let Some([first, second]) = canonical_pair(shaders) {
            if !push_shader(&mut buf, &mut len, first) || !push_shader(&mut buf, &mut len, second) {
                return false;
            }
        } else {
            for shader in shaders {
                if !push_shader(&mut buf, &mut len, shader) {
                    return false;
                }
            }
        }
        if !push_bytes(&mut buf, &mut len, &(color.len() as u32).to_le_bytes()) {
            return false;
        }
        for &bits in color {
            if !push_bytes(&mut buf, &mut len, &(bits as u32).to_le_bytes()) {
                return false;
            }
        }
        let tail = [
            u32::from(depth.is_some()),
            depth.unwrap_or(0) as u32,
            topology,
            // A module retyped for integer vertex inputs (`make`, `integer_inputs`):
            // two layouts that differ in which inputs are integers are two modules,
            // and the retype happens only when the layout has as many elements as the
            // shader has inputs, so with integers in it the count is part of it too.
            int_inputs,
            if int_inputs == 0 { 0 } else { element_count as u32 },
        ];
        let mut tail_bytes = [0u8; 20];
        for (i, w) in tail.into_iter().enumerate() {
            tail_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        if !push_bytes(&mut buf, &mut len, &tail_bytes) {
            return false;
        }
        // The dual-source variant (`super::dual_source`) is another pixel module. Only it streams
        // a word, so every other key is the digest it was before.
        if dual && !push_bytes(&mut buf, &mut len, b"dual-source") {
            return false;
        }
        true
    })();
    if ok {
        return xxhash_rust::xxh3::xxh3_128(&buf[..len]);
    }
    graphics_key_stream(shaders, color, depth, topology, int_inputs, element_count, dual)
}

fn graphics_key_stream(
    shaders: &[Arc<Shader>], color: &[i32], depth: Option<i32>, topology: u32,
    int_inputs: u32, element_count: usize, dual: bool,
) -> u128 {
    use xxhash_rust::xxh3::Xxh3;
    let mut h = Xxh3::new();
    let word = |h: &mut Xxh3, w: u32| h.update(&w.to_le_bytes());
    // A count before each list, a tag before each option: no two inputs
    // stream the same bytes.
    word(&mut h, shaders.len() as u32);
    let mut push_shader = |shader: &Shader| {
        h.update(shader.stage.as_bytes());
        h.update(&[0]);
        h.update(shader.hash().as_bytes());
        h.update(&[0]);
    };
    if let Some([first, second]) = canonical_pair(shaders) {
        push_shader(first);
        push_shader(second);
    } else {
        for shader in shaders {
            push_shader(shader);
        }
    }
    word(&mut h, color.len() as u32);
    for &bits in color {
        word(&mut h, bits as u32);
    }
    word(&mut h, u32::from(depth.is_some()));
    word(&mut h, depth.unwrap_or(0) as u32);
    word(&mut h, topology);
    word(&mut h, int_inputs);
    word(&mut h, if int_inputs == 0 { 0 } else { element_count as u32 });
    if dual {
        h.update(b"dual-source");
    }
    h.digest128()
}

/// What became of the host pipeline for `shaders` under `draw`, for [`super::unbound`].
/// `use_bind_topology` is `false` at `set_pipeline` (where `bind_topology` is still stale).
#[cfg(test)]
pub(super) fn test_seed_slot(key: u128) { let _ = slot_for(key); }
pub(super) fn slot_state(draw: &State, shaders: &[Arc<Shader>], use_bind_topology: bool) -> &'static str {
    let Some(formats) = &draw.formats else {
        return "no pass formats yet";
    };
    let depth = formats.1.filter(|_| super::dynamic::uses_depth(draw));
    let topology = if use_bind_topology { draw.bind_topology.unwrap_or_else(|| draw.topology_class()) } else { draw.topology_class() };
    let key = key_with_vertex(shaders, &formats.0, depth, topology, draw);
    let Some(slot) = existing_slot_for(key) else {
        return "never asked for under this pass's formats";
    };
    if slot.is_refused() {
        "refused: translation or pipeline creation failed"
    } else if slot.is_ready() {
        "made now (the bind that dropped it was earlier)"
    } else if slot.started.load(Ordering::Acquire) {
        "still being made on a worker (async compiling)"
    } else if slot.attempts() > 0 {
        "refused with VK_ERROR_UNKNOWN, asked again after a backoff"
    } else {
        "asked for, compile not started"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_the_pass_and_not_the_dynamic_state() {
        let _serial = crate::test_serial::lock();
        let d = State::default();
        let key = |color: &[i32], depth, topology, d: &State| key_with_vertex(&[], color, depth, topology, d);
        // No shaders is still a pass: the formats are what make two pipelines
        // of the same shaders different host pipelines.
        assert_eq!(key(&[0x25], Some(0x7e), 4, &d), key(&[0x25], Some(0x7e), 4, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25], None, 17, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25], Some(0), 4, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25, 0], None, 4, &d));
        // Stride, blend, depth/stencil and the layout are dynamic state: the
        // same pipeline whatever they are. Only the integer-typed inputs are not.
        for same in [
            State { stride: Some(16), ..State::default() },
            State { blend: Some(0), ..State::default() },
            State { depth_stencil: Some([1, 2, 3]), ..State::default() },
            State { elements: [(1, 0, 0)].into(), ..State::default() },
        ] {
            assert_eq!(key(&[], None, 4, &d), key(&[], None, 4, &same));
        }
        let integer = State { int_inputs: 0b10, ..State::default() };
        assert_ne!(key(&[], None, 4, &d), key(&[], None, 4, &integer));
    }

    #[test]
    fn a_pass_uses_the_bind_topology_not_a_later_dynamic_change() {
        let _serial = crate::test_serial::lock();
        let draw = State {
            formats: Some(std::sync::Arc::new((vec![37], None))),
            topology: Some(17),
            bind_topology: Some(4),
            ..State::default()
        };
        let opening = Command::BeginTarget {
            color: vec![(Default::default(), Default::default(), victory_vulkan::stream::handles::format(37))],
            depth: None,
            extent: Default::default(),
            clear: [0.0; 4],
        };
        let Command::BeginTarget { color, depth, .. } = opening else { unreachable!() };
        let color: smallvec::SmallVec<[i32; 8]> = color.iter().map(|(_, _, f)| f.as_raw()).collect();
        let expected = key_with_vertex(&[], &color, None, 4, &draw);
        let actual = key_with_vertex(
            &[],
            &color,
            depth.map(|(_, _, f)| f.as_raw()),
            draw.bind_topology.unwrap_or_else(|| draw.topology_class()),
            &draw,
        );
        assert_eq!(actual, expected);
        assert_ne!(actual, key_with_vertex(&[], &color, None, 17, &draw));
    }

    #[test]
    fn a_bind_needs_a_shader() {
        let _serial = crate::test_serial::lock();
        assert!(bind_command(&State::default(), &[]).is_none());
    }

    #[test]
    fn compute_refusals_do_not_increment_graphics_refusals_and_mesh_stages_are_rejected() {
        let _serial = crate::test_serial::lock();
        let graphics_before = counts().1;
        let compute_before = compute_refused_count();
        compute_refused(&[], "synthetic compute failure");
        assert_eq!(counts().1, graphics_before);
        assert_eq!(compute_refused_count(), compute_before + 1);

        let vs = super::super::shader("vertex", b"vs");
        let ps = super::super::shader("pixel", b"ps");
        let ms = super::super::shader("mesh", b"ms");
        assert_eq!(unsupported_graphics_stage(&[vs, ps.clone()], false), None);
        assert_eq!(unsupported_graphics_stage(&[ms.clone(), ps.clone()], false), Some("mesh"));
        assert_eq!(unsupported_graphics_stage(&[ms.clone()], false), Some("mesh"));
        assert_eq!(unsupported_graphics_stage(&[ms.clone(), ps], true), None);
        assert_eq!(unsupported_graphics_stage(&[ms], true), None);
    }

    #[test]
    fn graphics_key_matches_streaming_xxh3() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::shader("vertex", b"vs-bytes-1");
        let ps = super::super::shader("pixel", b"ps-bytes-2");
        let shaders = [vs.clone(), ps.clone()];
        let colors = [97, 10, 28, 42];
        for dual in [false, true] {
            for depth in [None, Some(40)] {
                for ints in [0u32, 0b101] {
                    assert_eq!(
                        graphics_key(&shaders, &colors, depth, 4, ints, 5, dual),
                        graphics_key_stream(&shaders, &colors, depth, 4, ints, 5, dual),
                    );
                }
            }
        }
        // Fallback path (> 512 bytes) matches streaming digest too.
        let many: Vec<Arc<Shader>> = (0..12).map(|i| super::super::shader("vertex", &[i; 8])).collect();
        assert_eq!(
            graphics_key(&many, &colors, Some(40), 4, 0, 0, true),
            graphics_key_stream(&many, &colors, Some(40), 4, 0, 0, true),
        );
    }

    #[test]
    fn graphics_key_canonicalizes_only_two_stage_mesh_or_vertex_pixel_pairs() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::shader("vertex", b"vs-canon");
        let ms = super::super::shader("mesh", b"ms-canon");
        let ps = super::super::shader("pixel", b"ps-canon");
        let amp = super::super::shader("amplification", b"amp-canon");
        let hull = super::super::shader("hull", b"hull-canon");
        let twin = super::super::quad_mask::twin_of(&ps, 0b0101);
        let colors = [43, 37, 37, 37, 83, 37];

        for dual in [false, true] {
            for depth in [None, Some(130)] {
                let fwd_v = [vs.clone(), ps.clone()];
                let rev_v = [ps.clone(), vs.clone()];
                assert_eq!(
                    graphics_key(&fwd_v, &colors, depth, 4, 0, 0, dual),
                    graphics_key(&rev_v, &colors, depth, 4, 0, 0, dual),
                );
                assert_eq!(
                    graphics_key_stream(&fwd_v, &colors, depth, 4, 0, 0, dual),
                    graphics_key_stream(&rev_v, &colors, depth, 4, 0, 0, dual),
                );

                let fwd_m = [ms.clone(), ps.clone()];
                let rev_m = [ps.clone(), ms.clone()];
                assert_eq!(
                    graphics_key(&fwd_m, &colors, depth, 4, 0, 0, dual),
                    graphics_key(&rev_m, &colors, depth, 4, 0, 0, dual),
                );
                assert_eq!(
                    graphics_key_stream(&fwd_m, &colors, depth, 4, 0, 0, dual),
                    graphics_key_stream(&rev_m, &colors, depth, 4, 0, 0, dual),
                );
            }
        }
        // Distinct dual/quad variants stay distinct after canonicalization.
        assert_ne!(
            graphics_key(&[ps.clone(), ms.clone()], &colors, Some(130), 4, 0, 0, false),
            graphics_key(&[ms.clone(), ps.clone()], &colors, Some(130), 4, 0, 0, true),
        );
        assert_ne!(
            graphics_key(&[ps.clone(), ms.clone()], &colors, Some(130), 4, 0, 0, false),
            graphics_key(&[twin, ms.clone()], &colors, Some(130), 4, 0, 0, false),
        );
        // Non-(mesh|vertex, pixel) pairs and 3-stage pipelines keep their order.
        assert_ne!(
            graphics_key(&[ps.clone(), hull.clone()], &colors, Some(130), 4, 0, 0, false),
            graphics_key(&[hull, ps.clone()], &colors, Some(130), 4, 0, 0, false),
        );
        assert_ne!(
            graphics_key(&[ps.clone(), ms.clone(), amp.clone()], &colors, Some(130), 4, 0, 0, false),
            graphics_key(&[amp, ms, ps], &colors, Some(130), 4, 0, 0, false),
        );
    }

    #[test]
    #[ignore]
    fn bench_pipeline_key_and_made_cache() {
        use std::time::Instant;
        let _serial = crate::test_serial::lock();
        let vs = super::super::shader("vertex", b"vs-bench-shader");
        let ps = super::super::shader("pixel", b"ps-bench-shader");
        let shaders = [vs, ps];
        let colors = [97, 10, 28];
        let iters = 200_000usize;

        // Warm up both.
        let mut sink = 0u128;
        for i in 0..1000u32 {
            sink ^= graphics_key_stream(&shaders, &colors, Some(40), i % 4, 0, 4, false);
            sink ^= graphics_key(&shaders, &colors, Some(40), i % 4, 0, 4, false);
        }
        std::hint::black_box(sink);

        let t0 = Instant::now();
        let mut s0 = 0u128;
        for i in 0..iters {
            s0 ^= graphics_key_stream(&shaders, &colors, Some(40), (i & 3) as u32, 0, 4, false);
        }
        let stream_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        std::hint::black_box(s0);

        let t1 = Instant::now();
        let mut s1 = 0u128;
        for i in 0..iters {
            s1 ^= graphics_key(&shaders, &colors, Some(40), (i & 3) as u32, 0, 4, false);
        }
        let flat_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
        std::hint::black_box(s1);
        println!("graphics_key: stream={stream_ns:.1} ns/call, stack_xxh3={flat_ns:.1} ns/call ({:.2}x)", stream_ns / flat_ns);

        // Multi-threaded MADE.lock() vs MADE_CACHE.
        let keys: Vec<u128> = (0..64u128).map(|i| graphics_key(&shaders, &colors, Some(40), i as u32, 0, 4, false)).collect();
        for &k in &keys {
            let _ = MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(k).or_default().clone();
        }
        let bench_made = |label: &str, mode: u8| -> f64 {
            let threads = 5usize;
            let per = 100_000usize;
            let start = std::sync::Barrier::new(threads);
            let total_ns: f64 = std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|_| {
                        let start = &start;
                        let keys = &keys;
                        s.spawn(move || {
                            if mode > 0 {
                                for &k in keys {
                                    let _ = slot_for(k);
                                }
                            }
                            start.wait();
                            let t = Instant::now();
                            for i in 0..per {
                                let k = keys[i & 63];
                                match mode {
                                    0 => {
                                        let slot = MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(k).or_default().clone();
                                        std::hint::black_box(slot);
                                    }
                                    1 => {
                                        let slot = slot_for(k);
                                        std::hint::black_box(slot);
                                    }
                                    _ => {
                                        // Zero-Arc-bounce ready probe (mirrors try_ready_command).
                                        let idx = made_cache_idx(k);
                                        let hit = MADE_CACHE.with(|c| {
                                            let borrow = c.borrow();
                                            let (ek, slot) = borrow[idx].as_ref()?;
                                            if *ek != k {
                                                return None;
                                            }
                                            Some(slot.is_finished())
                                        });
                                        std::hint::black_box(hit);
                                    }
                                }
                            }
                            t.elapsed().as_nanos() as f64 / per as f64
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            });
            let mean = total_ns / threads as f64;
            println!("{label} (5 threads, 64 keys): {mean:.1} ns/call");
            mean
        };
        let old_m = bench_made("MADE.lock()", 0);
        let arc_m = bench_made("MADE_CACHE (512, Arc::clone)", 1);
        let zc_m = bench_made("MADE_CACHE (512, zero-Arc-bounce)", 2);
        println!("  MADE speedup: Arc={:.2}x, zero-Arc={:.2}x", old_m / arc_m, old_m / zc_m);
    }

    #[test]
    fn sets_template_is_copy_and_fits_in_a_cache_line() {
        fn assert_copy<T: Copy + Send + Sync>() {}
        assert_copy::<victory_vulkan::pipeline::SetsTemplate>();
        assert!(std::mem::size_of::<victory_vulkan::pipeline::SetsTemplate>() <= 64);
        if SETS_TEMPLATE.get().is_none() && BOUND.get().is_none() {
            assert!(sets_command_for(0, victory_vulkan::stream::handles::graphics()).is_none());
        }
    }

    #[test]
    fn quad_mask_missing_twin_falls_back_to_ready_plain_while_queueing_twin() {
        let mut twin_queued = 0u32;
        let mut plain_checked = 0u32;
        let out = resolve_async_quad_bind(
            None,
            || { twin_queued += 1; None },
            || {
                plain_checked += 1;
                Some("plain_cmd")
            },
        );
        assert_eq!(out, Some("plain_cmd"));
        assert_eq!(twin_queued, 1);
        assert_eq!(plain_checked, 1);
    }

    #[test]
    fn quad_mask_prelinked_twin_binds_at_its_first_bind() {
        let out = resolve_async_quad_bind(None, || Some("prelinked twin"), || panic!("the plain pipeline is not needed"));
        assert_eq!(out, Some("prelinked twin"));
    }

    #[test]
    fn quad_mask_ready_twin_binds_twin_without_queueing_or_plain_fallback() {
        let mut twin_queued = 0u32;
        let mut plain_checked = 0u32;
        let out = resolve_async_quad_bind(
            Some(Some("twin_cmd")),
            || { twin_queued += 1; None },
            || {
                plain_checked += 1;
                Some("plain_cmd")
            },
        );
        assert_eq!(out, Some("twin_cmd"));
        assert_eq!(twin_queued, 0);
        assert_eq!(plain_checked, 0);
    }

    #[test]
    fn quad_mask_refused_twin_falls_back_to_plain_without_requeueing() {
        let mut twin_queued = 0u32;
        let mut plain_checked = 0u32;
        let out = resolve_async_quad_bind(
            Some(None),
            || { twin_queued += 1; None },
            || {
                plain_checked += 1;
                Some("plain_cmd")
            },
        );
        assert_eq!(out, Some("plain_cmd"));
        assert_eq!(twin_queued, 0);
        assert_eq!(plain_checked, 1);
    }

    #[test]
    fn quad_mask_neither_ready_queues_both_twin_and_plain() {
        let events = std::cell::RefCell::new(Vec::new());
        let out: Option<&str> = resolve_async_quad_bind(
            None,
            || { events.borrow_mut().push("queue_twin"); None },
            || {
                events.borrow_mut().push("queue_plain");
                None
            },
        );
        assert_eq!(out, None);
        assert_eq!(events.into_inner(), vec!["queue_twin", "queue_plain"]);
    }

    #[test]
    fn quad_mask_over_cap_skips_twin_queue_and_uses_plain_path() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "1111000011110000");
        let ps = super::super::test_shader_with_hash("pixel", "2222000022220000");
        let plain_shaders = [vs, ps];
        let twin_shaders = [plain_shaders[0].clone(), super::super::quad_mask::twin_of(&plain_shaders[1], 0b0101)];
        let plain_key = graphics_key(&plain_shaders, &[97], Some(40), 4, 0, 0, false);
        let twin_key = graphics_key(&twin_shaders, &[97], Some(40), 4, 0, 0, false);
        assert_ne!(plain_key, twin_key);

        // When plain is marked refused (ready cell = Some(None)), falling back
        // resolves cleanly with None and never panics without a Vulkan device.
        let plain_slot = slot_for(plain_key);
        plain_slot.set_result(None, false);
        assert!(plain_slot.is_finished());

        // queue_twin_if_first claims the twin slot exactly once (never double-submits).
        let twin_slot = slot_for(twin_key);
        let draw = State::default();
        assert!(!twin_slot.started.load(Ordering::Acquire));
        queue_twin_if_first(&twin_slot, &draw, &twin_shaders, &[97], Some(40), 4, false);
        assert!(twin_slot.started.load(Ordering::Acquire));
        // Second call is a no-op because `slot.begin()` returns false.
        assert!(!twin_slot.begin());
    }

    #[test]
    fn quad_mask_twin_and_plain_neither_ready_queues_plain_slot() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "3333000033330000");
        let ps = super::super::test_shader_with_hash("pixel", "4444000044440000");
        let plain_shaders = [vs, ps];
        let twin_shaders = [plain_shaders[0].clone(), super::super::quad_mask::twin_of(&plain_shaders[1], 0b1010)];
        let plain_key = graphics_key(&plain_shaders, &[87], Some(40), 4, 0, 0, false);
        let twin_key = graphics_key(&twin_shaders, &[87], Some(40), 4, 0, 0, false);
        let draw = State::default();
        let twin_slot = slot_for(twin_key);
        let plain_slot = slot_for(plain_key);
        assert!(twin_slot.is_empty());
        assert!(plain_slot.is_empty());

        let out = resolve_async_quad_bind(
            None,
            || queue_twin_if_first(&twin_slot, &draw, &twin_shaders, &[87], Some(40), 4, false),
            || bind_or_queue_plain(&draw, &plain_shaders, &[87], Some(40), 4, false, plain_key),
        );
        assert!(out.is_none());
        assert!(twin_slot.started.load(Ordering::Acquire), "twin slot was queued");
        assert!(plain_slot.started.load(Ordering::Acquire), "plain slot was queued cleanly");
    }
}

/// Tests and benches with no device: while one lives, every graphics bind is answered as made (after
/// its key and slot were looked up, as a made one is).
#[cfg(test)]
pub(crate) struct TestReady;

#[cfg(test)]
static TEST_READY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
impl TestReady {
    pub(crate) fn new() -> TestReady {
        TEST_READY.fetch_add(1, Ordering::Relaxed);
        TestReady
    }
    fn on() -> bool {
        TEST_READY.load(Ordering::Relaxed) != 0
    }
}

#[cfg(test)]
impl Drop for TestReady {
    fn drop(&mut self) {
        TEST_READY.fetch_sub(1, Ordering::Relaxed);
    }
}
