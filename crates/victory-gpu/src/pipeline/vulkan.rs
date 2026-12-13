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
use std::sync::atomic::{AtomicU64, Ordering};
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

mod made;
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
    super::draw_state::edit(this, |d| {
        d.bind_topology = Some(d.topology_class());
        d.bind = Some((command, Arc::clone(shaders)));
    });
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
        static SAY: OnceLock<bool> = OnceLock::new();
        if *SAY.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT").is_some()) {
            tracing::info!(shaders = ?shaders, "a pipeline waits for its first pass");
        }
        WITHOUT_FORMATS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let (color, depth) = (&formats.0, formats.1);
    bind_for(draw, shaders, color, depth, draw.topology_class())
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
    let swapped = super::pc_graphics::effective_shaders_opt(shaders);
    let shaders = swapped.as_deref().unwrap_or(shaders);
    if shaders.is_empty() || super::skipped_among(shaders).is_some() {
        return None;
    }
    // The depth format is part of the pipeline only when a draw under this
    // state touches the attachment: with the test and the stencil off the
    // pipeline is made without one and runs in a pass with or without depth
    // (`dynamicRenderingUnusedAttachments`).
    let depth = depth.filter(|_| super::dynamic::uses_depth(draw));
    let key = key_with_vertex(
        shaders,
        color,
        depth,
        topology,
        draw,
    );
    // Target 0 blends with `SRC1_*`: the dual-source variant (`super::dual_source`), keyed above.
    let dual = super::dual_source::wanted(draw);
    super::counters::lookup();
    let slot = MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(key).or_default().clone();
    if super::async_make::enabled() {
        return match slot.cell.get() {
            Some(_) => slot.current().map(|pipeline| pipeline.bind_command()),
            None => {
                // The first bind starts the compile; every bind until it is
                // done is a bind of no pipeline, and its draws wait a frame.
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
                if slot.begin() {
                    super::hot_pipelines::note_graphics(shaders, color, depth, topology, &draw.elements, dual);
                    super::counters::miss(draw, shaders, color, depth, topology);
                    let (shaders, color, elements) = (shaders.to_vec(), color.to_vec(), draw.elements.clone());
                    // In the warm book: a cache hit another lane may borrow (`lane_borrow`).
                    let cheap = super::known_hot::graphics(&shaders, &color, depth, topology, &elements, dual);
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
                    if post_or_present || lighting_or_sky || (non_mesh && critical) || parts_ready {
                        super::async_make::submit_front(job);
                    } else {
                        // Scored by class and size, and by how many draws the
                        // frame has dropped for it meanwhile (`async_queue`).
                        let bytes: usize = shaders_bytes;
                        let lane = if non_mesh {
                            super::async_make::Lane::FastGraphics
                        } else {
                            super::async_make::Lane::Graphics
                        };
                        let priority = super::async_make::graphics_priority(class, bytes);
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
                    if let Some(p) = slot.current() {
                        return Some(p.bind_command());
                    }
                }
                let _ = super::waits::blocked(super::waits::id_of(&slot), || {
                    let entry = super::hot_pipelines::Entry::graphics(shaders, color, depth, topology, &draw.elements, dual);
                    (entry.format(), super::waits::name_order(shaders))
                });
                None
            }
        };
    }
    // The slot is initialised once per key: that is the miss.
    slot.cell.get_or_init(|| {
        super::counters::miss(draw, shaders, color, depth, topology);
        let spirv_bytes = combined_spirv_len(shaders);
        super::driver_retry::clear();
        let made = settle(&slot, topology, make(shaders, color, depth, topology, &draw.elements, spirv_bytes, dual));
        // The binding thread's build is not retried (`VICTORY_ASYNC_PIPELINES=0`).
        super::driver_retry::clear();
        super::counters::publish();
        made
    });
    slot.current().map(|pipeline| pipeline.bind_command())
}

/// Sums translated SPIR-V byte lengths across graphics stages (populates
/// `fast_cache` so subsequent `linked::make` / `make` calls hit the cache).
fn combined_spirv_len(shaders: &[Arc<Shader>]) -> usize {
    shaders
        .iter()
        .filter(|s| matches!(s.stage, "vertex" | "pixel" | "mesh"))
        .filter_map(|s| {
            victory_shaders::fast_cache::translate_or_cached(s.hash(), s.container())
                .ok()
                .map(|(t, _)| t.spirv.len())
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
        set_refused: { let s = Arc::clone(&slot); move || s.cell.set(None).is_ok() },
    };
    let spirv_bytes = combined_spirv_len(&shaders);
    let is_mesh = shaders
        .iter()
        .any(|s| s.stage == "mesh" || s.stage == "amplification");
    let class = graphics_class_for_shaders(&shaders);
    let entry = super::hot_pipelines::Entry::graphics(&shaders, &color, depth, topology, &elements, dual);
    let cheap = super::known_hot::contains(&entry);
    // Every part is made already: this build is a link, whatever the shaders weigh, so it stays
    // on the lane it is on instead of queueing again behind the compiles of a bigger tier.
    let parts_ready = super::store_prefetch::fastpath()
        && super::linked::parts_ready(&shaders, &super::topology::of(topology), &elements, dual);
    if !parts_ready
        && let Some(next_lane) = super::async_make::graphics_next_tier(lane, spirv_bytes, is_mesh, class)
    {
        let priority = super::async_make::graphics_priority(class, spirv_bytes);
        let blocked = Arc::clone(&slot.blocked);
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
    let began = std::time::Instant::now();
    // One build at a time while the driver answers `VK_ERROR_UNKNOWN` (`driver_gate`).
    // Known hits get their own small gate while a storm lasts.
    let gate = super::driver_gate::enter(cheap);
    super::driver_retry::clear();
    let compile_began = std::time::Instant::now();
    let made = settle(&slot, topology, make(&shaders, &color, depth, topology, &elements, spirv_bytes, dual));
    drop(gate);
    let ok = made.is_some();
    if ok {
        // A compile that took seconds is not a cheap hit next run (`slow_list`).
        super::slow_list::note(&entry.format(), compile_began.elapsed());
    }
    super::waits::worked(super::waits::id_of(&slot), began.elapsed());
    let mut complete = Some(complete);
    if !ok && made::retry_after_refusal(&slot, &shaders, || drop(complete.take())) {
        // Asked again by the first bind after the backoff (`Slot::begin`).
        super::counters::publish();
        return;
    }
    if ok && slot.attempts() > 0 {
        super::driver_retry::made_on_retry();
    }
    let _ = slot.cell.set(made);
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
    bind_in_inner(draw, shaders, command, false)
}

/// Submission-time form: waits for the compile this bind started instead of
/// emitting a second null bind into a one-shot stream.
pub(crate) fn bind_in_at_submission(
    draw: &State,
    shaders: &[Arc<Shader>],
    command: &Command,
) -> Option<Command> {
    bind_in_inner(draw, shaders, command, true)
}

fn bind_in_inner(
    draw: &State,
    shaders: &[Arc<Shader>],
    command: &Command,
    wait: bool,
) -> Option<Command> {
    let Command::BeginTarget { color, depth, .. } = command else {
        return None;
    };
    // `as_raw` rather than the type's name: this crate has no `ash`, and a
    // format is a word here for the same reason it is one in `key`.
    let color: smallvec::SmallVec<[i32; 8]> = color.iter().map(|(_, _, format)| format.as_raw()).collect();
    let depth = depth.map(|(_, _, format)| format.as_raw());
    let topology = draw.bind_topology.unwrap_or_else(|| draw.topology_class());
    let sync = made::sync_only(shaders);
    let wait = wait || sync.is_some();
    if wait
        && super::async_make::enabled()
        && let Some(slot) = pipeline_slot(draw, shaders, &color, depth, topology)
        && slot.cell.get().is_none()
    {
        sync.map_or_else(|| slot.wait(), |limit| slot.wait_for(limit));
    }
    let made = bind_for(draw, shaders, &color, depth, topology);
    if wait && super::async_make::enabled() && made.is_none() {
        // This may be the first call that had pass formats, and therefore the
        // call that started the compile. Waiting only for slots that already
        // existed above would still submit this one-shot list with a null.
        if let Some(slot) = pipeline_slot(draw, shaders, &color, depth, topology) {
            sync.map_or_else(|| slot.wait(), |limit| slot.wait_for(limit));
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
    MADE.get()?.lock().get(&key).cloned()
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

#[cfg(test)]
pub(crate) use super::storage_textures::{test_seed_storage_placed_slot, test_seed_storage_slot};
#[cfg(test)]
pub(crate) use super::textures::{test_seed_placed_slot, test_seed_sampled_slot_with};
pub(crate) use super::storage_textures::{
    bind_storage_placed, bind_storage_texture, clear_storage_slot_if,
};
pub(crate) use super::textures::{
    bind_placed_texture, bind_sampled_texture, clear_sampled_slot_if, forget_texture_slots,
    make_placed_texture, placed_texture_cached,
};

/// Same as [`sets_command`], binding the parameters ring at `offset`.
pub(crate) fn sets_command_at(offset: u32) -> Option<Command> {
    sets_command_for(offset, victory_vulkan::stream::handles::graphics())
}

/// [`sets_command_at`] at either bind point: a dispatch reads its sets from
/// the compute point, which a graphics bind does not touch.
pub(crate) fn sets_command_for(offset: u32, point: Point) -> Option<Command> {
    let bound = BOUND.get()?.as_ref()?;
    let layout = LAYOUT.get()?.as_ref()?;
    if bound.uses_push_descriptor() {
        Some(Command::PushDescriptorBuffer {
            point,
            layout: layout.handle(),
            set: victory_vulkan::pipeline::PARAMETERS_SET,
            binding: victory_vulkan::pipeline::PARAMETERS_BINDING,
            buffer: bound.parameters_buffer(),
            offset: u64::from(offset),
            range: victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES,
            sampled_set: bound.sampled_set(),
            storage_set: bound.storage_set(),
        })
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
    BOUND
        .get_or_init(|| match Bound::new(device, layout) {
            Ok(bound) => {
                tracing::info!(
                    sets = bound.all().len(),
                    first_set = bound.first_set(),
                    "the descriptor sets a title pipeline binds"
                );
                let bound = Arc::new(bound);
                super::sampler_state::flush(&bound);
                Some(bound)
            }
            Err(why) => {
                tracing::warn!(why, "no descriptor sets for any title pipeline");
                None
            }
        })
        .clone()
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

/// Makes the linked parts of one graphics pipeline now, on the calling thread, and keeps them
/// in the run's part maps without linking anything (`super::store_prefetch`). `true` when
/// every part exists.
pub(super) fn prefetch(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    elements: &[(u32, u32, u32)],
    dual: bool,
) -> bool {
    let Some(queue) = crate::record::shared() else { return false };
    let device = queue.device();
    if !super::linked::enabled() {
        return false;
    }
    let fallback = victory_shader::emit::mesh_fallback();
    let mesh_enabled = fallback
        || (device.extensions.mesh_shader && !std::env::var_os("VICTORY_MESH_SHADERS").is_some_and(|v| v == "0"));
    if unsupported_graphics_stage(shaders, mesh_enabled).is_some() {
        return false;
    }
    let Some(layout) = layout_with_sets(device, shaders) else { return false };
    let shape = super::topology::of(topology);
    super::linked::prefetch(device, layout, shaders, color, depth, &shape, elements, dual)
}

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
    let mut modules = Vec::new();
    let mut dump_stages: Vec<(String, String, Vec<u8>)> = Vec::new();
    let mut outputs: Option<Vec<u32>> = None;
    let mut max_spirv_bytes = 0usize;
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
            let pipeline = made_ok(pipeline, topology, linked.stages.clone(), shaders, spirv_bytes, began);
            return Some((pipeline, Some(linked)));
        }
        if transient && super::driver_retry::enabled() {
            // The driver refused a part or the link with VK_ERROR_UNKNOWN: the
            // whole pipeline would meet the same driver now. Asked again later.
            refused(shaders, "a GPL part or the link was refused with ERROR_UNKNOWN");
            return None;
        }
    }
    for shader in shaders {
        // The console's graphics stages that Vulkan takes as they are. A
        // domain, hull or geometry shader is not made here: its stage needs
        // state this module has no way to state yet, and a pipeline built
        // without it would draw the wrong thing rather than nothing.
        let stage = match shader.stage {
            "vertex" => 0u8,
            "pixel" => 1,
            "mesh" => 6,
            _ => continue,
        };
        let hash = shader.hash();
        let (translation, cached) =
            match victory_shaders::fast_cache::translate_or_cached(hash, shader.container())
            {
                Ok(pair) => pair,
                Err(e) => {
                    refused(
                        shaders,
                        &format!("{} {hash} does not translate: {e}", shader.stage),
                    );
                    return None;
                }
            };
        // The mesh stage of the compute fallback is a vertex stage that pulls the records the
        // compute form stored (`victory_spirv_emit::mesh_pull`).
        let (mut translation, stage) = (translation, stage);
        let stage = if fallback && stage == 6 {
            if victory_spirv_emit::mesh_pull::SlotLayout::of(&translation.mesh_pull).is_none() {
                refused(shaders, &format!("mesh {hash} has no compute form to pull from"));
                return None;
            }
            translation.spirv = victory_spirv_emit::mesh_pull::pull_vertex_shader(&translation.mesh_pull[2..]);
            0u8
        } else {
            stage
        };
        crate::shader_traits::note(hash, &translation.spirv);
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if stage == 0 {
                let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 6 || n.is_power_of_two() {
                    tracing::info!(
                        vertex_shaders = n,
                        hash = %hash,
                        cached,
                        attributes = translation.vertex_inputs.len(),
                        locations = ?translation.vertex_inputs,
                        root_cbvs = ?translation.root_cbvs,
                        root_srvs = ?translation.root_srvs,
                        "what a vertex shader reads"
                    );
                }
            }
        }
        // `VICTORY_SPIRV_DUMP=dir` writes every emitted module there: the
        // remaining question -- a picture that never appears with every state
        // and every number correct -- is a question about the module, and
        // `spirv-dis`/`spirv-val` are what answer it.
        if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{}-{hash}.spv", shader.stage));
            let _ = std::fs::write(&path, &translation.spirv);
        }
        // A vertex attribute the title fetches as integers is read as such.
        let retyped = (stage == 0)
            .then(|| super::integer_inputs::retyped(elements, &translation.vertex_inputs, &translation.spirv))
            .flatten();
        let spirv: std::borrow::Cow<'_, [u8]> = match retyped {
            Some((_, spirv)) => {
                if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
                    let name = format!("{}-{hash}-uint.spv", shader.stage);
                    let _ = std::fs::write(std::path::Path::new(&dir).join(name), &spirv);
                }
                std::borrow::Cow::Owned(spirv)
            }
            None => std::borrow::Cow::Borrowed(&translation.spirv),
        };
        // The dual-source variant: `mrt1` is the second input of target 0's blend.
        let spirv = match (dual && stage == 1).then(|| super::dual_source::pixel(hash, &spirv)).flatten() {
            Some(dual_spirv) => std::borrow::Cow::Owned(dual_spirv),
            None => spirv,
        };
        // `VICTORY_SPIRV_OVERRIDE=dir`: a hand-edited `<stage>-<hash>.spv` there replaces the module
        // (edit a dumped `.spvasm`, `spirv-as` it, see what the picture does).
        let spirv = super::spirv_override::apply(shader.stage, &hash.to_string(), &spirv);
        if stage == 1 {
            // Its outputs against the attachment formats (`super::output_kinds`).
            super::output_kinds::check_module(hash, &spirv, color);
        }
        max_spirv_bytes = max_spirv_bytes.max(spirv.len());
        let module = match device.shader_module(&spirv) {
            Ok(module) => module,
            Err(e) => {
                refused(shaders, &format!("{} {hash} is not a module: {e}", shader.stage));
                return None;
            }
        };
        let flags = match victory_vulkan::warm::stage_of(stage) {
            Ok(flags) => flags,
            Err(e) => {
                refused(shaders, &e);
                return None;
            }
        };
        // The vertex attributes this stage declares: the list names exactly
        // these locations when it states the vertex input (`super::dynamic`).
        if stage == 0 {
            shader.set_inputs(&translation.vertex_inputs);
        }
        if stage == 0 {
            outputs = Some(translation.vertex_outputs.clone());
        }
        dump_stages.push((
            shader.stage.to_owned(),
            hash.to_string(),
            super::linked::parts::kept_bytes(&spirv),
        ));
        modules.push((flags, module));
    }
    // A rectangle list: the stage that completes each rectangle's fourth
    // corner from the vertex shader's outputs (`super::topology`).
    // With no vertex stage there is nothing to complete, and the pipeline is
    // refused below for that.
    if let (true, Some(outputs)) = (shape.rects, outputs) {
        let spirv = victory_spirv_emit::rect_gs::rect_list_gs(&outputs);
        let made = device.shader_module(&spirv).and_then(|module| {
            victory_vulkan::warm::stage_of(4).map(|flags| (flags, module))
        });
        match made {
            Ok(stage) => {
                dump_stages.push(("rect".to_owned(), String::new(), super::linked::parts::kept_bytes(&spirv)));
                modules.push(stage);
            }
            Err(e) => {
                refused(shaders, &format!("the rectangle stage is not a module: {e}"));
                return None;
            }
        }
    }
    if modules.is_empty() {
        refused(shaders, "no vertex or pixel stage to build a graphics pipeline from");
        return None;
    }
    let stages: Vec<Stage<'_>> = modules
        .iter()
        .map(|(stage, module)| Stage {
            stage: *stage,
            module,
        })
        .collect();
    use victory_vulkan::stream::handles::format;
    let color: Vec<_> = color.iter().map(|bits| format(*bits)).collect();
    let depth = depth.map(format);
    let began = std::time::Instant::now();
    let _big_guard = super::async_make::graphics_compile_lock(graphics_class_for_shaders(shaders), max_spirv_bytes);
    let result = Pipeline::graphics(
        device,
        layout,
        &stages,
        &color,
        depth,
        Graphics {
            // The class of the title's primitive: a rectangle list is a
            // triangle list into the stage above. The primitive itself, the
            // vertex input, the blend and the depth/stencil are dynamic state
            // the list sets (`super::dynamic`), not part of this pipeline.
            topology: victory_vulkan::translate::topology(shape.vulkan).ok(),
            ..Default::default()
        },
        super::vk_cache::cache(device).map_or_else(Default::default, victory_vulkan::cache::Cache::handle),
    );
    drop(_big_guard);
    if max_spirv_bytes > 64 * 1024 {
        victory_core::arena::trim();
    } else {
        victory_core::arena::trim_soon();
    }
    match result {
        Ok(pipeline) => Some((made_ok(pipeline, topology, dump_stages, shaders, spirv_bytes, began), None)),
        Err(e) => {
            refused(shaders, &e);
            None
        }
    }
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
    use xxhash_rust::xxh3::Xxh3;
    let mut h = Xxh3::new();
    let word = |h: &mut Xxh3, w: u32| h.update(&w.to_le_bytes());
    // A count before each list, a tag before each option: no two inputs
    // stream the same bytes.
    word(&mut h, shaders.len() as u32);
    for shader in shaders {
        h.update(shader.stage.as_bytes());
        h.update(&[0]);
        h.update(shader.hash().as_bytes());
        h.update(&[0]);
    }
    word(&mut h, color.len() as u32);
    for &bits in color {
        word(&mut h, bits as u32);
    }
    word(&mut h, u32::from(depth.is_some()));
    word(&mut h, depth.unwrap_or(0) as u32);
    word(&mut h, topology);
    // A module retyped for integer vertex inputs (`make`, `integer_inputs`):
    // two layouts that differ in which inputs are integers are two modules,
    // and the retype happens only when the layout has as many elements as the
    // shader has inputs, so with integers in it the count is part of it too.
    word(&mut h, draw.int_inputs);
    word(&mut h, if draw.int_inputs == 0 { 0 } else { draw.elements.len() as u32 });
    // The dual-source variant (`super::dual_source`) is another pixel module. Only it streams
    // a word, so every other key is the digest it was before.
    if super::dual_source::wanted(draw) {
        h.update(b"dual-source");
    }
    h.digest128()
}

/// What became of the host pipeline for `shaders` in a pass with `formats`
/// under the state `draw`, for [`super::unbound`]: asked for and still being
/// made by a worker, refused by the translation or the driver, or never asked
/// for under these formats.
pub(super) fn slot_state(draw: &State, shaders: &[Arc<Shader>]) -> &'static str {
    let Some(formats) = &draw.formats else {
        return "no pass formats yet";
    };
    let depth = formats.1.filter(|_| super::dynamic::uses_depth(draw));
    let key = key_with_vertex(
        shaders,
        &formats.0,
        depth,
        draw.bind_topology.unwrap_or_else(|| draw.topology_class()),
        draw,
    );
    let Some(slot) = MADE.get().and_then(|m| m.lock().get(&key).cloned()) else {
        return "never asked for under this pass's formats";
    };
    match slot.cell.get() {
        None if slot.started.load(Ordering::Acquire) => "still being made on a worker (async compiling)",
        None if slot.attempts() > 0 => "refused with VK_ERROR_UNKNOWN, asked again after a backoff",
        None => "asked for, compile not started",
        Some(_) if slot.current().is_none() => "refused: translation or pipeline creation failed",
        Some(_) => "made now (the bind that dropped it was earlier)",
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
}
