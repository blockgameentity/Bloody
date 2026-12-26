//! The graphics half of an in-run A/B (`crate::ab::variants`): a graphics pipeline that holds a listed vertex,
//! mesh or pixel program gets one more pipeline per arm, and a bind takes the one of its list's frame.
//!
//! [`swap`] runs after the bind the run makes anyway, so the base pipeline, its keys, its warm-book line and
//! its waits are those of a run without the A/B, and an arm that is not there draws with the base. An arm's
//! pipeline lives here, not in `super::MADE`: the books, the prefetch and the cold eviction never see it.
//!
//! The arm swaps the listed stages only; the others keep the base's module. Its shaders have hashes of their
//! own (`Shader::of_arm`), so its GPL parts and pipelines are others, and what its own warm put into the binary
//! store (keyed by what the driver compiles) answers them.

use std::sync::LazyLock;

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use victory_shaders::{fast_cache::CachedSpirv, names, variant_cache};

use super::*;
use crate::ab::interface::{self, Stage as Module};
use crate::ab::variants::{Outcome, Plan, Slot as Arms};
use crate::pipeline::{async_make, driver_gate, driver_retry, dual_source, dynamic, pc_graphics, quad_mask};

/// What a pipeline is made from.
struct Recipe {
    shaders: Vec<Arc<Shader>>,
    color: Vec<i32>,
    depth: Option<i32>,
    topology: u32,
    elements: Arc<[(u32, u32, u32)]>,
    dual: bool,
}

/// One pipeline of the run that holds a listed program, and its arms.
struct Pair {
    arms: Arc<Arms<Made>>,
    /// Where each arm's pipeline is built (`Slot::begin`: once, and again after a transient refusal).
    building: Vec<Made>,
    recipe: Recipe,
}

/// By the base pipeline's key.
static PAIRS: LazyLock<RwLock<FxHashMap<u128, Arc<Pair>>>> = LazyLock::new(Default::default);

fn stage_order(shader: &Shader) -> bool {
    shader.stage == "pixel"
}

/// `<mesh hash>+<pixel hash>@<8 digits of the pipeline's key>`: the same two programs in another pass, with
/// another mask or blend are another row, as their draws are not the same work.
fn label(recipe: &Recipe, key: u128) -> (Arc<str>, String) {
    let mut stages: Vec<&Arc<Shader>> = recipe.shaders.iter().collect();
    stages.sort_by_key(|s| stage_order(s));
    let hashes: Vec<&str> = stages.iter().map(|s| s.source_hash()).collect();
    let named: Vec<String> = stages
        .iter()
        .map(|s| format!("{} {}", s.stage, names::name_of(s.source_hash()).unwrap_or_else(|| "?".to_owned())))
        .collect();
    let mut pass: Vec<String> = recipe.color.iter().map(|f| format!("c{f}")).collect();
    pass.extend(recipe.depth.map(|f| format!("d{f}")));
    pass.extend(recipe.dual.then(|| "dual".to_owned()));
    pass.extend(quad_mask::any_twin(&recipe.shaders).then(|| "quad".to_owned()));
    (format!("{}@{:08x}", hashes.join("+"), key as u32).into(), format!("{} [{}]", named.join(" + "), pass.join(" ")))
}

impl Pair {
    fn new(plan: &Plan, recipe: Recipe, key: u128) -> Self {
        let (key, name) = label(&recipe, key);
        let n = plan.arms.len();
        Self { arms: Arc::new(Arms::new(key, name, n)), building: (0..n).map(|_| Made::default()).collect(), recipe }
    }
}

/// `base`, the command the run binds for `shaders` in this pass, or the one of the frame's arm.
pub(super) fn swap(
    plan: &'static Plan,
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    base: Command,
) -> Command {
    let Command::BindPipeline { pipeline, .. } = &base else {
        return base;
    };
    let swapped = pc_graphics::effective_shaders_opt(shaders);
    let plain = swapped.as_deref().unwrap_or(shaders);
    if !plain.iter().any(|s| plan.lists(s.source_hash())) {
        return base;
    }
    // As `bind_base` works them out; a masked twin that is not made yet was answered by the plain pipeline.
    let depth = depth.filter(|_| dynamic::uses_depth(draw));
    let dual = dual_source::wanted(draw);
    let key_of = |s: &[Arc<Shader>]| graphics_key(s, color, depth, topology, draw.int_inputs, draw.elements.len(), dual);
    let ready = |key: u128| existing_slot_for(key).filter(|slot| slot.is_ready());
    let quad = quad_mask::apply(plain, draw);
    let twin = quad.as_deref().and_then(|q| ready(key_of(q)).map(|slot| (q, slot)));
    let (used, slot) = twin.map_or_else(|| (plain, ready(key_of(plain))), |(q, slot)| (q, Some(slot)));
    let key = key_of(used);
    let known = PAIRS.read().get(&key).cloned();
    let pair = known.unwrap_or_else(|| {
        let recipe = Recipe { shaders: used.to_vec(), color: color.to_vec(), depth, topology, elements: draw.elements.clone(), dual };
        let mut pairs = PAIRS.write();
        Arc::clone(pairs.entry(key).or_insert_with(|| {
            let pair = Arc::new(Pair::new(plan, recipe, key));
            plan.add(Arc::clone(&pair.arms));
            pair
        }))
    });
    charge(plan, &pair, *pipeline, 0);
    start(plan, &pair);
    let relinked = slot.is_some_and(|slot| slot.relinked());
    let arm = plan.schedule.arm(crate::ab::frame_now());
    let Some(Command::BindPipeline { pipeline, point, layout }) = pick(&pair.arms, arm, relinked) else {
        return base;
    };
    charge(plan, &pair, pipeline, arm);
    Command::BindPipeline { pipeline, point, layout }
}

/// The bind of arm `arm`, or `None` for the base (counted unless the arm is the base). An arm whose
/// link-time-optimised form is not there while the base's is, or the other way round, is not compared yet.
fn pick(arms: &Arms<Made>, arm: usize, base_relinked: bool) -> Option<Command> {
    let made = arms.pick(arm)?;
    let command = (made.relinked() == base_relinked).then(|| made.bind_command()).flatten();
    if command.is_none() {
        arms.not_yet(arm);
    }
    command
}

/// The timestamps of `pipeline` are arm `arm`'s of `pair` from here on.
fn charge(plan: &Plan, pair: &Pair, pipeline: ash::vk::Pipeline, arm: usize) {
    let raw = victory_vulkan::stream::handles::pipeline_raw(pipeline);
    if plan.tagged(raw, &pair.arms.hash, arm) {
        return;
    }
    if arm > 0 {
        // Before the tag: a label is a new pipeline's, which forgets the handle.
        crate::frame_dump::label_pipeline(raw, format!("{} {} [ab v{arm}]", pair.arms.hash, pair.arms.name));
    }
    plan.tag(raw, &pair.arms.hash, arm);
}

/// Starts the arms nobody has built yet, behind every pipeline the title waits for.
fn start(plan: &'static Plan, pair: &Arc<Pair>) {
    for i in 0..pair.building.len() {
        if pair.arms.decided(i) || !pair.building[i].begin() {
            continue;
        }
        let job_pair = Arc::clone(pair);
        let job = move || make_arm(plan, &job_pair, i);
        if async_make::enabled() {
            let lane = async_make::Lane::GiantGraphics;
            async_make::submit_graphics(lane, quad_mask::twin_priority(usize::MAX), Arc::default(), false, Box::new(job));
        } else {
            std::thread::spawn(job);
        }
    }
}

fn make_arm(plan: &Plan, pair: &Pair, i: usize) {
    let (r, slot) = (&pair.recipe, &pair.building[i]);
    let dir = variant_cache::dir_with(&plan.arms[i]);
    let load = |hash: &str| variant_cache::load(dir.as_deref()?, hash);
    let shaders = match arm_shaders(&r.shaders, i + 1, |h| plan.lists(h), |s| s.translated().map(|(m, _)| m), load) {
        Ok(shaders) => shaders,
        Err(outcome) => {
            if let Outcome::Refused(why) = &outcome {
                tracing::warn!(pipeline = %pair.arms.hash, arm = i + 1, %why, "in-run A/B: a variant pipeline was refused");
            }
            pair.arms.decide(i, outcome);
            return;
        }
    };
    let gate = driver_gate::enter(false);
    driver_retry::clear();
    let bytes = combined_spirv_len(&shaders);
    let (made, store_backed) = settle(slot, r.topology, make(&shaders, &r.color, r.depth, r.topology, &r.elements, bytes, r.dual));
    drop(gate);
    let ok = made.is_some();
    if !ok && made::retry_after_refusal(slot, &shaders, || ()) {
        // A bind after the backoff starts it again.
        return;
    }
    slot.set_result(made, store_backed);
    let refused = || Outcome::Refused("no pipeline from the driver (`no Vulkan pipeline for a title pipeline` in the log)".to_owned());
    pair.arms.decide(i, if ok { Outcome::Ready(Arc::clone(slot)) } else { refused() });
}

/// The shaders of arm `arm`: the listed ones with the arm's module where it differs from the base's.
fn arm_shaders(
    shaders: &[Arc<Shader>],
    arm: usize,
    listed: impl Fn(&str) -> bool,
    base: impl Fn(&Shader) -> Result<CachedSpirv, String>,
    variant: impl Fn(&str) -> Option<CachedSpirv>,
) -> Result<Vec<Arc<Shader>>, Outcome<Made>> {
    if victory_shader::emit::mesh_fallback() {
        return Err(Outcome::Refused("the compute fallback of mesh programs has no variants".to_owned()));
    }
    let mut modules = Vec::new();
    for shader in shaders {
        let was = base(shader).map_err(Outcome::<Made>::Refused)?;
        let is = if listed(shader.source_hash()) {
            Some(variant(shader.source_hash()).ok_or(Outcome::<Made>::Missing)?).filter(|m| m.spirv != was.spirv)
        } else {
            None
        };
        modules.push((was, is));
    }
    if modules.iter().all(|(_, is)| is.is_none()) {
        return Err(Outcome::Identical);
    }
    let stages = |swapped: bool| -> Vec<Module<'_>> {
        shaders
            .iter()
            .zip(&modules)
            .map(|(s, (was, is))| Module { stage: s.stage, hash: s.source_hash(), module: is.as_ref().filter(|_| swapped).unwrap_or(was) })
            .collect()
    };
    interface::fits(&stages(false), &stages(true)).map_err(Outcome::<Made>::Refused)?;
    Ok(shaders
        .iter()
        .zip(modules)
        .map(|(s, (_, is))| is.map_or_else(|| Arc::clone(s), |module| s.of_arm(arm, module)))
        .collect())
}

#[cfg(test)]
#[path = "ab_arm_tests.rs"]
mod tests;
