//! What a title compute pipeline's bind asks again and again and the pipeline itself fixes
//! (`VICTORY_BIND_FACTS`, default on, `=0` = every bind asks as before).
//!
//! A compute `SetPipelineState` used to take the `MADE` map's lock and copy the hash, run
//! `skipped_among` (name-table lookups and a `String` of the name) three times, copy the hash into a
//! `String` five more times (`target`, `taint`, `dispatch_hint` twice, `skin_alloc`), take the
//! `taint::accumulates` and `dispatch_hint::CLASSES` maps' locks and build three `String`s for the
//! books. All of it is a function of the pipeline's container, so it is read once and kept here, in
//! the `Pipeline` object, where a bind finds it by one load.
//!
//! What is not fixed by the container is keyed, not guessed: whether the pipeline is skipped depends
//! on the ray-tracing gate and whether the name table has loaded. The facts hold a
//! `skipped` answer per ray-tracing gate and are only used with the name table
//! loaded (before it, a bind asks as before). A bind that finds its pipeline not made yet
//! (`SlotHandle::made` is `None`) takes the old path from `bind_command` on, so a compile is started
//! exactly as it was.

use std::sync::{Arc, OnceLock};

use super::{Pipeline, Shader, compute};
use crate::object::This;

/// The key-independent facts of one compute pipeline.
pub(crate) struct Compute {
    /// The compute stage's container.
    pub(crate) shader: Arc<Shader>,
    /// Its hash, shared by every book that names the bound program.
    pub(crate) hash: Arc<str>,
    pub(crate) slot: compute::SlotHandle,
    /// `dispatch_hint`'s answer to this program, `None` when no hint is wanted.
    pub(crate) hint: Option<crate::dispatch_hint::Bound>,
    /// Whether the program updates memory with atomics (`taint::accumulates`), read when first needed.
    accumulates: OnceLock<bool>,
    /// `(skipped, why)` by whether ray tracing is on (the movie policy only names pixel programs).
    skip: [OnceLock<(bool, Option<&'static str>)>; 2],
}

impl Compute {
    pub(crate) fn accumulates(&self) -> bool {
        *self.accumulates.get_or_init(|| crate::taint::accumulates_of(&self.hash, self.shader.container()))
    }

    /// Whether the policy skips this pipeline, and the reason a list's book names, under the current gates.
    pub(crate) fn skipped(&self, this: This) -> (bool, Option<&'static str>) {
        let key = usize::from(crate::pipeline::pc_graphics::raytracing_enabled());
        *self.skip[key].get_or_init(|| {
            let skipped = super::is_skipped(this);
            (skipped, if skipped { super::skip_reason(this) } else { None })
        })
    }
}

/// Facts of the compute pipeline `this`, or `None` (not a compute pipeline of the plain kind, the
/// switch is off, or the name table has not loaded: ask as before).
pub(crate) fn compute<'a>(this: This) -> Option<&'a Compute> {
    if this.is_null() || !enabled() || !victory_shaders::names::loaded() {
        return None;
    }
    let p: &'a Pipeline = super::pipeline(this);
    p.facts.get_or_init(|| build(p)).as_ref()
}

fn build(p: &Pipeline) -> Option<Compute> {
    // A pipeline with a mesh stage is bound by the mesh-fallback rule of `bind_or_prime`: not this path.
    if p.shaders.iter().any(|s| s.stage == "mesh" || s.stage == "pixel" || s.stage == "vertex") {
        return None;
    }
    let shader = Arc::clone(p.shaders.iter().find(|s| s.stage == "compute")?);
    let hash: Arc<str> = shader.hash().into();
    Some(Compute {
        slot: compute::slot_handle(&shader),
        hint: crate::dispatch_hint::bind_parts(&hash, shader.container()),
        hash,
        shader,
        accumulates: OnceLock::new(),
        skip: Default::default(),
    })
}

#[cfg(test)]
#[path = "bind_facts_tests.rs"]
pub(crate) mod tests;

/// `VICTORY_BIND_FACTS=0` makes every bind ask as before.
/// Test hook: 0 = the switch decides, 1 = on, 2 = off (an A/B in one process).
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn enabled() -> bool {
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::BindFacts) {
        return on;
    }
    #[cfg(test)]
    match FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BIND_FACTS").is_none_or(|v| v != "0"))
}
