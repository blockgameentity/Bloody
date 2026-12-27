//! What a title pipeline's bind asks again and again and the pipeline itself fixes
//! (`VICTORY_BIND_FACTS`, default on, `=0` = every bind asks as before).
//!
//! A compute `SetPipelineState` used to take the `MADE` map's lock and copy the hash, run
//! `skipped_among` (name-table lookups and a `String` of the name) three times, copy the hash into a
//! `String` five more times (`target`, `taint`, `dispatch_hint` twice, `skin_alloc`), take the
//! `taint::accumulates` and `dispatch_hint::CLASSES` maps' locks and build three `String`s for the
//! books. A graphics `SetPipelineState` cloned `Arc<[Arc<Shader>]>`, ran `effective_shaders`,
//! allocated `writes: Arc<[u8]>`, fetched five separate `pipeline::*_of` fields, recomputed
//! `vertex_layout::integer_inputs`, scanned for mesh hashes, and binary-searched `screen` tables.
//! All of it is a function of the pipeline's container and description, so it is read once and kept
//! here, in the `Pipeline` object, where a bind finds it by one load.
//!
//! What is not fixed by the container is keyed, not guessed: whether a compute pipeline is skipped
//! depends on the ray-tracing gate; whether a graphics pipeline is skipped depends on the
//! skip-all-movies gate; effective graphics shaders depend on the vignette gate; and pending native
//! write masks resolve once the write-mask census decides their layout. Facts are only used with
//! the name table loaded (before it, a bind asks as before). A compute bind that finds its pipeline
//! not made yet (`SlotHandle::made` is `None`) takes the old path from `bind_command` on, so a
//! compile is started exactly as it was.

use std::sync::{Arc, OnceLock};

use super::{Pipeline, Shader, compute, draw_state};
use crate::object::This;

/// Cached bind facts for a pipeline.
pub(crate) enum Facts {
    Compute(Compute),
    /// Boxed so the ~59k created-but-never-bound pipelines do not pay for graphics facts inline.
    Graphics(Box<Graphics>),
}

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
    /// Its name if it is part of a bake (`list::bake`).
    pub(crate) bake: Option<&'static str>,
    /// Whether `hash` is in `skin_alloc`'s immutable skinning-ring hash set.
    pub(crate) is_ring: bool,
    /// `(skipped, why)` by whether ray tracing is on (the movie policy only names pixel programs).
    skip: [OnceLock<(bool, Option<&'static str>)>; 2],
    /// The count of binds left out by policy, made at the first one.
    pub(crate) left_out: OnceLock<&'static crate::work_books::Program>,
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

/// The key-independent facts of one graphics pipeline.
pub(crate) struct Graphics {
    /// The pipeline's original shaders (used whenever vignette is on).
    shaders: draw_state::Shaders,
    /// `(effective_shaders, screen_bits)` when vignette is off.
    vignette_off: OnceLock<(draw_state::Shaders, u8)>,
    /// `screen::bits_of` ORed over every pixel shader in `shaders`.
    screen_bits: u8,
    /// The pipeline's resolved input layout: `(dxgi_format, offset, slot)`.
    pub(crate) elements: Arc<[(u32, u32, u32)]>,
    /// The pipeline's `CB_BLEND0_CONTROL`.
    pub(crate) blend: Option<u32>,
    /// Targets 1..7's `CB_BLENDn_CONTROL`.
    pub(crate) blend_rest: Arc<[u32]>,
    /// The pipeline's depth and stencil words.
    pub(crate) depth_stencil: Option<[u32; 3]>,
    /// The pipeline's `PA_SU_SC_MODE_CNTL`.
    pub(crate) raster: Option<u32>,
    /// The pipeline's depth bias.
    pub(crate) depth_bias: Option<[u32; 3]>,
    /// The pipeline's `DepthClipEnable` (`depth_clip`).
    pub(crate) depth_clip: Option<bool>,
    /// Precomputed `vertex_layout::integer_inputs(&elements)`.
    pub(crate) int_inputs: u32,
    /// Cached write mask once known (fixed at creation or resolved by the write-mask census).
    writes_resolved: OnceLock<Arc<[u8]>>,
    /// Fallback write mask while a native pipeline's state block awaits the write-mask census.
    writes_fallback: Arc<[u8]>,
    /// Shared mesh shader hash if present, so `mesh_probe` avoids scanning and `to_string()`.
    pub(crate) mesh_hash: Option<Arc<str>>,
    /// Its name if it is part of a bake (`list::bake`).
    pub(crate) bake: Option<&'static str>,
    /// `(skipped, why)` by whether `settled_movie::skip_all_movies()` is enabled.
    skip: [OnceLock<(bool, Option<&'static str>)>; 2],
    /// The host pipelines it was bound as (`VICTORY_BIND_KEY_CACHE=1`).
    pub(crate) keys: super::vulkan::kept::Keys,
}

fn writes_arc(masks: [u8; 8]) -> Arc<[u8]> {
    if masks == [0xf; 8] {
        static ALL_F: OnceLock<Arc<[u8]>> = OnceLock::new();
        return Arc::clone(ALL_F.get_or_init(|| Arc::from([0xfu8; 8])));
    }
    Arc::from(masks)
}

fn screen_bits_of(shaders: &[Arc<Shader>]) -> u8 {
    let mut bits = 0u8;
    for s in shaders {
        if s.stage == "pixel" {
            bits |= crate::screen::bits_of(s.hash());
        }
    }
    bits
}

impl Graphics {
    /// Effective shaders and precomputed `screen` bits under the current vignette toggle.
    pub(crate) fn shaders_and_screen_bits(&self) -> (&draw_state::Shaders, u8) {
        if super::pc_graphics::vignette_enabled() {
            (&self.shaders, self.screen_bits)
        } else {
            let (shaders, bits) = self.vignette_off.get_or_init(|| {
                let eff = super::pc_graphics::effective_shaders(&self.shaders);
                let bits = if Arc::ptr_eq(&eff, &self.shaders) {
                    self.screen_bits
                } else {
                    screen_bits_of(&eff)
                };
                (eff, bits)
            });
            (shaders, *bits)
        }
    }

    /// Every target's write mask, shared without allocating per bind.
    pub(crate) fn writes(&self, this: This) -> Arc<[u8]> {
        if let Some(w) = self.writes_resolved.get() {
            return Arc::clone(w);
        }
        let p = super::pipeline(this);
        if let Some(pending) = p.writes.pending.as_ref() {
            if let Some(masks) = pending.resolve() {
                return Arc::clone(self.writes_resolved.get_or_init(|| writes_arc(masks)));
            }
            return Arc::clone(&self.writes_fallback);
        }
        Arc::clone(self.writes_resolved.get_or_init(|| writes_arc(p.writes.now)))
    }

    /// Whether the policy skips this pipeline, and the reason a list's book names, under the current movie gate.
    pub(crate) fn skipped(&self, this: This) -> (bool, Option<&'static str>) {
        let key = usize::from(crate::settled_movie::skip_all_movies());
        *self.skip[key].get_or_init(|| {
            let skipped = super::is_skipped(this);
            (skipped, if skipped { super::skip_reason(this) } else { None })
        })
    }
}

/// Facts of pipeline `this`, or `None` (mixed/empty pipeline, switch off, or name table not loaded).
pub(crate) fn get<'a>(this: This) -> Option<&'a Facts> {
    if this.is_null() || !enabled() || !victory_shaders::names::loaded() {
        return None;
    }
    let p: &'a Pipeline = super::pipeline(this);
    p.facts.get_or_init(|| build(p)).as_ref()
}

/// Facts of the compute pipeline `this`, or `None` (not a plain compute pipeline, the
/// switch is off, or the name table has not loaded: ask as before).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compute<'a>(this: This) -> Option<&'a Compute> {
    match get(this)? {
        Facts::Compute(c) => Some(c),
        Facts::Graphics(_) => None,
    }
}

/// Facts of the graphics pipeline `this`, or `None` (not a plain graphics pipeline, the
/// switch is off, or the name table has not loaded: ask as before).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn graphics<'a>(this: This) -> Option<&'a Graphics> {
    match get(this)? {
        Facts::Graphics(g) => Some(g),
        Facts::Compute(_) => None,
    }
}

fn build(p: &Pipeline) -> Option<Facts> {
    if p.shaders.is_empty() {
        return None;
    }
    let has_compute = compute::is_compute(&p.shaders);
    let has_gfx = p.shaders.iter().any(|s| s.stage == "mesh" || s.stage == "pixel" || s.stage == "vertex");
    if has_compute && has_gfx {
        // A pipeline with both compute and graphics stages takes the old path.
        return None;
    }
    if !has_compute {
        return Some(Facts::Graphics(Box::new(build_graphics(p))));
    }
    let shader = Arc::clone(p.shaders.iter().find(|s| s.stage == "compute")?);
    let hash: Arc<str> = shader.hash().into();
    Some(Facts::Compute(Compute {
        bake: crate::list::bake::among(std::iter::once(shader.hash())),
        is_ring: crate::skin_alloc::is_ring_hash(&hash),
        slot: compute::slot_handle(&shader),
        hint: crate::dispatch_hint::bind_parts(&hash, shader.container()),
        hash,
        shader,
        accumulates: OnceLock::new(),
        skip: Default::default(),
        left_out: OnceLock::new(),
    }))
}

fn build_graphics(p: &Pipeline) -> Graphics {
    let elements = Arc::clone(&p.input_elements);
    let int_inputs = super::vertex_layout::integer_inputs(&elements);
    let writes_fallback = writes_arc(p.writes.now);
    let writes_resolved = OnceLock::new();
    if p.writes.pending.is_none() {
        let _ = writes_resolved.set(Arc::clone(&writes_fallback));
    }
    let mesh_hash = p.shaders.iter().find(|s| s.stage == "mesh").map(|ms| Arc::from(ms.hash()));
    let screen_bits = screen_bits_of(&p.shaders);
    Graphics {
        shaders: Arc::clone(&p.shaders),
        vignette_off: OnceLock::new(),
        screen_bits,
        elements,
        blend: p.blend,
        blend_rest: Arc::clone(&p.blend_rest),
        depth_stencil: p.depth,
        raster: p.raster,
        depth_bias: p.depth_bias,
        depth_clip: p.depth_clip,
        int_inputs,
        writes_resolved,
        writes_fallback,
        bake: crate::list::bake::among(p.shaders.iter().map(|s| s.hash())),
        mesh_hash,
        skip: Default::default(),
        keys: Default::default(),
    }
}

#[cfg(test)]
#[path = "bind_facts_tests.rs"]
pub(crate) mod tests;

/// `VICTORY_BIND_FACTS=0` makes every bind ask as before.
/// Test hook: 0 = the switch decides, 1 = on, 2 = off (an A/B in one process).
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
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
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BIND_FACTS").is_none_or(|v| v != "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}
