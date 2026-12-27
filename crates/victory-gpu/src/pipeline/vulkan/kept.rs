//! The host pipelines one title pipeline was bound as, kept in its bind facts
//! (`VICTORY_BIND_KEY_CACHE=1`, off by default; `super::super::bind_facts::Graphics::keys`).
//!
//! `super::bind_for` streams the stage names and hashes into `super::graphics_key` on every bind and
//! then looks the digest up in a 512-entry cache per thread, with the `MADE` lock behind it. A run
//! binds ~1.7k keys, but each title pipeline only under a few passes: here a bind compares what the
//! key is made of with what this pipeline was bound under before, and takes the slot it found then.
//!
//! What `graphics_key` reads, and where it is held here:
//! - the stages, their order and hashes: the shader list itself ([`Entry::shaders`], by address, kept
//!   alive so the address is not another list's; a `Shader`'s stage and hash never change);
//! - colour formats, depth format (after `uses_depth`), topology class, integer inputs, element
//!   count, dual source: [`Shape`], worked out anew on every bind.
//!
//! What `bind_for` decides before the key sends the bind down the old path instead ([`shape_of`]):
//! a program the policy skips, a vignette twin, a quad mask (its pixel stage is a twin, and the
//! answer changes when the twin is made), no pass formats yet. The write masks, blend, stride, depth
//! and stencil state are dynamic: they are not in the key and not here.
//!
//! An entry is made only for a slot that is ready, and a hit still asks the slot
//! (`Slot::ready_command`): an optimised relink is taken, a use is noted for cold eviction, and an
//! evicted pipeline takes the old path, which starts its reload.

use std::sync::{Arc, OnceLock};

use victory_vulkan::stream::Command;

use super::{Made, bind_command, existing_slot_for, graphics_key};
use crate::pipeline::draw_state::{Shaders, State};
use crate::sharded::Sharded;

/// Passes one title pipeline is kept under; a bind under any further one takes the old path.
const PASSES: usize = 4;
/// D3D12's most render targets.
const TARGETS: usize = 8;

static HITS: Sharded = Sharded::new();
static KEPT: Sharded = Sharded::new();
static FULL: Sharded = Sharded::new();

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, counter) in [("hit", &HITS), ("kept", &KEPT), ("full", &FULL)] {
        out.push((format!("bind_key.{name}"), counter.get()));
    }
}

/// May be flipped in a run: an entry never changes and a hit still asks its slot, so nothing goes stale while it is off.
fn enabled() -> bool {
    use victory_core::ab::live;
    let own = own_value();
    live::get(live::Live::BindKeyCache).unwrap_or(own)
}

fn own_value() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BIND_KEY_CACHE").is_some_and(|v| v == "1");
        if on || victory_core::ab::live::named(victory_core::ab::live::Live::BindKeyCache) {
            crate::counters::register_provider(fields);
        }
        on
    })
}

/// Everything `graphics_key` reads besides the shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    /// The first `targets` are the pass's formats, the rest 0.
    color: [i32; TARGETS],
    targets: usize,
    depth: Option<i32>,
    topology: u32,
    int_inputs: u32,
    elements: usize,
    dual: bool,
}

impl Shape {
    fn key(&self, shaders: &Shaders) -> u128 {
        graphics_key(
            shaders,
            &self.color[..self.targets],
            self.depth,
            self.topology,
            self.int_inputs,
            self.elements,
            self.dual,
        )
    }
}

/// The shape of a bind of `shaders` under `draw`, as `bind_command` and `bind_for` work it out, or
/// `None` where they bind something other than `shaders` themselves, or nothing.
fn shape_of(draw: &State, shaders: &Shaders) -> Option<Shape> {
    use crate::pipeline::{dual_source, dynamic, pc_graphics, skipped_among};
    let formats = draw.formats.as_ref()?;
    if shaders.is_empty()
        || draw.quad_bits.is_some()
        || formats.0.len() > TARGETS
        || pc_graphics::effective_shaders_opt(shaders).is_some()
        || skipped_among(shaders).is_some()
    {
        return None;
    }
    let mut color = [0; TARGETS];
    color[..formats.0.len()].copy_from_slice(&formats.0);
    Some(Shape {
        color,
        targets: formats.0.len(),
        depth: formats.1.filter(|_| dynamic::uses_depth(draw)),
        topology: draw.topology_class(),
        int_inputs: draw.int_inputs,
        elements: draw.elements.len(),
        dual: dual_source::wanted(draw),
    })
}

struct Entry {
    shaders: Shaders,
    shape: Shape,
    /// The digest `slot` is filed under.
    key: u128,
    slot: Made,
}

/// The passes of one title pipeline. Entries are written once and never change, so a bind reads
/// them without a lock.
#[derive(Default)]
pub(crate) struct Keys([OnceLock<Entry>; PASSES]);

impl Keys {
    fn find(&self, shaders: &Shaders, shape: &Shape) -> Option<&Entry> {
        self.0
            .iter()
            .map_while(OnceLock::get)
            .find(|e| Arc::ptr_eq(&e.shaders, shaders) && e.shape == *shape)
    }

    fn is_full(&self) -> bool {
        self.0[PASSES - 1].get().is_some()
    }

    /// Files `slot` in the first free place. Two threads may file the same pass twice: the second
    /// entry says the same and is never reached.
    fn keep(&self, shaders: &Shaders, shape: Shape, key: u128, slot: Made) {
        let mut entry = Entry { shaders: Arc::clone(shaders), shape, key, slot };
        for place in &self.0 {
            match place.set(entry) {
                Ok(()) => return,
                Err(back) => entry = back,
            }
        }
    }
}

/// Everything `shape_of` checks besides `effective_shaders_opt` and `skipped_among`, for callers
/// (`list::set_pipeline::graphics_bind`) that already resolved the vignette swap and policy skip.
#[inline]
fn shape_of_checked(draw: &State, shaders: &Shaders) -> Option<Shape> {
    use crate::pipeline::{dual_source, dynamic};
    let formats = draw.formats.as_ref()?;
    if shaders.is_empty() || draw.quad_bits.is_some() || formats.0.len() > TARGETS {
        return None;
    }
    debug_assert!(
        crate::pipeline::pc_graphics::effective_shaders_opt(shaders).is_none(),
        "bind_checked caller must pass vignette-resolved shaders"
    );
    let mut color = [0; TARGETS];
    color[..formats.0.len()].copy_from_slice(&formats.0);
    Some(Shape {
        color,
        targets: formats.0.len(),
        depth: formats.1.filter(|_| dynamic::uses_depth(draw)),
        topology: draw.topology_class(),
        int_inputs: draw.int_inputs,
        elements: draw.elements.len(),
        dual: dual_source::wanted(draw),
    })
}

/// [`bind_command`] for a pipeline whose facts hold `keys`.
pub(crate) fn bind(draw: &State, shaders: &Shaders, keys: Option<&Keys>) -> Option<Command> {
    match keys {
        // An in-run A/B picks an arm behind `bind_command`.
        Some(keys) if enabled() && !crate::ab::variants::on() => bind_kept(draw, shaders, keys),
        _ => bind_command(draw, shaders),
    }
}

/// [`bind`] when the caller already checked policy skip (`skipped`) and resolved vignette swaps
/// (`shaders`). Behind `VICTORY_BIND_DESC_FAST=1`, skips re-running `effective_shaders_opt` and
/// `skipped_among` on every bind.
pub(crate) fn bind_checked(
    draw: &State,
    shaders: &Shaders,
    keys: &Keys,
    skipped: bool,
) -> Option<Command> {
    if skipped {
        return None;
    }
    if crate::pipeline::hook_switch::BIND_DESC_FAST.on() && !crate::ab::variants::on() {
        return bind_kept_with(draw, shaders, keys, shape_of_checked);
    }
    bind(draw, shaders, Some(keys))
}

fn bind_kept(draw: &State, shaders: &Shaders, keys: &Keys) -> Option<Command> {
    bind_kept_with(draw, shaders, keys, shape_of)
}

fn bind_kept_with(
    draw: &State,
    shaders: &Shaders,
    keys: &Keys,
    shape_fn: impl FnOnce(&State, &Shaders) -> Option<Shape>,
) -> Option<Command> {
    let Some(shape) = shape_fn(draw, shaders) else {
        return bind_command(draw, shaders);
    };
    if let Some(entry) = keys.find(shaders, &shape) {
        debug_assert_eq!(entry.key, shape.key(shaders), "a kept bind is the pipeline its key names");
        if let Some(Some(command)) = entry.slot.ready_command() {
            crate::pipeline::counters::lookup();
            HITS.add(1);
            return Some(command);
        }
        // Evicted since: the old path makes it again, in the same slot.
        return bind_command(draw, shaders);
    }
    let command = bind_command(draw, shaders)?;
    if keys.is_full() {
        FULL.add(1);
        return Some(command);
    }
    // A bind can be answered before its slot is ready; that one is not kept.
    let key = shape.key(shaders);
    if let Some(slot) = existing_slot_for(key).filter(|slot| slot.is_ready()) {
        keys.keep(shaders, shape, key, slot);
        KEPT.add(1);
    }
    Some(command)
}

#[cfg(test)]
pub(crate) fn test_shape_check(draw: &State, shaders: &Shaders, checked: bool) -> bool {
    if checked {
        shape_of_checked(draw, shaders).is_some()
    } else {
        shape_of(draw, shaders).is_some()
    }
}

#[cfg(test)]
#[path = "kept_tests.rs"]
mod tests;
