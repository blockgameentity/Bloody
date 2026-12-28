//! The draw state a title sets on a command list, kept **per list**.
//!
//! D3D12 state belongs to the list: it is set between `Reset` and `Close` and
//! does not carry over to another list. The title records several lists at
//! once from different threads, and a process-wide copy of "the pipeline, the
//! stride, the topology, the pass formats in force" let one list's calls land
//! in another list's pipeline builds and submission-time bind injection --
//! a different picture from run to run.
//!
//! The map is locked only for a field's read or write, never across a pipeline
//! build (which takes the queue's lock) or a list's own lock: callers take a
//! [`snapshot`] and work on that.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::Deref;
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use rustc_hash::FxHasher;
use victory_vulkan::stream::Command;

use crate::pipeline::Shader;
use crate::pipeline::hook_switch::Switch;

/// The shaders a bind was made from, shared with the pipeline that owns them.
pub(crate) type Shaders = Arc<[Arc<Shader>]>;

/// Colour and depth formats of a pass.
pub(crate) type Formats = (Vec<i32>, Option<i32>);

/// What one list has set at one moment.
#[derive(Clone, Default)]
pub(crate) struct State {
    /// The graphics bind in force, and the shaders it was made from.
    pub(crate) bind: Option<(Command, Shaders)>,
    /// The topology class `bind` was built for, not a later dynamic change.
    pub(crate) bind_topology: Option<u32>,
    /// `IASetPrimitiveTopology`, as stated.
    pub(crate) topology: Option<u32>,
    /// The vertex stride last stated.
    pub(crate) stride: Option<u32>,
    /// The bound pipeline's input layout: `(format, offset, slot)`.
    pub(crate) elements: Arc<[(u32, u32, u32)]>,
    /// The bound pipeline's `CB_BLEND0_CONTROL`, when its description named one.
    pub(crate) blend: Option<u32>,
    /// The bound pipeline's depth and stencil words, likewise.
    pub(crate) depth_stencil: Option<[u32; 3]>,
    /// Its `PA_SU_SC_MODE_CNTL`: culled faces and front winding (`pipeline::raster_mode`).
    pub(crate) raster: Option<u32>,
    /// Its depth bias: constant, clamp and slope as `f32` bits (`pipeline::depth_bias`).
    pub(crate) depth_bias: Option<[u32; 3]>,
    /// Its `DepthClipEnable` (`pipeline::depth_clip`): `None` = old host default.
    pub(crate) depth_clip: Option<bool>,
    /// `OMSetDepthBounds(min, max)` as `f32` bits; `None` resets to D3D12's `0.0..=1.0`.
    pub(crate) depth_bounds: Option<[u32; 2]>,
    /// Colour and depth formats of the pass the last `OMSetRenderTargets` named.
    pub(crate) formats: Option<Arc<Formats>>,
    /// Which of `elements` are integer-typed, a bit each: the part of the input
    /// layout a vertex shader module can depend on (`vertex_layout::integer_inputs`).
    pub(crate) int_inputs: u32,
    /// `OMSetBlendFactor`: the constant colour blend factors read. D3D12's
    /// default, before the title sets one, is all ones.
    pub(crate) blend_factor: Option<[f32; 4]>,
    /// Targets 1..7's `CB_BLENDn_CONTROL`, when the bound pipeline's description
    /// named them (`description::blends`); target 0 is [`Self::blend`].
    pub(crate) blend_rest: Arc<[u32]>,
    /// Every target's `RenderTargetWriteMask`, D3D12's own byte each; empty
    /// where nothing described one, which is every channel of every target.
    pub(crate) writes: Arc<[u8]>,
    /// The vertex and index binds in force.
    pub(crate) vertex: Option<Command>,
    pub(crate) index: Option<Command>,
    /// `OMSetSampleMaskX`: the pixels of a 2x2 quad a draw keeps (bit `(x & 1) | (y & 1) << 1`),
    /// `None` for all (`pipeline::quad_mask`). The console resets it at every `SetPipelineState`.
    pub(crate) quad_bits: Option<u8>,
    /// The frame an in-run A/B chose this recording's arm by (`crate::ab::list_scope`), for the binds a
    /// submission puts in on another thread.
    pub(crate) ab_frame: Option<u64>,
}

/// Dynamic-state slot-group dirty bits on [`Draw::dirty_mask`].
pub(crate) const DIRTY_TOPO: u8 = 1 << 0;
pub(crate) const DIRTY_VERTEX: u8 = 1 << 1;
pub(crate) const DIRTY_BLEND: u8 = 1 << 2;
pub(crate) const DIRTY_DEPTH: u8 = 1 << 3;
pub(crate) const DIRTY_BLEND_FACTOR: u8 = 1 << 4;
pub(crate) const DIRTY_ALL: u8 =
    DIRTY_TOPO | DIRTY_VERTEX | DIRTY_BLEND | DIRTY_DEPTH | DIRTY_BLEND_FACTOR;

#[path = "draw_state_blood.rs"]
mod blood;

/// Lightweight snapshot of the `State` fields that feed `dynamic::block`, used
/// by [`edit`] and [`edit_and_snapshot`] to maintain [`Draw::dirty_mask`]
/// without cloning `State` or changing external callers.
struct DynamicMeta {
    topology: Option<u32>,
    stride: Option<u32>,
    blend: Option<u32>,
    depth_stencil: Option<[u32; 3]>,
    raster: Option<u32>,
    depth_bias: Option<[u32; 3]>,
    depth_clip: Option<bool>,
    depth_bounds: Option<[u32; 2]>,
    blend_factor: Option<[f32; 4]>,
    bind_shaders: (*const Arc<Shader>, usize),
    elements: (*const (u32, u32, u32), usize),
    blend_rest: (*const u32, usize),
    writes: (*const u8, usize),
    formats: Option<*const Formats>,
}

#[inline]
fn slice_id<T>(s: &[T]) -> (*const T, usize) {
    let len = s.len();
    (if len == 0 { std::ptr::null() } else { s.as_ptr() }, len)
}

impl DynamicMeta {
    #[inline]
    fn of(s: &State) -> Self {
        Self {
            topology: s.topology,
            stride: s.stride,
            blend: s.blend,
            depth_stencil: s.depth_stencil,
            raster: s.raster,
            depth_bias: s.depth_bias,
            depth_clip: s.depth_clip,
            depth_bounds: s.depth_bounds,
            blend_factor: s.blend_factor,
            bind_shaders: match s.bind.as_ref() {
                Some((_, shaders)) => slice_id(shaders),
                None => (std::ptr::null(), usize::MAX),
            },
            elements: slice_id(&s.elements),
            blend_rest: slice_id(&s.blend_rest),
            writes: slice_id(&s.writes),
            formats: s.formats.as_ref().map(Arc::as_ptr),
        }
    }

    #[inline]
    fn diff(&self, after: &State) -> u8 {
        if victory_blood::hooks_fast::enabled() {
            return blood::diff_meta(self, after);
        }
        self.diff_scalar(after)
    }

    #[inline]
    fn diff_scalar(&self, after: &State) -> u8 {
        let mut mask = 0u8;
        if self.topology != after.topology {
            mask |= DIRTY_TOPO;
            // A rectangle list culls nothing (`raster_mode::states`).
            let rectangle = Some(super::topology::RECTANGLES);
            if (self.topology == rectangle) != (after.topology == rectangle) {
                mask |= DIRTY_DEPTH;
            }
        }
        if self.stride != after.stride {
            mask |= DIRTY_VERTEX | DIRTY_BLEND;
        }
        if self.blend != after.blend {
            mask |= DIRTY_BLEND;
        }
        if self.depth_stencil != after.depth_stencil
            || self.raster != after.raster
            || self.depth_bias != after.depth_bias
            || self.depth_clip != after.depth_clip
            || self.depth_bounds != after.depth_bounds
        {
            mask |= DIRTY_DEPTH;
        }
        if self.blend_factor != after.blend_factor {
            mask |= DIRTY_BLEND_FACTOR;
        }
        let after_bind = match after.bind.as_ref() {
            Some((_, shaders)) => slice_id(shaders),
            None => (std::ptr::null(), usize::MAX),
        };
        if self.bind_shaders != after_bind {
            mask |= DIRTY_VERTEX | DIRTY_BLEND | DIRTY_DEPTH;
        }
        if self.elements != slice_id(&after.elements) {
            mask |= DIRTY_VERTEX;
        }
        if self.blend_rest != slice_id(&after.blend_rest) || self.writes != slice_id(&after.writes) {
            mask |= DIRTY_BLEND;
        }
        if self.formats != after.formats.as_ref().map(Arc::as_ptr) {
            mask |= DIRTY_BLEND | DIRTY_DEPTH;
        }
        mask
    }
}

/// What one list has set so far: its state now, and its state at each pass it
/// opened.
///
/// Both halves are shared, not copied: a [`snapshot`] is two reference-count
/// increments, and a change copies the state only when something (a snapshot
/// held across the change, or a pass-open record) still points at the old
/// one. Before this a snapshot deep-copied every field and every earlier
/// pass's copy, per draw.
#[derive(Clone)]
pub(crate) struct Draw {
    state: Arc<State>,
    /// The state at each pass this list opened, in order.
    pub(crate) opens: Arc<Vec<Arc<State>>>,
    /// The dynamic-state block this list's stream was last sent (`dynamic::delta`).
    pub(crate) sent: Option<super::dynamic::Sent>,
    /// Monotonic counter bumped on every `edit` of this list's state.
    pub(crate) state_gen: u64,
    /// The `state_gen` that `sent` was built from (`None` after a pass open).
    pub(crate) sent_gen: Option<u64>,
    /// Bitmask of dynamic-state slot groups modified since `sent` was updated.
    pub(crate) dirty_mask: u8,
    /// The state at every graphics null bind still present in the stream, in
    /// recording order. The final state cannot repair an earlier pending bind.
    nulls: Arc<Vec<Arc<State>>>,
}

impl Draw {
    /// An empty state of the list's own. A list kept a reference to the shared empty lists of
    /// [`Draw::default`] until it first changed them (the null binds: never), so every snapshot
    /// of every list counted up and down on lines all job threads write.
    fn own() -> Draw {
        Draw {
            state: Arc::default(),
            opens: Arc::default(),
            sent: None,
            state_gen: 0,
            sent_gen: None,
            dirty_mask: DIRTY_ALL,
            nulls: Arc::default(),
        }
    }
}

/// A list that has set nothing shares one empty state, so asking for it
/// allocates nothing.
impl Default for Draw {
    fn default() -> Draw {
        static EMPTY: LazyLock<Draw> = LazyLock::new(|| Draw {
            state: Arc::default(),
            opens: Arc::default(),
            sent: None,
            state_gen: 0,
            sent_gen: None,
            dirty_mask: DIRTY_ALL,
            nulls: Arc::default(),
        });
        EMPTY.clone()
    }
}

impl Deref for Draw {
    type Target = State;
    fn deref(&self) -> &State {
        &self.state
    }
}

/// Records list `this`'s state as a pass opens.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn note_pass_open(this: crate::object::This) {
    with_list(this, |d| {
        let at = Arc::clone(&d.state);
        Arc::make_mut(&mut d.opens).push(at);
        // The pass's top re-states the whole block (`inject`), so the list is
        // told the next change in full.
        d.sent = None;
        d.sent_gen = None;
        d.dirty_mask = DIRTY_ALL;
    });
}

/// Sets list `this`'s pass formats (reusing the existing `Arc<Formats>` when
/// unchanged) and records the list's state as a pass opens under one shard lock.
pub(crate) fn set_formats_and_open_pass(
    this: crate::object::This,
    color_formats: &[i32],
    depth_format: Option<i32>,
) {
    with_list(this, |d| {
        let same = d
            .formats
            .as_deref()
            .is_some_and(|(colors, depth)| colors.as_slice() == color_formats && *depth == depth_format);
        if !same {
            d.state_gen = d.state_gen.wrapping_add(1);
            Arc::make_mut(&mut d.state).formats =
                Some(Arc::new((color_formats.to_vec(), depth_format)));
        }
        let at = Arc::clone(&d.state);
        Arc::make_mut(&mut d.opens).push(at);
        // The pass's top re-states the whole block (`inject`), so the list is
        // told the next change in full.
        d.sent = None;
        d.sent_gen = None;
        d.dirty_mask = DIRTY_ALL;
    });
}

impl State {
    /// The topology class a pipeline is built for.
    pub(crate) fn topology_class(&self) -> u32 {
        super::topology::key_class(self.topology.unwrap_or(super::topology::DEFAULT))
    }
}

type Lists = HashMap<usize, Draw, BuildHasherDefault<FxHasher>>;

/// `VICTORY_DRAW_STATE_SHARDS=0` puts every list behind one lock. The title's job threads each
/// record their own list, and every bind, state change and vertex bind takes the lock several
/// times: with one lock they wait for each other and pass its cache line around.
pub(crate) static SHARDED: Switch = Switch::new("VICTORY_DRAW_STATE_SHARDS");

const SHARD_BITS: u32 = 6;

/// A shard per cache-line pair, so two threads' locks do not share one.
#[repr(align(128))]
struct Shard(Mutex<Option<Lists>>);

static LISTS: [Shard; 1 << SHARD_BITS] = [const { Shard(Mutex::new(None)) }; 1 << SHARD_BITS];

/// The lock list `this` lives behind. A list never moves between shards in one run.
fn lists_of(this: crate::object::This) -> &'static Mutex<Option<Lists>> {
    let at = match SHARDED.on() {
        true => ((this as usize as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARD_BITS)) as usize,
        false => 0,
    };
    &LISTS[at].0
}

fn with_list<R>(this: crate::object::This, change: impl FnOnce(&mut Draw) -> R) -> R {
    let mut lists = lists_of(this).lock();
    let fresh = || if SHARDED.on() { Draw::own() } else { Draw::default() };
    change(lists.get_or_insert_with(Lists::default).entry(this as usize).or_insert_with(fresh))
}

/// Runs `change` on `this`'s `Draw` entry under a single shard lock (or returns `None` if absent).
pub(crate) fn with_existing<R>(this: crate::object::This, change: impl FnOnce(&mut Draw) -> R) -> Option<R> {
    let mut lists = lists_of(this).lock();
    lists.as_mut()?.get_mut(&(this as usize)).map(change)
}

/// Changes list `this`'s state, updating [`Draw::dirty_mask`] for any dynamic-state
/// field that changed while a `sent` block exists.
pub(crate) fn edit<R>(this: crate::object::This, change: impl FnOnce(&mut State) -> R) -> R {
    with_list(this, |d| {
        d.state_gen = d.state_gen.wrapping_add(1);
        let before = d.sent.is_some().then(|| DynamicMeta::of(&d.state));
        let state = Arc::make_mut(&mut d.state);
        let out = change(state);
        if let Some(before) = before {
            d.dirty_mask |= before.diff(state);
        } else {
            d.dirty_mask = DIRTY_ALL;
        }
        out
    })
}

/// Changes list `this`'s state and returns the updated snapshot under the same shard lock.
pub(crate) fn edit_and_snapshot(this: crate::object::This, change: impl FnOnce(&mut State)) -> Draw {
    with_list(this, |d| {
        d.state_gen = d.state_gen.wrapping_add(1);
        let before = d.sent.is_some().then(|| DynamicMeta::of(&d.state));
        let state = Arc::make_mut(&mut d.state);
        change(state);
        if let Some(before) = before {
            d.dirty_mask |= before.diff(state);
        } else {
            d.dirty_mask = DIRTY_ALL;
        }
        d.clone()
    })
}

/// Records list `this`'s graphics pipeline bind and shaders under one shard lock,
/// reusing the existing `Arc<Shaders>` when the same pipeline is bound again and
/// setting `DIRTY_VERTEX | DIRTY_BLEND | DIRTY_DEPTH` only when the shaders change.
pub(crate) fn set_bind(this: crate::object::This, command: Command, shaders: &Shaders) {
    with_list(this, |d| bind_on(d, command, shaders));
}

fn bind_on(d: &mut Draw, command: Command, shaders: &Shaders) {
    d.state_gen = d.state_gen.wrapping_add(1);
    let state = Arc::make_mut(&mut d.state);
    let topo = state.topology_class();
    state.bind_topology = Some(topo);
    state.ab_frame = crate::ab::scoped_frame();
    let dirty = if let Some((old_cmd, old_shaders)) = state.bind.as_mut() {
        if Arc::ptr_eq(old_shaders, shaders) {
            *old_cmd = command;
            return;
        }
        let dirty = if super::hook_switch::BIND_DESC_FAST.on() {
            // Only `vertex_input`, the 16-byte alpha-blend fallback, and rectangle culling
            // inspect `state.bind`'s shaders (`State` field edits already dirtied everything else).
            let old_vs = old_shaders.iter().find(|s| s.stage == "vertex").map(Arc::as_ptr);
            let new_vs = shaders.iter().find(|s| s.stage == "vertex").map(Arc::as_ptr);
            let mut m = 0u8;
            if old_vs != new_vs {
                m |= DIRTY_VERTEX;
            }
            if old_vs.is_some() != new_vs.is_some() {
                if state.blend.is_none() && state.stride == Some(16) {
                    m |= DIRTY_BLEND;
                }
                if state.topology == Some(super::topology::RECTANGLES) {
                    m |= DIRTY_DEPTH;
                }
            }
            m
        } else {
            DIRTY_VERTEX | DIRTY_BLEND | DIRTY_DEPTH
        };
        *old_cmd = command;
        *old_shaders = Arc::clone(shaders);
        dirty
    } else {
        state.bind = Some((command, Arc::clone(shaders)));
        DIRTY_VERTEX | DIRTY_BLEND | DIRTY_DEPTH
    };
    d.dirty_mask |= dirty;
}

/// `VICTORY_BIND_ONE_LOCK` (default on: -3.8 % and -2.5 % of a frame in w362 and w367, paired; `=0` = old): a graphics bind files itself and works out its dynamic-state
/// delta under one shard lock ([`set_bind_and_delta`]), not one each.
pub(crate) static BIND_ONE_LOCK: Switch = Switch::new("VICTORY_BIND_ONE_LOCK").flippable(victory_core::ab::live::Live::BindOneLock);

/// [`set_bind`] and then `dynamic::delta_with`, under one shard lock. `emit` runs under it, as it does there.
pub(crate) fn set_bind_and_delta(this: crate::object::This, command: Command, shaders: &Shaders, emit: impl FnMut(Command)) {
    with_list(this, |d| {
        bind_on(d, command, shaders);
        super::dynamic::delta_on(d, emit);
    });
}

/// Records what dynamic state list `this`'s stream has been sent.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn set_sent(this: crate::object::This, sent: Option<super::dynamic::Sent>) {
    with_list(this, |d| {
        d.sent = sent;
        d.sent_gen = d.sent.is_some().then_some(d.state_gen);
        d.dirty_mask = if d.sent.is_some() { 0 } else { DIRTY_ALL };
    });
}

/// Remembers the complete state associated with a graphics null bind just
/// appended to list `this`'s stream.
pub(crate) fn note_null_bind(this: crate::object::This) {
    with_list(this, |d| Arc::make_mut(&mut d.nulls).push(Arc::clone(&d.state)));
}

/// Hands the submission each null bind's state, oldest first. A one-shot
/// submitted list must not retain history that would repair a later replay
/// with stale state.
pub(crate) fn take_null_binds(this: crate::object::This) -> Vec<Arc<State>> {
    lists_of(this).lock().as_mut().and_then(|m| m.get_mut(&(this as usize))).map_or_else(Vec::new, |d| {
        if d.nulls.is_empty() {
            Vec::new()
        } else {
            std::mem::take(Arc::make_mut(&mut d.nulls))
        }
    })
}

/// Atomically snapshots list `this`'s draw state and drains its pending null
/// binds under a single shard lock.
///
/// Matches calling [`take_null_binds`] followed by [`snapshot`], returning the
/// shared [`Draw`] handle after clearing `nulls` so no extra `Arc` reference
/// retains the drained entries.
pub(crate) fn snapshot_and_take_null_binds(this: crate::object::This) -> (Draw, Vec<Arc<State>>) {
    let mut lists = lists_of(this).lock();
    let Some(d) = lists.as_mut().and_then(|m| m.get_mut(&(this as usize))) else {
        return (Draw::default(), Vec::new());
    };
    let nulls = if d.nulls.is_empty() {
        Vec::new()
    } else {
        std::mem::take(Arc::make_mut(&mut d.nulls))
    };
    (d.clone(), nulls)
}

/// List `this`'s state, shared: no copy of any field.
pub(crate) fn snapshot(this: crate::object::This) -> Draw {
    lists_of(this).lock().as_ref().and_then(|m| m.get(&(this as usize)).cloned()).unwrap_or_default()
}

/// The vertex stride list `this` last stated.
pub(crate) fn stride(this: crate::object::This) -> Option<u32> {
    lists_of(this).lock().as_ref().and_then(|m| m.get(&(this as usize))?.state.stride)
}

/// A reset (or release) forgets what the list had set.
pub(crate) fn reset(this: crate::object::This) {
    if let Some(m) = lists_of(this).lock().as_mut() {
        m.remove(&(this as usize));
    }
}

#[cfg(test)]
mod tests;
