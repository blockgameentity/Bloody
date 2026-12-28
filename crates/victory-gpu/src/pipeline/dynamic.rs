//! A list's dynamic pipeline state: what the title has set that a pipeline no
//! longer bakes (`docs/vulkan-dynamic-state.md`, step 3).
//!
//! Topology, vertex input (layout and stride), blend and depth/stencil are
//! not part of a pipeline here. [`block`] works out the Vulkan calls the list's
//! current state means; [`delta`] answers what a stream still needs to be told
//! after a change, and [`full`] is the whole block for the top of a pass.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use smallvec::SmallVec;
use victory_vulkan::dynamic::{BlendEquation, DynamicState, VertexAttribute, VertexBinding};
use victory_vulkan::stream::Command;

use super::draw_state::{self, State};
use crate::object::This;

/// The calls one state means, always in this order: topology, vertex input,
/// blend enable, blend equation, the per-target write masks, the eight of depth
/// and stencil, blend constants, the culled faces, the front winding, the depth bias
/// and the depth clip/clamp mode.
pub(crate) type Block = Arc<[DynamicState]>;

/// Calls in a block.
pub(crate) const BLOCK: usize = 20;
/// The depth bias's slot (`super::depth_bias`): on with its numbers, or off.
const BIAS: usize = 16;
/// The depth clip / clamp slot (`super::depth_clip`).
const DEPTH_CLIP: usize = 17;
/// The depth bounds test enable and range slots (`super::depth_bounds`).
const DEPTH_BOUNDS_TEST: usize = 18;
const DEPTH_BOUNDS: usize = 19;

/// Fixed-length block kept as `draw_state::Draw::sent` so `dynamic::delta`
/// can mutate changed slots in place via `Arc::make_mut` without reallocating.
pub(crate) type Sent = Arc<[DynamicState; BLOCK]>;

/// `VICTORY_DEPTH_TEST=off`: no depth test or write anywhere.
#[inline]
fn depth_forced_off() -> bool {
    static OFF: AtomicU8 = AtomicU8::new(0);
    match OFF.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_depth_forced_off(&OFF),
    }
}

#[cold]
fn init_depth_forced_off(slot: &AtomicU8) -> bool {
    let off = std::env::var_os("VICTORY_DEPTH_TEST").is_some_and(|v| v == "off");
    slot.store(if off { 2 } else { 1 }, Ordering::Relaxed);
    off
}

/// `VICTORY_INTEGER_BLEND=0`: blending stays enabled on an integer (`UINT`/`SINT`) target the
/// title's blend word names. Default: the console ignores blending on integer targets (the
/// world enables it on an `R8_UINT` one; vodka's `host_blend`), and Vulkan has no blend for
/// them (`COLOR_ATTACHMENT_BLEND` is not a feature of integer formats), so it is turned off.
#[inline]
fn integer_blend_off() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_integer_blend_off(&ON),
    }
}

#[cold]
fn init_integer_blend_off(slot: &AtomicU8) -> bool {
    let off = std::env::var("VICTORY_INTEGER_BLEND").map_or(true, |v| v != "0");
    slot.store(if off { 2 } else { 1 }, Ordering::Relaxed);
    off
}

/// Whether target `at` of the pass `state` last named holds integers. The pass formats are
/// **Vulkan** formats (`Image::format_bits`, `list::state` records them from the attachments), not
/// DXGI numbers: read as DXGI, Vulkan 64 `A2B10G10R10_UNORM_PACK32` was DXGI 64 `R8_SINT` and the
/// title's Gaussian-pyramid synthesis (blended onto its A2B10G10R10 levels) drew opaque: the
/// whole frame came out as the 160x90 level scaled up (w121-w128, the "blur").
fn integer_target(state: &State, at: usize) -> bool {
    integer_blend_off()
        && state
            .formats
            .as_ref()
            .and_then(|f| f.0.get(at))
            .is_some_and(|&format| victory_vulkan::format::is_integer(ash::vk::Format::from_raw(format)))
}

/// Whether a draw under `state` touches the depth or stencil attachment: the
/// pipeline then names its format, and otherwise the format is not part of its
/// key (`dynamicRenderingUnusedAttachments`, doc step 5). No description, no
/// title state: the default, which tests and writes.
pub(crate) fn uses_depth(state: &State) -> bool {
    !depth_forced_off()
        && state
            .depth_stencil
            .is_none_or(|words| victory_vulkan::depth_stencil::DepthStencil::from_words(words).uses_attachment())
}

/// The title's blend for `state`: its own description's, or alpha blending for
/// a 16-byte vertex that described none (Scaleform's text and fills). Only a pipeline with a
/// vertex stage has a vertex stride: a mesh pipeline inherits the list's last one, and the
/// fallback alpha-blended the G-buffer's mesh draws (RT0 x the exported alpha: black walls).
pub(super) fn blend_of(state: &State) -> Option<victory_vulkan::pipeline::Blend> {
    let has_vertex = state.bind.as_ref().is_some_and(|(_, shaders)| shaders.iter().any(|s| s.stage == "vertex"));
    match state.blend {
        Some(control) => victory_vulkan::translate::gfx10_blend(control),
        None if state.stride == Some(16) && has_vertex => Some(victory_vulkan::pipeline::Blend {
            src: victory_vulkan::translate::blend_factor(5).unwrap(),
            dst: victory_vulkan::translate::blend_factor(6).unwrap(),
            op: victory_vulkan::translate::blend_op(1).unwrap(),
            alpha: None,
        }),
        None => None,
    }
}

/// `vkCmdSetVertexInputEXT` for the bound vertex shader, the stride the title
/// stated and its input elements. No stride, no vertex input: a binding of
/// zero stride would read every vertex from one address.
fn vertex_input(state: &State, shaders: &[Arc<super::Shader>]) -> DynamicState {
    let stride = state.stride.unwrap_or(0);
    let vs = if stride != 0 { shaders.iter().find(|s| s.stage == "vertex") } else { None };
    let inputs = vs.map(|s| s.inputs()).unwrap_or_default();
    if stride == 0 || inputs.is_empty() {
        return DynamicState::VertexInput { bindings: Vec::new(), attributes: Vec::new() };
    }
    let fallback_elements = if state.elements.is_empty() {
        vs.and_then(|s| super::known_input_elements(s.hash()))
    } else {
        None
    };
    let elements = fallback_elements.as_ref().unwrap_or(&state.elements);
    let described = super::vertex_layout::described(&inputs, stride, elements);
    {
        use std::collections::HashSet;
        use std::sync::OnceLock;
        use std::sync::atomic::AtomicBool;
        static SEEN_FULL: AtomicBool = AtomicBool::new(false);
        if !SEEN_FULL.load(Ordering::Relaxed) {
            static SEEN: OnceLock<parking_lot::Mutex<HashSet<(String, u32, bool)>>> = OnceLock::new();
            let vs_hash = vs.map(|s| s.hash().to_string()).unwrap_or_default();
            let key = (vs_hash, stride, !elements.is_empty());
            let mut seen = SEEN.get_or_init(Default::default).lock();
            if seen.len() >= 200 {
                SEEN_FULL.store(true, Ordering::Relaxed);
            } else if seen.insert(key) {
                let suspicious = (!elements.is_empty() && described.len() != inputs.len())
                    || described.iter().any(|&(_, _, format, _)| format == 0);
                if suspicious {
                    tracing::warn!(
                        stages = ?shaders,
                        stride,
                        from_pso = !elements.is_empty(),
                        pso_elements = ?elements,
                        described = ?described,
                        "the vertex input a list sets"
                    );
                } else {
                    tracing::debug!(
                        stages = ?shaders,
                        stride,
                        from_pso = !elements.is_empty(),
                        pso_elements = ?elements,
                        described = ?described,
                        "the vertex input a list sets"
                    );
                }
            }
        }
    }
    DynamicState::VertexInput {
        bindings: vec![VertexBinding { binding: 0, stride, per_instance: false, divisor: 1 }],
        attributes: described
            .iter()
            .map(|&(location, _, format, offset)| VertexAttribute {
                location,
                binding: 0,
                // The title's format, translated; `R32G32B32A32_SFLOAT` where
                // it described none, which is the `vec4` the emitter declares.
                format: victory_vulkan::stream::handles::format(if format == 0 { 109 } else { format }),
                offset,
            })
            .collect(),
    }
}

#[inline]
fn topology_state(state: &State) -> DynamicState {
    DynamicState::topology_of(super::topology::of(state.topology.unwrap_or(super::topology::DEFAULT)).vulkan)
}

#[inline]
fn blend_constants_state(state: &State) -> DynamicState {
    DynamicState::BlendConstants(state.blend_factor.unwrap_or([1.0; 4]))
}

#[inline]
fn depth_states(state: &State, has_depth: bool) -> [DynamicState; 8] {
    let own = state.depth_stencil.map(victory_vulkan::depth_stencil::DepthStencil::from_words);
    // The console's own default compare: 0 is LESS_OR_EQUAL, which a fragment
    // inside the clip volume passes against a far-plane clear.
    let default_op = victory_vulkan::translate::compare(0).unwrap_or_default();
    victory_vulkan::dynamic::depth_stencil_states(own, has_depth && !depth_forced_off(), default_op)
}

/// Computes `(enable, equations, masks)` for `colors` targets on the stack
/// (up to 8 MRTs, zero heap allocations) so unchanged slots never allocate.
fn compute_blend_parts(
    state: &State,
    colors: usize,
) -> (
    SmallVec<[bool; 8]>,
    SmallVec<[BlendEquation; 8]>,
    SmallVec<[ash::vk::ColorComponentFlags; 8]>,
) {
    let blend = blend_of(state);
    let has_rest = colors > 1 && !state.blend_rest.is_empty();
    let indep = super::independent_blend::supported();
    if has_rest {
        if indep {
            super::independent_blend::note_applied_rest();
        } else {
            super::independent_blend::note_fallback_no_feature();
        }
    }
    // Targets 1..7: the title's own words where its description named them.
    let blend_at = |at: usize| {
        if integer_target(state, at) {
            return None;
        }
        match at {
            0 => blend,
            _ if indep => state.blend_rest.get(at - 1).and_then(|&control| victory_vulkan::translate::gfx10_blend(control)),
            _ => None,
        }
    };
    let dual = blend_at(0).is_some_and(|b| b.equation().reads_src1()) && super::dual_source::supported();
    let mut enable = SmallVec::<[bool; 8]>::with_capacity(colors);
    let mut equations = SmallVec::<[BlendEquation; 8]>::with_capacity(colors);
    let mut masks = SmallVec::<[ash::vk::ColorComponentFlags; 8]>::with_capacity(colors);
    for at in 0..colors {
        let b = if dual && at > 0 { None } else { blend_at(at) };
        enable.push(b.is_some());
        // `SRC1_*` stays only on target 0 of a device with `dualSrcBlend`, where the bound
        // pipeline is the dual-source variant (`super::dual_source`).
        equations.push(super::dual_source::equation(at, b.map_or_else(BlendEquation::opaque, |b| b.equation())));
        // Every target's own `RenderTargetWriteMask`, not target 0's repeated.
        // A dual-source draw's `mrt1` is target 0's second blend input, not target 1: the
        // variant's module has no output for targets 1..7, so they are not written.
        let raw_mask = if dual && at > 0 { 0 } else { state.writes.get(at).copied().unwrap_or(0xf) };
        masks.push(victory_vulkan::dynamic::color_write_mask(raw_mask));
    }
    (enable, equations, masks)
}

fn build_block_in(state: &State, colors: usize, has_depth: bool) -> Option<[DynamicState; BLOCK]> {
    // A bind that waited for its first pass is remembered as an unbind and made
    // for real when the pass opens (`inject`): the block is the list's either way.
    let (_, shaders) = state.bind.as_ref()?;
    let (enable, equations, masks) = compute_blend_parts(state, colors);
    let [cull, front] = super::raster_mode::states(state);
    let [d0, d1, d2, d3, d4, d5, d6, d7] = depth_states(state, has_depth);
    Some([
        topology_state(state),
        vertex_input(state, shaders),
        DynamicState::ColorBlendEnable { first: 0, enable: enable.into_vec() },
        DynamicState::ColorBlendEquation { first: 0, equations: equations.into_vec() },
        DynamicState::ColorWriteMask { first: 0, masks: masks.into_vec() },
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        blend_constants_state(state),
        cull,
        front,
        super::depth_bias::state(state, has_depth),
        super::depth_clip::state(state),
        super::depth_bounds::test_state(state, has_depth && !depth_forced_off()),
        super::depth_bounds::range_state(state),
    ])
}

fn emit_block_in(
    state: &State,
    colors: usize,
    has_depth: bool,
    mut emit: impl FnMut(Command),
) -> bool {
    // A bind that waited for its first pass is remembered as an unbind and made
    // for real when the pass opens (`inject`): the block is the list's either way.
    let Some((_, shaders)) = state.bind.as_ref() else {
        return false;
    };
    let (enable, equations, masks) = compute_blend_parts(state, colors);
    let [d0, d1, d2, d3, d4, d5, d6, d7] = depth_states(state, has_depth);
    emit(Command::Dynamic(topology_state(state)));
    emit(Command::Dynamic(vertex_input(state, shaders)));
    emit(Command::Dynamic(DynamicState::ColorBlendEnable { first: 0, enable: enable.into_vec() }));
    emit(Command::Dynamic(DynamicState::ColorBlendEquation {
        first: 0,
        equations: equations.into_vec(),
    }));
    emit(Command::Dynamic(DynamicState::ColorWriteMask { first: 0, masks: masks.into_vec() }));
    for d in [d0, d1, d2, d3, d4, d5, d6, d7] {
        emit(Command::Dynamic(d));
    }
    emit(Command::Dynamic(blend_constants_state(state)));
    for r in super::raster_mode::states(state) {
        emit(Command::Dynamic(r));
    }
    emit(Command::Dynamic(super::depth_bias::state(state, has_depth)));
    emit(Command::Dynamic(super::depth_clip::state(state)));
    emit(Command::Dynamic(super::depth_bounds::test_state(state, has_depth && !depth_forced_off())));
    emit(Command::Dynamic(super::depth_bounds::range_state(state)));
    true
}

/// Appends the dynamic-state commands for `state` in a pass of `colors`
/// colour targets (with or without depth) directly into `out`, avoiding the
/// intermediate `Arc<[DynamicState]>` allocation and cloning.
pub(crate) fn push_block_in(
    state: &State,
    colors: usize,
    has_depth: bool,
    out: &mut Vec<Command>,
) -> bool {
    emit_block_in(state, colors, has_depth, |cmd| out.push(cmd))
}

/// [`push_block_in`] for the pass `state`'s last `OMSetRenderTargets` named.
pub(crate) fn push_block(state: &State, out: &mut Vec<Command>) -> bool {
    let Some(formats) = state.formats.as_ref() else {
        return false;
    };
    push_block_in(state, formats.0.len(), formats.1.is_some(), out)
}

/// The calls for `state` in a pass of `colors` colour targets, with a depth
/// attachment or without; `None` while the list has no pipeline to set them for.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn block_in(state: &State, colors: usize, has_depth: bool) -> Option<Block> {
    let calls = build_block_in(state, colors, has_depth)?;
    Some(Arc::from(calls))
}

/// [`block_in`] for the pass `state`'s last `OMSetRenderTargets` named.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn block(state: &State) -> Option<Block> {
    let formats = state.formats.as_ref()?;
    block_in(state, formats.0.len(), formats.1.is_some())
}

enum SentSink<'a> {
    InPlace(&'a mut [DynamicState; BLOCK]),
    Deferred {
        prev: &'a [DynamicState; BLOCK],
        updates: SmallVec<[(usize, DynamicState); BLOCK]>,
    },
}

impl<'a> SentSink<'a> {
    #[inline]
    fn slot(&self, at: usize) -> &DynamicState {
        match self {
            SentSink::InPlace(dst) => &dst[at],
            SentSink::Deferred { prev, .. } => &prev[at],
        }
    }

    #[inline]
    fn set(&mut self, at: usize, value: DynamicState) {
        match self {
            SentSink::InPlace(dst) => dst[at] = value,
            SentSink::Deferred { updates, .. } => updates.push((at, value)),
        }
    }
}

fn apply_partial(
    d: &State,
    shaders: &[Arc<super::Shader>],
    colors: usize,
    has_depth: bool,
    mask: u8,
    sink: &mut SentSink<'_>,
    mut emit: impl FnMut(Command),
) {
    if mask & draw_state::DIRTY_TOPO != 0 {
        let topo = topology_state(d);
        if *sink.slot(0) != topo {
            emit(Command::Dynamic(topo.clone()));
            sink.set(0, topo);
        }
    }
    if mask & draw_state::DIRTY_VERTEX != 0 {
        let skip_empty = super::hook_switch::BIND_DESC_FAST.on()
            && (d.stride.unwrap_or(0) == 0 || !shaders.iter().any(|s| s.stage == "vertex"))
            && matches!(sink.slot(1), DynamicState::VertexInput { bindings, attributes } if bindings.is_empty() && attributes.is_empty());
        if !skip_empty {
            let vi = vertex_input(d, shaders);
            if *sink.slot(1) != vi {
                emit(Command::Dynamic(vi.clone()));
                sink.set(1, vi);
            }
        }
    }
    if mask & draw_state::DIRTY_BLEND != 0 {
        let (enable, equations, masks) = compute_blend_parts(d, colors);
        if !matches!(sink.slot(2), DynamicState::ColorBlendEnable { first: 0, enable: old } if old.as_slice() == enable.as_slice()) {
            let s = DynamicState::ColorBlendEnable { first: 0, enable: enable.into_vec() };
            emit(Command::Dynamic(s.clone()));
            sink.set(2, s);
        }
        if !matches!(sink.slot(3), DynamicState::ColorBlendEquation { first: 0, equations: old } if old.as_slice() == equations.as_slice()) {
            let s = DynamicState::ColorBlendEquation { first: 0, equations: equations.into_vec() };
            emit(Command::Dynamic(s.clone()));
            sink.set(3, s);
        }
        if !matches!(sink.slot(4), DynamicState::ColorWriteMask { first: 0, masks: old } if old.as_slice() == masks.as_slice()) {
            let s = DynamicState::ColorWriteMask { first: 0, masks: masks.into_vec() };
            emit(Command::Dynamic(s.clone()));
            sink.set(4, s);
        }
    }
    if mask & draw_state::DIRTY_DEPTH != 0 {
        let ds = depth_states(d, has_depth);
        for (i, s) in ds.into_iter().enumerate() {
            let at = 5 + i;
            if *sink.slot(at) != s {
                emit(Command::Dynamic(s.clone()));
                sink.set(at, s);
            }
        }
        for (i, s) in super::raster_mode::states(d).into_iter().enumerate() {
            if *sink.slot(14 + i) != s {
                emit(Command::Dynamic(s.clone()));
                sink.set(14 + i, s);
            }
        }
        for (at, val) in [
            (BIAS, super::depth_bias::state(d, has_depth)),
            (DEPTH_CLIP, super::depth_clip::state(d)),
            (DEPTH_BOUNDS_TEST, super::depth_bounds::test_state(d, has_depth && !depth_forced_off())),
            (DEPTH_BOUNDS, super::depth_bounds::range_state(d)),
        ] {
            if *sink.slot(at) != val {
                emit(Command::Dynamic(val.clone()));
                sink.set(at, val);
            }
        }
    }
    if mask & draw_state::DIRTY_BLEND_FACTOR != 0 {
        let bf = blend_constants_state(d);
        if *sink.slot(13) != bf {
            emit(Command::Dynamic(bf.clone()));
            sink.set(13, bf);
        }
    }
}

/// Calls `emit` for each dynamic-state command list `this`'s stream still needs
/// after a change of state, updating the remembered `sent` block in place.
/// Avoids constructing or returning an intermediate `SmallVec<[Command; BLOCK]>`.
pub(crate) fn delta_with(this: This, emit: impl FnMut(Command)) {
    draw_state::with_existing(this, |d| delta_on(d, emit));
}

/// [`delta_with`] on a list's entry the caller has locked.
pub(super) fn delta_on(d: &mut draw_state::Draw, mut emit: impl FnMut(Command)) {
    if d.sent_gen == Some(d.state_gen) && d.sent.is_some() {
        return;
    }
    let Some(formats) = d.formats.as_ref() else {
        return;
    };
    if d.bind.is_none() {
        return;
    }
    let colors = formats.0.len();
    let has_depth = formats.1.is_some();
    let mask = d.dirty_mask;
    let state_gen = d.state_gen;

    if d.sent.is_some() && mask == 0 {
        d.sent_gen = Some(state_gen);
        return;
    }

    if d.sent.is_none() || mask == draw_state::DIRTY_ALL {
        let Some(now) = build_block_in(d, colors, has_depth) else {
            return;
        };
        if let Some(prev) = d.sent.as_ref() {
            let mut any = false;
            for at in 0..BLOCK {
                if prev[at] != now[at] {
                    emit(Command::Dynamic(now[at].clone()));
                    any = true;
                }
            }
            if any {
                *Arc::make_mut(d.sent.as_mut().unwrap()) = now;
            }
        } else {
            for call in &now {
                emit(Command::Dynamic(call.clone()));
            }
            d.sent = Some(Arc::new(now));
        }
        d.dirty_mask = 0;
        d.sent_gen = Some(state_gen);
        return;
    }

    // Partial update: recompute and diff only the slot groups marked dirty.
    // Move `sent` out so `&*d` is disjoint with `&mut sent` (preserving exact
    // `Arc` refcount for the in-place fast path when uniquely owned).
    let mut sent = d.sent.take().unwrap();
    let shaders = d.bind.as_ref().unwrap().1.as_ref();
    if let Some(dst) = Arc::get_mut(&mut sent) {
        let mut sink = SentSink::InPlace(dst);
        apply_partial(d, shaders, colors, has_depth, mask, &mut sink, emit);
    } else {
        let mut sink = SentSink::Deferred { prev: &sent, updates: SmallVec::new() };
        apply_partial(d, shaders, colors, has_depth, mask, &mut sink, emit);
        if let SentSink::Deferred { updates, .. } = sink
            && !updates.is_empty()
        {
            let dst = Arc::make_mut(&mut sent);
            for (at, s) in updates {
                dst[at] = s;
            }
        }
    }
    d.sent = Some(sent);
    d.dirty_mask = 0;
    d.sent_gen = Some(state_gen);
}

/// Appends the dynamic-state commands list `this`'s stream still needs directly
/// into `stream`, avoiding intermediate `SmallVec<[Command; BLOCK]>` spills and `extend`.
pub(crate) fn delta_into(this: This, stream: &mut victory_vulkan::stream::Stream) {
    delta_with(this, |cmd| stream.push(cmd));
}

/// The depth bias, depth clip and depth bounds of list `this`'s state, for a null bind. The submission may put the
/// pipeline in there (`inject::passes`), and its draws then run under what the stream was last told: a caster's bias,
/// clip mode or bounds must not reach them, nor theirs go missing.
pub(crate) fn bias_into(this: This, stream: &mut victory_vulkan::stream::Stream) {
    draw_state::with_existing(this, |d| {
        let Some(formats) = d.formats.as_ref() else {
            return;
        };
        let has_depth = formats.1.is_some();
        let tail = [
            (BIAS, super::depth_bias::state(d, has_depth)),
            (DEPTH_CLIP, super::depth_clip::state(d)),
            (DEPTH_BOUNDS_TEST, super::depth_bounds::test_state(d, has_depth && !depth_forced_off())),
            (DEPTH_BOUNDS, super::depth_bounds::range_state(d)),
        ];
        for (at, val) in tail {
            if d.sent.as_ref().is_none_or(|sent| sent[at] != val) {
                if let Some(sent) = d.sent.as_mut() {
                    Arc::make_mut(sent)[at] = val.clone();
                }
                stream.push(Command::Dynamic(val));
            }
        }
    });
}

/// What list `this`'s stream still needs after a change of state: the calls of
/// its block that differ from what it was last sent, and the block is then
/// what it was sent.
pub(crate) fn delta(this: This) -> SmallVec<[Command; BLOCK]> {
    let mut changed = SmallVec::new();
    delta_with(this, |cmd| changed.push(cmd));
    changed
}

#[cfg(test)]
mod tests;
