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
/// and stencil, blend constants, the culled faces, the front winding and the depth bias.
pub(crate) type Block = Arc<[DynamicState]>;

/// Calls in a block.
pub(crate) const BLOCK: usize = 17;
/// The depth bias's slot (`super::depth_bias`): on with its numbers, or off.
const BIAS: usize = 16;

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
                tracing::warn!(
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
    // `DB_DEPTH_CONTROL` bit 3 is DEPTH_BOUNDS_ENABLE, which the Vulkan state
    // does not carry yet: say which depth words ask for it, once each.
    if let Some(ds) = own
        && ds.depth & 8 != 0
    {
        static SEEN: parking_lot::Mutex<Option<rustc_hash::FxHashSet<u32>>> = parking_lot::Mutex::new(None);
        if SEEN.lock().get_or_insert_with(Default::default).insert(ds.depth) {
            tracing::warn!(depth = format_args!("{:#x}", ds.depth), "a pipeline asks for the depth-bounds test (DB_DEPTH_CONTROL bit 3), which is not applied");
        }
    }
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
    // Targets 1..7: the title's own words where its description named them.
    let blend_at = |at: usize| {
        if integer_target(state, at) {
            return None;
        }
        match at {
            0 => blend,
            _ => state.blend_rest.get(at - 1).and_then(|&control| victory_vulkan::translate::gfx10_blend(control)),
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
        let vi = vertex_input(d, shaders);
        if *sink.slot(1) != vi {
            emit(Command::Dynamic(vi.clone()));
            sink.set(1, vi);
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
        let bias = super::depth_bias::state(d, has_depth);
        if *sink.slot(BIAS) != bias {
            emit(Command::Dynamic(bias.clone()));
            sink.set(BIAS, bias);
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

/// The depth bias of list `this`'s state, for a null bind. The submission may put the pipeline in there
/// (`inject::passes`), and its draws then run under what the stream was last told: a caster's bias must not reach
/// them, nor theirs go missing.
pub(crate) fn bias_into(this: This, stream: &mut victory_vulkan::stream::Stream) {
    draw_state::with_existing(this, |d| {
        let Some(formats) = d.formats.as_ref() else {
            return;
        };
        let bias = super::depth_bias::state(d, formats.1.is_some());
        if let Some(sent) = d.sent.as_mut() {
            if sent[BIAS] == bias {
                return;
            }
            Arc::make_mut(sent)[BIAS] = bias.clone();
        }
        stream.push(Command::Dynamic(bias));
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
mod tests {
    use super::*;

    fn with_bind() -> State {
        let command = Command::Barrier(Vec::new());
        State { bind: Some((command, Arc::from([]))), ..State::default() }
    }

    #[test]
    fn nothing_is_set_for_a_list_with_no_pipeline() {
        let _serial = crate::test_serial::lock();
        assert!(block_in(&State::default(), 1, false).is_none());
    }

    #[test]
    fn a_block_is_seventeen_calls_in_a_fixed_order() {
        let _serial = crate::test_serial::lock();
        let block = block_in(&with_bind(), 2, true).expect("a bound list");
        let names: Vec<_> = block.iter().map(DynamicState::name).collect();
        assert_eq!(
            &names[..5],
            [
                "set_primitive_topology",
                "set_vertex_input",
                "set_color_blend_enable",
                "set_color_blend_equation",
                "set_color_write_mask"
            ]
        );
        assert_eq!(block.len(), BLOCK);
        assert_eq!([block[14].name(), block[15].name()], ["set_cull_mode", "set_front_face"]);
        assert_eq!(block[BIAS], DynamicState::DepthBiasEnable(false));
        match &block[2] {
            DynamicState::ColorBlendEnable { enable, .. } => assert_eq!(enable, &[false, false]),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_target_without_depth_tests_nothing() {
        let _serial = crate::test_serial::lock();
        let state = State { depth_stencil: Some([0x2f1, 0, 0x01ffff00]), ..with_bind() };
        let on = block_in(&state, 1, true).unwrap();
        let off = block_in(&state, 1, false).unwrap();
        assert_eq!(off[5], DynamicState::DepthTest(false));
        assert_ne!(on[8], off[8], "the stencil test follows the attachment");
    }

    #[test]
    fn blend_constants_default_to_ones_and_extra_targets_blend_on_their_own_words() {
        let _serial = crate::test_serial::lock();
        let state = State { blend_rest: Arc::from([0xe5010504, 0x80000000]), ..with_bind() };
        let block = block_in(&state, 3, false).unwrap();
        assert_eq!(block[13], DynamicState::BlendConstants([1.0; 4]));
        match &block[2] {
            DynamicState::ColorBlendEnable { enable, .. } => assert_eq!(enable, &[false, true, false]),
            other => panic!("{other:?}"),
        }
        let set = State { blend_factor: Some([0.0, 0.5, 0.0, 1.0]), ..state };
        assert_eq!(block_in(&set, 3, false).unwrap()[13], DynamicState::BlendConstants([0.0, 0.5, 0.0, 1.0]));
    }

    #[test]
    fn an_integer_target_never_blends() {
        let _serial = crate::test_serial::lock();
        // Target 0 blends (`CB_BLEND0_CONTROL` of a src-alpha blend, as `blend_of` reads it) over
        // an `R8_UINT` target (Vulkan 13); target 1 is `R16G16B16A16_SFLOAT` (Vulkan 97) and keeps its
        // blend. The pass formats are Vulkan numbers, not DXGI.
        let control = 0xe5010504;
        let state = State {
            blend: Some(control),
            blend_rest: Arc::from([control]),
            formats: Some(Arc::new((vec![13, 97], None))),
            ..with_bind()
        };
        let blend = |s: &State| match &block_in(s, 2, false).unwrap()[2] {
            DynamicState::ColorBlendEnable { enable, .. } => enable.clone(),
            other => panic!("{other:?}"),
        };
        let on = victory_vulkan::translate::gfx10_blend(control).is_some();
        assert_eq!(blend(&state), [false, on]);
        let float_only = State { formats: Some(Arc::new((vec![97, 97], None))), ..state.clone() };
        assert_eq!(blend(&float_only), [on, on]);
        // `A2B10G10R10_UNORM_PACK32` (64, the Gaussian pyramid's levels) and `R8G8B8A8_UNORM` (37) blend:
        // read as DXGI they were `R8_SINT` and `R16G16_SINT` and drew opaque.
        let unorm = State { formats: Some(Arc::new((vec![64, 37], None))), ..state };
        assert_eq!(blend(&unorm), [on, on]);
    }

    #[test]
    fn a_change_of_stride_changes_only_the_vertex_input() {
        let _serial = crate::test_serial::lock();
        let vertex = super::super::test_shader_with_hash("vertex", "00000000000000aa");
        let bind = || State { bind: Some((Command::Barrier(Vec::new()), Arc::from([vertex.clone()]))), ..State::default() };
        let a = block_in(&State { stride: Some(16), ..bind() }, 1, false).unwrap();
        let b = block_in(&State { stride: Some(24), ..bind() }, 1, false).unwrap();
        // A sixteen byte vertex with no description blends: that is the title's
        // text, and its blend rides along with the stride.
        let differing: Vec<_> = (0..a.len()).filter(|&at| a[at] != b[at]).collect();
        assert_eq!(differing, [2, 3]);
    }

    #[test]
    fn a_mesh_pipeline_does_not_blend_by_the_list_stride() {
        let _serial = crate::test_serial::lock();
        let mesh = super::super::test_shader_with_hash("mesh", "00000000000000bb");
        let state = State { stride: Some(16), bind: Some((Command::Barrier(Vec::new()), Arc::from([mesh]))), ..State::default() };
        let calls = block_in(&state, 4, true).unwrap();
        assert!(calls.iter().any(|c| matches!(c, DynamicState::ColorBlendEnable { enable, .. } if enable.iter().all(|e| !e))));
    }

    fn full_diff(before: Option<&Sent>, state: &State) -> Vec<DynamicState> {
        let now = block(state).expect("bound state with formats");
        now.iter()
            .enumerate()
            .filter(|&(at, call)| before.is_none_or(|b| b.get(at) != Some(call)))
            .map(|(_, call)| call.clone())
            .collect()
    }

    fn unwrap_dynamic(cmds: SmallVec<[Command; BLOCK]>) -> Vec<DynamicState> {
        cmds.into_iter()
            .map(|c| match c {
                Command::Dynamic(d) => d,
                _ => panic!("expected Command::Dynamic"),
            })
            .collect()
    }

    #[test]
    fn delta_matches_full_block_diff_for_every_single_field_mutation() {
        let _serial = crate::test_serial::lock();
        let vs1 = super::super::test_shader_with_hash("vertex", "00000000000000cc");
        vs1.set_inputs(&[(0, 3), (1, 4)]);
        let vs2 = super::super::test_shader_with_hash("vertex", "00000000000000dd");
        vs2.set_inputs(&[(0, 4)]);
        let shaders1: draw_state::Shaders = Arc::from([vs1]);
        let shaders2: draw_state::Shaders = Arc::from([vs2]);

        let list = 0x7700usize as This;
        draw_state::reset(list);
        draw_state::edit(list, |d| {
            d.formats = Some(Arc::new((vec![97, 37], Some(126))));
            d.stride = Some(24);
        });
        draw_state::set_bind(list, Command::Barrier(Vec::new()), &shaders1);

        // Initial delta sends the full block.
        let before = draw_state::snapshot(list);
        let expected = full_diff(before.sent.as_ref(), &before);
        let actual = unwrap_dynamic(delta(list));
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), BLOCK);
        assert_eq!(draw_state::snapshot(list).dirty_mask, 0);

        // Step helper: mutate, assert delta matches fresh full block diff and clears dirty_mask.
        let check = |label: &str, f: &dyn Fn()| {
            f();
            let after = draw_state::snapshot(list);
            let exp = full_diff(after.sent.as_ref(), &after);
            let got = unwrap_dynamic(delta(list));
            assert_eq!(got, exp, "{label}");
            let post = draw_state::snapshot(list);
            assert_eq!(post.dirty_mask, 0, "{label}: dirty_mask cleared");
            assert_eq!(post.sent.as_deref().unwrap().as_slice(), block(&post).unwrap().as_ref(), "{label}: sent matches block");
        };

        // Non-dynamic edits keep dirty_mask == 0 and produce empty delta.
        check("set_vertex_cmd", &|| {
            draw_state::edit(list, |d| d.vertex = Some(Command::Barrier(Vec::new())));
            assert_eq!(draw_state::snapshot(list).dirty_mask, 0);
        });
        check("set_index_cmd", &|| {
            draw_state::edit(list, |d| d.index = Some(Command::Barrier(Vec::new())));
            assert_eq!(draw_state::snapshot(list).dirty_mask, 0);
        });
        check("set_quad_bits", &|| {
            draw_state::edit(list, |d| d.quad_bits = Some(0b0101));
            assert_eq!(draw_state::snapshot(list).dirty_mask, 0);
        });

        // Single-field dynamic edits.
        check("set_topology", &|| {
            draw_state::edit(list, |d| d.topology = Some(5));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_TOPO);
        });
        check("set_stride_16_enables_fallback_blend", &|| {
            draw_state::edit(list, |d| d.stride = Some(16));
            assert_eq!(
                draw_state::snapshot(list).dirty_mask,
                draw_state::DIRTY_VERTEX | draw_state::DIRTY_BLEND
            );
        });
        check("set_stride_32_disables_fallback_blend", &|| {
            draw_state::edit(list, |d| d.stride = Some(32));
        });
        check("set_blend_factor", &|| {
            draw_state::edit(list, |d| d.blend_factor = Some([0.25, 0.5, 0.75, 1.0]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND_FACTOR);
        });
        check("set_blend_factor_same_noop", &|| {
            draw_state::edit(list, |d| d.blend_factor = Some([0.25, 0.5, 0.75, 1.0]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, 0);
        });
        check("set_blend_control", &|| {
            draw_state::edit(list, |d| d.blend = Some(0xe5010504));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND);
        });
        check("set_blend_rest", &|| {
            draw_state::edit(list, |d| d.blend_rest = Arc::from([0xe5010504]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND);
        });
        check("set_writes", &|| {
            draw_state::edit(list, |d| d.writes = Arc::from([0x7u8, 0x8u8]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND);
        });
        check("set_elements", &|| {
            draw_state::edit(list, |d| d.elements = Arc::from([(2, 0, 0), (2, 16, 0)]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_VERTEX);
        });
        check("set_depth_stencil", &|| {
            draw_state::edit(list, |d| d.depth_stencil = Some([0x2f1, 0, 0x01ffff00]));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
        });
        check("set_raster", &|| {
            draw_state::edit(list, |d| d.raster = Some(0x20_1a42));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
        });
        check("set_depth_bias", &|| {
            draw_state::edit(list, |d| d.depth_bias = Some([1.0f32, 0.0, 1.0].map(f32::to_bits)));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
        });
        check("clear_depth_bias", &|| {
            draw_state::edit(list, |d| d.depth_bias = None);
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
        });
        check("set_rectangle_list", &|| {
            draw_state::edit(list, |d| d.topology = Some(super::super::topology::RECTANGLES));
            assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_TOPO | draw_state::DIRTY_DEPTH);
        });
        check("leave_rectangle_list", &|| {
            draw_state::edit(list, |d| d.topology = Some(5));
        });
        check("set_formats_integer_and_no_depth", &|| {
            draw_state::edit(list, |d| d.formats = Some(Arc::new((vec![13, 97, 37], None))));
            assert_eq!(
                draw_state::snapshot(list).dirty_mask,
                draw_state::DIRTY_BLEND | draw_state::DIRTY_DEPTH
            );
        });
        check("set_bind_same_shaders_no_dirty", &|| {
            draw_state::set_bind(list, Command::Barrier(Vec::new()), &shaders1);
            assert_eq!(draw_state::snapshot(list).dirty_mask, 0);
        });
        check("set_bind_new_shaders", &|| {
            draw_state::set_bind(list, Command::Barrier(Vec::new()), &shaders2);
            assert_eq!(
                draw_state::snapshot(list).dirty_mask,
                draw_state::DIRTY_VERTEX | draw_state::DIRTY_BLEND | draw_state::DIRTY_DEPTH
            );
        });
        check("open_pass_resets_sent_and_sends_all", &|| {
            draw_state::note_pass_open(list);
            let snap = draw_state::snapshot(list);
            assert!(snap.sent.is_none());
            assert_eq!(snap.dirty_mask, draw_state::DIRTY_ALL);
        });
        check("set_formats_and_open_pass_resets_sent_and_sends_all", &|| {
            draw_state::set_formats_and_open_pass(list, &[97], Some(126));
            let snap = draw_state::snapshot(list);
            assert!(snap.sent.is_none());
            assert_eq!(snap.dirty_mask, draw_state::DIRTY_ALL);
        });

        draw_state::reset(list);
    }
}
