//! A list's dynamic pipeline state: what the title has set that a pipeline no
//! longer bakes (`docs/vulkan-dynamic-state.md`, step 3).
//!
//! Topology, vertex input (layout and stride), blend and depth/stencil are
//! not part of a pipeline here. [`block`] works out the Vulkan calls the list's
//! current state means; [`delta`] answers what a stream still needs to be told
//! after a change, and [`full`] is the whole block for the top of a pass.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashSet;
use smallvec::SmallVec;
use victory_vulkan::dynamic::{BlendEquation, DynamicState, VertexAttribute, VertexBinding};
use victory_vulkan::stream::Command;

use super::draw_state::{self, State};
use super::hook_switch::Switch;

#[path = "dynamic_memo.rs"]
pub(crate) mod memo;
use crate::object::This;

/// The calls one state means, always in this order: topology, vertex input,
/// blend enable, blend equation, the per-target write masks, the eight of depth
/// and stencil, blend constants.
pub(crate) type Block = Arc<[DynamicState]>;

/// `VICTORY_DEPTH_TEST=off`: no depth test or write anywhere.
fn depth_forced_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TEST").is_some_and(|v| v == "off"))
}

/// `VICTORY_INTEGER_BLEND=0`: blending stays enabled on an integer (`UINT`/`SINT`) target the
/// title's blend word names. Default: the console ignores blending on integer targets (the
/// world enables it on an `R8_UINT` one; vodka's `host_blend`), and Vulkan has no blend for
/// them (`COLOR_ATTACHMENT_BLEND` is not a feature of integer formats), so it is turned off.
fn integer_blend_off() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INTEGER_BLEND").map_or(true, |v| v != "0"))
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
    let inputs = shaders.iter().find(|s| s.stage == "vertex").map(|s| s.inputs()).unwrap_or_default();
    if stride == 0 || inputs.is_empty() {
        return DynamicState::VertexInput { bindings: Vec::new(), attributes: Vec::new() };
    }
    let fallback_elements = if state.elements.is_empty() {
        shaders
            .iter()
            .find(|s| s.stage == "vertex")
            .and_then(|s| super::known_input_elements(s.hash()))
    } else {
        None
    };
    let elements = fallback_elements.as_ref().unwrap_or(&state.elements);
    let described = super::vertex_layout::described(&inputs, stride, elements);
    say_once(shaders, stride, elements, &described);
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

/// `VICTORY_VERTEX_SEEN_LOCAL=0`: every vertex input takes the process-wide lock to ask whether
/// its line was logged.
pub(crate) static SEEN_LOCAL: Switch = Switch::new("VICTORY_VERTEX_SEEN_LOCAL");

/// Logs the vertex input once per vertex shader, stride and source, 200 lines at most.
fn say_once(
    shaders: &[Arc<super::Shader>],
    stride: u32,
    elements: &[(u32, u32, u32)],
    described: &super::vertex_layout::Described,
) {
    let vs_hash = shaders.iter().find(|s| s.stage == "vertex").map_or("", |s| s.hash());
    let from_pso = !elements.is_empty();
    // What this thread has asked about before is in the process's set or the set is full: either
    // way nothing is logged again, and no lock or `String` is needed to find that out.
    if SEEN_LOCAL.on() {
        thread_local! {
            static ASKED: RefCell<FxHashSet<([u8; 16], u32, bool)>> = RefCell::default();
        }
        let mut name = [0u8; 16];
        let n = vs_hash.len().min(name.len());
        name[..n].copy_from_slice(&vs_hash.as_bytes()[..n]);
        if !ASKED.with_borrow_mut(|asked| asked.insert((name, stride, from_pso))) {
            return;
        }
    }
    static SEEN: OnceLock<parking_lot::Mutex<HashSet<(String, u32, bool)>>> = OnceLock::new();
    let key = (vs_hash.to_owned(), stride, from_pso);
    let mut seen = SEEN.get_or_init(Default::default).lock();
    if seen.len() < 200 && seen.insert(key) {
        tracing::warn!(
            stages = ?shaders,
            stride,
            from_pso,
            pso_elements = ?elements,
            described = ?described,
            "the vertex input a list sets"
        );
    }
}

/// The calls for `state` in a pass of `colors` colour targets, with a depth
/// attachment or without; `None` while the list has no pipeline to set them for.
pub(crate) fn block_in(state: &State, colors: usize, has_depth: bool) -> Option<Block> {
    // A bind that waited for its first pass is remembered as an unbind and made
    // for real when the pass opens (`inject`): the block is the list's either way.
    let (_, shaders) = state.bind.as_ref()?;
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
    let mut calls: Vec<DynamicState> = Vec::with_capacity(13);
    calls.push(DynamicState::topology_of(super::topology::of(state.topology.unwrap_or(super::topology::DEFAULT)).vulkan));
    calls.push(vertex_input(state, shaders));
    calls.push(DynamicState::ColorBlendEnable { first: 0, enable: (0..colors).map(|at| blend_at(at).is_some()).collect() });
    // `SRC1_*` stays only on target 0 of a device with `dualSrcBlend`, where the bound
    // pipeline is the dual-source variant (`super::dual_source`).
    calls.push(DynamicState::ColorBlendEquation {
        first: 0,
        equations: (0..colors)
            .map(|at| super::dual_source::equation(at, blend_at(at).map_or_else(BlendEquation::opaque, |b| b.equation())))
            .collect(),
    });
    // Every target's own `RenderTargetWriteMask`, not target 0's repeated: a
    // pass that writes RGB to target 0 and only alpha to target 1 has two
    // different masks, and a mask off by one bit paints a channel of a whole
    // G-buffer. No description, every channel of every target.
    // A dual-source draw's `mrt1` is target 0's second blend input, not target 1: the
    // variant's module has no output for targets 1..7, so they are not written.
    let dual = super::dual_source::wanted(state);
    calls.push(DynamicState::ColorWriteMask {
        first: 0,
        masks: (0..colors)
            .map(|at| if dual && at > 0 { 0 } else { state.writes.get(at).copied().unwrap_or(0xf) })
            .map(victory_vulkan::dynamic::color_write_mask)
            .collect(),
    });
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
    calls.extend(victory_vulkan::dynamic::depth_stencil_states(own, has_depth && !depth_forced_off(), default_op));
    // D3D12's blend factor is all ones until the title sets one.
    calls.push(DynamicState::BlendConstants(state.blend_factor.unwrap_or([1.0; 4])));
    Some(calls.into())
}

/// [`block_in`] for the pass `state`'s last `OMSetRenderTargets` named, remembered where it can be.
pub(crate) fn block(state: &State) -> Option<Block> {
    let formats = state.formats.as_ref()?;
    memo::block(state, formats.0.len(), formats.1.is_some())
}

/// Every call of `block`, as stream commands.
pub(crate) fn commands(block: &Block) -> SmallVec<[Command; 16]> {
    block.iter().cloned().map(Command::Dynamic).collect()
}

/// What list `this`'s stream still needs after a change of state: the calls of
/// its block that differ from what it was last sent, and the block is then
/// what it was sent.
pub(crate) fn delta(this: This) -> SmallVec<[Command; 16]> {
    let draw = draw_state::snapshot(this);
    let Some(now) = block(&draw) else {
        return SmallVec::new();
    };
    let sent = draw.sent.clone();
    drop(draw);
    // The very block the stream was last sent (the memo's): nothing to compare or to store.
    if sent.as_ref().is_some_and(|before| Arc::ptr_eq(before, &now)) {
        return SmallVec::new();
    }
    let changed = now
        .iter()
        .enumerate()
        .filter(|&(at, call)| sent.as_ref().is_none_or(|before| before.get(at) != Some(call)))
        .map(|(_, call)| Command::Dynamic(call.clone()))
        .collect();
    draw_state::set_sent(this, Some(now));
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
    fn a_block_is_fourteen_calls_in_a_fixed_order() {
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
        assert_eq!(block.len(), 14);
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
}
