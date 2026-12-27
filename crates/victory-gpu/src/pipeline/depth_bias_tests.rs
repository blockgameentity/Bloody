use std::sync::Arc;

use victory_vulkan::stream::{Command, Stream};

use super::super::{draw_state, dynamic, inject};
use super::*;
use crate::object::This;

const CASTER: [f32; 3] = [0.0, 0.00225, 1.8125];

fn bits(v: [f32; 3]) -> Option<[u32; 3]> {
    Some(v.map(f32::to_bits))
}

fn bound(depth_bias: Option<[u32; 3]>) -> State {
    State {
        bind: Some((Command::Barrier(Vec::new()), Arc::from([]))),
        formats: Some(Arc::new((vec![], Some(124)))),
        depth_bias,
        ..State::default()
    }
}

fn on(v: [f32; 3]) -> DynamicState {
    DynamicState::DepthBias { constant: v[0], clamp: v[1], slope: v[2] }
}

const OFF: DynamicState = DynamicState::DepthBiasEnable(false);

fn biases(commands: &[Command]) -> Vec<DynamicState> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Dynamic(d @ (DynamicState::DepthBias { .. } | DynamicState::DepthBiasEnable(_))) => Some(d.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_descriptions_words_are_read_and_scaled_for_the_stand_in_only() {
    let mut desc = [0u32; 11];
    desc[..7].copy_from_slice(&[3, 3, 1, -2i32 as u32, 0.003f32.to_bits(), 2.0f32.to_bits(), 1]);
    // SAFETY: a whole `D3D12_RASTERIZER_DESC`.
    let words = unsafe { stream(desc.as_ptr().cast()) };
    assert_eq!(words, [-2i32 as u32, 0.003f32.to_bits(), 2.0f32.to_bits()]);
    for dxgi in [0, 40, 45, 55] {
        assert_eq!(described(words, dxgi), bits([-2.0, 0.003, 2.0]), "{dxgi}");
    }
    assert_eq!(described(words, 118), bits([-512.0, 0.003, 2.0]));
    assert_eq!(described([0, 0.003f32.to_bits(), 0x8000_0000], 55), None, "a clamp alone biases nothing");
}

/// `create_stream` finds the depth format on either side of the rasterizer.
#[test]
fn a_stream_pipeline_keeps_its_bias_wherever_the_depth_format_stands() {
    let _serial = crate::test_serial::lock();
    let raster = |bias: i32, slope: f32| {
        let mut w = vec![10u32, 3, 3, 0, bias as u32, 0, slope.to_bits(), 1];
        w.resize(super::super::subobject(10).unwrap().0 / 4, 0);
        w
    };
    let format = |dxgi: u32| vec![16u32, dxgi];
    let made = |parts: &[Vec<u32>]| {
        let mut words = parts.concat();
        // The stream is read eight bytes ahead and is eight-aligned.
        words.resize(words.len().next_multiple_of(2), 0);
        let desc = super::super::StreamDesc { size: words.len() * 4, stream: words.as_ptr().cast() };
        let mut out: This = std::ptr::null_mut();
        let hr = super::super::create_stream(std::ptr::null_mut(), &desc, &super::super::PIPELINE_IIDS[0], &mut out);
        assert!(hr >= 0 && !out.is_null(), "{hr:#x}");
        let bias = super::super::depth_bias_of(out);
        super::super::release(out);
        bias
    };
    assert_eq!(made(&[raster(1, 1.0), format(55)]), bits([1.0, 0.0, 1.0]));
    assert_eq!(made(&[raster(1, 1.0), format(118)]), bits([256.0, 0.0, 1.0]));
    assert_eq!(made(&[format(118), raster(1, 1.0)]), bits([256.0, 0.0, 1.0]));
    assert_eq!(made(&[raster(0, 0.0), format(55)]), None);
    assert_eq!(made(&[format(55)]), None);
    assert_eq!(super::super::depth_bias_of(std::ptr::null_mut()), None);
}

#[test]
fn the_switch_and_a_pass_without_depth_leave_the_bias_off() {
    let state = bound(bits(CASTER));
    assert_eq!(state_in(true, &state, true), on(CASTER));
    assert_eq!(state_in(false, &state, true), OFF);
    assert_eq!(state_in(true, &state, false), OFF);
    assert_eq!(state_in(true, &bound(None), true), OFF);
    assert!(parse(None) && parse(Some("1")) && !parse(Some("0")) && !parse(Some(" off ")));
}

/// The old sixteen calls, in their order, and "off" after them: a pipeline without a bias says nothing else that is new.
#[test]
fn an_unbiased_block_is_the_old_one_and_the_bias_off() {
    let _serial = crate::test_serial::lock();
    let (plain, biased) = (dynamic::block(&bound(None)).unwrap(), dynamic::block(&bound(bits(CASTER))).unwrap());
    let names: Vec<_> = plain.iter().map(DynamicState::name).collect();
    assert_eq!(names, [
        "set_primitive_topology",
        "set_vertex_input",
        "set_color_blend_enable",
        "set_color_blend_equation",
        "set_color_write_mask",
        "set_depth_test",
        "set_depth_write",
        "set_depth_compare",
        "set_stencil_test",
        "set_stencil_op",
        "set_stencil_op",
        "set_stencil_compare_mask",
        "set_stencil_write_mask",
        "set_blend_constants",
        "set_cull_mode",
        "set_front_face",
        "set_depth_bias_enable",
        "set_depth_clip",
        "set_depth_bounds_test",
        "set_depth_bounds",
    ]);
    assert_eq!(plain[16], OFF);
    assert_eq!(plain[..16], biased[..16], "the bias moves no other call");
    assert_eq!(biased[16], on(CASTER));
    assert_eq!(plain[17], DynamicState::DepthClip(None));
    assert_eq!(biased[17], DynamicState::DepthClip(None));
    assert_eq!(plain[18], DynamicState::DepthBoundsTest(false));
    assert_eq!(plain[19], DynamicState::DepthBounds { min: 0.0, max: 1.0 });
    assert_eq!(biased[18], DynamicState::DepthBoundsTest(false));
    assert_eq!(biased[19], DynamicState::DepthBounds { min: 0.0, max: 1.0 });
}

/// Within a pass: said once, not again while it stands, undone by the next pipeline without one.
#[test]
fn the_next_pipeline_without_a_bias_undoes_it() {
    let _serial = crate::test_serial::lock();
    let list = 0x7a10usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(None));
    let set = |bias: Option<[u32; 3]>| {
        draw_state::edit(list, |d| d.depth_bias = bias);
        dynamic::delta(list).to_vec()
    };
    let first = set(bits(CASTER));
    assert_eq!((first.len(), biases(&first)), (dynamic::BLOCK, vec![on(CASTER)]));
    assert!(set(bits(CASTER)).is_empty());
    let other = set(bits([1.0, 0.0, 1.0]));
    assert_eq!((other.len(), biases(&other)), (1, vec![on([1.0, 0.0, 1.0])]));
    let off = set(None);
    assert_eq!((off.len(), biases(&off)), (1, vec![OFF]));
    assert!(set(None).is_empty(), "unbiased binds in a row say nothing");
    // The next pass, and the next recording of the list, say the whole block.
    set(bits(CASTER));
    draw_state::note_pass_open(list);
    assert_eq!(biases(&set(None)), [OFF]);
    set(bits(CASTER));
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(None));
    assert_eq!(biases(&dynamic::delta(list)), [OFF]);
    draw_state::reset(list);
}

/// A pipeline still being made is a null bind the submission may repair: its own bias stands after it, and the next real
/// bind is still told what differs.
#[test]
fn a_null_bind_carries_its_own_bias() {
    let _serial = crate::test_serial::lock();
    let list = 0x7a20usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(bits(CASTER)));
    dynamic::delta(list);
    let null = |bias: Option<[u32; 3]>| {
        draw_state::edit(list, |d| d.depth_bias = bias);
        let mut stream = Stream::from_commands(Vec::new());
        dynamic::bias_into(list, &mut stream);
        biases(&stream.into_commands())
    };
    assert_eq!(null(None), [OFF]);
    assert!(null(None).is_empty());
    // Back to the caster: its bias was undone, so it is said again.
    draw_state::edit(list, |d| d.depth_bias = bits(CASTER));
    assert_eq!(biases(&dynamic::delta(list)), [on(CASTER)]);
    // Before a pass's first block nothing is known of the stream: said, and the block says all of it later.
    draw_state::note_pass_open(list);
    assert_eq!(null(None), [OFF]);
    assert_eq!(dynamic::delta(list).len(), dynamic::BLOCK);
    draw_state::reset(list);
}

/// Every pass of a list opens with its own state: a depth-only caster pass, then a pass without a bias.
#[test]
fn each_pass_opens_with_its_own_bias() {
    let _serial = crate::test_serial::lock();
    let list = 0x7a30usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(bits(CASTER)));
    draw_state::note_pass_open(list);
    draw_state::edit(list, |d| d.depth_bias = None);
    draw_state::note_pass_open(list);
    let open = || Command::BeginTarget {
        color: Vec::new(),
        depth: Some((ash::vk::Image::null(), ash::vk::ImageView::null(), ash::vk::Format::D16_UNORM)),
        extent: ash::vk::Extent2D { width: 4, height: 4 },
        clear: [0.0; 4],
    };
    let stream = Stream::from_commands(vec![open(), Command::EndRendering, open(), Command::EndRendering]);
    let out = inject::passes(stream, &draw_state::snapshot(list), &[]).into_commands();
    assert_eq!(biases(&out), [on(CASTER), OFF]);
    draw_state::reset(list);
}

#[test]
fn thirty_two_different_pipelines_are_named_once_each() {
    let shaders = |at: usize| -> Shaders {
        Arc::from([
            super::super::test_shader_with_hash("mesh", &format!("{at:016x}")),
            super::super::test_shader_with_hash("pixel", "00000000000000aa"),
        ])
    };
    let mut seen = Vec::new();
    let line = first(&mut seen, &shaders(1), CASTER.map(f32::to_bits)).unwrap();
    assert!(line.starts_with("constant=0 clamp=0.00225 slope=1.8125 mesh 0000000000000001"), "{line}");
    assert!(line.contains(" + pixel 00000000000000aa"), "{line}");
    assert_eq!(first(&mut seen, &shaders(1), CASTER.map(f32::to_bits)), None);
    let named = (0..100).filter(|&at| first(&mut seen, &shaders(at), CASTER.map(f32::to_bits)).is_some()).count();
    assert_eq!(named + 1, NAMED);
}

#[test]
fn binds_are_counted_by_the_pass_they_are_in() {
    let _serial = crate::test_serial::lock();
    let read = || counts().into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    let before = read();
    note_bind(&bound(bits(CASTER)));
    note_bind(&bound(None));
    note_bind(&State { formats: Some(Arc::new((vec![37], Some(129)))), ..bound(bits([1.0, 0.0, 1.0])) });
    note_bind(&State { formats: Some(Arc::new((vec![37], None))), ..bound(bits([1.0, 0.0, 1.0])) });
    let grown: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
    assert_eq!(grown[1..], [3, 1, 1, 1, 1, 1, 0]);
}
