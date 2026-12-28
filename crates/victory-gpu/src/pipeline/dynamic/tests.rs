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
    assert_eq!(block[DEPTH_CLIP], DynamicState::DepthClip(None));
    assert_eq!(block[DEPTH_BOUNDS_TEST], DynamicState::DepthBoundsTest(false));
    assert_eq!(block[DEPTH_BOUNDS], DynamicState::DepthBounds { min: 0.0, max: 1.0 });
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
    check("set_depth_clip", &|| {
        draw_state::edit(list, |d| d.depth_clip = Some(false));
        assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
    });
    check("clear_depth_clip", &|| {
        draw_state::edit(list, |d| d.depth_clip = None);
        assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
    });
    check("set_depth_bounds", &|| {
        draw_state::edit(list, |d| d.depth_bounds = Some([0.25f32.to_bits(), 0.75f32.to_bits()]));
        assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_DEPTH);
    });
    check("clear_depth_bounds", &|| {
        draw_state::edit(list, |d| d.depth_bounds = None);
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
        let want = if super::super::hook_switch::BIND_DESC_FAST.on() {
            draw_state::DIRTY_VERTEX
        } else {
            draw_state::DIRTY_VERTEX | draw_state::DIRTY_BLEND | draw_state::DIRTY_DEPTH
        };
        assert_eq!(draw_state::snapshot(list).dirty_mask, want);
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
