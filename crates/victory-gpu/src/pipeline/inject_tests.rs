use super::*;

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn target() -> Command {
    Command::BeginTarget {
        color: vec![(Default::default(), Default::default(), Default::default())],
        depth: None,
        extent: Default::default(),
        clear: [0.0; 4],
    }
}

#[test]
fn an_unmade_pass_bind_does_not_reuse_another_pass_pipeline() {
    let _serial = crate::test_serial::lock();
    use std::sync::Arc;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles::{graphics, pipeline_raw};

    let stale = Command::BindPipeline {
        point: graphics(),
        pipeline: ash::vk::Pipeline::from_raw(1),
        layout: Default::default(),
    };
    let draw = State {
        bind: Some((stale, Arc::default())),
        ..State::default()
    };
    let put = at_opening(&draw, &target(), false, None);
    let Command::BindPipeline { pipeline, .. } = put[0] else {
        panic!("a pass starts with its pipeline bind");
    };
    // Async compilation answers None for empty shaders before it can
    // touch a device. The old fallback sent the non-null stale pipeline.
    assert_eq!(pipeline_raw(pipeline), 0);
}

#[test]
fn a_list_without_a_pipeline_counts_its_draws_and_an_empty_one_nothing() {
    let _serial = crate::test_serial::lock();
    let before = edges::totals();
    edges::list_without_pipeline(&Stream::from_commands(Vec::new()));
    assert_eq!(edges::totals(), before);
    edges::list_without_pipeline(&Stream::from_commands(vec![draw(), draw()]));
    let after = edges::totals();
    assert_eq!(after[0], before[0] + 1);
    assert_eq!(after[1], before[1] + 2);
}

/// Draws under a bind that came to no pipeline are named with their programs, target and frame.
#[test]
fn a_lost_draw_is_named_and_one_with_a_pipeline_is_not() {
    let _serial = crate::test_serial::lock();
    use std::sync::Arc;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles::graphics;
    let bind = |raw| Command::BindPipeline { point: graphics(), pipeline: ash::vk::Pipeline::from_raw(raw), layout: Default::default() };
    let state = State { bind: Some((bind(0), Arc::default())), ..State::default() };
    let fake_list = 0x5520usize as crate::object::This;
    crate::pipeline::draw_state::edit(fake_list, |s| *s = state.clone());
    crate::pipeline::draw_state::note_pass_open(fake_list);
    let own = crate::pipeline::draw_state::snapshot(fake_list);
    crate::pipeline::draw_state::reset(fake_list);
    once_draw::test_forget();
    let mut opening = target();
    let Command::BeginTarget { color, extent, .. } = &mut opening else { unreachable!() };
    color[0].0 = ash::vk::Image::from_raw(0x5520);
    *extent = ash::vk::Extent2D { width: 512, height: 256 };
    let mesh = Command::DrawMeshTasks { x: 1, y: 1, z: 1 };
    // Two draws under the opening's bind, one under a null bind, one under a pipeline.
    let stream = Stream::from_commands(vec![opening, draw(), mesh, bind(0), draw(), bind(9), draw(), Command::EndRendering]);
    passes(stream, &own, &[Arc::new(state)]);
    let named: Vec<_> = once_draw::test_named().into_iter().filter(|(k, _)| k.starts_with("lost_draw.at.")).collect();
    assert_eq!(named, [(format!("lost_draw.at..512x256.f{}.once", crate::frame::current()), 3)]);
    once_draw::test_forget();
}

#[test]
fn a_stream_without_state_is_left_as_it_is() {
    let _serial = crate::test_serial::lock();
    let stream = Stream::from_commands(vec![draw()]);
    assert_eq!(passes(stream, &Draw::default(), &[]).len(), 1);
}

#[test]
fn stream_without_pass_openings_is_noop_even_with_nulls() {
    let _serial = crate::test_serial::lock();
    use std::sync::Arc;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles::graphics;

    let null_bind = Command::BindPipeline {
        point: graphics(),
        pipeline: ash::vk::Pipeline::from_raw(0),
        layout: Default::default(),
    };
    let state = State {
        bind: Some((
            Command::BindPipeline {
                point: graphics(),
                pipeline: ash::vk::Pipeline::from_raw(1),
                layout: Default::default(),
            },
            Arc::default(),
        )),
        ..State::default()
    };
    // Seed list state with a bound pipeline using draw_state helpers.
    let fake_list = 0x5500usize as crate::object::This;
    crate::pipeline::draw_state::edit(fake_list, |s| *s = state.clone());
    let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
    crate::pipeline::draw_state::reset(fake_list);

    let before_unmatched = edges::totals()[3];
    let stream = Stream::from_commands(vec![draw(), null_bind]);
    let ptr_before = stream.commands().as_ptr();
    let out = passes(stream, &draw_state, &[Arc::new(state)]);
    assert_eq!(out.commands().as_ptr(), ptr_before, "zero-copy no-op");
    assert_eq!(out.len(), 2);
    assert_eq!(edges::totals()[3], before_unmatched);
}

#[test]
fn all_empty_openings_fast_path_counts_and_skips_copy() {
    let _serial = crate::test_serial::lock();
    use std::sync::Arc;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles::graphics;

    let fake_list = 0x5508usize as crate::object::This;
    // Two openings with no pipeline set, then bind a pipeline at end.
    crate::pipeline::draw_state::note_pass_open(fake_list);
    crate::pipeline::draw_state::note_pass_open(fake_list);
    crate::pipeline::draw_state::edit(fake_list, |s| {
        s.bind = Some((
            Command::BindPipeline {
                point: graphics(),
                pipeline: ash::vk::Pipeline::from_raw(1),
                layout: Default::default(),
            },
            Arc::default(),
        ));
    });
    let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
    crate::pipeline::draw_state::reset(fake_list);

    let before_openings = edges::totals()[2];
    let stream = Stream::from_commands(vec![target(), Command::EndRendering, target()]);
    let ptr_before = stream.commands().as_ptr();
    let out = passes(stream, &draw_state, &[]);
    assert_eq!(out.commands().as_ptr(), ptr_before, "zero-copy no-op");
    assert_eq!(out.len(), 3);
    assert_eq!(edges::totals()[2], before_openings + 2);
    // Bind-after-open is valid D3D12 (no draw while unbound); draw-before-bind is flagged.
    let gfx_bind = Command::BindPipeline {
        point: graphics(),
        pipeline: ash::vk::Pipeline::from_raw(1),
        layout: Default::default(),
    };
    assert!(!edges::draws_without_pipeline(&[target(), gfx_bind, draw(), Command::EndRendering]));
    assert!(edges::draws_without_pipeline(&[target(), draw(), Command::EndRendering]));
}

#[test]
fn passes_reinjects_latest_graphics_sets_at_each_opening_without_compute_pollution() {
    let _serial = crate::test_serial::lock();
    use std::sync::Arc;
    use ash::vk::Handle as _;
    use victory_vulkan::stream::handles::{compute, graphics};

    let fake_list = 0x5510usize as crate::object::This;
    let bind_cmd = Command::BindPipeline {
        point: graphics(),
        pipeline: ash::vk::Pipeline::from_raw(1),
        layout: Default::default(),
    };
    crate::pipeline::draw_state::edit(fake_list, |s| {
        s.bind = Some((bind_cmd.clone(), Arc::default()));
    });
    crate::pipeline::draw_state::note_pass_open(fake_list);
    crate::pipeline::draw_state::note_pass_open(fake_list);
    let draw_state = crate::pipeline::draw_state::snapshot(fake_list);
    crate::pipeline::draw_state::reset(fake_list);

    let gfx_sets_1 = Command::BindDescriptorSets {
        point: graphics(),
        layout: Default::default(),
        first_set: 0,
        sets: vec![],
        dynamic_offsets: vec![512],
    };
    let gfx_sets_2 = Command::BindDescriptorSets {
        point: graphics(),
        layout: Default::default(),
        first_set: 0,
        sets: vec![],
        dynamic_offsets: vec![1024],
    };
    let cmp_sets = Command::BindDescriptorSets {
        point: compute(),
        layout: Default::default(),
        first_set: 0,
        sets: vec![],
        dynamic_offsets: vec![9999],
    };
    let list = vec![
        gfx_sets_1,
        gfx_sets_2,
        cmp_sets,
        target(),
        draw(),
        Command::EndRendering,
        target(),
    ];
    // Recorded, it knows where its passes are, and so does the result; the commands are the same.
    let mut recorded = Stream::new();
    recorded.extend(list.iter().cloned());
    let recorded = passes(recorded, &draw_state, &[]);
    assert_eq!(recorded.index(), Some(&victory_vulkan::stream::Index::of(recorded.commands())));
    let out = passes(Stream::from_commands(list), &draw_state, &[]);
    assert!(out.commands().iter().map(Command::name).eq(recorded.commands().iter().map(Command::name)));
    let injected_offsets: Vec<u32> = out
        .commands()
        .iter()
        .skip(3) // skip original gfx_sets_1, gfx_sets_2, cmp_sets
        .filter_map(|c| match c {
            Command::BindDescriptorSets { point, dynamic_offsets, .. }
                if *point == graphics() =>
            {
                dynamic_offsets.first().copied()
            }
            _ => None,
        })
        .collect();
    assert_eq!(injected_offsets, vec![1024, 1024]);
}
