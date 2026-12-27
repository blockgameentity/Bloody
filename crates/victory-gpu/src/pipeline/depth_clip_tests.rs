use std::sync::Arc;

use victory_vulkan::stream::{Command, Stream};

use super::super::{draw_state, dynamic, inject};
use super::*;
use crate::object::This;

fn bound(depth_clip: Option<bool>) -> State {
    State {
        bind: Some((Command::Barrier(Vec::new()), Arc::from([]))),
        formats: Some(Arc::new((vec![], Some(124)))),
        depth_clip,
        ..State::default()
    }
}

fn clips(commands: &[Command]) -> Vec<DynamicState> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Dynamic(d @ DynamicState::DepthClip(_)) => Some(d.clone()),
            _ => None,
        })
        .collect()
}

/// `D3D12_RASTERIZER_DESC` layout (11 words, 44 bytes; subobject 10 is 4 + 44 = 48 bytes).
#[test]
fn d3d12_rasterizer_desc_offsets_read_depth_clip_enable_at_24() {
    #[repr(C)]
    struct D3d12RasterizerDesc {
        fill_mode: u32,                // +0
        cull_mode: u32,                // +4
        front_counter_clockwise: u32,  // +8
        depth_bias: i32,               // +12
        depth_bias_clamp: f32,         // +16
        slope_scaled_depth_bias: f32,  // +20
        depth_clip_enable: u32,        // +24
        multisample_enable: u32,       // +28
        antialiased_line_enable: u32,  // +32
        forced_sample_count: u32,      // +36
        conservative_raster: u32,      // +40
    }
    assert_eq!(std::mem::size_of::<D3d12RasterizerDesc>(), 44);
    assert_eq!(std::mem::offset_of!(D3d12RasterizerDesc, depth_clip_enable), 24);
    assert_eq!(std::mem::offset_of!(D3d12RasterizerDesc, conservative_raster), 40);

    let mut desc = D3d12RasterizerDesc {
        fill_mode: 3,
        cull_mode: 3,
        front_counter_clockwise: 1,
        depth_bias: 0,
        depth_bias_clamp: 0.0,
        slope_scaled_depth_bias: 0.0,
        depth_clip_enable: 0,
        multisample_enable: 0,
        antialiased_line_enable: 0,
        forced_sample_count: 0,
        conservative_raster: 0,
    };
    // SAFETY: a whole `D3D12_RASTERIZER_DESC`.
    assert!(!unsafe { stream((&raw const desc).cast()) });
    desc.depth_clip_enable = 1;
    // SAFETY: a whole `D3D12_RASTERIZER_DESC`.
    assert!(unsafe { stream((&raw const desc).cast()) });
}

#[test]
fn a_stream_pipeline_keeps_its_depth_clip_flag() {
    let _serial = crate::test_serial::lock();
    let raster = |clip: u32| {
        let mut w = vec![10u32, 3, 3, 0, 0, 0, 0, clip];
        w.resize(super::super::subobject(10).unwrap().0 / 4, 0);
        w
    };
    let made = |parts: &[Vec<u32>]| {
        let mut words = parts.concat();
        words.resize(words.len().next_multiple_of(2), 0);
        let desc = super::super::StreamDesc { size: words.len() * 4, stream: words.as_ptr().cast() };
        let mut out: This = std::ptr::null_mut();
        let hr = super::super::create_stream(std::ptr::null_mut(), &desc, &super::super::PIPELINE_IIDS[0], &mut out);
        assert!(hr >= 0 && !out.is_null(), "{hr:#x}");
        let clip = super::super::depth_clip_of(out);
        super::super::release(out);
        clip
    };
    assert_eq!(made(&[raster(0)]), Some(false));
    assert_eq!(made(&[raster(1)]), Some(true));
    assert_eq!(made(&[]), None);
    assert_eq!(super::super::depth_clip_of(std::ptr::null_mut()), None);
}

#[test]
fn the_switch_restores_the_old_default() {
    assert_eq!(state_in(true, &bound(Some(false))), DynamicState::DepthClip(Some(false)));
    assert_eq!(state_in(true, &bound(Some(true))), DynamicState::DepthClip(Some(true)));
    assert_eq!(state_in(true, &bound(None)), DynamicState::DepthClip(None));
    assert_eq!(state_in(false, &bound(Some(false))), DynamicState::DepthClip(None));
    assert!(parse(None) && parse(Some("1")) && !parse(Some("0")) && !parse(Some(" off ")));
}

#[test]
fn the_next_pipeline_undoes_depth_clip_off() {
    let _serial = crate::test_serial::lock();
    let list = 0x7b10usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(None));
    let set = |clip: Option<bool>| {
        draw_state::edit(list, |d| d.depth_clip = clip);
        dynamic::delta(list).to_vec()
    };
    let first = set(Some(false));
    assert_eq!((first.len(), clips(&first)), (dynamic::BLOCK, vec![DynamicState::DepthClip(Some(false))]));
    assert!(set(Some(false)).is_empty());
    let on = set(Some(true));
    assert_eq!((on.len(), clips(&on)), (1, vec![DynamicState::DepthClip(Some(true))]));
    let none = set(None);
    assert_eq!((none.len(), clips(&none)), (1, vec![DynamicState::DepthClip(None)]));
    assert!(set(None).is_empty());
    draw_state::reset(list);
}

#[test]
fn a_null_bind_and_each_pass_carry_their_own_depth_clip() {
    let _serial = crate::test_serial::lock();
    let list = 0x7b20usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = bound(Some(false)));
    dynamic::delta(list);
    draw_state::edit(list, |d| d.depth_clip = Some(true));
    let mut stream = Stream::from_commands(Vec::new());
    dynamic::bias_into(list, &mut stream);
    assert_eq!(clips(&stream.into_commands()), [DynamicState::DepthClip(Some(true))]);

    draw_state::edit(list, |d| d.depth_clip = Some(false));
    draw_state::note_pass_open(list);
    draw_state::edit(list, |d| d.depth_clip = None);
    draw_state::note_pass_open(list);
    let open = || Command::BeginTarget {
        color: Vec::new(),
        depth: Some((ash::vk::Image::null(), ash::vk::ImageView::null(), ash::vk::Format::D16_UNORM)),
        extent: ash::vk::Extent2D { width: 4, height: 4 },
        clear: [0.0; 4],
    };
    let s = Stream::from_commands(vec![open(), Command::EndRendering, open(), Command::EndRendering]);
    let out = inject::passes(s, &draw_state::snapshot(list), &[]).into_commands();
    assert_eq!(clips(&out), [DynamicState::DepthClip(Some(false)), DynamicState::DepthClip(None)]);
    draw_state::reset(list);
}

#[test]
fn binds_and_pipelines_are_counted() {
    let _serial = crate::test_serial::lock();
    let read = || counts().into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    let before = read();
    described(false);
    described(true);
    note_bind(&bound(Some(false)));
    note_bind(&bound(Some(true)));
    note_bind(&bound(None));
    let grown: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
    assert_eq!(&grown[..4], &[1, 1, 1, 1]);
}
