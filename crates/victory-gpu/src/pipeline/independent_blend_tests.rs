use std::sync::Arc;

use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::stream::Command;

use super::super::draw_state::{self, State};
use super::super::{dual_source, dynamic};
use super::*;
use crate::object::This;

/// `D3D12_BLEND_DESC` layout (2 + 8 x 10 words = 328 bytes; subobject 8 is 4 + 328 padded to 336).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12RenderTargetBlendDesc {
    blend_enable: u32,           // +0
    logic_op_enable: u32,        // +4
    src_blend: u32,              // +8
    dest_blend: u32,             // +12
    blend_op: u32,               // +16
    src_blend_alpha: u32,        // +20
    dest_blend_alpha: u32,       // +24
    blend_op_alpha: u32,         // +28
    logic_op: u32,               // +32
    render_target_write_mask: u8,// +36
    _pad: [u8; 3],
}

#[repr(C)]
struct D3d12BlendDesc {
    alpha_to_coverage_enable: u32,                // +0
    independent_blend_enable: u32,                // +4
    render_target: [D3d12RenderTargetBlendDesc; 8], // +8
}

#[test]
fn d3d12_blend_desc_offsets_match_stream_state() {
    assert_eq!(std::mem::size_of::<D3d12RenderTargetBlendDesc>(), 40);
    assert_eq!(std::mem::size_of::<D3d12BlendDesc>(), 328);
    assert_eq!(std::mem::offset_of!(D3d12BlendDesc, independent_blend_enable), 4);
    assert_eq!(std::mem::offset_of!(D3d12BlendDesc, render_target), 8);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, blend_enable), 0);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, src_blend), 8);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, dest_blend), 12);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, blend_op), 16);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, src_blend_alpha), 20);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, dest_blend_alpha), 24);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, blend_op_alpha), 28);
    assert_eq!(std::mem::offset_of!(D3d12RenderTargetBlendDesc, render_target_write_mask), 36);
}

fn alpha_rt() -> [u32; 10] {
    [1, 0, 5, 6, 1, 2, 6, 1, 0, 0xf]
}

fn add_rt() -> [u32; 10] {
    [1, 0, 2, 2, 1, 2, 2, 1, 0, 0xf]
}

fn blend_subobject(indep: u32, rts: &[(usize, [u32; 10])]) -> Vec<u32> {
    let mut w = vec![8u32, 0, indep];
    w.resize(3 + 80, 0);
    for &(i, rt) in rts {
        w[3 + i * 10..3 + (i + 1) * 10].copy_from_slice(&rt);
    }
    w.resize(super::super::subobject(8).unwrap().0 / 4, 0);
    w
}

fn make_stream_pso(parts: &[Vec<u32>]) -> (Option<u32>, Arc<[u32]>) {
    let mut words = parts.concat();
    words.resize(words.len().next_multiple_of(2), 0);
    let desc = super::super::StreamDesc { size: words.len() * 4, stream: words.as_ptr().cast() };
    let mut out: This = std::ptr::null_mut();
    let hr = super::super::create_stream(std::ptr::null_mut(), &desc, &super::super::PIPELINE_IIDS[0], &mut out);
    assert!(hr >= 0 && !out.is_null(), "{hr:#x}");
    let res = (super::super::blend_of(out), super::super::blend_rest_of(out));
    super::super::release(out);
    res
}

#[test]
fn stream_blend_rest_follows_independent_blend_enable() {
    let _serial = crate::test_serial::lock();
    let (_, empty) = make_stream_pso(&[blend_subobject(0, &[(0, alpha_rt()), (1, add_rt())])]);
    assert!(empty.is_empty(), "IndependentBlendEnable=0 leaves blend_rest empty");

    let (b0, rest_alpha) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt()), (1, alpha_rt())])]);
    assert_eq!(b0, Some(0xe501_0504));
    assert_eq!(&*rest_alpha, &[0xe501_0504]);

    let (_, rest_rt2) = make_stream_pso(&[blend_subobject(1, &[(2, add_rt())])]);
    assert_eq!(rest_rt2.len(), 2);
    assert_eq!(rest_rt2[0], 0x8000_0000);
    assert_ne!(rest_rt2[1], 0x8000_0000);

    // Trailing disabled targets are trimmed so an all-off MRT stays empty.
    let (_, off) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt())])]);
    assert!(off.is_empty());
}

/// Two stream PSOs differing only in RT1's blend emit distinct dynamic
/// `ColorBlendEnable` / `ColorBlendEquation` state (and mark `DIRTY_BLEND`).
/// Their shared Vulkan pipeline key is also checked in `kept_tests`.
#[test]
fn different_rt1_blends_emit_distinct_dynamic_state_and_delta() {
    let _serial = crate::test_serial::lock();
    let (b0_a, rest_a) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt()), (1, alpha_rt())])]);
    let (b0_b, rest_b) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt()), (1, add_rt())])]);
    let (b0_c, rest_c) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt())])]);
    let shaders = Arc::from([
        super::super::test_shader_with_hash("vertex", "1111111111111111"),
        super::super::test_shader_with_hash("pixel", "2222222222222222"),
    ]);
    let make_state = |b0, rest: Arc<[u32]>| State {
        bind: Some((Command::Barrier(Vec::new()), Arc::clone(&shaders))),
        formats: Some(Arc::new((vec![97, 97], Some(124)))),
        blend: b0,
        blend_rest: rest,
        ..State::default()
    };
    let (sa, sb, sc) = (make_state(b0_a, rest_a.clone()), make_state(b0_b, rest_b.clone()), make_state(b0_c, rest_c.clone()));
    let ba = dynamic::block(&sa).unwrap();
    let bb = dynamic::block(&sb).unwrap();
    let bc = dynamic::block(&sc).unwrap();
    assert_ne!(ba[3], bb[3], "RT1 alpha vs additive equations must differ");
    assert_ne!(ba[2], bc[2], "RT1 enabled vs disabled must differ");
    match &bc[2] {
        DynamicState::ColorBlendEnable { enable, .. } => assert_eq!(enable, &[true, false]),
        other => panic!("{other:?}"),
    }

    let list = 0x7c10usize as This;
    draw_state::reset(list);
    draw_state::edit(list, |d| *d = sa);
    assert_eq!(dynamic::delta(list).len(), dynamic::BLOCK);
    draw_state::edit(list, |d| d.blend_rest = rest_b);
    assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND);
    let eq_delta = dynamic::delta(list);
    assert_eq!(eq_delta.len(), 1);
    assert!(matches!(&eq_delta[0], Command::Dynamic(DynamicState::ColorBlendEquation { .. })));
    draw_state::edit(list, |d| d.blend_rest = rest_c);
    assert_eq!(draw_state::snapshot(list).dirty_mask, draw_state::DIRTY_BLEND);
    let en_delta = dynamic::delta(list);
    assert!(!en_delta.is_empty());
    draw_state::reset(list);
}

/// Dual-source RT0 keeps RT1..7 off; non-dual RT0 strips `SRC1_*` on RT1..7.
#[test]
fn dual_source_interaction_stays_valid_for_rt1() {
    let _serial = crate::test_serial::lock();
    let src1_rt: [u32; 10] = [1, 0, 2, 16, 1, 2, 18, 1, 0, 0xf];
    let (b0, rest) = make_stream_pso(&[blend_subobject(1, &[(0, alpha_rt()), (1, src1_rt)])]);
    let eq = victory_vulkan::translate::gfx10_blend(rest[0]).unwrap().equation();
    assert!(eq.reads_src1());
    let stripped = dual_source::equation(1, eq);
    assert!(!stripped.reads_src1(), "RT1 must never keep SRC1_*");
    assert!(b0.is_some());
}

#[test]
fn switch_parse_and_counters() {
    let _serial = crate::test_serial::lock();
    assert!(parse(None) && parse(Some("1")) && !parse(Some("0")) && !parse(Some(" off ")));
    let read = || counts().into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    let before = read();
    note_indep();
    note_indep_applied();
    note_non_indep_rt0_on();
    note_unsupported_target();
    note_bind();
    note_applied_rest();
    note_fallback_no_feature();
    let grown: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
    assert_eq!(grown, [1; 7]);
}
