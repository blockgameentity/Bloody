use std::mem::offset_of;

use super::*;
use crate::pipeline::stream_state;

#[allow(dead_code)]
#[repr(C)]
struct D3d12DepthStencilOpDesc {
    stencil_fail_op: u32,
    stencil_depth_fail_op: u32,
    stencil_pass_op: u32,
    stencil_func: u32,
}

#[allow(dead_code)]
#[repr(C)]
struct D3d12DepthStencilDesc1 {
    depth_enable: i32,
    depth_write_mask: u32,
    depth_func: u32,
    stencil_enable: i32,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    front_face: D3d12DepthStencilOpDesc,
    back_face: D3d12DepthStencilOpDesc,
    depth_bounds_test_enable: i32,
}

#[test]
fn d3d12_depth_stencil_desc1_offsets_match_stream_reader() {
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, depth_enable), 0);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, depth_write_mask), 4);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, depth_func), 8);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, stencil_enable), 12);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, stencil_read_mask), 16);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, stencil_write_mask), 17);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, front_face), 20);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, back_face), 36);
    assert_eq!(offset_of!(D3d12DepthStencilDesc1, depth_bounds_test_enable), 52);
    assert_eq!(std::mem::size_of::<D3d12DepthStencilDesc1>(), 56);
}

#[test]
fn subobject_11_ignores_offset_52_and_subobject_21_reads_it() {
    let mut bytes = [0u8; 64];
    bytes[8..12].copy_from_slice(&8u32.to_le_bytes()); // DepthFunc = ALWAYS
    bytes[52..56].copy_from_slice(&1u32.to_le_bytes()); // DepthBoundsTestEnable = 1
    // SAFETY: 64 bytes covers both DESC and DESC1 payloads.
    let d11 = unsafe { stream_state::depth_stencil_with_bounds(bytes.as_ptr(), false) };
    let d21 = unsafe { stream_state::depth_stencil_with_bounds(bytes.as_ptr(), true) };
    let d_compat = unsafe { stream_state::depth_stencil(bytes.as_ptr()) };
    assert_eq!(d11[0] & 8, 0, "subobject 11 has no bounds field");
    assert_eq!(d_compat, d11);
    assert_eq!(d21[0] & 8, 8, "subobject 21 sets DB_DEPTH_CONTROL bit 3");
    assert_eq!(d21[0] & !8, d11[0]);
    assert_eq!((d21[1], d21[2]), (d11[1], d11[2]));

    bytes[52..56].copy_from_slice(&0u32.to_le_bytes());
    let d21_off = unsafe { stream_state::depth_stencil_with_bounds(bytes.as_ptr(), true) };
    assert_eq!(d21_off[0] & 8, 0);
}

#[test]
fn switch_gates_test_enable_and_range_and_list_reset_restores_zero_to_one() {
    let _serial = crate::test_serial::lock();
    assert!(parse(None) && parse(Some("1")) && !parse(Some("0")) && !parse(Some(" off ")));

    let list = 0x7b10usize as This;
    draw_state::reset(list);
    assert_eq!(range_state_in(true, &draw_state::snapshot(list)), DynamicState::DepthBounds { min: 0.0, max: 1.0 });

    set(list, 0.25, 0.75);
    draw_state::edit(list, |d| d.depth_stencil = Some([8, 0, 0]));
    let snap = draw_state::snapshot(list);
    assert_eq!(test_state_in(true, &snap, true), DynamicState::DepthBoundsTest(true));
    assert_eq!(test_state_in(true, &snap, false), DynamicState::DepthBoundsTest(false));
    assert_eq!(test_state_in(false, &snap, true), DynamicState::DepthBoundsTest(false));
    assert_eq!(range_state_in(true, &snap), DynamicState::DepthBounds { min: 0.25, max: 0.75 });
    assert_eq!(range_state_in(false, &snap), DynamicState::DepthBounds { min: 0.0, max: 1.0 });

    draw_state::reset(list);
    let after_reset = draw_state::snapshot(list);
    assert_eq!(after_reset.depth_bounds, None);
    assert_eq!(range_state_in(true, &after_reset), DynamicState::DepthBounds { min: 0.0, max: 1.0 });
}

#[test]
fn counters_track_pipelines_calls_binds_and_application() {
    let _serial = crate::test_serial::lock();
    let read = || counts().into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    let before = read();

    note_pipeline_enabled();
    note_bind();
    let list = 0x7b20usize as This;
    draw_state::reset(list);
    set(list, 0.1, 0.9);
    draw_state::edit(list, |d| d.depth_stencil = Some([8, 0, 0]));
    let snap = draw_state::snapshot(list);
    let _ = test_state(&snap, true);
    let _ = range_state(&snap);
    draw_state::reset(list);

    let delta: Vec<u64> = read().iter().zip(&before).map(|(a, b)| a - b).collect();
    assert_eq!(delta[0], 1, "pipelines.enabled");
    assert_eq!(delta[1], 1, "calls");
    assert_eq!(delta[2], 1, "binds.enabled");
    assert_eq!(delta[3] + delta[5] >= 1, true, "applied.test_on or fallback");
    assert_eq!(delta[4] + delta[5] >= 1, true, "applied.range or fallback");
}
