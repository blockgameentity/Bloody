use super::*;
use vk::Handle;

#[test]
fn a_depth_bias_is_elided_only_while_it_stands() {
    let mut c = StateCache::new();
    let bias = [1.0, 0.00225, 1.8125];
    assert!(!c.same_or_set_depth_bias(bias));
    assert!(c.same_or_set_depth_bias(bias));
    for at in 0..3 {
        let mut other = bias;
        other[at] += 1.0;
        assert!(!c.same_or_set_depth_bias(other), "word {at}");
        assert!(!c.same_or_set_depth_bias(bias));
    }
    // Switched off and on again: the values still stand.
    assert!(!c.same_or_set_depth_bias_enable(true));
    assert!(!c.same_or_set_depth_bias_enable(false));
    assert!(c.same_or_set_depth_bias(bias));
    // Another pipeline's static state (`depth_copy`), a pass's end, a new command buffer: said again.
    c.invalidate_graphics();
    assert!(!c.same_or_set_depth_bias(bias) && !c.same_or_set_depth_bias_enable(false));
    c.reset();
    assert!(!c.same_or_set_depth_bias(bias) && !c.same_or_set_depth_bias_enable(false));
}

#[test]
fn dedup_defaults_on_and_rolls_back_on_zero() {
    assert!(enabled_with(None));
    assert!(enabled_with(Some("1")));
    assert!(!enabled_with(Some("0")));
    assert!(!enabled_with(Some(" off ")));
    assert!(!enabled_with(Some("false")));
}

#[test]
fn pipeline_viewport_scissor_and_float_sign_bits() {
    let mut c = StateCache::new();
    let p1 = vk::Pipeline::from_raw(1);
    let p2 = vk::Pipeline::from_raw(2);
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p1));
    assert!(c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p1));
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p2));
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p1));
    assert!(c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p1));

    let vp_pos = vk::Viewport { x: 0.0, y: 0.0, width: 1280.0, height: 720.0, min_depth: 0.0, max_depth: 1.0 };
    let vp_neg = vk::Viewport { x: -0.0, ..vp_pos };
    assert!(!c.same_or_set_viewport(&[vp_pos]));
    assert!(c.same_or_set_viewport(&[vp_pos]));
    assert!(!c.same_or_set_viewport(&[vp_neg]), "-0.0 differs bitwise from +0.0");

    let sc = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1280, height: 720 } };
    assert!(!c.same_or_set_scissor(&[sc]));
    assert!(c.same_or_set_scissor(&[sc]));
    assert!(!c.same_or_set_scissor(&[sc, sc]));
    assert!(!c.same_or_set_scissor(&[sc]), "multi-scissor invalidated single cache");
}

#[test]
fn push_constants_track_partial_words_and_invalidation() {
    let mut c = StateCache::new();
    let l1 = vk::PipelineLayout::from_raw(10);
    let l2 = vk::PipelineLayout::from_raw(20);
    let s = vk::ShaderStageFlags::COMPUTE;
    assert!(!c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(c.same_or_set_push_constants(l1, s, 4, &[5, 6, 7, 8]), "sub-range hit");
    assert!(!c.same_or_set_push_constants(l1, s, 4, &[9, 9, 9, 9]));
    assert!(c.same_or_set_push_constants(l1, s, 0, &[1, 2, 3, 4]), "untouched word stays valid");
    assert!(!c.same_or_set_push_constants(l2, s, 0, &[1, 2, 3, 4]), "layout change invalidates");
    c.invalidate_push_range(0, 4);
    assert!(!c.same_or_set_push_constants(l2, s, 0, &[1, 2, 3, 4]));
}

#[test]
fn desc_sets_and_barriers_invalidate_cleanly() {
    let mut c = StateCache::new();
    let l = vk::PipelineLayout::from_raw(1);
    let s0 = vk::DescriptorSet::from_raw(100);
    let s1 = vk::DescriptorSet::from_raw(101);
    assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[64]));
    assert!(c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[64]));
    assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[128]));

    let p = vk::Pipeline::from_raw(7);
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p));
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p));
    c.invalidate_after_barrier();
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::COMPUTE, p));
    assert!(!c.same_or_set_pipeline(vk::PipelineBindPoint::GRAPHICS, p));
    assert!(!c.same_or_set_desc_sets(vk::PipelineBindPoint::COMPUTE, l, 0, &[s0, s1], &[128]));
}

#[test]
fn mesh_and_graphics_invalidation_clear_expected_dynamic_state() {
    let mut c = StateCache::new();
    assert!(!c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert!(c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert!(!c.same_or_set_primitive_restart(true));
    assert!(c.same_or_set_primitive_restart(true));
    assert!(!c.same_or_set_depth_test(true));
    c.invalidate_mesh_topology();
    assert!(!c.same_or_set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert!(!c.same_or_set_primitive_restart(true));
    assert!(c.same_or_set_depth_test(true));

    assert!(!c.same_or_set_color_blend_enable(0, &[false, true]));
    assert!(c.same_or_set_color_blend_enable(0, &[false, true]));
    assert!(!c.same_or_set_color_blend_enable(1, &[false]));
    c.invalidate_graphics();
    assert!(!c.same_or_set_depth_test(true));
    assert!(!c.same_or_set_color_blend_enable(0, &[false, false]));
}
