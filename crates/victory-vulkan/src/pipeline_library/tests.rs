use super::*;

#[test]
fn relink_is_off_by_default_only_with_the_binary_store() {
    assert!(relink_default(None, false));
    assert!(!relink_default(None, true));
    assert!(!relink_default(Some("0"), false));
    assert!(relink_default(Some("1"), true));
    assert!(relink_default(Some(""), false));
}

#[test]
fn part_flags_only_retain_lto_info_when_needed() {
    assert_eq!(part_flags_for(false, false, false), LIBRARY);
    assert_eq!(part_flags_for(false, true, false), LIBRARY | RETAIN_LTO_INFO);
    assert_eq!(part_flags_for(true, false, false), LIBRARY | RETAIN_LTO_INFO);
    assert_eq!(part_flags_for(true, true, false), LIBRARY | RETAIN_LTO_INFO);
    assert_eq!(
        part_flags_for(false, false, true),
        LIBRARY | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
    assert_eq!(
        part_flags_for(true, true, true),
        LIBRARY | RETAIN_LTO_INFO | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
}

#[test]
fn static_part_states_match_pipeline_states_and_cover_every_entry() {
    use vk::DynamicState as D;
    use vk::GraphicsPipelineLibraryFlagsEXT as L;
    let filter = |wanted: &[D]| -> Vec<D> {
        PIPELINE_STATES
            .iter()
            .copied()
            .filter(|s| wanted.contains(s))
            .collect()
    };
    assert_eq!(
        states(L::VERTEX_INPUT_INTERFACE),
        filter(&[D::VERTEX_INPUT_EXT, D::PRIMITIVE_TOPOLOGY]).as_slice()
    );
    assert_eq!(
        states(L::PRE_RASTERIZATION_SHADERS),
        filter(&[D::VIEWPORT, D::SCISSOR, D::CULL_MODE, D::FRONT_FACE, D::DEPTH_BIAS_ENABLE, D::DEPTH_BIAS]).as_slice()
    );
    assert_eq!(
        states(L::FRAGMENT_SHADER),
        filter(&[
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
        ])
        .as_slice()
    );
    assert_eq!(
        states(L::FRAGMENT_OUTPUT_INTERFACE),
        filter(&[
            D::COLOR_BLEND_ENABLE_EXT,
            D::COLOR_BLEND_EQUATION_EXT,
            D::COLOR_WRITE_MASK_EXT,
            D::BLEND_CONSTANTS,
        ])
        .as_slice()
    );
    for s in states(L::PRE_RASTERIZATION_SHADERS) {
        assert!(!matches!(
            *s,
            D::VERTEX_INPUT_EXT
                | D::VERTEX_INPUT_BINDING_STRIDE
                | D::PRIMITIVE_TOPOLOGY
                | D::PRIMITIVE_RESTART_ENABLE
        ));
    }
    let total = states(L::VERTEX_INPUT_INTERFACE).len()
        + states(L::PRE_RASTERIZATION_SHADERS).len()
        + states(L::FRAGMENT_SHADER).len()
        + states(L::FRAGMENT_OUTPUT_INTERFACE).len();
    assert_eq!(total, PIPELINE_STATES.len());
}
