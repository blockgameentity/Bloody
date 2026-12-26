//! `VICTORY_QUAD_MASK_DYNAMIC`: one twin a program, and the word that tells it the mask.

use super::*;

const TITLE_MASKS: [u8; 10] = [0x1, 0x2, 0x4, 0x8, 0x7, 0xb, 0xd, 0xe, 0x6, 0x9];

#[test]
fn ten_masks_are_ten_fixed_twins_and_one_dynamic() {
    let vs = crate::pipeline::test_shader_with_hash("vertex", "1111222233330001");
    let ps = crate::pipeline::test_shader_with_hash("pixel", "aaaa111122220001");
    let names = |dynamic: bool| {
        let mut budget = TwinBudget::default();
        let names: FxHashSet<String> = TITLE_MASKS
            .iter()
            .map(|m| {
                let bind = apply_twin(&[vs.clone(), ps.clone()], variant(*m, dynamic), 0, |h, p, l| budget.try_admit(h, p, l));
                bind.expect("admitted")[1].hash().to_owned()
            })
            .collect();
        assert_eq!(budget.count, names.len(), "the budget counts twins");
        names
    };
    let (fixed, one) = (names(false), names(true));
    assert_eq!((fixed.len(), one.len()), (10, 1));
    // Its own name: no fixed twin's pipeline key can find it.
    assert!((0..16).all(|m| !one.contains(&twin_hash("aaaa111122220001", m))));
    assert_eq!(discard_only_twin(DYNAMIC).quad_pixels(), Some(DYNAMIC));
    assert!((0..16).all(|m| discard_only_twin(m).hash() != discard_only_twin(DYNAMIC).hash()));
}

#[test]
fn the_word_is_the_left_out_pixels_and_zero_without_a_mask() {
    use ash::vk::Handle as _;
    assert_eq!(left_out(None), 0);
    for m in 0..16u8 {
        assert_eq!(left_out(Some(m)), 0xf - u32::from(m));
    }
    let made = push_for(ash::vk::PipelineLayout::from_raw(9), Some(0b0110));
    let Command::PushConstants { layout, stages, offset, constants } = made else { panic!("a push") };
    assert_eq!((layout.as_raw(), offset, constants), (9, victory_vulkan::command::QUAD_MASK_OFFSET, vec![0b1001]));
    assert_eq!(stages, ash::vk::ShaderStageFlags::FRAGMENT);
}

/// The discard-only stage and a twin take the dynamic rewrite through the run's own path.
#[test]
fn a_dynamic_twin_builds_a_module_with_the_push_word() {
    let ps = crate::pipeline::test_shader_with_hash("pixel", "aaaa111122220002");
    let plain = crate::pipeline::dual_source_spirv::tests::pixel(&[0]);
    let dynamic = pixel(&twin_of(&ps, DYNAMIC), &plain).expect("rewritten");
    let text = victory_spirv_emit::disasm::disassemble_spv(&dynamic).expect("disassembles");
    assert!(text.contains("PushConstant"), "{text}");
    assert_ne!(Some(dynamic), pixel(&twin_of(&ps, 0), &plain));
}
