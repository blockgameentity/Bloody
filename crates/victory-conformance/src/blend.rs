//! D3D12 blend state in Vulkan's numbers (`PLAN.md` §24 R6).
//!
//! Pure tables for `D3D12_BLEND`, `D3D12_BLEND_OP`, `D3D12_LOGIC_OP`,
//! `RenderTargetWriteMask`, and `D3D12_RENDER_TARGET_BLEND_DESC`. Reserved or
//! out-of-range values (e.g. `0`, `12`, `13` in `D3D12_BLEND`, or high bits in
//! write masks) are refused by name rather than defaulted.

use ash::vk;

/// Translates a `D3D12_BLEND` (`1..=21`, excluding unused `12..=13`) to
/// `vk::BlendFactor`.
pub fn blend_factor(d3d12: u32) -> Result<vk::BlendFactor, String> {
    use vk::BlendFactor as B;
    Ok(match d3d12 {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        // 12 and 13 are unused slots in D3D12_BLEND.
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        other => return Err(format!("{other} is not a D3D12_BLEND factor")),
    })
}

/// Whether `factor` reads the second fragment output (`SRC1_*`, dual-source
/// blending, `D3D12_BLEND` `16..=19`).
pub fn is_dual_source(factor: vk::BlendFactor) -> bool {
    matches!(
        factor,
        vk::BlendFactor::SRC1_COLOR
            | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
            | vk::BlendFactor::SRC1_ALPHA
            | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
    )
}

/// Translates a `D3D12_BLEND_OP` (`1..=5`) to `vk::BlendOp`.
pub fn blend_op(d3d12: u32) -> Result<vk::BlendOp, String> {
    use vk::BlendOp as O;
    Ok(match d3d12 {
        1 => O::ADD,
        2 => O::SUBTRACT,
        3 => O::REVERSE_SUBTRACT,
        4 => O::MIN,
        5 => O::MAX,
        other => return Err(format!("{other} is not a D3D12_BLEND_OP")),
    })
}

/// Translates a `D3D12_LOGIC_OP` (`0..=15`) to `vk::LogicOp`.
///
/// Refuses when the device lacks Vulkan's `logicOp` feature or `d3d12 >= 16`.
pub fn logic_op(d3d12: u32, logic_op_supported: bool) -> Result<vk::LogicOp, String> {
    if !logic_op_supported {
        return Err(format!(
            "D3D12_LOGIC_OP {d3d12} requires Vulkan logicOp feature"
        ));
    }
    use vk::LogicOp as L;
    Ok(match d3d12 {
        0 => L::CLEAR,
        1 => L::SET,
        2 => L::COPY,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        other => return Err(format!("{other} is not a D3D12_LOGIC_OP (0..=15)")),
    })
}

/// Translates a 4-bit `D3D12_COLOR_WRITE_ENABLE` mask (`0..=0xf`).
pub fn write_mask(mask: u8) -> Result<vk::ColorComponentFlags, String> {
    if mask & !0x0f != 0 {
        return Err(format!(
            "0x{mask:x} sets bits outside D3D12_COLOR_WRITE_ENABLE_ALL (0xf)"
        ));
    }
    let mut flags = vk::ColorComponentFlags::empty();
    if mask & 0x1 != 0 {
        flags |= vk::ColorComponentFlags::R;
    }
    if mask & 0x2 != 0 {
        flags |= vk::ColorComponentFlags::G;
    }
    if mask & 0x4 != 0 {
        flags |= vk::ColorComponentFlags::B;
    }
    if mask & 0x8 != 0 {
        flags |= vk::ColorComponentFlags::A;
    }
    Ok(flags)
}

/// D3D12 per-target blend description fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetBlend {
    pub blend_enable: bool,
    pub logic_op_enable: bool,
    pub src_blend: u32,
    pub dst_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dst_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub write_mask: u8,
}

/// Converts a [`TargetBlend`] into Vulkan's `PipelineColorBlendAttachmentState`.
///
/// Refuses enabling both blending and logic ops on the same target (invalid in
/// both D3D12 and Vulkan) or dual-source factors when `dual_source_supported` is
/// false.
pub fn attachment(
    desc: &TargetBlend,
    dual_source_supported: bool,
) -> Result<vk::PipelineColorBlendAttachmentState, String> {
    if desc.blend_enable && desc.logic_op_enable {
        return Err("blend_enable and logic_op_enable cannot both be true on a target".to_owned());
    }
    let color_write_mask = write_mask(desc.write_mask)?;
    if !desc.blend_enable {
        return Ok(vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(color_write_mask));
    }
    let src_color = blend_factor(desc.src_blend)?;
    let dst_color = blend_factor(desc.dst_blend)?;
    let src_alpha = blend_factor(desc.src_blend_alpha)?;
    let dst_alpha = blend_factor(desc.dst_blend_alpha)?;
    if !dual_source_supported
        && [src_color, dst_color, src_alpha, dst_alpha]
            .into_iter()
            .any(is_dual_source)
    {
        return Err("dual-source blend factor requires dualSrcBlend".to_owned());
    }
    Ok(vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(src_color)
        .dst_color_blend_factor(dst_color)
        .color_blend_op(blend_op(desc.blend_op)?)
        .src_alpha_blend_factor(src_alpha)
        .dst_alpha_blend_factor(dst_alpha)
        .alpha_blend_op(blend_op(desc.blend_op_alpha)?)
        .color_write_mask(color_write_mask))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_d3d12_blend_factor_and_unused_holes_match() {
        use vk::BlendFactor as B;
        let expected = [
            (1u32, B::ZERO),
            (2, B::ONE),
            (3, B::SRC_COLOR),
            (4, B::ONE_MINUS_SRC_COLOR),
            (5, B::SRC_ALPHA),
            (6, B::ONE_MINUS_SRC_ALPHA),
            (7, B::DST_ALPHA),
            (8, B::ONE_MINUS_DST_ALPHA),
            (9, B::DST_COLOR),
            (10, B::ONE_MINUS_DST_COLOR),
            (11, B::SRC_ALPHA_SATURATE),
            (14, B::CONSTANT_COLOR),
            (15, B::ONE_MINUS_CONSTANT_COLOR),
            (16, B::SRC1_COLOR),
            (17, B::ONE_MINUS_SRC1_COLOR),
            (18, B::SRC1_ALPHA),
            (19, B::ONE_MINUS_SRC1_ALPHA),
            (20, B::CONSTANT_ALPHA),
            (21, B::ONE_MINUS_CONSTANT_ALPHA),
        ];
        for (d3d, want) in expected {
            assert_eq!(blend_factor(d3d), Ok(want), "D3D12_BLEND {d3d}");
            assert_eq!(is_dual_source(want), (16..=19).contains(&d3d));
        }
        for bad in [0u32, 12, 13, 22, 99] {
            assert!(blend_factor(bad).is_err(), "D3D12_BLEND {bad}");
        }
    }

    #[test]
    fn blend_ops_logic_ops_and_write_masks_validate_all_rows() {
        let ops = [
            (1u32, vk::BlendOp::ADD),
            (2, vk::BlendOp::SUBTRACT),
            (3, vk::BlendOp::REVERSE_SUBTRACT),
            (4, vk::BlendOp::MIN),
            (5, vk::BlendOp::MAX),
        ];
        for (d3d, want) in ops {
            assert_eq!(blend_op(d3d), Ok(want));
        }
        assert!(blend_op(0).is_err());
        assert!(blend_op(6).is_err());

        for op in 0..=15u32 {
            assert!(logic_op(op, true).is_ok(), "logic op {op}");
            assert!(logic_op(op, false).is_err(), "logic op {op} without feature");
        }
        assert!(logic_op(16, true).is_err());

        use vk::ColorComponentFlags as C;
        assert_eq!(write_mask(0x0), Ok(C::empty()));
        assert_eq!(write_mask(0x1), Ok(C::R));
        assert_eq!(write_mask(0x2), Ok(C::G));
        assert_eq!(write_mask(0x4), Ok(C::B));
        assert_eq!(write_mask(0x8), Ok(C::A));
        assert_eq!(write_mask(0xf), Ok(C::RGBA));
        assert!(write_mask(0x10).is_err());
    }

    #[test]
    fn attachment_enforces_dual_source_and_logic_op_exclusivity() {
        let dual = TargetBlend {
            blend_enable: true,
            logic_op_enable: false,
            src_blend: 16, // SRC1_COLOR
            dst_blend: 17, // ONE_MINUS_SRC1_COLOR
            blend_op: 1,
            src_blend_alpha: 2,
            dst_blend_alpha: 1,
            blend_op_alpha: 1,
            write_mask: 0x7,
        };
        assert!(attachment(&dual, false).is_err());
        let ok = attachment(&dual, true).unwrap();
        assert_eq!(ok.src_color_blend_factor, vk::BlendFactor::SRC1_COLOR);
        assert_eq!(
            ok.color_write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
        );

        let both = TargetBlend {
            logic_op_enable: true,
            ..dual
        };
        assert!(attachment(&both, true).is_err());
    }
}
