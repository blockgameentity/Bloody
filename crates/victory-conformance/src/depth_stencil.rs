//! D3D12 and console depth/stencil state in Vulkan's numbers (`PLAN.md` §24 R6).
//!
//! Pure tables translating `D3D12_COMPARISON_FUNC` (`1..=8`, `0` unstated),
//! `D3D12_STENCIL_OP` (`1..=8`, `0` unstated), `D3D12_DEPTH_WRITE_MASK`, and
//! GFX10 `DB_DEPTH_CONTROL` / `DB_STENCIL_CONTROL` hardware fields to Vulkan.

use ash::vk;

/// Translates a `D3D12_COMPARISON_FUNC` (`1..=8`, or `0` unstated -> `LEQUAL`)
/// to `vk::CompareOp`.
pub fn compare_op(d3d12: u32) -> Result<vk::CompareOp, String> {
    crate::sampler::compare(d3d12)
}

/// Translates a 3-bit hardware `DB_DEPTH_CONTROL` comparison code (`0..=7`)
/// to `vk::CompareOp`.
pub fn console_compare_op(hw: u32) -> Result<vk::CompareOp, String> {
    use vk::CompareOp as C;
    Ok(match hw {
        0 => C::NEVER,
        1 => C::LESS,
        2 => C::EQUAL,
        3 => C::LESS_OR_EQUAL,
        4 => C::GREATER,
        5 => C::NOT_EQUAL,
        6 => C::GREATER_OR_EQUAL,
        7 => C::ALWAYS,
        other => return Err(format!("{other} is not a 3-bit hardware comparison op")),
    })
}

/// Translates a `D3D12_STENCIL_OP` (`1..=8`, `0` unstated -> `KEEP`) to
/// `vk::StencilOp`.
pub fn stencil_op(d3d12: u32) -> Result<vk::StencilOp, String> {
    use vk::StencilOp as S;
    Ok(match d3d12 {
        0 | 1 => S::KEEP,
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        other => return Err(format!("{other} is not a D3D12_STENCIL_OP (1..=8)")),
    })
}

/// Translates a GFX10 `DB_STENCIL_CONTROL` hardware stencil op (`0..=9`) to
/// `vk::StencilOp`.
pub fn console_stencil_op(hw: u32) -> Result<vk::StencilOp, String> {
    use vk::StencilOp as S;
    Ok(match hw {
        0 => S::KEEP,
        1 => S::ZERO,
        // 2 = REPLACE_TEST, 3 = REPLACE_OP, 4 = ONES (all map to REPLACE with ref).
        2..=4 => S::REPLACE,
        5 => S::INCREMENT_AND_CLAMP,
        6 => S::DECREMENT_AND_CLAMP,
        7 => S::INVERT,
        8 => S::INCREMENT_AND_WRAP,
        9 => S::DECREMENT_AND_WRAP,
        other => return Err(format!("{other} is not a hardware DB_STENCIL_CONTROL op")),
    })
}

/// Translates a `D3D12_DEPTH_WRITE_MASK` (`0` ZERO -> `false`, `1` ALL -> `true`).
pub fn depth_write_mask(d3d12: u32) -> Result<bool, String> {
    match d3d12 {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(format!("{other} is not a D3D12_DEPTH_WRITE_MASK (0 or 1)")),
    }
}

/// One stencil face (`D3D12_DEPTH_STENCILOP_DESC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilFace {
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub pass_op: u32,
    pub func: u32,
}

impl StencilFace {
    pub fn to_vk(self, compare_mask: u8, write_mask: u8) -> Result<vk::StencilOpState, String> {
        Ok(vk::StencilOpState {
            fail_op: stencil_op(self.fail_op)?,
            pass_op: stencil_op(self.pass_op)?,
            depth_fail_op: stencil_op(self.depth_fail_op)?,
            compare_op: compare_op(self.func)?,
            compare_mask: u32::from(compare_mask),
            write_mask: u32::from(write_mask),
            reference: 0,
        })
    }
}

/// Full `D3D12_DEPTH_STENCIL_DESC1` parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthStencilDesc {
    pub depth_enable: bool,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front: StencilFace,
    pub back: StencilFace,
    pub depth_bounds_test_enable: bool,
}

/// Converts a [`DepthStencilDesc`] to Vulkan's `PipelineDepthStencilStateCreateInfo`.
pub fn depth_stencil_state(
    desc: &DepthStencilDesc,
    depth_bounds_supported: bool,
) -> Result<vk::PipelineDepthStencilStateCreateInfo<'static>, String> {
    if desc.depth_bounds_test_enable && !depth_bounds_supported {
        return Err("depthBoundsTest requires Vulkan depthBounds feature".to_owned());
    }
    let write = depth_write_mask(desc.depth_write_mask)?;
    let depth_cmp = compare_op(desc.depth_func)?;
    let front = desc
        .front
        .to_vk(desc.stencil_read_mask, desc.stencil_write_mask)?;
    let back = desc
        .back
        .to_vk(desc.stencil_read_mask, desc.stencil_write_mask)?;
    Ok(vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth_enable)
        // D3D12/Vulkan ignore depth writes when depth testing is off.
        .depth_write_enable(desc.depth_enable && write)
        .depth_compare_op(depth_cmp)
        .depth_bounds_test_enable(desc.depth_bounds_test_enable)
        .stencil_test_enable(desc.stencil_enable)
        .front(front)
        .back(back)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_ops_match_between_d3d12_and_hardware_numberings() {
        for hw in 0..=7u32 {
            assert_eq!(
                console_compare_op(hw),
                compare_op(hw + 1),
                "hardware {hw} vs D3D12 {}",
                hw + 1
            );
        }
        assert_eq!(compare_op(0), Ok(vk::CompareOp::LESS_OR_EQUAL));
        assert!(console_compare_op(8).is_err());
        assert!(compare_op(9).is_err());
    }

    #[test]
    fn stencil_ops_cover_every_d3d12_and_hardware_row() {
        use vk::StencilOp as S;
        let rows = [
            (1u32, 0u32, S::KEEP),
            (2, 1, S::ZERO),
            (3, 2, S::REPLACE),
            (4, 5, S::INCREMENT_AND_CLAMP),
            (5, 6, S::DECREMENT_AND_CLAMP),
            (6, 7, S::INVERT),
            (7, 8, S::INCREMENT_AND_WRAP),
            (8, 9, S::DECREMENT_AND_WRAP),
        ];
        for (d3d, hw, want) in rows {
            assert_eq!(stencil_op(d3d), Ok(want), "D3D12 stencil op {d3d}");
            assert_eq!(console_stencil_op(hw), Ok(want), "hardware stencil op {hw}");
        }
        assert_eq!(stencil_op(0), Ok(S::KEEP));
        assert_eq!(console_stencil_op(3), Ok(S::REPLACE));
        assert_eq!(console_stencil_op(4), Ok(S::REPLACE));
        assert!(stencil_op(9).is_err());
        assert!(console_stencil_op(10).is_err());
    }

    #[test]
    fn depth_stencil_state_respects_depth_enable_and_bounds_feature() {
        let mask_face = StencilFace {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 7, // INCR_WRAP
            func: 3,    // EQUAL
        };
        let desc = DepthStencilDesc {
            depth_enable: false,
            depth_write_mask: 1,
            depth_func: 4,
            stencil_enable: true,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: mask_face,
            back: mask_face,
            depth_bounds_test_enable: true,
        };
        assert!(depth_stencil_state(&desc, false).is_err());
        let state = depth_stencil_state(&desc, true).unwrap();
        assert_eq!(state.depth_test_enable, 0);
        assert_eq!(state.depth_write_enable, 0, "no depth write when test disabled");
        assert_eq!(state.stencil_test_enable, 1);
        assert_eq!(state.front.compare_op, vk::CompareOp::EQUAL);
        assert_eq!(state.front.pass_op, vk::StencilOp::INCREMENT_AND_WRAP);
        assert!(depth_write_mask(2).is_err());
    }
}
