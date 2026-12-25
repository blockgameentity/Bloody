//! `PA_SU_SC_MODE_CNTL` (GFX10 `0x28814`): which faces the title culls and which winding is the front.
//!
//! Until 2026-12-25 every pipeline was made with `cullMode = NONE`: the back half of every closed model was
//! rasterized and shaded in every pass that culls on the console.
//!
//! Bits: 0 cull front, 1 cull back, 2 `FACE` (0 = counter-clockwise is the front, 1 = clockwise), 3..4 polygon mode
//! (0 = off), 5..7 / 8..10 the front and back fill types (2 = triangles), 11..13 polygon offset enables, 21
//! `MULTI_PRIM_IB_ENA`. The title's two values in 1,588 vertex-stage state blocks (w259): `0x201a40` and `0x201a42`.
//!
//! Winding is judged on the picture as displayed, on the console and in Vulkan alike. The negative viewport height
//! makes our picture upright, so the same winding is the front on both sides (vkd3d-proton and radv agree).

use ash::vk;

use crate::dynamic::DynamicState;

/// Whether `word` can be this register with filled triangles: the bits the title never varies are as they must be.
pub fn plausible(word: u32) -> bool {
    word & 0x7e0 == 0x240 && word & 0x18 == 0 && word >> 22 == 0
}

/// The register a `D3D12_RASTERIZER_DESC`'s `CullMode` (1 none, 2 front, 3 back) and `FrontCounterClockwise` mean.
pub fn from_d3d12(cull: u32, front_counter_clockwise: bool) -> u32 {
    let faces = match cull {
        2 => 1,
        3 => 2,
        _ => 0,
    };
    0x240 | faces | u32::from(!front_counter_clockwise) << 2
}

/// The two calls `word` means; `None` = nothing described it: both faces, the clockwise front.
pub fn states(word: Option<u32>) -> [DynamicState; 2] {
    let Some(word) = word else {
        return [DynamicState::CullMode(vk::CullModeFlags::NONE), DynamicState::FrontFace(vk::FrontFace::CLOCKWISE)];
    };
    let mut cull = vk::CullModeFlags::NONE;
    if word & 1 != 0 {
        cull |= vk::CullModeFlags::FRONT;
    }
    if word & 2 != 0 {
        cull |= vk::CullModeFlags::BACK;
    }
    let front = if word & 4 != 0 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE };
    [DynamicState::CullMode(cull), DynamicState::FrontFace(front)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_titles_two_values_decode() {
        for word in [0x20_1a40, 0x20_1a42] {
            assert!(plausible(word));
        }
        assert_eq!(
            states(Some(0x20_1a40)),
            [DynamicState::CullMode(vk::CullModeFlags::NONE), DynamicState::FrontFace(vk::FrontFace::COUNTER_CLOCKWISE)]
        );
        assert_eq!(
            states(Some(0x20_1a42)),
            [DynamicState::CullMode(vk::CullModeFlags::BACK), DynamicState::FrontFace(vk::FrontFace::COUNTER_CLOCKWISE)]
        );
    }

    #[test]
    fn neighbouring_register_words_of_the_block_are_not_plausible() {
        for word in [0, 1, 0x00cc_0010, 0x0070_07e7, 0x0100_ff00, 0x8000_0000, 0xe501_0504, 0x0008_0000, 0x0140_0303, 0xffff_ffff] {
            assert!(!plausible(word), "{word:#x}");
        }
    }

    #[test]
    fn a_d3d12_description_keeps_its_faces_and_its_front() {
        for (cull, flags) in [(1, vk::CullModeFlags::NONE), (2, vk::CullModeFlags::FRONT), (3, vk::CullModeFlags::BACK)] {
            for (ccw, front) in [(false, vk::FrontFace::CLOCKWISE), (true, vk::FrontFace::COUNTER_CLOCKWISE)] {
                let word = from_d3d12(cull, ccw);
                assert!(plausible(word));
                assert_eq!(states(Some(word)), [DynamicState::CullMode(flags), DynamicState::FrontFace(front)]);
            }
        }
    }

    /// The front winding on the displayed picture is the same with the viewport the recorder sets as in D3D12.
    #[test]
    fn a_flipped_viewport_keeps_the_displayed_winding() {
        // Clip space, y up: clockwise as displayed by D3D12 (top left, top right, bottom left).
        let clip = [(-0.5f32, 0.5f32), (0.5, 0.5), (-0.5, -0.5)];
        let (width, height) = (100.0f32, 100.0f32);
        // Vulkan: y_f = y0 + (h / 2) * (y_d + 1) with y0 = height and h = -height.
        let fb = clip.map(|(x, y)| (width / 2.0 * (x + 1.0), height - height / 2.0 * (y + 1.0)));
        // The specification's signed area; positive is counter-clockwise.
        let area: f32 = -0.5 * (0..3).map(|i| {
            let (a, b) = (fb[i], fb[(i + 1) % 3]);
            a.0 * b.1 - b.0 * a.1
        }).sum::<f32>();
        assert!(area < 0.0, "clockwise in D3D12 is clockwise here");
    }
}
