//! The vertex input a draw is described with: what `vkCmdSetVertexInputEXT`
//! carries, worked out from the vertex shader's attributes, the stride the
//! title stated and the input elements its pipeline named.
//!
//! This used to run inside `vulkan::make`, once per pipeline, because the
//! layout was baked into it. It is a function of three things the list knows
//! and the pipeline no longer does, so it runs where the list states them
//! (`super::dynamic`).

use std::sync::Arc;

/// `(location, components, format bits, byte offset)` of each attribute, in
/// the shader's order. `format bits` is a Vulkan format number, or 0.
pub(crate) type Described = Vec<(u32, u8, i32, u32)>;

/// The attributes of a vertex of `stride` bytes whose shader declares
/// `attributes` (`(location, components)`), with the title's own `elements`
/// (`(dxgi format, offset, slot)`) where they describe the same attributes.
pub(crate) fn described(attributes: &[(u32, u8)], stride: u32, elements: &Arc<[(u32, u32, u32)]>) -> Described {
    // Every declared attribute is a `vec4` (that is what the emitter
    // declares), and a vertex is `stride` bytes. Start from each attribute's
    // actual shader component count (`1..=4`). When the unpacked float count
    // exceeds the vertex buffer stride (24-byte `[pos:3, rgba8:4, uv:2]` or
    // 16-byte `[color:4, factor:4, pos:2]`), pack 4-component attributes into
    // one-dword `R8G8B8A8_UNORM` until they fit. A location whose components
    // are not all present reads the missing ones as zero and one, which
    // Vulkan supplies for an unspecified component.
    let floats = (stride / 4) as usize;
    let mut sizes: Vec<usize> = attributes.iter().map(|&(_, comps)| usize::from(comps).clamp(1, 4)).collect();
    while sizes.iter().sum::<usize>() > floats && floats > 0 {
        if let Some(s) = sizes.iter_mut().find(|s| **s == 4) {
            *s = 1;
        } else if let Some(s) = sizes.iter_mut().max()
            && *s > 1
        {
            *s -= 1;
        } else {
            break;
        }
    }
    let width = |n: usize| match n {
        // A 1-dword attribute in a packed DXGI/Scaleform vertex is `R8G8B8A8_UNORM`
        // (DXGI 28): byte 2 is `.z` (Scaleform batch index), byte 3 is `.w` (AA alpha).
        1 => victory_vulkan::stream::handles::format(37), // R8G8B8A8_UNORM
        2 => victory_vulkan::stream::handles::format(103), // R32G32_SFLOAT
        3 => victory_vulkan::stream::handles::format(106), // R32G32B32_SFLOAT
        _ => victory_vulkan::stream::handles::format(109), // R32G32B32A32_SFLOAT
    };
    // Joined by component count where the list position is wrong or nothing was stated.
    let fitted = super::vertex_fit::fit(attributes, stride, elements);
    let elements: &[(u32, u32, u32)] = fitted.as_deref().unwrap_or(elements);
    let use_pso = elements.len() == attributes.len() && !elements.is_empty();
    // A single 3- or 4-component float attribute packed into an 8-byte vertex
    // (light volume spheres/cones: `VSPointLight`, `VSSpotLight`, `VSCapsuleLight`,
    // `VSQuadLight`) cannot fit as 32-bit floats (`R32G32_SFLOAT` drops `.z`/`.w`);
    // it is `R16G16B16A16_SFLOAT` (VK format 97, 8 bytes).
    if !use_pso && stride == 8 && attributes.len() == 1 && attributes[0].1 >= 3 {
        return vec![(
            attributes[0].0,
            4,
            victory_vulkan::stream::handles::format_bits(
                victory_vulkan::stream::handles::format(97),
            ),
            0,
        )];
    }
    let mut offset = 0u32;
    attributes
        .iter()
        .enumerate()
        .map(|(at, &(location, _))| {
            if use_pso {
                let (dxgi_fmt, describe_offset, _) = elements[at];
                let vk_fmt = victory_vulkan::format::from_console(dxgi_fmt)
                    .map(victory_vulkan::stream::handles::format_bits)
                    .unwrap_or(109);
                (location, 4, vk_fmt, describe_offset)
            } else {
                let n = sizes.get(at).copied().unwrap_or(1).clamp(1, 4);
                let at_offset = offset;
                offset += (n as u32) * 4;
                (location, n as u8, width(n).as_raw(), at_offset)
            }
        })
        .collect()
}

/// Which of a pipeline's input elements are integer-typed, as a bit per
/// element position.
///
/// A vertex shader declares an attribute as float or integer, and Vulkan
/// wants the format a draw supplies to be the same class
/// (`VUID-vkCmdDraw-Input-08734`). With the layout dynamic that is the one
/// thing the layout still says about the *shader*: it belongs in the pipeline
/// key, so a shader module that is retyped for integer attributes is a
/// different pipeline from the float one. (`vulkan::key_with_vertex` hashes
/// it; the module variant itself is made in `vulkan::make`.)
pub(crate) fn integer_inputs(elements: &[(u32, u32, u32)]) -> u32 {
    elements
        .iter()
        .take(32)
        .enumerate()
        .filter(|&(_, &(dxgi, _, _))| victory_vulkan::format::from_console(dxgi).is_some_and(victory_vulkan::format::is_integer))
        .fold(0, |mask, (at, _)| mask | 1 << at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_vertex_shrinks_its_attributes_to_fit_the_stride() {
        let _serial = crate::test_serial::lock();
        // pos:3, rgba8:4, uv:2 in 24 bytes.
        let got = described(&[(0, 3), (1, 4), (2, 2)], 24, &Arc::default());
        let offsets: Vec<u32> = got.iter().map(|a| a.3).collect();
        assert_eq!(offsets, [0, 12, 16]);
        assert_eq!(got.iter().map(|a| a.1).collect::<Vec<_>>(), [3, 1, 2]);
    }

    #[test]
    fn the_titles_elements_win_when_they_match_in_count() {
        let _serial = crate::test_serial::lock();
        let elements: Arc<[(u32, u32, u32)]> = [(6, 0, 0), (16, 12, 0)].into();
        let got = described(&[(0, 4), (1, 4)], 20, &elements);
        assert_eq!(got.iter().map(|a| a.3).collect::<Vec<_>>(), [0, 12]);
    }

    #[test]
    fn eight_byte_3d_vertex_uses_r16g16b16a16_sfloat_without_pso() {
        let _serial = crate::test_serial::lock();
        let got = described(&[(8, 3)], 8, &Arc::default());
        assert_eq!(got, vec![(8, 4, 97, 0)]);
        // 2-component 8-byte vertex still stays R32G32_SFLOAT (103).
        let uv = described(&[(8, 2)], 8, &Arc::default());
        assert_eq!(uv, vec![(8, 2, 103, 0)]);
    }

    #[test]
    fn integer_elements_set_their_bit() {
        let _serial = crate::test_serial::lock();
        // DXGI 6 is R32G32B32_FLOAT, 30 R8G8B8A8_UINT, 31 R8G8B8A8_SNORM, 42 R32_UINT.
        assert_eq!(integer_inputs(&[(6, 0, 0), (30, 12, 0), (31, 16, 0), (42, 20, 0)]), 0b1010);
        assert_eq!(integer_inputs(&[]), 0);
    }
}
