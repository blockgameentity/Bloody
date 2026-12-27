//! Which input element each vertex shader attribute reads, where position in the list does not say it.
//!
//! D3D12 joins the two by semantic name; a native program keeps only registers and component masks. Counting
//! position by position is wrong for a shader that declares its attributes in another order than the vertex holds
//! them (`VS_Bink`: position, uv, colour), or leaves one out (`VS_WithViewProjection`: position, uv). What is left to
//! join them by is the number of components.
//!
//! A pipeline that states no elements at all (built from the title's archive) is drawn with the title's own
//! immediate-mode vertices when the stride is 24 or 36 bytes: [`IMMEDIATE`], as other pipelines of the title state them.

/// `(dxgi format, offset, slot)`.
type Element = (u32, u32, u32);

/// By stride: position, (normal,) `R8G8B8A8_UNORM` colour, uv.
const IMMEDIATE: [(u32, &[Element]); 2] = [
    (24, &[(6, 0, 0), (28, 12, 0), (16, 16, 0)]),
    (36, &[(6, 0, 0), (6, 12, 0), (28, 24, 0), (16, 28, 0)]),
];

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VERTEX_FIT").is_none_or(|v| v != "0"))
}

/// The element of each attribute (`(location, components)`), in the attributes' order; `None` = no join is
/// certain or position in the list is right already: the caller keeps its own rule.
pub(super) fn fit(attributes: &[(u32, u8)], stride: u32, elements: &[Element]) -> Option<Vec<Element>> {
    if !enabled() {
        return None;
    }
    if elements.is_empty() {
        // Position first and whole: a screen quad that reads xy alone is right at offset 0 anyway.
        if attributes.first()?.1 != 3 {
            return None;
        }
        let (_, layout) = IMMEDIATE.iter().find(|(s, _)| *s == stride)?;
        // The packing rule finds this one itself; at 36 bytes it takes the normal for a float colour.
        if stride == 24 && in_place(attributes, layout) {
            return None;
        }
        return join(attributes, layout);
    }
    if in_place(attributes, elements) {
        return None;
    }
    join(attributes, elements)
}

/// Whether each element has as many components as the attribute at its position.
fn in_place(attributes: &[(u32, u8)], elements: &[Element]) -> bool {
    elements.len() == attributes.len() && elements.iter().zip(attributes).all(|(e, a)| components(e.0) == Some(a.1))
}

/// The first unused element with each attribute's number of components; `None` unless every attribute has one.
fn join(attributes: &[(u32, u8)], elements: &[Element]) -> Option<Vec<Element>> {
    let mut used = [false; 64];
    if elements.len() > used.len() {
        return None;
    }
    attributes
        .iter()
        .map(|&(_, wanted)| {
            let at = (0..elements.len())
                .find(|&i| !used[i] && elements[i].2 == 0 && components(elements[i].0) == Some(wanted))?;
            used[at] = true;
            Some(elements[at])
        })
        .collect()
}

/// Components of a float-class DXGI vertex format. Integer ones are left out: the pipeline key names integer inputs
/// by their position in the title's list (`vertex_layout::integer_inputs`), which a join would move.
fn components(dxgi: u32) -> Option<u8> {
    Some(match dxgi {
        // R32G32B32A32, R16G16B16A16 (float, unorm, snorm), R10G10B10A2, R8G8B8A8 (unorm, srgb, snorm), B8G8R8A8.
        2 | 10 | 11 | 13 | 24 | 28 | 29 | 31 | 87 | 91 => 4,
        // R32G32B32, R11G11B10.
        6 | 26 => 3,
        // R32G32, R16G16, R8G8.
        16 | 34 | 35 | 37 | 49 | 51 => 2,
        // R32, R16, R8.
        41 | 54 | 56 | 58 | 61 | 63 => 1,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::vertex_layout::described;
    use std::sync::Arc;

    const F3: i32 = 106;
    const F2: i32 = 103;
    const RGBA8: i32 = 37;

    /// `(location, format, offset)` of each attribute.
    fn layout(attributes: &[(u32, u8)], stride: u32, elements: &[(u32, u32, u32)]) -> Vec<(u32, i32, u32)> {
        let elements: Arc<[(u32, u32, u32)]> = elements.into();
        described(attributes, stride, &elements).iter().map(|a| (a.0, a.2, a.3)).collect()
    }

    /// `VS_Bink` 3dd54c557d5b49aa. Its colour was read at 20, from v: 1.0f is the bytes 00 00 80 3f, so the movie
    /// was multiplied by (0, 0, 0.5, 0.25), and its uv at 12 was (colour, u).
    #[test]
    fn a_movie_quad_reads_its_colour_and_uv_where_the_vertex_holds_them() {
        let _serial = crate::test_serial::lock();
        let got = layout(&[(8, 3), (9, 2), (10, 4)], 24, &[]);
        assert_eq!(got, [(8, F3, 0), (9, F2, 16), (10, RGBA8, 12)]);

        // The bottom right corner, read through that layout.
        let mut vertex = Vec::new();
        for f in [1.0f32, -1.0, 0.0] {
            vertex.extend(f.to_le_bytes());
        }
        vertex.extend([255u8; 4]);
        for f in [1.0f32, 1.0] {
            vertex.extend(f.to_le_bytes());
        }
        assert_eq!(vertex[20..24], [0, 0, 0x80, 0x3f], "what the old layout took for a colour");
        assert_eq!(vertex[got[2].2 as usize..][..4], [255; 4]);
        let uv = &vertex[got[1].2 as usize..][..8];
        assert_eq!(uv, [1.0f32.to_le_bytes(), 1.0f32.to_le_bytes()].concat());
    }

    #[test]
    fn a_shader_without_the_colour_skips_it() {
        let _serial = crate::test_serial::lock();
        // ea67de99c82e965b, whose pipeline states the elements; vs_moon 7e0b6fc93692aa27, whose does not.
        let want = [(8, F3, 0), (9, F2, 16)];
        assert_eq!(layout(&[(8, 3), (9, 2)], 24, &[(6, 0, 0), (28, 12, 0), (16, 16, 0)]), want);
        assert_eq!(layout(&[(8, 3), (9, 2)], 24, &[]), want);
    }

    #[test]
    fn a_vertex_with_a_normal_keeps_its_colour_behind_it() {
        let _serial = crate::test_serial::lock();
        // default_vs e889e5f756f244a9 at 36 bytes; w418 logged 0,0,0 | 0,0,-1 | ff000000 | u,v.
        assert_eq!(layout(&[(8, 3), (9, 4), (10, 2)], 36, &[]), [(8, F3, 0), (9, RGBA8, 24), (10, F2, 28)]);
    }

    #[test]
    fn elements_in_another_order_than_the_shaders_are_joined_by_their_components() {
        let _serial = crate::test_serial::lock();
        let elements = [(6, 0, 0), (28, 12, 0), (16, 16, 0)];
        assert_eq!(layout(&[(8, 3), (9, 2), (10, 4)], 24, &elements), [(8, F3, 0), (9, F2, 16), (10, RGBA8, 12)]);
    }

    #[test]
    fn what_was_right_or_is_not_certain_stays() {
        let _serial = crate::test_serial::lock();
        assert_eq!(layout(&[(8, 3), (9, 4), (10, 2)], 24, &[]), [(8, F3, 0), (9, RGBA8, 12), (10, F2, 16)]);
        // One light volume corner: a 16-bit float4 read as xyz.
        assert_eq!(layout(&[(8, 3)], 8, &[(10, 0, 0)]), [(8, 97, 0)]);
        // The corona's 48 bytes are floats throughout.
        let corona = layout(&[(8, 3), (9, 4), (10, 2), (11, 3)], 48, &[]);
        assert_eq!(corona.iter().map(|a| a.2).collect::<Vec<_>>(), [0, 12, 28, 36]);
        // A quad that reads xy only.
        assert_eq!(layout(&[(8, 2)], 24, &[]), [(8, F2, 0)]);
        // An integer element (R8G8B8A8_UINT) is never joined by its count.
        assert_eq!(super::fit(&[(8, 3), (9, 2), (10, 4)], 24, &[(6, 0, 0), (30, 12, 0), (16, 16, 0)]), None);
    }
}
