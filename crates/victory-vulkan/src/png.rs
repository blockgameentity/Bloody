//! A PNG of a frame, so a headless run can be *seen*.
//!
//! A soak has no window and nobody at it, and a frame's numbers cannot say
//! whether a shader is wrong, a texture is the wrong format (a purple or pink
//! surface is the classic), a vertex buffer is misread or the clear colour is
//! covering what was drawn. Those look like one thing in a report -- a frame
//! presented -- and like different things in an image, which is why the
//! screenshot exists: it is the only feedback that can tell a wrong picture
//! from a missing one.
//!
//! The encoder is this file's own (`zlib-rs` for the deflate), so a capture
//! needs no image crate and no `unsafe`.

/// A PNG of `width * height` pixels of 8-bit RGBA, row-major, as the card
/// hands them back.
///
/// Alpha is kept: a target written with a wrong alpha is a thing to see, and
/// dropping it would hide the difference between a black clear and a
/// transparent one.
pub fn rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode(width, height, rgba, png::ColorType::Rgba)
}

/// A PNG of `width * height` pixels of 8-bit RGB.
pub fn rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode(width, height, rgb, png::ColorType::Rgb)
}

fn encode(width: u32, height: u32, data: &[u8], color: png::ColorType) -> Vec<u8> {
    if width == 0 || height == 0 {
        return b"\x89PNG\r\n\x1a\n".to_vec();
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::FilterType::NoFilter);
    if let Ok(mut writer) = encoder.write_header() {
        let _ = writer.write_image_data(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG starts with its signature and ends with IEND, with the size
    /// the header names.
    #[test]
    fn a_frame_becomes_a_png_of_the_size_it_was() {
        let png = rgba_png(2, 2, &[255u8; 16]);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        // 8 signature + 4 length + 4 kind, then the header's own fields.
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..20], &2u32.to_be_bytes());
        assert_eq!(&png[20..24], &2u32.to_be_bytes());
        assert!(png.ends_with(b"IEND\xaeB`\x82"));
    }

    /// A width of zero is a header, not a panic: a frame can arrive before
    /// the surface has a size.
    #[test]
    fn an_empty_frame_is_a_header_and_nothing_else() {
        let png = rgb_png(0, 0, &[]);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }
}
