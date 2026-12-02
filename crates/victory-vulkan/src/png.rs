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
    let row = width as usize * 4;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgba.chunks_exact(row.max(1)) {
        // Filter 0 (none): the deflate below does the work, and a filter
        // chosen here would be a guess about the content.
        raw.push(0);
        raw.extend_from_slice(line);
    }
    encode(width, height, &raw, 6)
}

/// A PNG of `width * height` pixels of 8-bit RGB.
pub fn rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row = width as usize * 3;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgb.chunks_exact(row.max(1)) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    encode(width, height, &raw, 2)
}

/// `colour_type` is 2 for RGB and 6 for RGBA: both are 8 bits a channel.
fn encode(w: u32, h: u32, raw: &[u8], colour_type: u8) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, colour_type, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(1));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
            }
            *slot = c;
        }
        t
    });
    let mut crc = !0u32;
    for &b in bytes {
        crc = table[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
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
