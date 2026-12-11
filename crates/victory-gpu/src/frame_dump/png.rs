//! A pass's picture as a PNG, written from bytes: the writer half of a
//! per-pass dump, and it needs no device.
//!
//! [`super::plan`] decides which files a dump holds and [`super::convert`]
//! turns a target's values into eight bits; this module turns those bytes into
//! a file a viewer opens. The encoder is the smallest that does: one `IHDR`,
//! one `IDAT`, one `IEND`, filter 0 on every row. `zlib-rs` is already a
//! dependency (the shader archive and `save_share` use it) so the deflate is not
//! new code, and `flate2`/`png` would be two more crates for one function; the
//! CRC-32 below is eight lines.
//!
//! Filter 0 is chosen rather than measured: a pass target is read back once, and
//! a dump's rows are a clear plus what the pass drew, which deflate already
//! collapses. A per-row Paeth loop would be another thing to test for a number
//! nothing here uses.
//!
//! [`decode`] is here for the tests: a 4097-pixel row is handed back to the code
//! that wrote it, which checks the header, every chunk's CRC, the zlib stream and
//! the rows in one step instead of against a viewer. An encode is
//! deterministic — the same pixels give the same bytes — so a dump of the same
//! frame in two runs diffs to nothing.

use std::fmt;

/// Every PNG starts with these eight bytes; the line breaks are why a text
/// transfer cannot corrupt one silently.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// Eight bits a channel, four channels a texel: what a readback decodes to.
const COLOR_RGBA: u8 = 6;

/// The only filter this writer emits: every row is its own bytes.
const FILTER_NONE: u8 = 0;

/// The largest side a PNG's header can name: its fields are unsigned 31-bit.
const MAX_DIMENSION: u32 = 0x7fff_ffff;

/// Why pixels did not become a file, or a file did not become pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A width or height of zero. A PNG of nothing is not a file a reader
    /// accepts, so it is refused instead of written.
    Empty,
    /// A side past what the header's 31-bit fields can name.
    TooLarge,
    /// The bytes are not `width * height * 4` of them.
    NotPixels,
    /// Deflate refused the rows.
    Deflate,
    /// A chunk's CRC-32 is not the one over its bytes.
    Crc,
    /// Not a PNG this writer made: a bad signature, header, chunk or filter.
    NotPng,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "an image with no pixels",
            Self::TooLarge => "an image larger than a PNG's header can name",
            Self::NotPixels => "the bytes are not four per pixel",
            Self::Deflate => "deflate refused the rows",
            Self::Crc => "a chunk's CRC-32 does not match it",
            Self::NotPng => "not a PNG this writes",
        })
    }
}

impl std::error::Error for Error {}

/// A PNG read back: its size and its 8-bit RGBA texels, row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// The bytes of an 8-bit RGBA PNG of `width` x `height` texels in `rgba`.
///
/// A zero side is [`Error::Empty`], not a file: a header naming a size with no
/// rows behind it is a corrupt file, and a dump that wrote one would be a
/// reader's crash instead of a missing picture.
pub fn rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Empty);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::TooLarge);
    }
    let Some(row) = (width as usize).checked_mul(4) else {
        return Err(Error::TooLarge);
    };
    let Some(texels) = row.checked_mul(height as usize) else {
        return Err(Error::TooLarge);
    };
    if rgba.len() != texels {
        return Err(Error::NotPixels);
    }
    let mut raw = Vec::with_capacity(texels + height as usize);
    for line in rgba.chunks_exact(row) {
        raw.push(FILTER_NONE);
        raw.extend_from_slice(line);
    }
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    // Eight bits a channel, RGBA, deflate, adaptive filtering, no interlace.
    header.extend_from_slice(&[8, COLOR_RGBA, 0, 0, 0]);
    let mut out = SIGNATURE.to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib(&raw)?);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// The image a PNG holds, refusing anything this writer would not have made.
pub fn decode(png: &[u8]) -> Result<Image, Error> {
    if !png.starts_with(&SIGNATURE) {
        return Err(Error::NotPng);
    }
    let mut at = SIGNATURE.len();
    let mut size: Option<(u32, u32)> = None;
    let mut idat = Vec::new();
    while let Some(chunk) = png.get(at..) {
        if chunk.len() < 12 {
            return Err(Error::NotPng);
        }
        let length = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let rest = &chunk[4..];
        if rest.len() < length + 8 {
            return Err(Error::NotPng);
        }
        let (kind, data) = rest.split_at(4);
        let (data, crc) = data.split_at(length);
        if crc32(&rest[..4 + length]) != u32::from_be_bytes([crc[0], crc[1], crc[2], crc[3]]) {
            return Err(Error::Crc);
        }
        match kind {
            b"IHDR" => {
                if data.len() != 13 || data[8] != 8 || data[9] != COLOR_RGBA || data[12] != 0 {
                    return Err(Error::NotPng);
                }
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                if width == 0 || height == 0 {
                    return Err(Error::Empty);
                }
                size = Some((width, height));
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + length;
    }
    let (width, height) = size.ok_or(Error::NotPng)?;
    let row = width as usize * 4;
    let Some(expected) = (row + 1).checked_mul(height as usize) else {
        return Err(Error::TooLarge);
    };
    let mut raw = vec![0u8; expected];
    let (got, rc) = zlib_rs::decompress_slice(
        &mut raw,
        &idat,
        zlib_rs::InflateConfig { window_bits: 15 },
    );
    if rc != zlib_rs::ReturnCode::Ok || got.len() != expected {
        return Err(Error::NotPng);
    }
    let mut rgba = Vec::with_capacity(row * height as usize);
    for line in raw.chunks_exact(row + 1) {
        if line[0] != FILTER_NONE {
            return Err(Error::NotPng);
        }
        rgba.extend_from_slice(&line[1..]);
    }
    Ok(Image {
        width,
        height,
        rgba,
    })
}

/// `raw` as a zlib stream: the header, the deflate and the Adler-32 PNG's
/// `IDAT` is.
fn zlib(raw: &[u8]) -> Result<Vec<u8>, Error> {
    let mut packed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    // Level 6 and a 32 KiB window: the zlib wrapper a PNG chunk needs, and the
    // same input always gives the same bytes.
    let config = zlib_rs::DeflateConfig {
        window_bits: 15,
        ..zlib_rs::DeflateConfig::new(6)
    };
    let (bytes, code) = zlib_rs::compress_slice(&mut packed, raw, config);
    if code == zlib_rs::ReturnCode::Ok {
        Ok(bytes.to_vec())
    } else {
        Err(Error::Deflate)
    }
}

/// One chunk: its length, its kind, its data and the CRC over the latter two.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

/// PNG's CRC-32: the reflected `0xedb88320` polynomial, the check value of
/// `123456789` being `0xcbf43926`.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gradient wide, tall and every alpha level: the picture a pass is.
    fn gradient(width: u32, height: u32) -> Vec<u8> {
        let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                rgba.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255]);
            }
        }
        rgba
    }

    #[test]
    fn a_pixel_comes_back_as_the_pixel_it_was() {
        let _serial = crate::test_serial::lock();
        let png = rgba_png(1, 1, &[1, 2, 3, 4]).expect("a 1x1 image");
        // The bits a reader checks first, written out: the signature, then a
        // 13-byte IHDR of one texel, eight-bit RGBA.
        assert_eq!(&png[..8], &SIGNATURE);
        assert_eq!(&png[8..16], &[0u8, 0, 0, 13, b'I', b'H', b'D', b'R']);
        assert_eq!(&png[16..29], &[0u8, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
        // And the empty chunk at the end, whose CRC-32 is a constant of the
        // format, so it pins the CRC as much as it pins the tail.
        assert!(png.ends_with(b"IEND\xaeB`\x82"));
        let image = decode(&png).expect("its own file");
        assert_eq!((image.width, image.height), (1, 1));
        assert_eq!(image.rgba, [1, 2, 3, 4]);
    }

    #[test]
    fn the_crc_is_the_png_check_value() {
        let _serial = crate::test_serial::lock();
        // The standard check value of the reflected polynomial.
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        // One flipped byte in an IDAT is caught, not decoded.
        let mut png = rgba_png(2, 2, &gradient(2, 2)).expect("a 2x2 image");
        let at = png.len() / 2;
        png[at] ^= 1;
        assert!(matches!(decode(&png), Err(Error::Crc | Error::NotPng)));
    }

    #[test]
    fn an_image_with_no_pixels_is_refused() {
        let _serial = crate::test_serial::lock();
        // Not a header-only file: either side zero is the same wrong answer to
        // a reader.
        assert_eq!(rgba_png(0, 0, &[]), Err(Error::Empty));
        assert_eq!(rgba_png(0, 4, &[]), Err(Error::Empty));
        assert_eq!(rgba_png(4, 0, &[]), Err(Error::Empty));
        // And bytes that are not four a pixel are refused too, rather than
        // written short.
        assert_eq!(rgba_png(2, 2, &[0; 15]), Err(Error::NotPixels));
        assert_eq!(rgba_png(2, 2, &[0; 17]), Err(Error::NotPixels));
    }

    #[test]
    fn a_row_wider_than_the_inflate_stride_round_trips() {
        let _serial = crate::test_serial::lock();
        // 4097 crosses the 4096 stride a frame is read back in, and three rows
        // are enough to show the row boundary is the filter byte's.
        let pixels = gradient(4097, 3);
        let png = rgba_png(4097, 3, &pixels).expect("a wide image");
        let image = decode(&png).expect("its own file");
        assert_eq!((image.width, image.height), (4097, 3));
        assert_eq!(image.rgba, pixels);
    }

    #[test]
    fn the_same_pixels_give_the_same_file() {
        let _serial = crate::test_serial::lock();
        // A dump diffs: two encodes of one frame are one file.
        let pixels = gradient(512, 128);
        let once = rgba_png(512, 128, &pixels).expect("a gradient");
        let twice = rgba_png(512, 128, &pixels).expect("a gradient");
        assert_eq!(once, twice);
        assert_eq!(decode(&once).expect("its own file").rgba, pixels);
        // A one-texel difference is a different file, so the equality above is
        // not the encoder ignoring its input.
        let mut changed = pixels.clone();
        changed[100] = changed[100].wrapping_add(1);
        assert_ne!(once, rgba_png(512, 128, &changed).expect("a gradient"));
    }
}
