//! DXGI block-compressed (BC1–BC7) texture decoding and DDS inspection.
//!
//! Powers compressed GPU texture readback (`VICTORY_DUMP_READS`) and
//! controller-to-keyboard texture remapping (`victory-remap`) without
//! hand-rolled block decoders.
//!
//! What the CPU decoder in this module handles, per PLAN §24 R6:
//!
//! | format | decode | note |
//! |---|---|---|
//! | BC1 UNORM/SRGB | yes | both palettes: four colours, and three plus punch-through alpha |
//! | BC2, BC3 | yes | 4-bit and 8-bit alpha blocks |
//! | BC4, BC5 UNORM/SRGB | yes | both 8-value modes, single and two channel |
//! | BC4, BC5 SNORM | yes | signed endpoints, `v / 127` clamped to ±1 |
//! | BC6H UF16/SF16 | **refused** | [`bc6h`] names the mode table it lacks |
//! | BC7 | mode 6 only | other modes are refused by number, never zero-filled |
//!
//! A refusal is always a `String`: an unsupported DXGI format, a short block
//! or a BC7 mode this crate does not decode. Nothing is silently zero.
//!
//! The `_SRGB` DXGI numbers decode to the same *bytes*: sRGB is a property of
//! the view's transfer function, not of the block, so a caller that needs
//! linear values applies [`crate::pixel::srgb8_decode`] afterwards.

mod bc1;
mod bc4;
mod bc6h;
mod bc7;

use num_enum::TryFromPrimitive;

/// A block's 16 texels as RGBA floats in 0..=1 (SNORM channels in -1..=1).
pub type Texels = [[f32; 4]; 16];

/// DXGI block-compressed formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, TryFromPrimitive)]
#[repr(u32)]
pub enum BcFormat {
    Bc1Unorm = 71,
    Bc1UnormSrgb = 72,
    Bc2Unorm = 74,
    Bc2UnormSrgb = 75,
    Bc3Unorm = 77,
    Bc3UnormSrgb = 78,
    Bc4Unorm = 80,
    Bc4Snorm = 81,
    Bc5Unorm = 83,
    Bc5Snorm = 84,
    Bc6hUf16 = 95,
    Bc6hSf16 = 96,
    Bc7Unorm = 98,
    Bc7UnormSrgb = 99,
}

impl BcFormat {
    /// How many bytes one 4x4 block of this format is.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Bc1Unorm | Self::Bc1UnormSrgb | Self::Bc4Unorm | Self::Bc4Snorm => 8,
            _ => 16,
        }
    }

    /// Whether the `_SNORM` and `_SF16` numbers read their endpoints signed.
    pub fn is_signed(self) -> bool {
        matches!(self, Self::Bc4Snorm | Self::Bc5Snorm | Self::Bc6hSf16)
    }

    /// The format's name as the D3D documentation writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bc1Unorm => "BC1_UNORM",
            Self::Bc1UnormSrgb => "BC1_UNORM_SRGB",
            Self::Bc2Unorm => "BC2_UNORM",
            Self::Bc2UnormSrgb => "BC2_UNORM_SRGB",
            Self::Bc3Unorm => "BC3_UNORM",
            Self::Bc3UnormSrgb => "BC3_UNORM_SRGB",
            Self::Bc4Unorm => "BC4_UNORM",
            Self::Bc4Snorm => "BC4_SNORM",
            Self::Bc5Unorm => "BC5_UNORM",
            Self::Bc5Snorm => "BC5_SNORM",
            Self::Bc6hUf16 => "BC6H_UF16",
            Self::Bc6hSf16 => "BC6H_SF16",
            Self::Bc7Unorm => "BC7_UNORM",
            Self::Bc7UnormSrgb => "BC7_UNORM_SRGB",
        }
    }
}

/// Decodes one block of `dxgi_format` (8 or 16 bytes) into 16 RGBA texels.
pub fn decode_block(dxgi_format: u32, block: &[u8]) -> Result<Texels, String> {
    let fmt = BcFormat::try_from(dxgi_format)
        .map_err(|_| format!("DXGI format {dxgi_format} is not a BC1-BC7 format"))?;
    let need = fmt.block_bytes();
    if block.len() < need {
        return Err(format!(
            "a {} block is {need} bytes, {} were given",
            fmt.name(),
            block.len()
        ));
    }
    let mut texels: Texels = [[0.0; 4]; 16];
    match fmt {
        BcFormat::Bc1Unorm | BcFormat::Bc1UnormSrgb => bc1::bc1(&block[..8], &mut texels),
        BcFormat::Bc2Unorm | BcFormat::Bc2UnormSrgb => bc1::bc2(&block[..16], &mut texels),
        BcFormat::Bc3Unorm | BcFormat::Bc3UnormSrgb => bc1::bc3(&block[..16], &mut texels),
        BcFormat::Bc4Unorm => bc4::single(&block[..8], &mut texels, false),
        BcFormat::Bc4Snorm => bc4::single(&block[..8], &mut texels, true),
        BcFormat::Bc5Unorm => bc4::two(&block[..16], &mut texels, false),
        BcFormat::Bc5Snorm => bc4::two(&block[..16], &mut texels, true),
        BcFormat::Bc6hUf16 | BcFormat::Bc6hSf16 => bc6h::block(fmt, &block[..16], &mut texels)?,
        BcFormat::Bc7Unorm | BcFormat::Bc7UnormSrgb => {
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&block[..16]);
            bc7::block(&bytes, &mut texels)?;
        }
    }
    Ok(texels)
}

/// Decodes BC1–BC7 compressed texture bytes for `dxgi_format` into 8-bit RGBA.
pub fn decode_to_rgba(
    dxgi_format: u32,
    width: usize,
    height: usize,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let fmt = BcFormat::try_from(dxgi_format)
        .map_err(|_| format!("DXGI format {dxgi_format} is not a BC1-BC7 format"))?;
    let need = fmt.block_bytes();
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let short = format!(
        "a {} x {} {} needs {} bytes, {} were given",
        width,
        height,
        fmt.name(),
        blocks_x * blocks_y * need,
        data.len()
    );
    let mut out = vec![0u8; width * height * 4];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let at = (by * blocks_x + bx) * need;
            let block = data.get(at..at + need).ok_or_else(|| short.clone())?;
            let texels = decode_block(dxgi_format, block)?;
            for ty in 0..4 {
                let y = by * 4 + ty;
                if y >= height {
                    break;
                }
                for tx in 0..4 {
                    let x = bx * 4 + tx;
                    if x >= width {
                        break;
                    }
                    let texel = texels[ty * 4 + tx];
                    let dst = (y * width + x) * 4;
                    for (ch, value) in texel.iter().enumerate() {
                        out[dst + ch] = to_unorm8(*value);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// A 0..=1 channel as the byte a `R8G8B8A8_UNORM` write would store.
pub(crate) fn to_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One 8-bit channel as the 0..=1 a UNORM format names.
pub(super) fn unorm(byte: u8) -> f32 {
    f32::from(byte) / 255.0
}

/// One 8-bit two's-complement channel as the -1..=1 a SNORM format names;
/// `-128` and `-127` both read as -1.0, which is what the format's clamp says.
pub(super) fn snorm(byte: u8) -> f32 {
    (f32::from(byte as i8) / 127.0).clamp(-1.0, 1.0)
}

/// Summary metadata parsed from a DDS container via `ddsfile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdsInfo {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub dxgi_format: Option<u32>,
}

/// Parses a DDS file header from `bytes`.
pub fn parse_dds(bytes: &[u8]) -> Result<DdsInfo, String> {
    let dds = ddsfile::Dds::read(std::io::Cursor::new(bytes))
        .map_err(|e| format!("DDS parse failed: {e}"))?;
    Ok(DdsInfo {
        width: dds.get_width(),
        height: dds.get_height(),
        mip_levels: dds.get_num_mipmap_levels(),
        dxgi_format: dds.get_dxgi_format().map(|f| f as u32),
    })
}

#[cfg(test)]
mod tests;
