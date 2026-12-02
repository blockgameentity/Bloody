//! DXGI block-compressed (BC1–BC7) texture decoding and DDS inspection.
//!
//! Powers compressed GPU texture readback (`VICTORY_DUMP_READS`) and
//! controller-to-keyboard texture remapping (`victory-remap`) without
//! hand-rolled block decoders.

use bcndecode::bcndecode as bcn;
use num_enum::TryFromPrimitive;

/// DXGI block-compressed formats supported by `bcndecode`.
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
    Bc7Unorm = 98,
    Bc7UnormSrgb = 99,
}

impl BcFormat {
    fn encoding(self) -> bcn::BcnEncoding {
        match self {
            Self::Bc1Unorm | Self::Bc1UnormSrgb => bcn::BcnEncoding::Bc1,
            Self::Bc2Unorm | Self::Bc2UnormSrgb => bcn::BcnEncoding::Bc2,
            Self::Bc3Unorm | Self::Bc3UnormSrgb => bcn::BcnEncoding::Bc3,
            Self::Bc4Unorm | Self::Bc4Snorm => bcn::BcnEncoding::Bc4,
            Self::Bc5Unorm | Self::Bc5Snorm => bcn::BcnEncoding::Bc5,
            Self::Bc7Unorm | Self::Bc7UnormSrgb => bcn::BcnEncoding::Bc7,
        }
    }
}

/// Decodes BC1–BC7 compressed texture bytes for `dxgi_format` into 8-bit RGBA.
pub fn decode_to_rgba(
    dxgi_format: u32,
    width: usize,
    height: usize,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let fmt = BcFormat::try_from(dxgi_format)
        .map_err(|_| format!("DXGI format {dxgi_format} is not a supported BC1-BC7 format"))?;
    bcn::decode(data, width, height, fmt.encoding(), bcn::BcnDecoderFormat::RGBA)
        .map_err(|e| format!("bcndecode failed: {e:?}"))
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
mod tests {
    use super::*;

    #[test]
    fn decodes_single_bc1_block_to_rgba() {
        // 4x4 BC1 block (8 bytes): all-white RGB565 endpoints (0xffff, 0xffff), indices 0.
        let block = [0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00];
        let rgba = decode_to_rgba(71, 4, 4, &block).expect("BC1 decodes");
        assert_eq!(rgba.len(), 4 * 4 * 4);
        assert_eq!(&rgba[..4], &[255, 255, 255, 255]);
        assert!(decode_to_rgba(28, 4, 4, &block).is_err());
    }
}
