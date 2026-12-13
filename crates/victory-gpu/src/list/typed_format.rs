//! `VICTORY_TYPED_FORMAT` (default on, `=0` off): the format code a typed buffer view stamps beside its stride.
//!
//! A MUBUF `buffer_load_format_*` names no format; the console's V# does. The title's SRV/UAV
//! description does carry it (DXGI), so a view of sub-dword channels (`R16G16_UINT`,
//! `R8G8B8A8_UNORM`, `R16G16B16A16_FLOAT`, `R10G10B10A2`, `R11G11B10_FLOAT`) stamps a 7-bit code
//! the emitter converts with (`emitter/typed_format.rs`, same layout):
//! `(channels - 1) | class << 2 | kind << 4`, class 0 = 8-bit, 1 = 16-bit, 2 = 10/10/10/2,
//! 3 = 11/11/10 float; kind 1 unorm, 2 snorm, 3 uint, 4 sint, 5 float. 0 = plain dwords.

use victory_vulkan::pipeline::{TYPED_FORMAT_HIGH_SHIFT, TYPED_FORMAT_LOW_SHIFT, TYPED_STRIDE_MASK};

/// Whether stamps carry the code (`VICTORY_TYPED_FORMAT`, default on)
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TYPED_FORMAT").is_none_or(|v| v != "0"))
}

const fn code(channels: u32, class: u32, kind: u32) -> u32 {
    (channels - 1) | class << 2 | kind << 4
}

const UNORM: u32 = 1;
const SNORM: u32 = 2;
const UINT: u32 = 3;
const SINT: u32 = 4;
const FLOAT: u32 = 5;

/// The code of a DXGI format; 0 for whole-dword channels and anything not served (sRGB is read
/// as plain unorm: a buffer has no sRGB conversion; `B8G8R8A8` swizzles are not served).
pub(crate) fn code_of_dxgi(dxgi: u32) -> u32 {
    match dxgi {
        10 => code(4, 1, FLOAT),
        11 => code(4, 1, UNORM),
        12 => code(4, 1, UINT),
        13 => code(4, 1, SNORM),
        14 => code(4, 1, SINT),
        24 => code(4, 2, UNORM),
        25 => code(4, 2, UINT),
        26 => code(3, 3, FLOAT),
        28 | 29 => code(4, 0, UNORM),
        30 => code(4, 0, UINT),
        31 => code(4, 0, SNORM),
        32 => code(4, 0, SINT),
        34 => code(2, 1, FLOAT),
        35 => code(2, 1, UNORM),
        36 => code(2, 1, UINT),
        37 => code(2, 1, SNORM),
        38 => code(2, 1, SINT),
        49 => code(2, 0, UNORM),
        50 => code(2, 0, UINT),
        51 => code(2, 0, SNORM),
        52 => code(2, 0, SINT),
        54 => code(1, 1, FLOAT),
        56 => code(1, 1, UNORM),
        57 => code(1, 1, UINT),
        58 => code(1, 1, SNORM),
        59 => code(1, 1, SINT),
        61 => code(1, 0, UNORM),
        62 => code(1, 0, UINT),
        63 => code(1, 0, SNORM),
        64 => code(1, 0, SINT),
        _ => 0,
    }
}

/// Word `+24` for a typed view of `stride` bytes and format `dxgi`: the stride alone when the
/// switch is off or the format needs no conversion.
pub(crate) fn tag_stride(stride: u32, dxgi: u32) -> u32 {
    if !enabled() {
        return stride;
    }
    tag_with(stride, code_of_dxgi(dxgi))
}

/// [`tag_stride`] for an already known code.
pub(crate) fn tag_with(stride: u32, code: u32) -> u32 {
    if code == 0 || stride > TYPED_STRIDE_MASK {
        return stride;
    }
    stride | (code & 15) << TYPED_FORMAT_LOW_SHIFT | (code >> 4) << TYPED_FORMAT_HIGH_SHIFT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_dword_formats_have_no_code() {
        for dxgi in [0, 2, 3, 6, 16, 17, 41, 42, 43] {
            assert_eq!(code_of_dxgi(dxgi), 0, "dxgi {dxgi}");
        }
    }

    #[test]
    fn the_code_sits_clear_of_the_stride_and_of_texbuf_bit() {
        let word = tag_with(4, code_of_dxgi(36));
        assert_eq!(word & TYPED_STRIDE_MASK, 4);
        assert_eq!(word & victory_vulkan::pipeline::TEXBUF_BIT, 0);
        let back = (word >> TYPED_FORMAT_LOW_SHIFT) & 15 | ((word >> TYPED_FORMAT_HIGH_SHIFT) & 7) << 4;
        assert_eq!(back, code_of_dxgi(36));
        for dxgi in 0..140 {
            let c = code_of_dxgi(dxgi);
            assert_eq!(tag_with(8, c) & victory_vulkan::pipeline::TEXBUF_BIT, 0, "dxgi {dxgi}");
            assert!(c < 128);
        }
    }

    #[test]
    fn a_view_window_carries_the_code_in_its_stride_word() {
        // R16G16_UINT SRV of 1024 elements over 4096 bytes: stride 4, code of dxgi 36.
        let mut desc = [0u32; 12];
        desc[0] = 36;
        desc[1] = 1;
        desc[6] = 1024;
        let (_, size, word) = super::super::stamp_view::buffer_view_window(false, &desc, 4096);
        assert_eq!(size, 4096);
        let want = if enabled() { tag_with(4, code_of_dxgi(36)) } else { 4 };
        assert_eq!(word, want);
    }
}
