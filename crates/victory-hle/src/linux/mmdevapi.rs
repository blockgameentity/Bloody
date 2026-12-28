//! `mmdevapi`'s formats, which is all a title needs from it here.
//!
//! `WAVEFORMATEX` and `WAVEFORMATEXTENSIBLE` are plain structures, and the
//! `KSDATAFORMAT_SUBTYPE_*` GUIDs are the reason a title can say "32-bit
//! float" instead of only "PCM". No device is enumerated by this module: the
//! sound *output* is [`super::audio_out`]'s (a host audio stream), and a title
//! that asks `mmdevapi` for a device finds the default one there.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use super::combase::{Guid, guid};

/// `WAVE_FORMAT_PCM`.
pub const WAVE_FORMAT_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT`.
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE`.
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// `WAVEFORMATEX`, as the title lays it out: **18 bytes**, which `repr(C)`
/// alone does not give — it pads the structure to its 4-byte alignment, so
/// the fields sit at the offsets a title already reads but `sizeof` is 20.
/// `packed(2)` is Windows' own packing for this structure, and the difference
/// matters the moment a title copies one into a buffer it sized itself.
#[repr(C, packed(2))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveFormat {
    pub tag: u16,
    pub channels: u16,
    pub rate: u32,
    pub bytes_per_second: u32,
    pub block_align: u16,
    pub bits: u16,
    pub extra: u16,
}

/// `WAVEFORMATEXTENSIBLE`, the same with a channel mask and a sub-format:
/// 18 + 2 + 4 + 16 = 40 bytes, packed the same way.
#[repr(C, packed(2))]
#[derive(Clone, Copy, Debug, Default)]
pub struct WaveFormatExtensible {
    pub format: WaveFormat,
    /// Bits per sample, for a container wider than the samples.
    pub samples: u16,
    /// `KSAUDIO_SPEAKER_*`.
    pub mask: u32,
    pub sub_format: Guid,
}

/// `KSDATAFORMAT_SUBTYPE_PCM`.
pub const KSDATAFORMAT_SUBTYPE_PCM: Guid = guid(
    0x0000_0001,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = guid(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `KSAUDIO_SPEAKER_5POINT1`: front left and right, front centre and the
/// low-frequency channel, then the two surrounds.
pub const KSAUDIO_SPEAKER_5POINT1: u32 = 0x3F;

/// The module. `mmdevapi`'s device *enumerators* and property stores are not
/// here (see the header); a title that only asks for formats gets them.
#[allow(dead_code)]
pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "mmdevapi",
        dlls: &["mmdevapi.dll"],
        exports: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The format structures are the sizes the title's own `sizeof` says.
    #[test]
    fn the_formats_are_their_windows_sizes() {
        assert_eq!(std::mem::size_of::<WaveFormat>(), 18);
        assert_eq!(std::mem::size_of::<WaveFormatExtensible>(), 40);
    }

    /// The sub-format GUIDs are the ones in the Windows headers: the first
    /// two fields differ, the rest is the common tail.
    #[test]
    fn the_sub_format_guids_are_the_headers() {
        assert_eq!(KSDATAFORMAT_SUBTYPE_PCM.data1, 1);
        assert_eq!(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data1, 3);
        assert_eq!(
            KSDATAFORMAT_SUBTYPE_PCM.data4,
            KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data4
        );
        assert_eq!(WAVE_FORMAT_EXTENSIBLE, 0xFFFE);
    }
}
