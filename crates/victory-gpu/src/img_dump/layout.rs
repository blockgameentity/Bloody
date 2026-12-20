//! Where an image dump's bytes sit and what its files are called (pure, unit-tested).
//!
//! * A **3D image** is copied with its whole z extent: slice `k` of an entry starts `k * w * h * bpp`
//!   bytes in (tight rows, tight slices: `vkCmdCopyImageToBuffer` with `bufferRowLength = w`,
//!   `bufferImageHeight = 0`). The `.raw` file is all slices; the index head line names the size
//!   `WxHxD` (a 2D image keeps `WxH`, so old dumps and old readers are unaffected). The `.png` and
//!   `.cells.txt` show slice 0; `.slices.txt` lists every slice's range. `VICTORY_DUMP_SLICES=0` = slice 0 only (old).
//! * A **depth-stencil image** also gets its stencil aspect, one byte a texel (R8_UINT), as a second
//!   entry named `<name>-stencil` with its own files. `VICTORY_DUMP_STENCIL=0` = depth only (old).
//! * A snapshot taken right after a named producer (`VICTORY_DUMP_AFTER=<hash>`) is the same image
//!   under `<name>-after-<hash8>-<n>`.

use std::ops::Range;

use super::texels::{self, Fmt};

/// `VICTORY_DUMP_SLICES` (default on): every slice of a 3D image.
pub(super) fn slices_wanted() -> bool {
    std::env::var("VICTORY_DUMP_SLICES").map_or(true, |v| v != "0")
}

/// `VICTORY_DUMP_STENCIL` (default on): the stencil aspect of a depth-stencil image.
pub(super) fn stencil_wanted() -> bool {
    std::env::var("VICTORY_DUMP_STENCIL").map_or(true, |v| v != "0")
}

/// Bytes of `slices` tight slices of `w x h` texels of `bpp` bytes.
pub(super) fn entry_bytes(w: u32, h: u32, slices: u32, bpp: usize) -> u64 {
    victory_vulkan::copy_memory::slice_bytes(h, w, bpp as u64) * u64::from(slices.max(1))
}

/// How many of `slices` slices fit `cap` bytes (at least one: the old copy).
pub(super) fn slices_fitting(w: u32, h: u32, bpp: usize, slices: u32, cap: u64) -> u32 {
    let one = entry_bytes(w, h, 1, bpp).max(1);
    ((cap / one).min(u64::from(slices.max(1))) as u32).max(1)
}

/// The bytes of slice `k` inside an entry's `w x h` slices of `bpp` bytes.
pub(super) fn slice_range(k: u32, w: u32, h: u32, bpp: usize) -> Range<usize> {
    let one = entry_bytes(w, h, 1, bpp) as usize;
    k as usize * one..(k as usize + 1) * one
}

/// The size token of an index head line: `WxH`, or `WxHxD` for a multi-slice entry.
pub(super) fn size_token(w: u32, h: u32, slices: u32) -> String {
    if slices > 1 { format!("{w}x{h}x{slices}") } else { format!("{w}x{h}") }
}

/// Whether a Vulkan format number has a stencil aspect (`D16_UNORM_S8_UINT`, `D24_UNORM_S8_UINT`,
/// `D32_SFLOAT_S8_UINT`).
pub(super) fn has_stencil(bits: i32) -> bool {
    matches!(bits, 128..=130)
}

/// The entry name of `name`'s stencil aspect.
pub(super) fn stencil_name(name: &str) -> String {
    format!("{name}-stencil")
}

/// The stencil texel format: one unsigned byte.
pub(super) fn stencil_fmt() -> Fmt {
    texels::classify(13).expect("R8_UINT is readable")
}

/// The entry name of `name` taken right after the `n`-th run of the producer `hash` (8 digits kept).
pub(super) fn after_name(name: &str, hash: &str, n: u64) -> String {
    format!("{name}-after-{}-{n}", &hash[..hash.len().min(8)])
}

/// The needle of `needles` (hashes, as typed) that the shader label `label` contains.
pub(super) fn after_hit<'a>(label: &str, needles: &'a [String]) -> Option<&'a str> {
    needles.iter().map(String::as_str).find(|n| !n.is_empty() && label.contains(*n))
}

/// `VICTORY_DUMP_AFTER=<hash>[,<hash>]`, lower-cased, empty entries dropped.
pub(super) fn parse_after(raw: &str) -> Vec<String> {
    raw.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty() && s != "0").collect()
}

/// Per-slice lines for `<image>.slices.txt`: the first channel's range and how many texels are non-zero.
pub(super) fn slice_summary(fmt: Fmt, bytes: &[u8], w: u32, h: u32, slices: u32) -> String {
    let bpp = fmt.bytes();
    let mut out = format!("{slices} slices of {w}x{h}, {bpp} bytes a texel, slice pitch {} bytes\n", entry_bytes(w, h, 1, bpp));
    for k in 0..slices {
        let Some(s) = bytes.get(slice_range(k, w, h, bpp)) else {
            out.push_str(&format!("slice {k}: past the end of the {} bytes read\n", bytes.len()));
            break;
        };
        let (mut nz, mut lo, mut hi) = (0usize, u32::MAX, 0u32);
        for i in 0..(w as usize * h as usize) {
            let v = texels::raw(fmt, s, i)[0];
            nz += usize::from(v != 0);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        out.push_str(&format!("slice {k}: nonzero {nz} min {lo:#x} max {hi:#x}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle};
    use victory_vulkan::copy_memory::{ImageToBuffer, region, regions};

    #[test]
    fn slices_are_tight_and_the_pitch_is_rows_times_row_texels_times_texel_bytes() {
        // The hair tile list: 320x180 R32_UINT, 34 slices.
        assert_eq!(entry_bytes(320, 180, 1, 4), 230_400);
        assert_eq!(entry_bytes(320, 180, 34, 4), 34 * 230_400);
        assert_eq!(entry_bytes(320, 180, 0, 4), 230_400, "no slice count means the one slice");
        assert_eq!(slice_range(0, 320, 180, 4), 0..230_400);
        assert_eq!(slice_range(3, 320, 180, 4), 3 * 230_400..4 * 230_400);
        // The three LUT slices: 256x32 R16F.
        assert_eq!(slice_range(2, 256, 32, 2), 2 * 16_384..3 * 16_384);
    }

    #[test]
    fn a_cap_cuts_the_slices_but_never_below_one() {
        assert_eq!(slices_fitting(320, 180, 4, 34, 64 << 20), 34);
        assert_eq!(slices_fitting(320, 180, 4, 34, 3 * 230_400 + 5), 3);
        assert_eq!(slices_fitting(8192, 8192, 4, 4, 64 << 20), 1, "one slice over the cap is still the old single slice");
        assert_eq!(slices_fitting(4, 4, 1, 0, 1 << 20), 1);
    }

    #[test]
    fn the_size_token_keeps_old_dumps_two_dimensional() {
        assert_eq!(size_token(320, 180, 1), "320x180");
        assert_eq!(size_token(320, 180, 34), "320x180x34");
    }

    #[test]
    fn file_names_for_stencil_and_producer_snapshots() {
        assert_eq!(stencil_name("r0s54-srv"), "r0s54-srv-stencil");
        assert_eq!(after_name("r0s160-uav", "0c9f3d9ebbfdbfb6", 2), "r0s160-uav-after-0c9f3d9e-2");
        assert_eq!(after_name("r0s1-uav", "ab", 1), "r0s1-uav-after-ab-1");
        let needles = parse_after(" 0C9F3D9E , ,0");
        assert_eq!(needles, vec!["0c9f3d9e"]);
        assert_eq!(after_hit("0c9f3d9ebbfdbfb6(CS_GenerateShadowMasks_HairOnly)", &needles), Some("0c9f3d9e"));
        assert_eq!(after_hit("ce74af936e809178(TL_PS_HAIR)", &needles), None);
        assert!(has_stencil(129) && has_stencil(130) && has_stencil(128));
        assert!(!has_stencil(126) && !has_stencil(124) && !has_stencil(97));
        assert_eq!(stencil_fmt().bytes(), 1);
    }

    fn base() -> ImageToBuffer {
        ImageToBuffer::rect(vk::Image::from_raw(1), vk::Format::R32_UINT, (320, 180), vk::Buffer::from_raw(2), 4096).row_length(320)
    }

    #[test]
    fn a_3d_copy_is_one_region_with_the_whole_depth_and_tight_pitches() {
        let one = region(&base());
        assert_eq!((one.image_extent.width, one.image_extent.height, one.image_extent.depth), (320, 180, 1));
        let r = region(&base().slices(34));
        assert_eq!((r.image_extent.width, r.image_extent.height, r.image_extent.depth), (320, 180, 34));
        assert_eq!((r.buffer_row_length, r.buffer_image_height, r.buffer_offset), (320, 0, 4096), "image height 0 = tight slices");
        assert_eq!(r.image_subresource.layer_count, 1);
        assert_eq!(r.image_subresource.base_array_layer, 0);
        assert_eq!(r.image_subresource.aspect_mask, vk::ImageAspectFlags::COLOR);
        assert_eq!(regions(&base().slices(34)).len(), 1);
        assert_eq!(region(&base().slices(0)).image_extent.depth, 1, "zero slices is the one slice");
    }

    #[test]
    fn the_stencil_copy_takes_the_stencil_aspect_only_where_one_exists() {
        let ds = |f| ImageToBuffer::rect(vk::Image::from_raw(1), f, (2560, 1440), vk::Buffer::from_raw(2), 0).row_length(2560);
        assert_eq!(region(&ds(vk::Format::D32_SFLOAT_S8_UINT)).image_subresource.aspect_mask, vk::ImageAspectFlags::DEPTH);
        assert_eq!(region(&ds(vk::Format::D32_SFLOAT_S8_UINT).stencil_aspect()).image_subresource.aspect_mask, vk::ImageAspectFlags::STENCIL);
        assert_eq!(region(&ds(vk::Format::D24_UNORM_S8_UINT).stencil_aspect()).image_subresource.aspect_mask, vk::ImageAspectFlags::STENCIL);
        // A depth-only or colour format ignores the request: the old aspect.
        assert_eq!(region(&ds(vk::Format::D32_SFLOAT).stencil_aspect()).image_subresource.aspect_mask, vk::ImageAspectFlags::DEPTH);
        assert_eq!(region(&ds(vk::Format::R32_UINT).stencil_aspect()).image_subresource.aspect_mask, vk::ImageAspectFlags::COLOR);
        // Plain constructor output equals the old literal's region.
        let plain = ds(vk::Format::R8G8B8A8_UNORM);
        let (r, old) = (region(&plain), vk::BufferImageCopy::default());
        assert_eq!((r.image_extent.depth, plain.depth, plain.stencil), (1, 1, false));
        assert_eq!(r.image_subresource.mip_level, old.image_subresource.mip_level);
    }

    #[test]
    fn the_slice_summary_counts_each_slice_alone() {
        let fmt = texels::classify(98).unwrap();
        // 2x1 R32_UINT, 3 slices: [min|max<<16] of slice 0, a mask in slice 1, empty slice 2.
        let mut bytes = Vec::new();
        for w in [0x0003_0001u32, 0, 0, 0xffff_ffff, 0, 0] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let s = slice_summary(fmt, &bytes, 2, 1, 3);
        assert!(s.contains("slice 0: nonzero 1 min 0x0 max 0x30001"), "{s}");
        assert!(s.contains("slice 1: nonzero 1 min 0x0 max 0xffffffff"), "{s}");
        assert!(s.contains("slice 2: nonzero 0"), "{s}");
        assert!(slice_summary(fmt, &bytes[..12], 2, 1, 3).contains("past the end"));
    }
}
