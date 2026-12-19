//! Texels of a read-back image (pure): what a Vulkan format number holds, a PNG, and the
//! per-cell report (`<image>.cells.txt`).
//!
//! Format numbers are `VkFormat` values (`Image::format_bits`); depth is the depth aspect as
//! `vkCmdCopyImageToBuffer` writes it (a 24-bit depth is the low 24 bits of a 32-bit word).

use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comp {
    U8,
    U16,
    U32,
    F16,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Unorm,
    Uint,
    Float,
    /// 24-bit depth in a 32-bit word.
    Depth24,
    /// 2-bit alpha, three 10-bit channels (`A2B10G10R10`), unorm or uint.
    Packed1010102 { uint: bool },
}

/// A readable format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fmt {
    pub channels: usize,
    pub comp: Comp,
    pub kind: Kind,
    /// B and R are swapped in storage (`B8G8R8A8`).
    pub bgra: bool,
}

impl Fmt {
    pub(crate) fn bytes(&self) -> usize {
        match self.kind {
            Kind::Depth24 | Kind::Packed1010102 { .. } => 4,
            _ => {
                self.channels
                    * match self.comp {
                        Comp::U8 => 1,
                        Comp::U16 | Comp::F16 => 2,
                        Comp::U32 | Comp::F32 => 4,
                    }
            }
        }
    }

    pub(crate) fn is_uint(&self) -> bool {
        matches!(self.kind, Kind::Uint | Kind::Packed1010102 { uint: true })
    }
}

/// The format of `VkFormat` number `bits`, or `None` when this dump cannot read it.
pub(crate) fn classify(bits: i32) -> Option<Fmt> {
    use Comp::*;
    use Kind::*;
    let f = |channels, comp, kind| Some(Fmt { channels, comp, kind, bgra: false });
    match bits {
        9 | 15 => f(1, U8, Unorm),
        13 => f(1, U8, Uint),
        16 => f(2, U8, Unorm),
        20 => f(2, U8, Uint),
        37 | 43 => f(4, U8, Unorm),
        41 => f(4, U8, Uint),
        44 | 50 => Some(Fmt { channels: 4, comp: U8, kind: Unorm, bgra: true }),
        64 => f(1, U32, Packed1010102 { uint: false }),
        68 => f(1, U32, Packed1010102 { uint: true }),
        70 => f(1, U16, Unorm),
        74 => f(1, U16, Uint),
        76 => f(1, F16, Float),
        77 => f(2, U16, Unorm),
        81 => f(2, U16, Uint),
        83 => f(2, F16, Float),
        91 => f(4, U16, Unorm),
        95 => f(4, U16, Uint),
        97 => f(4, F16, Float),
        98 => f(1, U32, Uint),
        100 => f(1, F32, Float),
        101 => f(2, U32, Uint),
        103 => f(2, F32, Float),
        107 => f(4, U32, Uint),
        109 => f(4, F32, Float),
        // D16_UNORM and the depth aspect of D16_UNORM_S8_UINT.
        124 | 128 => f(1, U16, Unorm),
        // X8_D24_UNORM_PACK32 and D24_UNORM_S8_UINT.
        125 | 129 => f(1, U32, Depth24),
        // D32_SFLOAT and D32_SFLOAT_S8_UINT.
        126 | 130 => f(1, F32, Float),
        _ => None,
    }
}

/// Whether the format is a depth aspect (`D16`..`D32S8`).
pub(crate) fn is_depth(bits: i32) -> bool {
    (124..=130).contains(&bits)
}

fn half(h: u16) -> f32 {
    let (s, e, m) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
    let v = match e {
        0 => (m as f32) * (1.0 / 16_777_216.0),
        31 => {
            if m == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((e + 112) << 23) | (m << 13)),
    };
    if s == 1 { -v } else { v }
}

/// The channels of texel `i` as raw unsigned words (floats as their bit patterns, packed
/// formats split into `[r, g, b, a]`).
pub(crate) fn raw(fmt: Fmt, bytes: &[u8], i: usize) -> [u32; 4] {
    let n = fmt.bytes();
    let t = &bytes[i * n..(i + 1) * n];
    let mut out = [0u32; 4];
    match fmt.kind {
        Kind::Packed1010102 { .. } => {
            let w = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
            out = [w & 0x3ff, (w >> 10) & 0x3ff, (w >> 20) & 0x3ff, w >> 30];
        }
        Kind::Depth24 => out[0] = u32::from_le_bytes([t[0], t[1], t[2], 0]),
        _ => {
            let step = n / fmt.channels;
            for (c, o) in out.iter_mut().enumerate().take(fmt.channels) {
                let s = &t[c * step..(c + 1) * step];
                *o = match step {
                    1 => u32::from(s[0]),
                    2 => u32::from(u16::from_le_bytes([s[0], s[1]])),
                    _ => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                };
            }
            if fmt.bgra {
                out.swap(0, 2);
            }
        }
    }
    out
}

/// The channels of texel `i` as numbers: unorm in `[0, 1]`, integers and floats as they are.
pub(crate) fn texel(fmt: Fmt, bytes: &[u8], i: usize) -> [f32; 4] {
    let r = raw(fmt, bytes, i);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        out[c] = match (fmt.kind, fmt.comp) {
            (Kind::Depth24, _) => r[c] as f32 / 16_777_215.0,
            (Kind::Packed1010102 { uint: false }, _) => r[c] as f32 / if c == 3 { 3.0 } else { 1023.0 },
            (Kind::Packed1010102 { uint: true }, _) | (Kind::Uint, _) => r[c] as f32,
            (Kind::Float, Comp::F16) => half(r[c] as u16),
            (Kind::Float, _) => f32::from_bits(r[c]),
            (Kind::Unorm, Comp::U8) => r[c] as f32 / 255.0,
            (Kind::Unorm, _) => r[c] as f32 / 65_535.0,
        };
    }
    out
}

/// An RGBA8 picture of the image, alpha always 255 (a PNG's alpha hides content in a viewer).
/// Channels are scaled by the largest value found (so a dim or integer image is visible); a
/// one-channel image is grey, two channels are R and G.
pub(crate) fn rgba(fmt: Fmt, bytes: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut max = 0.0f32;
    for i in 0..n {
        let shown = if matches!(fmt.kind, Kind::Packed1010102 { .. }) { 3 } else { fmt.channels.min(4) };
        for v in texel(fmt, bytes, i).into_iter().take(shown) {
            if v.is_finite() && v.abs() > max {
                max = v.abs();
            }
        }
    }
    let scale = if max > 0.0 { 255.0 / max } else { 0.0 };
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let t = texel(fmt, bytes, i);
        let q = |v: f32| if v.is_finite() { (v.abs() * scale).round().clamp(0.0, 255.0) as u8 } else { 255 };
        let px = match fmt.channels {
            1 if !matches!(fmt.kind, Kind::Packed1010102 { .. }) => [q(t[0]), q(t[0]), q(t[0])],
            2 => [q(t[0]), q(t[1]), 0],
            _ => [q(t[0]), q(t[1]), q(t[2])],
        };
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    out
}

/// A nearest-neighbour enlargement by `k` (small images are unreadable at native size).
pub(crate) fn enlarge(rgba: &[u8], w: usize, h: usize, k: usize) -> (Vec<u8>, usize, usize) {
    if k <= 1 {
        return (rgba.to_vec(), w, h);
    }
    let mut out = Vec::with_capacity(w * h * k * k * 4);
    for y in 0..h {
        let row: Vec<u8> = (0..w).flat_map(|x| (0..k).flat_map(move |_| rgba[(y * w + x) * 4..(y * w + x) * 4 + 4].iter().copied())).collect();
        for _ in 0..k {
            out.extend_from_slice(&row);
        }
    }
    (out, w * k, h * k)
}

/// Texels per cell side: the tile-lighting grid is 20 cells wide at every size (an image of
/// at most 20 texels wide is reported texel by texel).
pub(crate) fn default_cell(w: usize) -> usize {
    if w <= 20 { 1 } else { w.div_ceil(20) }
}

/// The whole report: shape, ranges, value histogram, bit census (integer formats) and per-cell
/// grids. `cell` texels per side (`0` = [`default_cell`]).
pub(crate) fn report(title: &str, fmt: Fmt, bytes: &[u8], w: usize, h: usize, cell: usize) -> String {
    let cell = if cell == 0 { default_cell(w) } else { cell };
    let n = w * h;
    let (cols, rows) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut out = format!("{title}\nformat {fmt:?} {w}x{h}, cell {cell}x{cell} texels -> {cols}x{rows} cells\n");
    let (mut nz, mut lo, mut hi) = (0usize, [f32::MAX; 4], [f32::MIN; 4]);
    let mut hist: BTreeMap<[u32; 4], usize> = BTreeMap::new();
    let mut bits = [0usize; 32];
    let mut zero = vec![0u32; cols * rows];
    let mut area = vec![0u32; cols * rows];
    let mut or = vec![0u32; cols * rows];
    let mut pop = vec![0u32; cols * rows];
    let mut peak = vec![f32::MIN; cols * rows];
    for i in 0..n {
        let (x, y) = (i % w, i / w);
        let c = (y / cell) * cols + x / cell;
        let (r, t) = (raw(fmt, bytes, i), texel(fmt, bytes, i));
        area[c] += 1;
        if r[0] == 0 {
            zero[c] += 1;
        }
        if r.iter().take(fmt.channels).any(|&v| v != 0) {
            nz += 1;
        }
        for k in 0..fmt.channels.min(4) {
            if t[k].is_finite() {
                lo[k] = lo[k].min(t[k]);
                hi[k] = hi[k].max(t[k]);
            }
        }
        if t[0].is_finite() {
            peak[c] = peak[c].max(t[0]);
        }
        if fmt.is_uint() {
            or[c] |= r[0];
            pop[c] += r[0].count_ones();
            for (b, count) in bits.iter_mut().enumerate() {
                if r[0] >> b & 1 == 1 {
                    *count += 1;
                }
            }
            if hist.len() < 4096 || hist.contains_key(&r) {
                *hist.entry(r).or_default() += 1;
            }
        }
    }
    let _ = writeln!(out, "non-zero texels {nz} of {n} ({:.2}%)", 100.0 * nz as f64 / n.max(1) as f64);
    for k in 0..fmt.channels.min(4) {
        let _ = writeln!(out, "channel {k}: min {} max {}", lo[k], hi[k]);
    }
    if fmt.is_uint() {
        let set: Vec<String> = bits.iter().enumerate().filter(|(_, c)| **c > 0).map(|(b, c)| format!("bit{b}:{c}")).collect();
        let _ = writeln!(out, "texels with each bit set (channel 0): {}", if set.is_empty() { "none".into() } else { set.join(" ") });
        let mut top: Vec<_> = hist.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let _ = writeln!(out, "distinct values {} (top 16 by texels):", hist.len());
        for (v, c) in top.into_iter().take(16) {
            let _ = writeln!(out, "  {:#010x} {:#010x} {:#010x} {:#010x}  x{c}", v[0], v[1], v[2], v[3]);
        }
    }
    let grid = |out: &mut String, name: &str, cell_text: &dyn Fn(usize) -> String| {
        let _ = writeln!(out, "\n{name} (rows top to bottom, {cols} columns):");
        for r in 0..rows {
            let _ = write!(out, "{r:3}:");
            for c in 0..cols {
                let _ = write!(out, " {}", cell_text(r * cols + c));
            }
            out.push('\n');
        }
    };
    if fmt.is_uint() {
        grid(&mut out, "OR of channel 0 per cell (hex)", &|c| format!("{:x}", or[c]));
        grid(&mut out, "set bits (popcount sum of channel 0) per cell", &|c| pop[c].to_string());
    } else {
        grid(&mut out, "max of channel 0 per cell", &|c| if peak[c] == f32::MIN { "nan".into() } else { format!("{:.4}", peak[c]) });
    }
    grid(&mut out, "texels with channel 0 exactly zero per cell", &|c| format!("{}/{}", zero[c], area[c]));
    out
}

/// The index line `  content ...` of a snapshot: an input that is entirely zero (an empty G-buffer, a
/// cleared target) is named `EMPTY` where the reader looks first.
pub(super) fn content_line(bytes: &[u8]) -> String {
    let nz = bytes.iter().filter(|b| **b != 0).count();
    if nz == 0 {
        format!("  content EMPTY: all {} bytes are zero\n", bytes.len())
    } else {
        format!("  content non-zero bytes {nz} of {}\n", bytes.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le32(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn formats_are_told_apart_by_their_number() {
        let _serial = crate::test_serial::lock();
        assert_eq!(classify(98).map(|f| (f.bytes(), f.is_uint())), Some((4, true)));
        assert_eq!(classify(70).map(|f| (f.bytes(), f.is_uint())), Some((2, false)));
        assert_eq!(classify(97).map(|f| f.bytes()), Some(8));
        assert_eq!(classify(109).map(|f| f.bytes()), Some(16));
        assert_eq!(classify(129).map(|f| f.bytes()), Some(4));
        assert!(classify(122).is_none());
        assert!(is_depth(129) && !is_depth(98));
    }

    #[test]
    fn half_floats_decode() {
        let _serial = crate::test_serial::lock();
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0), 0.0);
        assert!(half(0x7c00).is_infinite());
        assert!(half(0x7e00).is_nan());
        assert!((half(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn depth_24_masks_the_stencil_byte_and_scales() {
        let _serial = crate::test_serial::lock();
        let f = classify(129).unwrap();
        let b = le32(&[0xff00_0000 | 0x00ff_ffff, 0]);
        assert_eq!(texel(f, &b, 0)[0], 1.0);
        assert_eq!(texel(f, &b, 1)[0], 0.0);
    }

    #[test]
    fn a_uint_report_counts_bits_values_and_cell_ors() {
        let _serial = crate::test_serial::lock();
        // 4x2 R32_UINT, cell 2: left cell holds 0b001, 0b010, 0, 0; right cell 0b100 x4.
        let f = classify(98).unwrap();
        let b = le32(&[1, 2, 4, 4, 0, 0, 4, 4]);
        let r = report("t", f, &b, 4, 2, 2);
        assert!(r.contains("non-zero texels 6 of 8"), "{r}");
        assert!(r.contains("bit0:1 bit1:1 bit2:4"), "{r}");
        assert!(r.contains("distinct values 4"), "{r}");
        assert!(r.contains("0x00000004 0x00000000 0x00000000 0x00000000  x4"), "{r}");
        assert!(r.contains("  0: 3 4"), "{r}");
        assert!(r.contains("  0: 2 4"), "{r}");
        assert!(r.contains("  0: 2/4 0/4"), "{r}");
    }

    #[test]
    fn an_all_zero_snapshot_is_named_empty_in_the_index() {
        assert_eq!(content_line(&[0; 16]), "  content EMPTY: all 16 bytes are zero\n");
        assert_eq!(content_line(&[0, 0, 7, 0]), "  content non-zero bytes 1 of 4\n");
        assert!(content_line(&[]).contains("EMPTY"));
    }

    #[test]
    fn a_float_report_names_the_zero_texels_of_each_cell() {
        let _serial = crate::test_serial::lock();
        let f = classify(100).unwrap();
        let v: Vec<u8> = [0.0f32, 0.5, 0.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let r = report("d", f, &v, 2, 2, 1);
        assert!(r.contains("channel 0: min 0 max 0.5"), "{r}");
        assert!(r.contains("  0: 0.0000 0.5000"), "{r}");
        assert!(r.contains("  1: 0.0000 0.0000"), "{r}");
        assert!(r.contains("  0: 1/1 0/1"), "{r}");
    }

    #[test]
    fn pictures_are_opaque_scaled_and_enlarged() {
        let _serial = crate::test_serial::lock();
        let f = classify(98).unwrap();
        let b = le32(&[0, 4, 2, 0]);
        let p = rgba(f, &b, 2, 2);
        assert_eq!(p, vec![0, 0, 0, 255, 255, 255, 255, 255, 128, 128, 128, 255, 0, 0, 0, 255]);
        let (big, w, h) = enlarge(&p, 2, 2, 3);
        assert_eq!((w, h, big.len()), (6, 6, 6 * 6 * 4));
        assert_eq!(&big[(6 * 3 + 5) * 4..(6 * 3 + 5) * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&big[3 * 4..3 * 4 + 4], &[255, 255, 255, 255]);
    }

    #[test]
    fn default_cells_make_twenty_columns() {
        let _serial = crate::test_serial::lock();
        assert_eq!(default_cell(160), 8);
        assert_eq!(default_cell(20), 1);
        assert_eq!(default_cell(2560), 128);
    }
}
