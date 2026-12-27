//! Block-compressed textures of a dump: every level in one `.dds` beside the `.raw`, which image tools open.
//!
//! Before 2026-12-27 a dump skipped them (`format N not readable`), so none of a material's own maps were in it.

/// Offset, size and texel extent of each of `levels` levels of a `width` x `height` image with 4x4 blocks of `block` bytes, packed tightly as
/// a DDS file has them; each entry is `(offset, end, (w, h))`.
pub(super) fn chain(width: u32, height: u32, levels: u32, block: u64) -> Vec<(u64, u64, (u32, u32))> {
    let mut at = 0;
    (0..levels.max(1))
        .map(|l| {
            let (w, h) = ((width >> l).max(1), (height >> l).max(1));
            let start = at;
            at += u64::from(w.div_ceil(4)) * u64::from(h.div_ceil(4)) * block;
            (start, at, (w, h))
        })
        .collect()
}

/// The DXGI number of a block-compressed `VkFormat` number.
pub(super) fn dxgi(vk: i32) -> Option<u32> {
    Some(match vk {
        // BC1 RGB and RGBA.
        131 | 133 => 71,
        132 | 134 => 72,
        135 => 74,
        136 => 75,
        137 => 77,
        138 => 78,
        139 => 80,
        140 => 81,
        141 => 83,
        142 => 84,
        143 => 95,
        144 => 96,
        145 => 98,
        146 => 99,
        _ => return None,
    })
}

/// The header of a DDS file with the DX10 part, 148 bytes, for `levels` levels of `VkFormat` number `vk`.
pub(super) fn header(vk: i32, width: u32, height: u32, levels: u32, first_level_bytes: u32) -> Option<Vec<u8>> {
    let format = dxgi(vk)?;
    let mut w = [0u32; 37];
    w[0] = u32::from_le_bytes(*b"DDS ");
    w[1] = 124;
    // Caps, height, width, pixel format, mip count, linear size.
    w[2] = 0x000A_1007;
    (w[3], w[4], w[5], w[7]) = (height, width, first_level_bytes, levels);
    (w[19], w[20], w[21]) = (32, 4, u32::from_le_bytes(*b"DX10"));
    // Complex, texture, mip map.
    w[27] = 0x0040_1008;
    // 2D, one layer.
    (w[32], w[33], w[35]) = (format, 3, 1);
    Some(w.iter().flat_map(|x| x.to_le_bytes()).collect())
}

/// One line a level: hash, share of zero blocks. Two runs are compared by it, and an empty lower level is seen without opening the file.
pub(super) fn levels_line(bytes: &[u8], width: u32, height: u32, levels: u32, block: u64) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (l, (start, end, (w, h))) in chain(width, height, levels, block).into_iter().enumerate() {
        let Some(level) = bytes.get(start as usize..end as usize) else { break };
        let blocks = level.chunks_exact(block as usize);
        let (n, zero) = (blocks.len(), blocks.filter(|b| b.iter().all(|&x| x == 0)).count());
        let _ = writeln!(out, "  level {l} {w}x{h} hash={:016x} zero_blocks={zero}/{n}", xxhash_rust::xxh3::xxh3_64(level));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_lie_as_in_a_dds_file() {
        assert_eq!(chain(16, 8, 5, 8), [(0, 64, (16, 8)), (64, 80, (8, 4)), (80, 88, (4, 2)), (88, 96, (2, 1)), (96, 104, (1, 1))]);
        assert_eq!(chain(5, 9, 1, 16), [(0, 96, (5, 9))]);
    }

    #[test]
    fn a_header_names_the_format_and_every_level() {
        let h = header(146, 512, 256, 10, 65536 * 2).unwrap();
        let word = |i: usize| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!((h.len(), &h[..4], &h[84..88]), (148, &b"DDS "[..], &b"DX10"[..]));
        assert_eq!((word(3), word(4), word(5), word(7), word(32)), (256, 512, 131_072, 10, 99));
        assert!(header(37, 4, 4, 1, 64).is_none());
    }

    #[test]
    fn an_empty_lower_level_is_told_from_a_good_first_one() {
        let mut bytes = vec![7u8; 64];
        bytes.extend([0; 16]);
        let lines = levels_line(&bytes, 16, 8, 2, 8);
        assert!(lines.contains("level 0 16x8") && lines.contains("zero_blocks=0/8"), "{lines}");
        assert!(lines.contains("level 1 8x4") && lines.contains("zero_blocks=2/2"), "{lines}");
    }
}
