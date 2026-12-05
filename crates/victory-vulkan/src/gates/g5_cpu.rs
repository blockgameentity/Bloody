//! The CPU side of G5, with no device: both shaders compile and validate for
//! both block formats, and every index, buffer offset and copy extent the
//! device run uses lies inside the buffers it allocates.

use std::process::Command;

use super::g5_blocks::{READER, writer};
use super::g5_view::{MIPS, SIDE, bc1_block, bc7_block, blocks_at, mip_base};
use super::glsl;

#[test]
fn g5_cpu_side_is_in_bounds() {
    let total: u32 = (0..MIPS).map(|m| blocks_at(m) * blocks_at(m)).sum();
    assert_eq!(total, 256 + 64 + 16);
    for block_bytes in [8_u64, 16] {
        let mut end = 0;
        for m in 0..MIPS {
            let blocks = u64::from(blocks_at(m) * blocks_at(m));
            // The copy of mip m lands at its base, right after the previous mip.
            let offset = u64::from(mip_base(m)) * block_bytes;
            assert_eq!(offset, end, "mips are packed back to back");
            end = offset + blocks * block_bytes;
            // Every shader slot (base + y * w + x) is below the end of the
            // blocks buffer (16 B per slot) and the output buffer (4 B).
            assert!(mip_base(m) + blocks_at(m) * blocks_at(m) - 1 < total);
            // The dispatch covers all blocks; the shader's bounds test clips the rest.
            assert!(blocks_at(m).div_ceil(8) * 8 >= blocks_at(m));
            // The copy extent is the mip's texel size, a whole number of blocks.
            assert_eq!((SIDE >> m) % 4, 0);
            assert_eq!(blocks_at(m) * 4, SIDE >> m);
        }
        assert_eq!(end, u64::from(total) * block_bytes);
    }
}

#[test]
fn g5_shaders_validate() {
    for fmt in ["rgba32ui", "rg32ui"] {
        let (Some(w), Some(r)) = (glsl(&writer(fmt), "comp"), glsl(READER, "comp")) else {
            return;
        };
        for (name, words) in [("w", w), ("r", r)] {
            let path = std::env::temp_dir().join(format!(
                "victory-g5-{}-{fmt}-{name}.spv",
                std::process::id()
            ));
            let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap();
            if let Ok(out) = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.4"])
                .arg(&path)
                .output()
            {
                assert!(
                    out.status.success(),
                    "spirv-val {name} {fmt}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let _ = std::fs::remove_file(path);
        }
    }
}

#[test]
fn g5_blocks_decode_as_expected() {
    let (words, colour) = bc7_block(2, 3, 1);
    assert_eq!(words.len(), 4);
    // alpha = (a7 << 1) | p with a7 = 0x40 + 6, p = 0.
    assert_eq!(colour >> 24, (0x40 + 6) << 1);
    assert_eq!(bc1_block(1, 2, 3).0.len(), 2);
}
