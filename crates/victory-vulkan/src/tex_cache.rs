//! P11.2: Native driver-tiled texture cache (`VK_HOST_IMAGE_COPY_MEMCPY`).
//!
//! Keys cached driver-tiled texture bytes by the adapter's
//! `optimalTilingLayoutUUID` (Vulkan 1.4 `VkPhysicalDeviceHostImageCopyProperties`)
//! plus DirectStorage P7 provenance `(file_id, file_offset, dst_size, bc_fmt)`,
//! so driver upgrades automatically invalidate stale native layouts.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ash::vk;

use crate::device::Device;

/// Whether P11.2 native texture caching is enabled (default ON;
/// `VICTORY_NATIVE_TEX_CACHE=0` opts out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_NATIVE_TEX_CACHE").is_some_and(|v| v == "0"))
}

/// Content + driver-layout key for one native-tiled texture blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexCacheKey {
    pub layout_uuid: [u8; 16],
    pub file_id: u64,
    pub file_offset: u64,
    pub dst_size: u32,
    pub bc_fmt: u8,
}

impl TexCacheKey {
    /// Deterministic 64-bit FNV-1a key hex string for the provenance fields.
    pub fn hex_key(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &self.file_id.to_le_bytes());
        mix(&mut h, &self.file_offset.to_le_bytes());
        mix(&mut h, &self.dst_size.to_le_bytes());
        mix(&mut h, &[self.bc_fmt]);
        format!("{h:016x}")
    }

    /// Subdirectory stamped with the driver's 16-byte `optimalTilingLayoutUUID`.
    pub fn uuid_dir(&self) -> String {
        let mut out = String::with_capacity(43);
        out.push_str("native-tex-");
        for b in self.layout_uuid {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    fn path_in(&self, root: &Path) -> PathBuf {
        let key = self.hex_key();
        root.join(self.uuid_dir())
            .join(&key[..2])
            .join(format!("{key}.bin"))
    }
}

/// Queries the adapter's `optimalTilingLayoutUUID` from Vulkan 1.4
/// `VkPhysicalDeviceHostImageCopyProperties`.
pub fn optimal_tiling_uuid(device: &Device) -> [u8; 16] {
    let mut hic = vk::PhysicalDeviceHostImageCopyProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut hic).cast(),
        ..Default::default()
    };
    // SAFETY: `physical()` belongs to `instance()`, and `hic` outlives the call.
    unsafe {
        device
            .instance()
            .get_physical_device_properties2(device.physical(), &mut props2);
    }
    hic.optimal_tiling_layout_uuid
}

/// Loads cached driver-tiled bytes for `key` under `root`, if present.
pub fn load(root: &Path, key: &TexCacheKey) -> Option<Vec<u8>> {
    if !enabled() {
        return None;
    }
    std::fs::read(key.path_in(root)).ok()
}

/// Saves driver-tiled bytes for `key` under `root` atomically (`tmp` + rename).
pub fn save(root: &Path, key: &TexCacheKey, bytes: &[u8]) -> std::io::Result<()> {
    if !enabled() || bytes.is_empty() {
        return Ok(());
    }
    let path = key.path_in(root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_native_tex_cache_and_isolates_driver_uuids() {
        let dir = tempfile::tempdir().expect("tempdir");
        let k1 = TexCacheKey {
            layout_uuid: [0x11; 16],
            file_id: 42,
            file_offset: 8192,
            dst_size: 65536,
            bc_fmt: 7,
        };
        let k2 = TexCacheKey {
            layout_uuid: [0x22; 16],
            ..k1
        };
        save(dir.path(), &k1, b"driver-tiled-v1").expect("save");
        assert_eq!(load(dir.path(), &k1).as_deref(), Some(b"driver-tiled-v1".as_slice()));
        assert_eq!(load(dir.path(), &k2), None, "different driver UUID must miss");
    }
}
