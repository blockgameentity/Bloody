//! Pure-Rust CTA-861 EDID HDR Static Metadata parser and Linux DRM sysfs reader.
//!
//! Reads `/sys/class/drm/card*-*/edid` for connected outputs and extracts the
//! CTA-861-G HDR Static Metadata Data Block (Data Block Collection tag `0x07`,
//! extended tag `0x06`) without ever guessing luminance values.

use std::path::Path;

/// Real display luminance reported by CTA-861 HDR Static Metadata (in nits).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrLuminance {
    /// Minimum mastering/tone-map luminance (cd/m^2).
    pub min_nits: f32,
    /// Peak content luminance (`CV_max`, cd/m^2).
    pub max_nits: f32,
    /// Maximum frame-average luminance (`CV_max_fall`, cd/m^2).
    pub max_frame_avg_nits: f32,
}

impl HdrLuminance {
    /// Converts to the Xbox `XDisplayHdrModeInfo` tuple:
    /// `(min_tone_map_luminance, max_tone_map_luminance, max_full_frame_tone_map_luminance)`.
    pub fn as_tuple(self) -> (f32, f32, f32) {
        (self.min_nits, self.max_nits, self.max_frame_avg_nits)
    }
}

/// Supported electro-optical transfer functions from CTA-861 HDR Static Metadata byte 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EotfSupport {
    pub sdr_gamma: bool,
    pub hdr_gamma: bool,
    pub st2084_pq: bool,
    pub hlg: bool,
}

impl EotfSupport {
    fn from_byte(byte: u8) -> Self {
        Self {
            sdr_gamma: (byte & 0x01) != 0,
            hdr_gamma: (byte & 0x02) != 0,
            st2084_pq: (byte & 0x04) != 0,
            hlg: (byte & 0x08) != 0,
        }
    }
}

/// Verifies the 8-byte EDID 1.x base header and 128-byte modulo-256 checksum.
fn valid_block_checksum(block: &[u8]) -> bool {
    block.len() == 128 && block.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) == 0
}

/// CTA-861-G §7.5.13 max luminance / max frame-average luminance encoding:
/// `50 * 2^(code / 32)` nits for non-zero `code`.
fn decode_max_luminance(code: u8) -> Option<f32> {
    if code == 0 {
        return None;
    }
    Some(50.0 * 2.0_f32.powf(f32::from(code) / 32.0))
}

/// CTA-861-G §7.5.13 min luminance encoding:
/// `max_nits * (code / 255)^2 / 100` nits (0 when `code == 0`).
fn decode_min_luminance(code: u8, max_nits: f32) -> f32 {
    if code == 0 {
        return 0.0;
    }
    let ratio = f32::from(code) / 255.0;
    max_nits * ratio * ratio / 100.0
}

/// Parses HDR10 (SMPTE ST.2084 PQ) static metadata luminance from raw EDID bytes.
///
/// Returns `None` if the EDID is malformed, lacks a CTA-861 extension block
/// (`0x02`) with an HDR Static Metadata Data Block (extended tag `0x06`), does
/// not advertise ST.2084 PQ EOTF support, or omits a non-zero max luminance.
/// Never guesses fallback luminance numbers.
pub fn parse_edid_hdr_luminance(edid: &[u8]) -> Option<HdrLuminance> {
    const EDID_HEADER: [u8; 8] = [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
    if edid.len() < 256 || !edid.starts_with(&EDID_HEADER) || !valid_block_checksum(&edid[..128]) {
        return None;
    }

    let declared_exts = usize::from(edid[126]);
    let available_exts = (edid.len() / 128).saturating_sub(1);
    let ext_count = declared_exts.min(available_exts);

    for ext_idx in 1..=ext_count {
        let block = &edid[ext_idx * 128..(ext_idx + 1) * 128];
        if !valid_block_checksum(block) || block[0] != 0x02 {
            continue;
        }
        // Byte 2 is the offset within the 128-byte block where 18-byte DTDs start.
        // Values <= 4 mean there is no Data Block Collection in this extension.
        let dtd_offset = usize::from(block[2]).min(128);
        if dtd_offset <= 4 {
            continue;
        }
        if let Some(lum) = parse_cta_data_blocks(&block[4..dtd_offset]) {
            return Some(lum);
        }
    }
    None
}

fn parse_cta_data_blocks(collection: &[u8]) -> Option<HdrLuminance> {
    let mut pos = 0;
    while pos < collection.len() {
        let header = collection[pos];
        let tag = (header >> 5) & 0x07;
        let len = usize::from(header & 0x1F);
        pos += 1;
        if pos + len > collection.len() {
            break;
        }
        let payload = &collection[pos..pos + len];
        pos += len;

        // Tag 0x07 = Use Extended Tag; Extended Tag 0x06 = HDR Static Metadata Data Block.
        if tag == 0x07 && payload.len() >= 3 && payload[0] == 0x06 {
            let eotf = EotfSupport::from_byte(payload[1]);
            if !eotf.st2084_pq {
                continue;
            }
            // payload[2] = supported static metadata descriptors bitmask.
            // payload[3] = Desired Content Max Luminance (optional, required by us so we never guess).
            let max_code = *payload.get(3)?;
            let max_nits = decode_max_luminance(max_code)?;
            let max_frame_avg_nits = payload
                .get(4)
                .copied()
                .and_then(decode_max_luminance)
                .unwrap_or(max_nits);
            let min_nits = payload
                .get(5)
                .copied()
                .map_or(0.0, |code| decode_min_luminance(code, max_nits));
            return Some(HdrLuminance {
                min_nits,
                max_nits,
                max_frame_avg_nits,
            });
        }
    }
    None
}

/// Scans a sysfs DRM directory (normally `/sys/class/drm`) for a connected
/// display whose EDID advertises HDR10 ST.2084 luminance.
pub fn parse_sysfs_drm_dir(drm_dir: &Path) -> Option<HdrLuminance> {
    let entries = std::fs::read_dir(drm_dir).ok()?;
    let mut best: Option<HdrLuminance> = None;

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("card") {
            continue;
        }
        let edid_path = path.join("edid");
        if !edid_path.is_file() {
            continue;
        }
        let status_path = path.join("status");
        if let Ok(status) = std::fs::read_to_string(&status_path)
            && status.trim() != "connected"
        {
            continue;
        }
        let Ok(bytes) = std::fs::read(&edid_path) else {
            continue;
        };
        if let Some(lum) = parse_edid_hdr_luminance(&bytes) {
            best = Some(match best {
                Some(prev) if prev.max_nits >= lum.max_nits => prev,
                _ => lum,
            });
        }
    }
    best
}

/// Reads real HDR10 luminance from `/sys/class/drm/card*-*/edid` on Linux.
/// Returns `None` on non-Linux hosts or when no connected display carries HDR10 EDID metadata.
pub fn read_sysfs_hdr_luminance() -> Option<HdrLuminance> {
    #[cfg(target_os = "linux")]
    {
        parse_sysfs_drm_dir(Path::new("/sys/class/drm"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finish_checksum(block: &mut [u8; 128]) {
        block[127] = 0;
        let sum: u8 = block[..127].iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        block[127] = 0u8.wrapping_sub(sum);
    }

    fn build_edid(cta_data_blocks: &[u8]) -> Vec<u8> {
        let mut base = [0u8; 128];
        base[0..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
        base[126] = 1; // one extension block
        finish_checksum(&mut base);

        let mut ext = [0u8; 128];
        ext[0] = 0x02; // CTA-861 extension tag
        ext[1] = 0x03; // revision 3
        let dtd_offset = 4 + cta_data_blocks.len();
        ext[2] = dtd_offset as u8;
        ext[4..dtd_offset].copy_from_slice(cta_data_blocks);
        finish_checksum(&mut ext);

        let mut edid = Vec::with_capacity(256);
        edid.extend_from_slice(&base);
        edid.extend_from_slice(&ext);
        edid
    }

    #[test]
    fn parses_real_cta861_hdr10_edid_luminance() {
        // Extended Tag Block (tag=7, len=6): ext_tag=0x06, EOTF=0x06 (HDR+ST2084),
        // SM=0x01, max_lum=128 (~800 nits: 50*2^(128/32)=800),
        // max_fall=96 (~400 nits: 50*2^(96/32)=400), min_lum=25.
        let hdr_block = [(7 << 5) | 6, 0x06, 0x06, 0x01, 128, 96, 25];
        let edid = build_edid(&hdr_block);

        let lum = parse_edid_hdr_luminance(&edid).expect("HDR10 block should parse");
        assert!((lum.max_nits - 800.0).abs() < 0.01, "max={}", lum.max_nits);
        assert!(
            (lum.max_frame_avg_nits - 400.0).abs() < 0.01,
            "fall={}",
            lum.max_frame_avg_nits
        );
        let expected_min = 800.0 * (25.0_f32 / 255.0).powi(2) / 100.0;
        assert!(
            (lum.min_nits - expected_min).abs() < 0.0005,
            "min={}",
            lum.min_nits
        );
    }

    #[test]
    fn sdr_monitor_without_hdr_static_metadata_returns_none() {
        // Basic CTA-861 Video Data Block only (tag=2, len=2)
        let vdb = [(2 << 5) | 2, 16, 4];
        let edid = build_edid(&vdb);
        assert_eq!(parse_edid_hdr_luminance(&edid), None);
    }

    #[test]
    fn hdr_block_without_st2084_or_max_luminance_never_guesses() {
        // EOTF=0x01 (SDR gamma only, no ST.2084)
        let sdr_only_eotf = [(7 << 5) | 6, 0x06, 0x01, 0x01, 128, 96, 25];
        assert_eq!(parse_edid_hdr_luminance(&build_edid(&sdr_only_eotf)), None);

        // ST.2084 set (0x04), but max_luminance code is 0 (unspecified) -> must return None
        let zero_max_lum = [(7 << 5) | 6, 0x06, 0x04, 0x01, 0, 96, 0];
        assert_eq!(parse_edid_hdr_luminance(&build_edid(&zero_max_lum)), None);
    }

    #[test]
    fn sysfs_drm_scan_respects_connected_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        let disconnected = dir.path().join("card0-HDMI-A-1");
        let connected = dir.path().join("card0-DP-1");
        std::fs::create_dir_all(&disconnected).unwrap();
        std::fs::create_dir_all(&connected).unwrap();

        let high_hdr = build_edid(&[(7 << 5) | 6, 0x06, 0x04, 0x01, 160, 128, 10]);
        let real_hdr = build_edid(&[(7 << 5) | 6, 0x06, 0x04, 0x01, 128, 96, 25]);
        std::fs::write(disconnected.join("status"), "disconnected\n").unwrap();
        std::fs::write(disconnected.join("edid"), &high_hdr).unwrap();
        std::fs::write(connected.join("status"), "connected\n").unwrap();
        std::fs::write(connected.join("edid"), &real_hdr).unwrap();

        let lum = parse_sysfs_drm_dir(dir.path()).expect("connected HDR display found");
        assert!((lum.max_nits - 800.0).abs() < 0.01);
    }
}
