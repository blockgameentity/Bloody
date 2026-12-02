//! Full-image pixel statistics over decoded 8-bit RGBA frames.
//!
//! A coarse 64x64 grid catches full-screen fills fast, but can miss a small
//! cursor, HUD element, or faint dark gradient. Scanning the full already-
//! decoded RGBA buffer takes only a few milliseconds and reports exact channel
//! min/max, non-background pixel count, and the bounding box of everything that
//! differs from the dominant background colour.

/// Exact per-channel bounds and non-background coverage over every pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelStats {
    pub total_pixels: usize,
    pub channel_min: [u8; 4],
    pub channel_max: [u8; 4],
    pub non_common_pixels: usize,
    /// `[min_x, min_y, max_x, max_y]` inclusive, when `non_common_pixels > 0`.
    pub non_common_bbox: Option<[u32; 4]>,
}

impl Default for PixelStats {
    fn default() -> Self {
        Self {
            total_pixels: 0,
            channel_min: [0; 4],
            channel_max: [0; 4],
            non_common_pixels: 0,
            non_common_bbox: None,
        }
    }
}

impl PixelStats {
    /// Scans all `width * height` RGBA pixels relative to `common`.
    pub fn scan(width: u32, height: u32, rgba: &[u8], common: [u8; 4]) -> Self {
        let total = (width as usize).saturating_mul(height as usize);
        if total == 0 || rgba.len() < total * 4 {
            return Self::default();
        }
        let mut cmin = [255u8; 4];
        let mut cmax = [0u8; 4];
        let mut non_common = 0usize;
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let w = width as usize;

        for y in 0..height as usize {
            let row_start = y * w * 4;
            let row = &rgba[row_start..row_start + w * 4];
            for (x, px) in row.chunks_exact(4).enumerate() {
                for ch in 0..4 {
                    let v = px[ch];
                    if v < cmin[ch] {
                        cmin[ch] = v;
                    }
                    if v > cmax[ch] {
                        cmax[ch] = v;
                    }
                }
                if px != common {
                    non_common += 1;
                    let xu = x as u32;
                    let yu = y as u32;
                    if xu < min_x {
                        min_x = xu;
                    }
                    if yu < min_y {
                        min_y = yu;
                    }
                    if xu > max_x {
                        max_x = xu;
                    }
                    if yu > max_y {
                        max_y = yu;
                    }
                }
            }
        }

        Self {
            total_pixels: total,
            channel_min: cmin,
            channel_max: cmax,
            non_common_pixels: non_common,
            non_common_bbox: (non_common > 0).then_some([min_x, min_y, max_x, max_y]),
        }
    }

    /// Report summary line for `report.txt` and terminal output.
    pub fn line(&self) -> String {
        let channels = format!(
            "R[{}..{}] G[{}..{}] B[{}..{}] A[{}..{}]",
            self.channel_min[0],
            self.channel_max[0],
            self.channel_min[1],
            self.channel_max[1],
            self.channel_min[2],
            self.channel_max[2],
            self.channel_min[3],
            self.channel_max[3],
        );
        match self.non_common_bbox {
            Some([x0, y0, x1, y1]) => {
                let pct = if self.total_pixels > 0 {
                    (self.non_common_pixels as f64 * 100.0) / self.total_pixels as f64
                } else {
                    0.0
                };
                format!(
                    "picture stats {channels} · {} non-bg pixels ({pct:.2}%) bbox ({x0},{y0})..({x1},{y1})",
                    self.non_common_pixels
                )
            }
            None => format!("picture stats {channels} · 0 non-bg pixels"),
        }
    }

    /// JSON fields appended inside the `"picture"` object.
    pub fn json_fields(&self) -> String {
        let bbox = match self.non_common_bbox {
            Some([x0, y0, x1, y1]) => format!("[{x0},{y0},{x1},{y1}]"),
            None => "null".to_owned(),
        };
        format!(
            "\"channel_min\":[{},{},{},{}],\"channel_max\":[{},{},{},{}],\"non_common_pixels\":{},\"non_common_bbox\":{bbox}",
            self.channel_min[0],
            self.channel_min[1],
            self.channel_min[2],
            self.channel_min[3],
            self.channel_max[0],
            self.channel_max[1],
            self.channel_max[2],
            self.channel_max[3],
            self.non_common_pixels,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_single_non_background_pixel_and_bbox() {
        let mut rgba = vec![0u8; 4 * 4 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        // Paint pixel (2, 3) faint dark grey.
        let at = (3 * 4 + 2) * 4;
        rgba[at..at + 4].copy_from_slice(&[12, 34, 56, 255]);

        let stats = PixelStats::scan(4, 4, &rgba, [0, 0, 0, 255]);
        assert_eq!(stats.non_common_pixels, 1);
        assert_eq!(stats.non_common_bbox, Some([2, 3, 2, 3]));
        assert_eq!(stats.channel_min, [0, 0, 0, 255]);
        assert_eq!(stats.channel_max, [12, 34, 56, 255]);
        assert!(stats.line().contains("1 non-bg pixels"));
        assert!(stats.line().contains("bbox (2,3)..(2,3)"));
    }
}
