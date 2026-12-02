//! Full-image pixel statistics over decoded 8-bit RGBA frames.
//!
//! A coarse 64x64 grid catches full-screen fills fast, but can miss a small
//! cursor, HUD element, or faint dark gradient. Scanning the full already-
//! decoded RGBA buffer takes only a few milliseconds and reports exact channel
//! min/max, non-background pixel count, and the bounding box of everything that
//! differs from the dominant background colour.

/// Exact per-channel bounds and non-background coverage over every pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PixelStats {
    pub total_pixels: usize,
    pub channel_min: [u8; 4],
    pub channel_max: [u8; 4],
    pub non_common_pixels: usize,
    /// `[min_x, min_y, max_x, max_y]` inclusive, when `non_common_pixels > 0`.
    pub non_common_bbox: Option<[u32; 4]>,
    /// Auto-written cropped PNG path when non-background pixels occupy `< 25%` of the frame.
    pub crop_path: Option<String>,
}

impl Default for PixelStats {
    fn default() -> Self {
        Self {
            total_pixels: 0,
            channel_min: [0; 4],
            channel_max: [0; 4],
            non_common_pixels: 0,
            non_common_bbox: None,
            crop_path: None,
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
            crop_path: None,
        }
    }

    /// Writes a 32-px-padded crop PNG (`<stem>-crop.png`) around `non_common_bbox`
    /// when non-background pixels cover a small region (`0% < pct < 25%`) of a
    /// real frame (`>= 64x64`), so UI elements in a 4K screenshot are legible 1:1.
    pub fn write_crop(
        &mut self,
        source: &std::path::Path,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) {
        let Some([x0, y0, x1, y1]) = self.non_common_bbox else {
            return;
        };
        if width < 64 || height < 64 || self.total_pixels == 0 {
            return;
        }
        let pct = (self.non_common_pixels as f64 * 100.0) / self.total_pixels as f64;
        if pct <= 0.0 || pct >= 25.0 {
            return;
        }
        let pad = 32u32;
        let cx0 = x0.saturating_sub(pad);
        let cy0 = y0.saturating_sub(pad);
        let cx1 = (x1 + pad).min(width - 1);
        let cy1 = (y1 + pad).min(height - 1);
        let cw = cx1 - cx0 + 1;
        let ch = cy1 - cy0 + 1;
        let mut buf = Vec::with_capacity((cw as usize) * (ch as usize) * 4);
        let stride = (width as usize) * 4;
        for y in cy0..=cy1 {
            let start = (y as usize) * stride + (cx0 as usize) * 4;
            let end = start + (cw as usize) * 4;
            if end <= rgba.len() {
                buf.extend_from_slice(&rgba[start..end]);
            }
        }
        let stem = source
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("current");
        let crop_path = source
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join(format!("{stem}-crop.png"));
        let png = victory_vulkan::png::rgba_png(cw, ch, &buf);
        if std::fs::write(&crop_path, png).is_ok() {
            self.crop_path = Some(crop_path.display().to_string());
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
                let mut line = format!(
                    "picture stats {channels} · {} non-bg pixels ({pct:.2}%) bbox ({x0},{y0})..({x1},{y1})",
                    self.non_common_pixels
                );
                if let Some(crop) = self.crop_path.as_deref() {
                    line.push_str(&format!(" · crop {crop}"));
                }
                line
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
        let crop = match self.crop_path.as_deref() {
            Some(p) => format!("\"{}\"", p.replace('\\', "\\\\").replace('"', "\\\"")),
            None => "null".to_owned(),
        };
        format!(
            "\"channel_min\":[{},{},{},{}],\"channel_max\":[{},{},{},{}],\"non_common_pixels\":{},\"non_common_bbox\":{bbox},\"crop_path\":{crop}",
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
