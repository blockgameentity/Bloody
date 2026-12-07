//! A captured frame as a display shows it, and what changed between two.
//!
//! A title's presented image carries whatever alpha its last pass left: the
//! legal screen's background is `#00000000`, so `current.png` opens as a
//! transparent sheet in a viewer, while the display ignores alpha. And the
//! report's picture numbers did not tell two runs apart: "7,928,230 non-bg
//! pixels" before and after the glyph fix that filled in half the menu text.
//! `shown.png` is the frame with alpha ignored, at half size; under `--diff`
//! the two frames are compared as shown, and `picture-diff.png` marks every
//! pixel that moved.

use std::path::{Path, PathBuf};

/// A channel step smaller than this is noise (dither, a blend rounding).
const THRESHOLD: u8 = 8;

/// What moved between two frames, as shown.
pub struct Moved {
    /// Pixels whose RGB moved by more than [`THRESHOLD`] in any channel.
    pub pixels: u64,
    /// Of how many.
    pub total: u64,
    /// The box around them, `(x0, y0, x1, y1)` inclusive.
    pub bbox: Option<(u32, u32, u32, u32)>,
}

impl Moved {
    /// The report line.
    pub fn line(&self, against: &Path) -> String {
        let share = self.pixels as f64 * 100.0 / self.total.max(1) as f64;
        match self.bbox {
            Some((x0, y0, x1, y1)) => format!(
                "diff picture  {} px moved ({share:.2}%) bbox ({x0},{y0})..({x1},{y1}) against {}; marked in picture-diff.png",
                self.pixels,
                against.display()
            ),
            None => format!("diff picture  no pixel moved against {}", against.display()),
        }
    }
}

/// Golden-frame comparison (`--golden <ref.png>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenDiff {
    pub against: String,
    pub pixels: u64,
    pub total: u64,
    pub bbox: Option<(u32, u32, u32, u32)>,
}

impl GoldenDiff {
    pub fn line(&self) -> String {
        let share = self.pixels as f64 * 100.0 / self.total.max(1) as f64;
        match self.bbox {
            Some((x0, y0, x1, y1)) => format!(
                "golden diff:  {} px moved ({share:.2}%) bbox ({x0},{y0})..({x1},{y1}) against {}; marked in golden-diff.png",
                self.pixels, self.against
            ),
            None => format!("golden diff:  0 px moved against {}", self.against),
        }
    }

    pub fn json(&self) -> String {
        let share = self.pixels as f64 * 100.0 / self.total.max(1) as f64;
        let bbox = match self.bbox {
            Some((x0, y0, x1, y1)) => format!("[{x0},{y0},{x1},{y1}]"),
            None => "null".to_owned(),
        };
        format!(
            "{{\"against\":{},\"px_moved\":{},\"total_px\":{},\"pct\":{share:.4},\"bbox\":{bbox},\"diff_png\":\"golden-diff.png\"}}",
            crate::report::json_quoted(&self.against),
            self.pixels,
            self.total,
        )
    }
}

/// Compares `golden` against `shown` (or `capture` if `golden` matches full
/// capture dimensions), writing `diff_png`.
pub fn compare_golden(
    golden: &Path,
    shown: Option<&Path>,
    capture: &Path,
    diff_png: &Path,
) -> Result<GoldenDiff, String> {
    let moved = match shown {
        Some(shown_path) => match compare(golden, shown_path, diff_png) {
            Ok(m) => m,
            Err(err) if err.contains("not the same frame size") => {
                compare(golden, capture, diff_png)?
            }
            Err(err) => return Err(err),
        },
        None => compare(golden, capture, diff_png)?,
    };
    Ok(GoldenDiff {
        against: golden.display().to_string(),
        pixels: moved.pixels,
        total: moved.total,
        bbox: moved.bbox,
    })
}

/// Decodes a capture.
fn read(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    crate::picture::decode_rgba(&bytes)
}

/// Writes 8-bit RGB pixels as a PNG.
fn write_rgb(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgb).map_err(|e| e.to_string())
}

/// Every second pixel of every second row, alpha dropped: what the display
/// shows, small enough to open.
fn half(
    width: u32,
    height: u32,
    rgba: &[u8],
    mut colour: impl FnMut(usize) -> [u8; 3],
) -> (u32, u32, Vec<u8>) {
    let (w, h) = (width.div_ceil(2), height.div_ceil(2));
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            let at = (y * width + x) as usize;
            debug_assert!(at * 4 + 3 < rgba.len());
            out.extend_from_slice(&colour(at));
        }
    }
    (w, h, out)
}

/// Writes `shown.png` beside the capture: the frame with alpha ignored, at
/// half size. Returns its path.
pub fn write_shown(capture: &Path) -> Result<PathBuf, String> {
    let (width, height, rgba) = read(capture)?;
    let (w, h, rgb) = half(width, height, &rgba, |at| {
        [rgba[at * 4], rgba[at * 4 + 1], rgba[at * 4 + 2]]
    });
    let path = capture.with_file_name("shown.png");
    write_rgb(&path, w, h, &rgb)?;
    Ok(path)
}

/// Compares two captures as shown (RGB only) and writes `diff_png`: the new
/// frame dimmed to a third, every moved pixel magenta, at half size.
pub fn compare(before: &Path, after: &Path, diff_png: &Path) -> Result<Moved, String> {
    let (bw, bh, old) = read(before)?;
    let (width, height, new) = read(after)?;
    if (bw, bh) != (width, height) {
        return Err(format!(
            "{bw}x{bh} against {width}x{height}: not the same frame size"
        ));
    }
    let moved = |at: usize| (0..3).any(|c| old[at * 4 + c].abs_diff(new[at * 4 + c]) > THRESHOLD);
    let (mut pixels, mut bbox) = (0u64, None::<(u32, u32, u32, u32)>);
    for y in 0..height {
        for x in 0..width {
            if moved((y * width + x) as usize) {
                pixels += 1;
                bbox = Some(match bbox {
                    None => (x, y, x, y),
                    Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                });
            }
        }
    }
    // A half-size pixel is marked when any of its four moved, so a one-pixel
    // change is not lost to the sampling.
    let marked = |at: usize| {
        let (x, y) = ((at as u32) % width, (at as u32) / width);
        [(0, 0), (1, 0), (0, 1), (1, 1)].iter().any(|&(dx, dy)| {
            x + dx < width && y + dy < height && moved(((y + dy) * width + x + dx) as usize)
        })
    };
    let (w, h, rgb) = half(width, height, &new, |at| {
        if marked(at) {
            [255, 0, 255]
        } else {
            [new[at * 4] / 3, new[at * 4 + 1] / 3, new[at * 4 + 2] / 3]
        }
    });
    write_rgb(diff_png, w, h, &rgb)?;
    Ok(Moved {
        pixels,
        total: u64::from(width) * u64::from(height),
        bbox,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(dir: &Path, name: &str, pixels: &[[u8; 4]], width: u32) -> PathBuf {
        let path = dir.join(name);
        let file = std::fs::File::create(&path).unwrap();
        let mut e = png::Encoder::new(file, width, pixels.len() as u32 / width);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&pixels.concat())
            .unwrap();
        path
    }

    /// Alpha alone is not a change (the display ignores it); a colour is,
    /// and the box is around it.
    #[test]
    fn alpha_is_ignored_and_a_moved_pixel_is_boxed() {
        let dir = std::env::temp_dir().join(format!("picture-diff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = png(
            &dir,
            "a.png",
            &[
                [0, 0, 0, 0],
                [10, 10, 10, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
            ],
            2,
        );
        let b = png(
            &dir,
            "b.png",
            &[
                [0, 0, 0, 255],
                [10, 10, 10, 255],
                [0, 200, 0, 255],
                [0, 0, 0, 255],
            ],
            2,
        );
        let moved = compare(&a, &b, &dir.join("d.png")).unwrap();
        assert_eq!(moved.pixels, 1);
        assert_eq!(moved.bbox, Some((0, 1, 0, 1)));
        let shown = write_shown(&b).unwrap();
        assert!(shown.exists());
        let golden = compare_golden(&a, Some(&shown), &b, &dir.join("golden-diff.png")).unwrap();
        assert_eq!(golden.pixels, 1);
        assert!(golden.line().starts_with("golden diff:  1 px moved"), "{}", golden.line());
        assert!(golden.json().contains("\"px_moved\":1"), "{}", golden.json());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
