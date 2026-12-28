//! Pixel comparison of two replays' pass targets (`victory replay --ab`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;

pub struct Rgba {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

pub fn read_png(path: &Path) -> anyhow::Result<Rgba> {
    let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    let mut dec = png::Decoder::new(std::io::BufReader::new(file));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    buf.truncate(info.buffer_size());
    let px = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Indexed => anyhow::bail!("{}: indexed png", path.display()),
    };
    Ok(Rgba { w: info.width, h: info.height, px })
}

/// Share of pixels (percent) with any non-zero colour channel; alpha ignored.
pub fn nonzero_percent(img: &Rgba) -> f64 {
    let n = img.px.as_chunks::<4>().0.iter().filter(|p| p[0] | p[1] | p[2] != 0).count();
    100.0 * n as f64 / (img.px.len() / 4).max(1) as f64
}

/// Pixels whose RGB differ, and the diff picture: unchanged pixels dimmed to a quarter, changed ones magenta.
/// `None` when the sizes differ (a diff of different shapes is meaningless).
pub fn diff(a: &Rgba, b: &Rgba) -> Option<(u64, Vec<u8>)> {
    if (a.w, a.h) != (b.w, b.h) {
        return None;
    }
    let mut moved = 0u64;
    let mut out = Vec::with_capacity(a.px.len());
    for (p, q) in a.px.as_chunks::<4>().0.iter().zip(b.px.as_chunks::<4>().0) {
        if p[..3] != q[..3] {
            moved += 1;
            out.extend([255, 0, 255, 255]);
        } else {
            out.extend([q[0] / 4, q[1] / 4, q[2] / 4, 255]);
        }
    }
    Some((moved, out))
}

/// The pass-target PNGs in a replay's output folder, by file name.
pub fn targets(dir: &Path) -> BTreeMap<String, PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter_map(|p| {
            let n = p.file_name()?.to_str()?.to_owned();
            (n.ends_with(".png") && (n.starts_with("pass-") || n == "presented.png")).then_some((n, p))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(px: &[[u8; 4]]) -> Rgba {
        Rgba { w: px.len() as u32, h: 1, px: px.concat() }
    }

    #[test]
    fn nonzero_ignores_alpha_and_diff_marks_changed_pixels() {
        let a = img(&[[0, 0, 0, 255], [9, 0, 0, 0], [0, 0, 0, 0], [4, 4, 4, 255]]);
        assert_eq!(nonzero_percent(&a), 50.0);
        let b = img(&[[0, 0, 0, 0], [9, 0, 0, 255], [1, 0, 0, 0], [4, 4, 4, 255]]);
        let (moved, pic) = diff(&a, &b).unwrap();
        assert_eq!(moved, 1, "alpha-only changes are not moves");
        assert_eq!(&pic[8..12], &[255, 0, 255, 255]);
        assert_eq!(&pic[12..16], &[1, 1, 1, 255]);
        assert!(diff(&a, &img(&[[0; 4]])).is_none());
    }

    #[test]
    fn a_written_png_reads_back() {
        let d = std::env::temp_dir().join(format!("rd-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let png = victory_vulkan::png::rgba_png(2, 1, &[1, 2, 3, 4, 5, 6, 7, 8]);
        std::fs::write(d.join("pass-000-a.png"), png).unwrap();
        std::fs::write(d.join("note.txt"), "x").unwrap();
        let t = targets(&d);
        assert_eq!(t.len(), 1);
        let i = read_png(&t["pass-000-a.png"]).unwrap();
        assert_eq!((i.w, i.h, i.px), (2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]));
        let _ = std::fs::remove_dir_all(&d);
    }
}
