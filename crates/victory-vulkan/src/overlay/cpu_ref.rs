//! CPU reference of the overlay pipeline (`presenter/overlay.frag`): draws an
//! [`OverlayDrawList`] over a background into RGBA8, so layouts can be looked
//! at as PNGs in tests without a GPU.
//!
//! Same rules as the shader: a quad with `u >= 2` samples the sprite sheet at
//! `(u - 2, v)` times its colour, every other quad is the colour with alpha
//! times the atlas coverage; bilinear sampling, straight alpha blending in the
//! swapchain's (UNORM, display-encoded) space.

use std::path::Path;

use super::{GlyphAtlas, OverlayDrawList, SpriteSheet};

fn bilinear(w: u32, h: u32, u: f32, v: f32, fetch: impl Fn(u32, u32) -> [f32; 4]) -> [f32; 4] {
    let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let clamp = |a: f32, n: u32| a.clamp(0.0, (n - 1) as f32) as u32;
    let (xa, xb, ya, yb) = (clamp(x0, w), clamp(x0 + 1.0, w), clamp(y0, h), clamp(y0 + 1.0, h));
    let (p00, p10, p01, p11) = (fetch(xa, ya), fetch(xb, ya), fetch(xa, yb), fetch(xb, yb));
    std::array::from_fn(|i| {
        let top = p00[i] + (p10[i] - p00[i]) * fx;
        let bot = p01[i] + (p11[i] - p01[i]) * fx;
        top + (bot - top) * fy
    })
}

/// Draws `list` over `bg` (RGBA8, `w x h`), returning the result.
pub fn render(list: &OverlayDrawList, atlas: &GlyphAtlas, sheet: Option<&SpriteSheet>, w: u32, h: u32, bg: &[u8]) -> Vec<u8> {
    let mut out: Vec<f32> = bg.iter().map(|&b| f32::from(b) / 255.0).collect();
    out.resize((w * h * 4) as usize, 0.0);
    let atlas_px = |x: u32, y: u32| {
        let c = f32::from(atlas.pixels[(y * atlas.width + x) as usize]) / 255.0;
        [c; 4]
    };
    for q in &list.quads {
        let sprite = q.u0 >= 2.0;
        let (x0, y0) = (q.x.max(0.0), q.y.max(0.0));
        let (x1, y1) = ((q.x + q.w).min(w as f32), (q.y + q.h).min(h as f32));
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        for py in y0.floor() as u32..y1.ceil() as u32 {
            // Pixel-centre coverage of the quad (the rasteriser's rule), plus
            // fractional edge coverage so sub-pixel quads still show.
            let cy = ((py as f32 + 1.0).min(y1) - (py as f32).max(y0)).clamp(0.0, 1.0);
            for px in x0.floor() as u32..x1.ceil() as u32 {
                let cx = ((px as f32 + 1.0).min(x1) - (px as f32).max(x0)).clamp(0.0, 1.0);
                let edge = cx * cy;
                if edge <= 0.0 {
                    continue;
                }
                let tu = ((px as f32 + 0.5 - q.x) / q.w).clamp(0.0, 1.0);
                let tv = ((py as f32 + 0.5 - q.y) / q.h).clamp(0.0, 1.0);
                let (u, v) = (q.u0 + (q.u1 - q.u0) * tu, q.v0 + (q.v1 - q.v0) * tv);
                let c = [q.color.r, q.color.g, q.color.b, q.color.a];
                let src = if sprite {
                    let Some(s) = sheet else { continue };
                    let t = bilinear(s.width, s.height, u - 2.0, v, |x, y| {
                        let i = ((y * s.width + x) * 4) as usize;
                        std::array::from_fn(|k| f32::from(s.rgba[i + k]) / 255.0)
                    });
                    [t[0] * c[0], t[1] * c[1], t[2] * c[2], t[3] * c[3]]
                } else {
                    let cov = bilinear(atlas.width, atlas.height, u, v, atlas_px)[0];
                    [c[0], c[1], c[2], c[3] * cov]
                };
                let a = src[3] * edge;
                let i = ((py * w + px) * 4) as usize;
                for k in 0..3 {
                    out[i + k] = src[k] * a + out[i + k] * (1.0 - a);
                }
                out[i + 3] = a + out[i + 3] * (1.0 - a);
            }
        }
    }
    out.iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect()
}

/// A flat background of one colour.
pub fn flat(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    rgba.iter().copied().cycle().take((w * h * 4) as usize).collect()
}

/// Reads a PNG as RGBA8 scaled (nearest) to `w x h`; `None` if unreadable.
pub fn background(path: &Path, w: u32, h: u32) -> Option<Vec<u8>> {
    let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).ok()?));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info().ok()?;
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).ok()?;
    let ch = info.color_type.samples();
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let sx = (x as u64 * u64::from(info.width) / u64::from(w)) as usize;
            let sy = (y as u64 * u64::from(info.height) / u64::from(h)) as usize;
            let i = (sy * info.width as usize + sx) * ch;
            let p = &buf[i..i + ch];
            out.extend_from_slice(&match ch {
                4 => [p[0], p[1], p[2], 255],
                3 => [p[0], p[1], p[2], 255],
                2 => [p[0], p[0], p[0], 255],
                _ => [p[0], p[0], p[0], 255],
            });
        }
    }
    Some(out)
}

/// Reads a PNG as straight-alpha RGBA8 at its own size.
pub fn read_png_rgba(path: &Path) -> Option<super::swf_render::Image> {
    let mut dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path).ok()?));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info().ok()?;
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf.as_chunks::<2>().0.iter().flat_map(|&[g, a]| [g, g, g, a]).collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => return None,
    };
    Some(super::swf_render::Image { width: info.width, height: info.height, rgba })
}

/// Writes RGBA8 as a PNG.
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(std::io::Error::other)?;
    wr.write_image_data(rgba).map_err(std::io::Error::other)
}

/// Where tests write their renders: `$OVERLAY_RENDER_DIR`, else `<workspace>/target/overlay-renders`.
pub fn render_dir() -> std::path::PathBuf {
    std::env::var_os("OVERLAY_RENDER_DIR").map(Into::into).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/overlay-renders")
    })
}
