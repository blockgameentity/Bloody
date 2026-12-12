//! Glyph atlas packing and binary disk cache for the 2D overlay.
//!
//! Packs printable ASCII (`0x20..=0x7E`) plus a padded solid white texel block
//! (for untextured solid rectangles) into a single `R8_UNORM` atlas. When a
//! cache directory is provided, the rasterized atlas is persisted to
//! `overlay-atlas-v1.bin` so subsequent launches skip rasterization.

use std::path::{Path, PathBuf};

use super::glyphs;

/// First and last ASCII codepoints packed into the atlas (`0x20..=0x7E`).
pub const FIRST_CHAR: u8 = 0x20;
pub const LAST_CHAR: u8 = 0x7E;
pub const GLYPH_COUNT: usize = (LAST_CHAR - FIRST_CHAR + 1) as usize;

/// Default rasterization height in pixels (crisp at 1080p and 4K).
pub const DEFAULT_PIXEL_HEIGHT: u32 = 28;

const ATLAS_WIDTH: u32 = 512;
const ATLAS_HEIGHT: u32 = 512;
const CACHE_MAGIC: &[u8; 8] = b"VOVLATL1";

/// Metrics and normalized atlas UVs for one ASCII glyph.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GlyphMetrics {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub width: f32,
    pub height: f32,
    pub bearing_x: f32,
    pub bearing_y: f32,
    pub advance: f32,
}

/// Which typeface populated a [`GlyphAtlas`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontSource {
    BuiltInSans,
    /// The title's own UI font (`title_font`), by its movie's font name.
    TitleUi(String),
}

/// CPU-side R8 glyph atlas ready to upload once to Vulkan on first overlay draw.
#[derive(Clone, Debug)]
pub struct GlyphAtlas {
    pub width: u32,
    pub height: u32,
    pub pixel_height: u32,
    pub line_height: f32,
    pub white_uv: (f32, f32),
    pub glyphs: [GlyphMetrics; GLYPH_COUNT],
    pub pixels: Vec<u8>,
    pub source: FontSource,
    /// The body face ([`Face::Body`]) when the atlas holds two; `None` draws it with the main face.
    pub body: Option<Box<[GlyphMetrics; GLYPH_COUNT]>>,
}

/// Which of the atlas's faces a text is set in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Face {
    /// The main face: the title's condensed display face (headings, prompts, labels).
    #[default]
    Display,
    /// The title's text face (list entries, body copy), when loaded.
    Body,
}

impl GlyphAtlas {
    /// Builds the default built-in atlas at [`DEFAULT_PIXEL_HEIGHT`].
    pub fn build_default() -> Self {
        Self::build(DEFAULT_PIXEL_HEIGHT)
    }

    /// Loads the cached atlas from `cache_dir/overlay-atlas-v1.bin` if valid,
    /// otherwise builds it and writes the cache file best-effort.
    pub fn load_or_build(cache_dir: Option<&Path>, pixel_height: u32) -> Self {
        // The title's own font, when `VICTORY_UI_FONT_CAPTURE` left one in the cache.
        if let Some(atlas) = super::title_font::default_dir()
            .and_then(|d| super::title_font::load_atlas(&d, pixel_height))
        {
            return atlas;
        }
        if let Some(dir) = cache_dir {
            let path = cache_file(dir);
            if let Some(loaded) = Self::load_cache(&path, pixel_height) {
                return loaded;
            }
            let built = Self::build(pixel_height);
            let _ = built.save_cache(&path);
            return built;
        }
        Self::build(pixel_height)
    }

    /// Rasterizes all 95 printable ASCII glyphs into a `512x512` R8 atlas.
    pub fn build(pixel_height: u32) -> Self {
        Self::build_from(pixel_height, FontSource::BuiltInSans, |ch| {
            glyphs::rasterize_builtin(ch, pixel_height)
        })
    }

    /// Packs the glyphs `raster` makes for printable ASCII into an atlas.
    pub fn build_from(
        pixel_height: u32,
        source: FontSource,
        raster: impl Fn(char) -> glyphs::RasterizedGlyph,
    ) -> Self {
        Self::build_faces(pixel_height, source, raster, None::<fn(char) -> glyphs::RasterizedGlyph>)
    }

    /// Like [`Self::build_from`], with a second face ([`Face::Body`]) packed
    /// beside the first when `body` is given.
    pub fn build_faces(
        pixel_height: u32,
        source: FontSource,
        raster: impl Fn(char) -> glyphs::RasterizedGlyph,
        body: Option<impl Fn(char) -> glyphs::RasterizedGlyph>,
    ) -> Self {
        let mut p = Packer::new(ATLAS_WIDTH, ATLAS_HEIGHT);
        let glyphs = p.face(raster);
        let body = body.map(|b| Box::new(p.face(b)));
        Self {
            width: p.width,
            height: p.height,
            pixel_height,
            line_height: (pixel_height as f32 * 1.25).round(),
            white_uv: (3.0 / p.width as f32, 3.0 / p.height as f32),
            glyphs,
            pixels: p.pixels,
            source,
            body,
        }
    }


    /// Looks up metrics for `ch`: typographic characters the UI text uses
    /// (`·`, `—`, `…`, curly quotes, arrows) are drawn as their ASCII
    /// look-alikes ([`ascii_stand_in`]), anything else outside ASCII as `'?'`.
    pub fn glyph(&self, ch: char) -> GlyphMetrics {
        self.glyph_in(Face::Display, ch)
    }

    /// [`Self::glyph`] in `face` (the main face when the atlas has no body face).
    pub fn glyph_in(&self, face: Face, ch: char) -> GlyphMetrics {
        let set = match (face, &self.body) {
            (Face::Body, Some(b)) => &**b,
            _ => &self.glyphs,
        };
        let code = ascii_stand_in(ch) as u32;
        if (u32::from(FIRST_CHAR)..=u32::from(LAST_CHAR)).contains(&code) {
            set[(code - u32::from(FIRST_CHAR)) as usize]
        } else {
            set[(b'?' - FIRST_CHAR) as usize]
        }
    }

    /// Measures the pixel width of `text` at `scale`.
    pub fn measure_width(&self, text: &str, scale: f32) -> f32 {
        self.measure_in(Face::Display, text, scale)
    }

    /// [`Self::measure_width`] in `face`.
    pub fn measure_in(&self, face: Face, text: &str, scale: f32) -> f32 {
        text.chars().map(|ch| self.glyph_in(face, ch).advance * scale).sum()
    }

    /// Saves the rasterized atlas to `path` atomically (best-effort).
    pub fn save_cache(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut buf = Vec::with_capacity(32 + GLYPH_COUNT * 36 + self.pixels.len());
        buf.extend_from_slice(CACHE_MAGIC);
        buf.extend_from_slice(&self.width.to_le_bytes());
        buf.extend_from_slice(&self.height.to_le_bytes());
        buf.extend_from_slice(&self.pixel_height.to_le_bytes());
        buf.extend_from_slice(&self.line_height.to_le_bytes());
        buf.extend_from_slice(&self.white_uv.0.to_le_bytes());
        buf.extend_from_slice(&self.white_uv.1.to_le_bytes());
        for g in &self.glyphs {
            for f in [
                g.u0,
                g.v0,
                g.u1,
                g.v1,
                g.width,
                g.height,
                g.bearing_x,
                g.bearing_y,
                g.advance,
            ] {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        buf.extend_from_slice(&self.pixels);
        let tmp = path.with_extension("bin.tmp");
        std::fs::write(&tmp, &buf)?;
        std::fs::rename(&tmp, path)
    }

    /// Loads a cached atlas from `path` if the header and `pixel_height` match.
    pub fn load_cache(path: &Path, expected_pixel_height: u32) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        let header_len = 8 + 6 * 4 + GLYPH_COUNT * 9 * 4;
        if data.len() < header_len || &data[..8] != CACHE_MAGIC {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap_or([0; 4]));
        let f32_at = |o: usize| f32::from_le_bytes(data[o..o + 4].try_into().unwrap_or([0; 4]));
        let width = u32_at(8);
        let height = u32_at(12);
        let pixel_height = u32_at(16);
        if pixel_height != expected_pixel_height {
            return None;
        }
        let expected_pixels = (width as usize).checked_mul(height as usize)?;
        if data.len() != header_len + expected_pixels {
            return None;
        }
        let line_height = f32_at(20);
        let white_uv = (f32_at(24), f32_at(28));
        let mut glyphs = [GlyphMetrics::default(); GLYPH_COUNT];
        let mut off = 32;
        for g in &mut glyphs {
            *g = GlyphMetrics {
                u0: f32_at(off),
                v0: f32_at(off + 4),
                u1: f32_at(off + 8),
                v1: f32_at(off + 12),
                width: f32_at(off + 16),
                height: f32_at(off + 20),
                bearing_x: f32_at(off + 24),
                bearing_y: f32_at(off + 28),
                advance: f32_at(off + 32),
            };
            off += 36;
        }
        let pixels = data[header_len..].to_vec();
        Some(Self {
            width,
            height,
            pixel_height,
            line_height,
            white_uv,
            glyphs,
            pixels,
            source: FontSource::BuiltInSans,
            body: None,
        })
    }
}


/// Shelf packer of the atlas: a white block at the top left, then glyph rows.
struct Packer {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    x: u32,
    y: u32,
    row_h: u32,
}

impl Packer {
    fn new(width: u32, height: u32) -> Self {
        let mut pixels = vec![0u8; (width * height) as usize];
        // 4x4 solid white block at (1, 1)..(5, 5) with 1px transparent border
        // so linear filtering at `white_uv` always reads 1.0.
        for y in 1..5 {
            for x in 1..5 {
                pixels[(y * width + x) as usize] = 255;
            }
        }
        Self { width, height, pixels, x: 8, y: 2, row_h: 0 }
    }

    /// Packs printable ASCII from `raster`; glyphs that do not fit keep only their advance.
    fn face(&mut self, raster: impl Fn(char) -> glyphs::RasterizedGlyph) -> [GlyphMetrics; GLYPH_COUNT] {
        const PAD: u32 = 2;
        let mut out = [GlyphMetrics::default(); GLYPH_COUNT];
        for (idx, slot) in out.iter_mut().enumerate() {
            let g = raster((FIRST_CHAR + idx as u8) as char);
            slot.advance = g.advance;
            if g.width == 0 || g.height == 0 {
                continue;
            }
            if self.x + g.width + PAD > self.width {
                self.x = 2;
                self.y += self.row_h + PAD;
                self.row_h = 0;
            }
            if self.y + g.height + PAD > self.height {
                continue;
            }
            for gy in 0..g.height {
                let dst = ((self.y + gy) * self.width + self.x) as usize;
                let src = (gy * g.width) as usize;
                self.pixels[dst..dst + g.width as usize].copy_from_slice(&g.pixels[src..src + g.width as usize]);
            }
            let (w, h) = (self.width as f32, self.height as f32);
            *slot = GlyphMetrics {
                u0: self.x as f32 / w,
                v0: self.y as f32 / h,
                u1: (self.x + g.width) as f32 / w,
                v1: (self.y + g.height) as f32 / h,
                width: g.width as f32,
                height: g.height as f32,
                bearing_x: g.bearing_x,
                bearing_y: g.bearing_y,
                advance: g.advance,
            };
            self.x += g.width + PAD;
            self.row_h = self.row_h.max(g.height);
        }
        out
    }
}

fn cache_file(dir: &Path) -> PathBuf {
    dir.join("overlay-atlas-v1.bin")
}

/// The ASCII character drawn for `ch`. The atlas holds printable ASCII only,
/// and UI strings use a few typographic characters ("Preparing shaders · 495
/// of 2,324" drew every `·` as `?`).
pub fn ascii_stand_in(ch: char) -> char {
    match ch {
        '·' | '•' | '‧' | '∙' | '–' | '—' | '‒' | '−' => '-',
        '…' => '.',
        '‘' | '’' | '‚' | '′' => '\'',
        '“' | '”' | '„' | '″' => '"',
        '→' | '›' | '»' => '>',
        '←' | '‹' | '«' => '<',
        '×' => 'x',
        '\u{a0}' | '\u{2009}' | '\u{202f}' => ' ',
        _ => ch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_covers_all_printable_ascii_and_roundtrips_cache() {
        let atlas = GlyphAtlas::build_default();
        assert_eq!(atlas.pixels.len(), (atlas.width * atlas.height) as usize);
        // Solid white texel at (3, 3) is 255.
        assert_eq!(atlas.pixels[(3 * atlas.width + 3) as usize], 255);
        for code in FIRST_CHAR..=LAST_CHAR {
            let ch = code as char;
            let m = atlas.glyph(ch);
            assert!(m.advance > 0.0, "advance must be positive for {ch:?}");
            if ch != ' ' {
                assert!(m.width > 0.0 && m.height > 0.0, "non-empty box for {ch:?}");
                assert!(m.u0 >= 0.0 && m.u1 <= 1.0 && m.u0 < m.u1);
                assert!(m.v0 >= 0.0 && m.v1 <= 1.0 && m.v0 < m.v1);
            }
        }
        assert!(atlas.measure_width("Hello 120 FPS", 1.0) > 60.0);

        let dir = tempfile::tempdir().expect("tempdir");
        let loaded = GlyphAtlas::load_or_build(Some(dir.path()), DEFAULT_PIXEL_HEIGHT);
        let cached = GlyphAtlas::load_or_build(Some(dir.path()), DEFAULT_PIXEL_HEIGHT);
        assert_eq!(loaded.glyphs, cached.glyphs);
        assert_eq!(loaded.pixels, cached.pixels);
    }

    #[test]
    fn ui_punctuation_is_drawn_as_its_ascii_look_alike_not_a_question_mark() {
        let atlas = GlyphAtlas::build_default();
        let question = atlas.glyph('?');
        for (ch, like) in [('·', '-'), ('—', '-'), ('…', '.'), ('’', '\''), ('→', '>')] {
            assert_eq!(atlas.glyph(ch), atlas.glyph(like), "{ch:?}");
            assert_ne!(atlas.glyph(ch), question, "{ch:?}");
        }
        assert_eq!(atlas.glyph('漢'), question, "unknown characters stay '?'");
    }

    #[test]
    fn contour_rasterizer_fills_interior_and_leaves_exterior_zero() {
        let square = vec![vec![(2.0, 2.0), (14.0, 2.0), (14.0, 14.0), (2.0, 14.0)]];
        let bmp = glyphs::rasterize_contours(&square, 16, 16);
        assert_eq!(bmp[0], 0);
        assert_eq!(bmp[8 * 16 + 8], 255);
    }
}
