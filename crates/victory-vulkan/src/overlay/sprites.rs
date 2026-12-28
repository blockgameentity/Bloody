//! RGBA image sprites for the overlay (controller diagrams, button prompts).
//!
//! The app decodes its PNGs on the CPU, packs them with [`SpriteSheet::pack`]
//! and installs the sheet once ([`install_sprites`]); the presenter uploads it
//! beside the glyph atlas the first time an overlay is drawn. A sprite quad
//! carries `u >= 2.0` so the overlay shader samples the sheet (`overlay.frag`).

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::RwLock;

use super::{Color, OverlayDrawList, Quad};

/// A packed image: UVs already carry the `+2.0` that selects the sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sprite {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    /// Native size in pixels.
    pub w: f32,
    pub h: f32,
}

/// All sprites in one `RGBA8` image.
#[derive(Debug, Default)]
pub struct SpriteSheet {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    entries: HashMap<String, Sprite>,
}

/// One decoded image to pack: name, size, straight-alpha RGBA bytes.
pub struct SpriteImage<'a> {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

const SHEET_W: u32 = 1024;

impl SpriteSheet {
    /// Shelf-packs `images` (tallest first) with a 2 px gutter into a
    /// `1024 x pow2` sheet. Fully transparent pixels take their neighbours'
    /// colour so bilinear edges do not darken.
    pub fn pack(images: &[SpriteImage<'_>]) -> Self {
        let mut order: Vec<&SpriteImage<'_>> = images.iter().filter(|i| i.width > 0 && i.width <= SHEET_W - 4).collect();
        order.sort_by(|a, b| b.height.cmp(&a.height).then(a.name.cmp(&b.name)));
        let (mut x, mut y, mut row_h) = (2u32, 2u32, 0u32);
        let mut placed = Vec::new();
        for img in &order {
            if x + img.width + 2 > SHEET_W {
                x = 2;
                y += row_h + 2;
                row_h = 0;
            }
            placed.push((img, x, y));
            x += img.width + 2;
            row_h = row_h.max(img.height);
        }
        let height = (y + row_h + 2).next_power_of_two().max(8);
        let mut rgba = vec![0u8; (SHEET_W * height * 4) as usize];
        let mut entries = HashMap::new();
        for (img, px, py) in placed {
            for row in 0..img.height {
                let src = (row * img.width * 4) as usize;
                let dst = (((py + row) * SHEET_W + px) * 4) as usize;
                rgba[dst..dst + img.width as usize * 4].copy_from_slice(&img.rgba[src..src + img.width as usize * 4]);
            }
            bleed(&mut rgba, px, py, img.width, img.height);
            entries.insert(
                img.name.clone(),
                Sprite {
                    u0: 2.0 + px as f32 / SHEET_W as f32,
                    v0: py as f32 / height as f32,
                    u1: 2.0 + (px + img.width) as f32 / SHEET_W as f32,
                    v1: (py + img.height) as f32 / height as f32,
                    w: img.width as f32,
                    h: img.height as f32,
                },
            );
        }
        Self { width: SHEET_W, height, rgba, entries }
    }

    pub fn get(&self, name: &str) -> Option<Sprite> {
        self.entries.get(name).copied()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Gives transparent pixels the average colour of their opaque neighbours.
fn bleed(rgba: &mut [u8], x0: u32, y0: u32, w: u32, h: u32) {
    let at = |x: u32, y: u32| (((y0 + y) * SHEET_W + x0 + x) * 4) as usize;
    let copy = rgba.to_vec();
    for y in 0..h {
        for x in 0..w {
            if copy[at(x, y) + 3] != 0 {
                continue;
            }
            let (mut sum, mut n) = ([0u32; 3], 0u32);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let i = at(nx as u32, ny as u32);
                if copy[i + 3] != 0 {
                    for c in 0..3 {
                        sum[c] += u32::from(copy[i + c]);
                    }
                    n += 1;
                }
            }
            if let [Some(r), Some(g), Some(b)] = sum.map(|c| c.checked_div(n)) {
                let i = at(x, y);
                rgba[i] = r as u8;
                rgba[i + 1] = g as u8;
                rgba[i + 2] = b as u8;
            }
        }
    }
}

static SHEET: RwLock<Option<Arc<SpriteSheet>>> = RwLock::new(None);

/// Installs the sheet the presenter will upload (before the first overlay frame).
pub fn install_sprites(sheet: SpriteSheet) {
    *SHEET.write() = Some(Arc::new(sheet));
}

/// The installed sheet, if any.
pub fn installed_sheet() -> Option<Arc<SpriteSheet>> {
    SHEET.read().clone()
}

/// Looks up an installed sprite by name (e.g. `xbox/a`, `ps5/diagram`).
pub fn sprite(name: &str) -> Option<Sprite> {
    SHEET.read().as_ref()?.get(name)
}

impl OverlayDrawList {
    /// Draws `sprite` stretched into `(x, y, w, h)`, multiplied by `tint`
    /// (white leaves the image as it is).
    pub fn push_sprite(&mut self, sprite: &Sprite, x: f32, y: f32, w: f32, h: f32, tint: Color) {
        if w <= 0.0 || h <= 0.0 || tint.a <= 0.0 {
            return;
        }
        self.quads.push(Quad { x, y, w, h, u0: sprite.u0, v0: sprite.v0, u1: sprite.u1, v1: sprite.v1, color: tint });
    }

    /// Draws `sprite` centred at `(cx, cy)` fitted into a `size` square.
    pub fn push_sprite_centered(&mut self, sprite: &Sprite, cx: f32, cy: f32, size: f32) {
        let k = size / sprite.w.max(sprite.h);
        let (w, h) = (sprite.w * k, sprite.h * k);
        self.push_sprite(sprite, cx - w * 0.5, cy - h * 0.5, w, h, Color::rgba(1.0, 1.0, 1.0, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_places_every_image_without_overlap_and_marks_sheet_uvs() {
        let a = vec![255u8; 64 * 64 * 4];
        let b = vec![128u8; 700 * 400 * 4];
        let imgs = [
            SpriteImage { name: "big".into(), width: 700, height: 400, rgba: &b },
            SpriteImage { name: "a".into(), width: 64, height: 64, rgba: &a },
            SpriteImage { name: "b".into(), width: 64, height: 64, rgba: &a },
        ];
        let s = SpriteSheet::pack(&imgs);
        assert_eq!(s.len(), 3);
        assert!(s.height.is_power_of_two());
        let rects: Vec<_> = ["big", "a", "b"]
            .iter()
            .map(|n| {
                let e = s.get(n).unwrap();
                assert!(e.u0 >= 2.0 && e.u1 <= 3.0 && e.v1 <= 1.0);
                ((e.u0 - 2.0) * s.width as f32, e.v0 * s.height as f32, e.w, e.h)
            })
            .collect();
        for i in 0..rects.len() {
            for j in i + 1..rects.len() {
                let (p, q) = (rects[i], rects[j]);
                let apart = p.0 + p.2 <= q.0 || q.0 + q.2 <= p.0 || p.1 + p.3 <= q.1 || q.1 + q.3 <= p.1;
                assert!(apart, "{p:?} overlaps {q:?}");
            }
        }
    }

    #[test]
    fn transparent_pixels_take_their_neighbours_colour() {
        let mut px = vec![0u8; 3 * 4];
        px[0..4].copy_from_slice(&[200, 100, 50, 255]);
        let s = SpriteSheet::pack(&[SpriteImage { name: "x".into(), width: 3, height: 1, rgba: &px }]);
        let e = s.get("x").unwrap();
        let (x, y) = (((e.u0 - 2.0) * s.width as f32) as u32 + 1, (e.v0 * s.height as f32) as u32);
        let i = ((y * s.width + x) * 4) as usize;
        assert_eq!(&s.rgba[i..i + 4], &[200, 100, 50, 0]);
    }
}
