//! Swapping a button's glyph for a key's.
//!
//! A title's button icons are textures: the atlas is a `DXT`/`BCn` block of
//! tiles, and which tile is which button is a table in the title. There are
//! two honest ways to replace one, and this module is the second:
//!
//! 1. **replace the pixels** — decode the tile, draw the key's own glyph into
//!    it, re-encode. Needs a text renderer, a font, and a size that matches;
//!    it cannot be done without the title's atlas in hand.
//! 2. **replace the reference** — the title names the glyph by an id or a
//!    pointer, and pointing every "A" at a tile this crate supplies draws the
//!    keyboard's own art. No decoding, no font, and the atlas is untouched.
//!
//! This module is the second, because it is the one that can be built, tested
//! and shipped without a title: [`Replacement`] pairs a [`Button`] with the
//! image bytes to draw, and [`GlyphPatch`] is the memory write that makes a
//! title use it. The first is a later job, and it needs a font.
//!
//! A replacement is `RGBA8` at a square size the caller picks. The console's
//! own icons are 64x64 in the games measured so far, so that is the default.

use crate::button::Button;

/// One button's new art.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replacement {
    pub button: Button,
    /// Square edge, in pixels.
    pub size: u32,
    /// `size * size * 4` bytes, RGBA8.
    pub pixels: Vec<u8>,
}

/// Why a replacement is not a usable image.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GlyphError {
    #[error("{size}x{size} needs {} bytes of RGBA8, and {got} were given", size * size * 4)]
    WrongLength { size: u32, got: usize },
    #[error("a glyph has to have an edge, not 0x0")]
    Empty,
    #[error("a glyph is at most 1024x1024, and {0} is larger")]
    TooLarge(u32),
}

impl Replacement {
    /// The size the console's own icons use.
    pub const DEFAULT_SIZE: u32 = 64;
    /// The largest edge this crate will accept: a button glyph, not a texture.
    pub const MAX: u32 = 1024;

    /// A replacement from RGBA8 pixels.
    pub fn new(button: Button, size: u32, pixels: Vec<u8>) -> Result<Replacement, GlyphError> {
        if size == 0 {
            return Err(GlyphError::Empty);
        }
        if size > Replacement::MAX {
            return Err(GlyphError::TooLarge(size));
        }
        let need = (size as usize)
            .checked_mul(size as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(GlyphError::TooLarge(size))?;
        if pixels.len() != need {
            return Err(GlyphError::WrongLength {
                size,
                got: pixels.len(),
            });
        }
        Ok(Replacement {
            button,
            size,
            pixels,
        })
    }

    /// A solid-colour replacement, which is what a test and a placeholder use.
    pub fn solid(button: Button, size: u32, rgba: [u8; 4]) -> Result<Replacement, GlyphError> {
        let len = (size as usize) * (size as usize) * 4;
        let mut pixels = Vec::with_capacity(len);
        for _ in 0..(size as usize) * (size as usize) {
            pixels.extend_from_slice(&rgba);
        }
        Replacement::new(button, size, pixels)
    }

    /// A glyph drawn from a 5x7 bitmap font scaled up, which is the one way to
    /// draw a key's letter without shipping a font file.
    ///
    /// The bitmap is the classic one: each letter is seven rows of five bits,
    /// most significant bit on the left. A key whose name is longer than one
    /// character (`LeftShift`) draws its first character, because a 64-pixel
    /// tile has room for one glyph and a player recognises the letter.
    pub fn letter(button: Button, size: u32, ink: [u8; 4], paper: [u8; 4]) -> Result<Replacement, GlyphError> {
        let text = button.glyph();
        let first = text.chars().next().unwrap_or('?').to_ascii_uppercase();
        let bitmap = glyph_5x7(first);
        let mut pixels = Vec::with_capacity((size as usize) * (size as usize) * 4);
        let cell = size.max(1) as f32;
        // Centre the 5x7 letter with a one-pixel margin, and scale by whole
        // pixels so no edge is soft: a button glyph at 64 px is 8 px a dot.
        let scale = ((cell / 7.0).floor() as u32).max(1);
        let drawn_w = 5 * scale;
        let drawn_h = 7 * scale;
        let left = (size.saturating_sub(drawn_w)) / 2;
        let top = (size.saturating_sub(drawn_h)) / 2;
        for y in 0..size {
            for x in 0..size {
                let inside = x >= left && x < left + drawn_w && y >= top && y < top + drawn_h;
                let lit = if inside {
                    let dot_x = (x - left) / scale;
                    let dot_y = (y - top) / scale;
                    bitmap[dot_y as usize] & (0x10 >> dot_x) != 0
                } else {
                    false
                };
                pixels.extend_from_slice(if lit { &ink } else { &paper });
            }
        }
        Replacement::new(button, size, pixels)
    }

    /// How many bytes the image is.
    pub fn len(&self) -> usize {
        self.pixels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }
}

/// The 5x7 bitmap for `c`, as seven rows of five bits.
///
/// Only what a button glyph needs: A-Z and 0-9. Anything else is a filled
/// square, which is visible rather than invisible — a missing glyph must look
/// wrong, not like a blank button.
fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        // A filled square, so an unmapped glyph is loud.
        _ => [0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_solid_glyph_is_the_size_it_says() {
        let glyph = Replacement::solid(Button::A, 8, [0, 0, 0, 255]).unwrap();
        assert_eq!(glyph.len(), 8 * 8 * 4);
        assert!(glyph.pixels.chunks(4).all(|px| px == [0, 0, 0, 255]));
    }

    #[test]
    fn a_letter_is_drawn_with_ink_inside_and_paper_outside() {
        let ink = [255, 255, 255, 255];
        let paper = [0, 0, 0, 255];
        let glyph = Replacement::letter(Button::A, 64, ink, paper).unwrap();
        assert_eq!(glyph.len(), 64 * 64 * 4);
        let ink_count = glyph
            .pixels
            .chunks(4)
            .filter(|px| *px == ink)
            .count();
        let paper_count = glyph
            .pixels
            .chunks(4)
            .filter(|px| *px == paper)
            .count();
        assert_eq!(ink_count + paper_count, 64 * 64, "only two colours");
        assert!(ink_count > 20, "the letter is drawn: {ink_count} pixels");
        assert!(ink_count < 64 * 64 / 2, "and it is a letter, not a block");
        // The corner is outside the letter.
        assert_eq!(&glyph.pixels[0..4], &paper);
    }

    #[test]
    fn every_button_draws_a_letter_with_ink_in_it() {
        let ink = [255, 255, 255, 255];
        let paper = [0, 0, 0, 255];
        for button in Button::ALL {
            let glyph = Replacement::letter(button, 32, ink, paper).expect("a glyph");
            let ink_count = glyph.pixels.chunks(4).filter(|px| *px == ink).count();
            assert!(ink_count > 0, "{} drew nothing", button.name());
        }
    }

    #[test]
    fn a_wrong_length_image_is_refused_by_name() {
        assert_eq!(
            Replacement::new(Button::A, 8, vec![0; 10]),
            Err(GlyphError::WrongLength {
                size: 8,
                got: 10
            })
        );
        assert_eq!(Replacement::new(Button::A, 0, Vec::new()), Err(GlyphError::Empty));
        assert_eq!(
            Replacement::new(Button::A, Replacement::MAX + 1, Vec::new()),
            Err(GlyphError::TooLarge(Replacement::MAX + 1))
        );
    }

    #[test]
    fn an_unmapped_glyph_is_a_filled_square_rather_than_blank() {
        assert_eq!(glyph_5x7('\u{263A}'), [0x1F; 7]);
        // And a mapped one is not.
        assert_ne!(glyph_5x7('A'), [0x1F; 7]);
    }

    #[test]
    fn a_tiny_edge_still_draws_one_pixel_of_scale() {
        // 5 px for a 5x7 letter: the scale floor is 1, so it draws rather than
        // dividing by zero.
        let glyph = Replacement::letter(Button::A, 5, [1, 1, 1, 255], [0, 0, 0, 255]).unwrap();
        assert_eq!(glyph.len(), 5 * 5 * 4);
        assert!(glyph.pixels.chunks(4).any(|px| px == [1, 1, 1, 255]));
    }
}
