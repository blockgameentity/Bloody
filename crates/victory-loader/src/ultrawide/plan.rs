// Ported from VI-Ultrawide (https://github.com/outcome/VI-Ultrawide, commit 9f5c60f,
// `src/patches.rs`), under its licence:
//
// MIT License. Copyright (c) 2026 PicaroDL
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
// OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

//! What is to be written: our block's code and data, and the edits of the title that lead to it.

use super::asm::{Asm, rel32};
use super::sites::Site;
use super::size::Output;

/// Bytes of our block for code; its data follows on pages of their own.
pub const CODE: usize = 0x2000;
/// The block without the page array, which goes behind it.
pub const FIXED: usize = CODE + 0x1000;

/// Offsets in our block of what the code reads and writes.
pub mod data {
    use super::CODE;
    /// Four `u64`s of the pause submenus' code: root wrapper and movie, marked wrapper and movie.
    pub const MENU: usize = CODE;
    /// Two `i32`s: the size the UI is laid out for.
    pub const UI_SIZE: usize = CODE + 0x20;
    /// Two `i32`s: 3840, 2160.
    pub const AUTHORED: usize = CODE + 0x28;
    /// `f32`: the output's aspect ratio.
    pub const ASPECT: usize = CODE + 0x30;
    /// Four `f32`s each, for the pause map cursor (`map.rs`).
    pub const STAGE_OFFSET: usize = CODE + 0x40;
    pub const STAGE_SCALE: usize = CODE + 0x50;
    pub const UI_TO_SCREEN: usize = CODE + 0x60;
    /// `f32`: 1 / the stage's scale.
    pub const STAGE_UNSCALE: usize = CODE + 0x70;
    /// Three `f32`s: the picture ratio from which bars go at the top, the one side bars are measured
    /// against, and the picture ratio below which that one is used.
    pub const BARS: usize = CODE + 0x74;
    /// Four `f32`s each: a movie's share of its target, and the target's centre.
    pub const MOVIE_SCALE: usize = CODE + 0x80;
    pub const MOVIE_CENTRE: usize = CODE + 0x90;
    /// Two `f32`s: what asks for a black movie, and above which vertex opacity one was asked for.
    pub const MOVIE_BLACK: usize = CODE + 0xa0;
    pub const END: usize = CODE + 0xb0;
}

/// One replacement of the title's bytes, as long as its site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edit {
    pub at: usize,
    pub bytes: Vec<u8>,
}

/// Everything for one output size and one place of our block.
pub struct Plan<'a> {
    pub output: Output,
    /// Our block's image offset.
    pub block: usize,
    /// The code at the start of our block.
    pub asm: Asm,
    pub edits: Vec<Edit>,
    data: Vec<u8>,
    stock: &'a dyn Fn(Site) -> Vec<u8>,
}

impl<'a> Plan<'a> {
    /// `stock` gives a site's bytes in the image, already checked.
    pub fn new(output: Output, block: usize, stock: &'a dyn Fn(Site) -> Vec<u8>) -> Self {
        Self {
            output,
            block,
            asm: Asm::new(block),
            edits: Vec::new(),
            data: vec![0; data::END - CODE],
            stock,
        }
    }

    pub fn stock(&self, site: Site) -> Vec<u8> {
        let bytes = (self.stock)(site);
        assert_eq!(bytes.len(), site.len);
        bytes
    }

    /// The image offset of `at` in our block.
    pub fn of(&self, at: usize) -> usize {
        self.block + at
    }

    /// Our block's data from its start (at [`CODE`]).
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Sets data of our block; `at` is one of [`data`].
    pub fn set(&mut self, at: usize, words: &[u32]) {
        for (i, word) in words.iter().enumerate() {
            let from = at - CODE + 4 * i;
            self.data[from..from + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    pub fn set_f32(&mut self, at: usize, values: &[f64]) {
        let words: Vec<u32> = values.iter().map(|v| (*v as f32).to_bits()).collect();
        self.set(at, &words);
    }

    pub fn replace(&mut self, site: Site, bytes: Vec<u8>) {
        assert_eq!(bytes.len(), site.len, "the site at {:#x}", site.at);
        self.edits.push(Edit { at: site.at, bytes });
    }

    /// The site's instruction with its last four bytes, a disp32, leading to `target`.
    pub fn redirect(&mut self, site: Site, target: usize) {
        self.redirect_before(site, target, 0);
    }

    /// As [`redirect`](Self::redirect), for an instruction with `tail` immediate bytes at its end.
    pub fn redirect_before(&mut self, site: Site, target: usize, tail: usize) {
        let mut bytes = self.stock(site);
        let end = site.len - tail;
        bytes[end - 4..end].copy_from_slice(&rel32(target, site.at + site.len));
        self.replace(site, bytes);
    }

    /// A jump from the site to the next code of our block, which goes on with [`moved`](Self::moved).
    pub fn hook(&mut self, site: Site) {
        let mut jump = Asm::new(site.at);
        jump.to("e9", self.asm.here());
        let mut bytes = jump.code().to_vec();
        bytes.resize(site.len, 0x90);
        self.replace(site, bytes);
    }

    /// The site's own instructions, run from our block (all of them are position-independent).
    pub fn moved(&mut self, site: Site) {
        let bytes = self.stock(site);
        self.asm.bytes(&bytes);
    }

    /// Jumps back behind the site and ends the routine.
    pub fn back(&mut self, site: Site) {
        self.asm.to("e9", site.at + site.len).end();
    }
}

/// The two integers as the title keeps a size in one register.
pub fn int_pair((w, h): (u32, u32)) -> u64 {
    u64::from(w) | u64::from(h) << 32
}

/// The same as two `f32`s.
pub fn f32_pair((w, h): (u32, u32)) -> u64 {
    int_pair(((w as f32).to_bits(), (h as f32).to_bits()))
}

/// Every group, in the order their code is laid out.
pub fn build<'a>(output: Output, block: usize, stock: &'a dyn Fn(Site) -> Vec<u8>) -> Plan<'a> {
    let mut plan = Plan::new(output, block, stock);
    super::resolution::plan(&mut plan);
    super::camera::plan(&mut plan);
    super::ui::plan(&mut plan);
    super::hud::plan(&mut plan);
    super::map::plan(&mut plan);
    super::cinema::plan(&mut plan);
    assert!(plan.asm.code().len() <= CODE, "our code is past its pages");
    plan
}
