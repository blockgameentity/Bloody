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

//! The output size asked for, what follows from it, and what is refused. The value is read by
//! `victory_core::output`, as everywhere else; only what the title cannot do is refused here.

use victory_core::output::{VAR, parse_size, parse_switch};

/// The title's stock Series X output, in pixels.
const PIXELS_4K: u64 = 3840 * 2160;
/// Series X's render-target heap.
const TARGET_HEAP: u64 = 2199 << 20;
/// Series X's per-frame target pages (64 KiB each).
const TARGET_PAGES: u64 = 0x2c60;
/// The largest UI target the stock pools were seen to hold (VI-Ultrawide).
const UI_PIXELS_STOCK: u64 = 6450 * 2700;

/// An output size the patches support. The scene is drawn at this size too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    pub width: u32,
    pub height: u32,
}

impl Output {
    /// `<width>x<height>`, or why not.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let Some(size) = parse_size(spec) else {
            return Err(unusable(spec));
        };
        Self::supported(size)
    }

    /// The size, if the patches can serve it.
    fn supported((width, height): (u32, u32)) -> Result<Self, String> {
        let bad = |why: &str| Err(format!("{VAR}={width}x{height}: {why}"));
        // Past 4096 the title's tiled lighting needs changed shaders, which are not ported.
        if width > 4096 || height > 4096 {
            return bad("wider or higher than 4096: the title's lighting tiles do not cover it");
        }
        let output = Self { width, height };
        // The title keeps this heap's size in 32 bits.
        if output.target_heap() >= 0xfff0_0000 {
            return bad(
                "too large: the render-target heap for its scene and UI would pass the 4 GiB the title can count",
            );
        }
        Ok(output)
    }

    fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub fn aspect(self) -> f32 {
        (f64::from(self.width) / f64::from(self.height)) as f32
    }

    /// The UI is authored for 3840x2160: the factor that lays it out for a screen at least that big
    /// both ways, drawn back over the real one. Every size `parse` accepts is smaller than 4K one
    /// way, so it is above 1. No UI target may pass 16384.
    pub fn ui_scale(self) -> f64 {
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        (2160.0 / h).max(3840.0 / w).min(16384.0 / w.max(h))
    }

    /// The size the UI is laid out for: 5160x2160 at 3440x1440.
    pub fn ui_size(self) -> (u32, u32) {
        let scaled = |v: u32| (f64::from(v) * self.ui_scale()).round() as u32;
        (scaled(self.width), scaled(self.height))
    }

    /// The output whose stock pools would hold this one, in pixels, when 4K's do not. They are sized
    /// for a scene at 2/3 of the output each way (4/9 of the pixels); ours is drawn at all of it.
    fn pool_pixels(self) -> Option<u64> {
        let scene = self.pixels() * 9 / 4;
        let (w, h) = self.ui_size();
        let ui = u64::from(w) * u64::from(h);
        (scene > PIXELS_4K || ui > UI_PIXELS_STOCK).then_some(scene.max(ui))
    }

    /// Bytes of the render-target heap (stock where that is enough).
    pub fn target_heap(self) -> u64 {
        let bytes = |px: u64| (TARGET_HEAP * px / PIXELS_4K).next_multiple_of(1 << 20);
        self.pool_pixels()
            .map_or(TARGET_HEAP, |px| bytes(px).max(TARGET_HEAP))
    }

    /// 64 KiB pages of the per-frame target pool, when the stock count is not enough.
    pub fn target_pages(self) -> Option<u32> {
        let pages = TARGET_PAGES * self.pool_pixels()? / PIXELS_4K;
        (pages > TARGET_PAGES).then_some(pages as u32)
    }
}

fn unusable(spec: &str) -> String {
    format!(
        "{VAR}={spec}: expected <width>x<height>, such as 3440x1440 (both even, at least 640x360, from \
         1:1 to 4:1)"
    )
}

/// What `VICTORY_OUTPUT` asks for: `None` when it is unset, empty, `0` or `off`. An error names what
/// cannot be done; the run must stop on it rather than go on at another size.
pub fn asked(
    var: impl Fn(&str) -> Option<String>,
    series_x: bool,
) -> Result<Option<Output>, String> {
    let on = |value: &str| !matches!(value.trim(), "" | "0" | "off");
    let Some(size) = parse_switch(var(VAR).as_deref()).map_err(|spec| unusable(&spec))? else {
        return Ok(None);
    };
    let output = Output::supported(size)?;
    if !series_x {
        return Err("VICTORY_OUTPUT needs the Series X profile".to_owned());
    }
    // Both change the same places of the title.
    for other in ["VICTORY_NATIVE_1440P", "VICTORY_RENDER_1080P"] {
        if var(other).is_some_and(|v| on(&v)) {
            return Err(format!(
                "VICTORY_OUTPUT and {other} both set the output size: unset one"
            ));
        }
    }
    Ok(Some(output))
}
