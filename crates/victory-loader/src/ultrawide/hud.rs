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

//! The HUD and every other movie laid out for the UI's size, so at 3840x2160's proportions.

use super::plan::{Plan, data, f32_pair, int_pair};
use super::sites::{DEPTH_GET, DEPTH_MAKE, MOVIE_UPDATE, UI_HEIGHT_LOADS, UI_WIDTH_LOADS};

pub fn plan(p: &mut Plan) {
    let ui = p.output.ui_size();
    p.set(data::UI_SIZE, &[ui.0, ui.1]);
    // The title reads its UI size through these instructions only. Reading ours, it lays out, draws
    // and places every movie for the larger size and draws it back over the screen. The title's own
    // copy stays the output's size.
    for (loads, at) in [
        (UI_WIDTH_LOADS, data::UI_SIZE),
        (UI_HEIGHT_LOADS, data::UI_SIZE + 4),
    ] {
        for load in loads {
            // The 10-byte ones are `vpinsrd`, with an immediate byte behind the displacement.
            p.redirect_before(load, p.of(at), usize::from(load.len == 10));
        }
    }
    // With the scene as large as the output the title hands the UI the scene's depth buffer, which is
    // smaller than the UI's target now: it makes and uses the UI's own, as at its stock scale.
    p.replace(DEPTH_GET, vec![0x90; DEPTH_GET.len]);
    p.replace(DEPTH_MAKE, vec![0x90; DEPTH_MAKE.len]);
    overlay_viewports(p, ui);
}

/// The pause map's overlays can be given the output's size (`map.rs`) before their movie exists.
/// While the wrapper (`rcx`) says the output's size and its movie's viewport is still the UI's, the
/// viewport is marked to be applied again.
fn overlay_viewports(p: &mut Plan, ui: (u32, u32)) {
    let screen = (p.output.width, p.output.height);
    p.hook(MOVIE_UPDATE);
    let a = &mut p.asm;
    a.hex("4c8b91a0000000").hex("49bb").u64(f32_pair(screen)); // mov r10, [rcx+0A0h] ; mov r11, screen
    a.hex("4d39da").jump("0f85", "out"); // cmp r10, r11
    a.hex("4c8b91c0000000").hex("4d85d2").jump("0f84", "out"); // mov r10, [rcx+0C0h] ; test r10, r10
    a.hex("49bb").u64(int_pair(ui)); // mov r11, ui
    a.hex("4d399aa8000000").jump("0f85", "out"); // cmp [r10+0A8h], r11
    a.hex("8089cc00000040"); // or byte [rcx+0CCh], 40h
    a.label("out");
    p.moved(MOVIE_UPDATE);
    p.back(MOVIE_UPDATE);
}
