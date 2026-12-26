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

//! The pause map under the scaled UI.
//!
//! The map is a 3D view and two overlay movies, all sized from the UI's size, while its cursor lives
//! in a 16:9 stage centred in the UI. The view and the overlays get the output's size where they were
//! handed the UI's; the cursor stays in stage pixels (its field at +140h, which the ring is drawn
//! from) and every reader that wants the view's pixels gets them converted.

use super::plan::{Plan, data, f32_pair};
use super::sites::{
    CAM_SIZE, CURSOR_DRAW, CURSOR_READ, CURSOR_X, CURSOR_Y, MAP_CAM, MAP_OVERLAYS, MAP_WINDOW, Site,
};

pub fn plan(p: &mut Plan) {
    let (w, h) = (f64::from(p.output.width), f64::from(p.output.height));
    let (ui_w, ui_h) = p.output.ui_size();
    let (uw, uh) = (f64::from(ui_w), f64::from(ui_h));
    // UI px = stage px (of 3840x2160) x scale + offset.
    let scale = uw.min(uh * 16.0 / 9.0) / 3840.0;
    let offset = |free: f64| (free / 2.0).max(0.0);
    let (ox, oy) = (offset(uw - uh * 16.0 / 9.0), offset(uh - uw * 9.0 / 16.0));
    p.set_f32(data::STAGE_OFFSET, &[ox, oy, 0.0, 0.0]);
    p.set_f32(data::STAGE_SCALE, &[scale, scale, 1.0, 1.0]);
    p.set_f32(data::UI_TO_SCREEN, &[w / uw, h / uh, 1.0, 1.0]);
    p.set_f32(data::STAGE_UNSCALE, &[1.0 / scale]);

    // vmovq rax, xmm / vpinsrq xmm, xmm, rax, 0 for the register each site makes the size in.
    screen_sized(p, MAP_CAM, "c4e1f97ec0", "c4e3f922c000"); // xmm0
    screen_sized(p, MAP_OVERLAYS, "c4e1f97ef0", "c4e3c922f000"); // xmm6
    cursor(p);
    window(p);
    // The map renderer converts with the map window's size (+19A44h), which stays the UI's: with its
    // camera's (+1AC00h), the output's.
    for (i, site) in CAM_SIZE.into_iter().enumerate() {
        let mut bytes = p.stock(site);
        let field = if i == 3 { 0x1ac04u32 } else { 0x1ac00 };
        bytes[site.len - 4..].copy_from_slice(&field.to_le_bytes());
        p.replace(site, bytes);
    }
}

/// Behind the site's instruction, a size of the UI becomes the output's.
fn screen_sized(p: &mut Plan, site: Site, load: &str, store: &str) {
    let (ui, screen) = (p.output.ui_size(), (p.output.width, p.output.height));
    p.hook(site);
    p.moved(site);
    let a = &mut p.asm;
    a.hex("9c5051").hex(load); // pushfq ; push rax ; push rcx ; rax = the size
    a.hex("48b9").u64(f32_pair(ui)); // mov rcx, ui
    a.hex("4839c8").short("75", "out"); // cmp rax, rcx ; jne
    a.hex("48b8").u64(f32_pair(screen)).hex(store); // mov rax, screen ; the size = rax
    a.label("out").hex("59589d"); // pop rcx ; pop rax ; popfq
    p.back(site);
}

fn cursor(p: &mut Plan) {
    let (offset, scale) = (p.of(data::STAGE_OFFSET), p.of(data::STAGE_SCALE));
    let (to_screen, unscale) = (p.of(data::UI_TO_SCREEN), p.of(data::STAGE_UNSCALE));

    // Stored: UI px -> stage px. The site loads xmm1; the rest of CURSOR_X is `lea rsi, [rdi+140h]`.
    p.hook(CURSOR_X);
    p.moved(CURSOR_X);
    p.asm.to("c5f25c0d", offset).to("c5f2590d", unscale); // vsubss xmm1, .. ; vmulss xmm1, ..
    p.back(CURSOR_X);
    p.hook(CURSOR_Y);
    p.moved(CURSOR_Y);
    p.asm.to("c5f25c0d", offset + 4).to("c5f2590d", unscale);
    p.back(CURSOR_Y);

    // Drawn: `vmovsd xmm0, [rsi]`, converted, then the rest (`lea rdx, [rsp+40h] ; vmovaps [rdx], xmm0`).
    let draw = p.stock(CURSOR_DRAW);
    p.hook(CURSOR_DRAW);
    p.asm.bytes(&draw[..4]);
    p.asm
        .to("c5f85905", scale)
        .to("c5f85805", offset)
        .to("c5f85905", to_screen);
    p.asm.bytes(&draw[4..]);
    p.back(CURSOR_DRAW);

    // Read: into xmm0, the fourth into xmm6; the last wants UI px, the others the view's.
    for (i, site) in CURSOR_READ.into_iter().enumerate() {
        let (mul, add) = if i == 3 {
            ("c5c85935", "c5c85835")
        } else {
            ("c5f85905", "c5f85805")
        };
        p.hook(site);
        p.moved(site);
        p.asm.to(mul, scale).to(add, offset); // vmulps, vaddps
        if i != 4 {
            p.asm.to(mul, to_screen);
        }
        p.back(site);
    }
}

/// The overlays are made UI-sized before the map (`rcx`) has its window: when its setup leaves it at
/// the UI's size, the two still at that size get the output's and have their viewport applied again.
fn window(p: &mut Plan) {
    let (ui, screen) = (p.output.ui_size(), (p.output.width, p.output.height));
    p.hook(MAP_WINDOW);
    let a = &mut p.asm;
    a.hex("53")
        .hex("4889cb")
        .hex("4883ec20")
        .jump("e8", "setup"); // push rbx ; mov rbx, rcx ; sub rsp, 20h
    a.hex("4c8b93349a0100").hex("49bb").u64(f32_pair(ui)); // mov r10, [rbx+19A34h] ; mov r11, ui
    a.hex("4d39da").jump("0f85", "done"); // cmp r10, r11
    a.hex("48ba").u64(f32_pair(screen)); // mov rdx, screen
    for (overlay, next) in [("488b8b28990100", "second"), ("488b8b80990100", "done")] {
        a.hex(overlay).hex("4885c9").jump("0f84", next); // mov rcx, [rbx+..] ; test rcx, rcx
        a.hex("4c3999a0000000").jump("0f85", next); // cmp [rcx+0A0h], r11
        a.hex("488991a0000000").hex("488991a8000000"); // mov [rcx+0A0h], rdx ; mov [rcx+0A8h], rdx
        a.hex("8089cc00000040"); // or byte [rcx+0CCh], 40h
        a.label(next);
    }
    a.hex("4883c420").hex("5b").hex("c3"); // add rsp, 20h ; pop rbx ; ret
    a.label("setup");
    p.moved(MAP_WINDOW);
    p.back(MAP_WINDOW);
}
