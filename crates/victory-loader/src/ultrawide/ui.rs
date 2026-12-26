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

//! The UI's composite, its full-screen canvases, the loading art and the pause submenus.

use super::plan::{Plan, data};
use super::sites::{CANVAS_FIT, PROJECTION, SCALE_MODE, SET_VIEWPORT, VIEW_UPDATE};

pub fn plan(p: &mut Plan) {
    projection(p);
    canvas_fit(p);
    loading_art(p);
    submenus(p);
}

/// The composite's constants (0x78 dwords at `rsp+0C0h`) hold 2/3840 and -2/2160: the output's instead.
fn projection(p: &mut Plan) {
    /// Copy the constants, and compare them first.
    const COPY: usize = 0x4fa_3249;
    const COMPARE: usize = 0x4fa_322c;
    let of = |v: f64| (v as f32).to_bits();
    let (w, h) = (f64::from(p.output.width), f64::from(p.output.height));
    p.hook(PROJECTION);
    let a = &mut p.asm;
    a.hex("488d9424c0000000").hex("31c9"); // lea rdx, [rsp+0C0h] ; xor ecx, ecx
    a.label("next").hex("8b048a"); // mov eax, [rdx+rcx*4]
    a.hex("3d").u32(of(2.0 / 3840.0)).short("75", "not x"); // cmp eax, 2/3840 ; jne
    a.hex("c7048a").u32(of(2.0 / w)).short("eb", "step"); // mov dword [rdx+rcx*4], 2/w
    a.label("not x")
        .hex("3d")
        .u32(of(-2.0 / 2160.0))
        .short("75", "step");
    // Only the -2/2160 five dwords behind an x just changed: cmp dword [rdx+rcx*4-14h], 2/w
    a.hex("817c8aec").u32(of(2.0 / w)).short("75", "step");
    a.hex("c7048a").u32(of(-2.0 / h));
    a.label("step")
        .hex("ffc1")
        .hex("83f978")
        .short("72", "next"); // inc ecx ; cmp ecx, 78h ; jb
    a.hex("4584ff").to("0f85", COPY); // test r15b, r15b ; jne
    a.to("e9", COMPARE).end();
}

/// "LOAD SAVED GAME?" and its like are 3840x2160 canvases stretched over the screen. Where a layout
/// (`rbx`) fetches such a canvas's (`rcx`) design size for the viewport size at `rdi`, the design is
/// first widened to the viewport's aspect, so the stretch is even.
fn canvas_fit(p: &mut Plan) {
    const DESIGN_SIZE: usize = 0x7b_cd50;
    let stub = p.asm.here();
    p.redirect(CANVAS_FIT, stub);
    let a = &mut p.asm;
    a.hex("488b83e8000000").hex("4885c0").jump("0f84", "out"); // mov rax, [rbx+0E8h] ; test ; je
    a.hex("83781c01").jump("0f85", "out"); // cmp dword [rax+1Ch], 1 (stretch)
    a.hex("80b95501000000").jump("0f84", "out"); // cmp byte [rcx+155h], 0 (has its own size)
    a.hex("48b8").u32(3840f32.to_bits()).u32(2160f32.to_bits()); // mov rax, (3840.0, 2160.0)
    a.hex("48398198000000").jump("0f85", "out"); // cmp [rcx+98h], rax
    a.hex("837f0400").jump("0f84", "out"); // cmp dword [rdi+4], 0
    a.hex("c5fa10819c000000"); // vmovss xmm0, [rcx+9Ch]
    a.hex("c5fa5907").hex("c5fa5e4704"); // vmulss xmm0, xmm0, [rdi] ; vdivss xmm0, xmm0, [rdi+4]
    a.hex("c5fa5f8198000000").hex("c5fa118198000000"); // vmaxss xmm0, [rcx+98h] ; vmovss [rcx+98h], xmm0
    a.label("out").to("e9", DESIGN_SIZE).end();
}

/// Loading art is set to cover the screen (scale mode 3), which cuts its top and bottom off on a
/// wider one: shown whole instead (mode 1), and clipped to a centred 16:9 rectangle, since its layers
/// reach past the stage. Only the loading screens were seen in that mode (VI-Ultrawide).
fn loading_art(p: &mut Plan) {
    p.hook(VIEW_UPDATE);
    let a = &mut p.asm;
    a.hex("83b9f000000003").jump("0f85", "out"); // cmp dword [rcx+0F0h], 3 ; jne
    a.hex("8b81bc000000").hex("6bc010").hex("99"); // mov eax, [rcx+0BCh] ; imul eax, eax, 16 ; cdq
    a.hex("41b809000000").hex("41f7f8"); // mov r8d, 9 ; idiv r8d: the stage's width
    a.hex("448b89b8000000").hex("4439c8").jump("0f8d", "out"); // mov r9d, [rcx+0B8h] ; cmp eax, r9d ; jge
    a.hex("4129c1").hex("41d1f9").hex("440389b0000000"); // r9d = left + (width - eax) / 2
    a.hex("448989c0000000"); // mov [rcx+0C0h], r9d: the scissor's left
    a.hex("448b91b4000000").hex("448991c4000000"); // its top
    a.hex("8981c8000000"); // its width
    a.hex("448b91bc000000").hex("448991cc000000"); // its height
    a.hex("8389d000000004"); // or dword [rcx+0D0h], 4: use it
    a.label("out");
    p.moved(VIEW_UPDATE);
    p.back(VIEW_UPDATE);

    p.hook(SCALE_MODE);
    p.moved(SCALE_MODE); // the movie's scale mode, in eax
    p.asm.hex("83f803").short("75", "out"); // cmp eax, 3 ; jne
    p.asm.hex("b801000000").label("out"); // mov eax, 1
    p.back(SCALE_MODE);
}

/// Pause submenus (Settings, Help, Photo Studio, Load) at the UI's scale.
///
/// Every pause screen is one generic movie. The sidebar is the first, and lives under its submenus: a
/// generic movie built while the remembered root is alive and is the sidebar is a submenu, and each
/// full-screen viewport given to it (`rcx` movie, `rdx` viewport, `rsi` wrapper) gets a canvas of the
/// UI's size drawn back at the viewport's scale. Any other generic movie becomes the root.
fn submenus(p: &mut Plan) {
    /// Return addresses: of the call that sets a wrapper's viewport, and of the generic movie's making.
    const FROM_WRAPPER: usize = 0x13c_bb37;
    const FROM_GENERIC: usize = 0x404_21b0;
    let output = p.output;
    let (canvas_w, canvas_h) = output.ui_size();
    let menu = p.of(data::MENU);
    p.hook(SET_VIEWPORT);
    let a = &mut p.asm;
    a.to("4c8d15", FROM_WRAPPER); // lea r10, [..]
    a.hex("4c391424").jump("0f85", "done"); // cmp [rsp], r10
    a.to("4c8d15", menu); // lea r10, [root wrapper, root movie, marked wrapper, marked movie]
    a.to("4c8d1d", FROM_GENERIC); // lea r11, [..]
    a.hex("4c399c24b0000000").jump("0f85", "check"); // cmp [rsp+0B0h], r11
    a.hex("4d8b1a").hex("4d85db").jump("0f84", "root"); // mov r11, [r10] ; test r11, r11
    a.hex("41817b70").u32(0x10).jump("0f85", "root"); // cmp dword [r11+70h], 10h: the sidebar's id
    a.hex("41817b74").u32(0x7b).jump("0f85", "root"); // cmp dword [r11+74h], 7Bh
    a.hex("4d8b9bc0000000"); // mov r11, [r11+0C0h]: its movie
    a.hex("4d3b5a08").jump("0f85", "root"); // cmp r11, [r10+8]
    a.hex("49897210").hex("49894a18").jump("e9", "size"); // mov [r10+10h], rsi ; mov [r10+18h], rcx
    a.label("root").hex("498932").hex("49894a08"); // mov [r10], rsi ; mov [r10+8], rcx
    a.hex("49c7421000000000").jump("e9", "done"); // mov qword [r10+10h], 0
    a.label("check").hex("49397210").jump("0f85", "done"); // cmp [r10+10h], rsi
    a.hex("49394a18").jump("0f85", "done"); // cmp [r10+18h], rcx
    a.label("size")
        .hex("817a10")
        .u32(output.width)
        .jump("0f85", "done"); // cmp dword [rdx+10h], width
    a.hex("817a14").u32(output.height).jump("0f85", "done"); // cmp dword [rdx+14h], height
    a.hex("c74208").u32(0).hex("c7420c").u32(0); // the viewport's left and top
    a.hex("c74210").u32(canvas_w).hex("c74214").u32(canvas_h); // its size
    a.hex("c7422c").u32((output.ui_scale() as f32).to_bits()); // its scale
    a.hex("c702").u32(canvas_w).hex("c74204").u32(canvas_h); // the buffer's size
    a.label("done");
    p.moved(SET_VIEWPORT);
    p.back(SET_VIEWPORT);
}
