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

//! The output and scene size, and the pools that must hold them.

use super::asm::Asm;
use super::plan::{FIXED, Plan, data};
use super::sites::{
    FALLBACK_SIZE, OUTPUT_SIZE, PAGE_ARRAY, PAGE_POOL, POOL_ASSERT, PRESETS, SCENE_SCALE,
    SCREEN_RECT, TARGET_HEAP, UI_PIXEL_H, UI_PIXEL_W, UI_WINDOW,
};
use super::size::Output;

/// The title's output size, two `i32`s.
const OUTPUT: usize = 0xa94_38cc;

/// `mov`s the size into the settings (`rsi`, +0x204/+0x208), and as the title does there sets the
/// output from it, twice if the first is not taken.
fn output_size(output: Output) -> Vec<u8> {
    const SET_OUTPUT: usize = 0x247_8130;
    const MODE_CHANGED: usize = 0xd8_c3a0;
    let mut a = Asm::new(OUTPUT_SIZE.at);
    a.hex("b8").u32(output.width); // mov eax, width
    a.hex("898604020000"); // mov [rsi+204h], eax
    a.hex("bf").u32(output.height); // mov edi, height
    a.hex("89be08020000"); // mov [rsi+208h], edi
    a.to("8b2d", OUTPUT + 4); // mov ebp, [the output's height until now]
    a.hex("89c1").hex("89fa"); // mov ecx, eax ; mov edx, edi
    a.to("e8", SET_OUTPUT);
    a.hex("39fd").short("74", "done"); // cmp ebp, edi ; je
    a.hex("b101").to("e8", MODE_CHANGED); // mov cl, 1
    a.short("eb", "done");
    // The rest is never reached; `done` is the first instruction behind the site.
    let used = a.here() - OUTPUT_SIZE.at;
    a.bytes(&vec![0xcc; OUTPUT_SIZE.len - used])
        .label("done")
        .end();
    a.code()[..OUTPUT_SIZE.len].to_vec()
}

pub fn plan(p: &mut Plan) {
    let output = p.output;
    let (w, h) = (output.width, output.height);

    // Every mode at least as large as the output becomes the output, so none larger is chosen.
    let mut presets = p.stock(PRESETS);
    let rows = presets.len() / 16;
    for (i, row) in presets.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let word = |at: usize| u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
        let pixels = u64::from(word(0)) * u64::from(word(4));
        if i + 1 == rows || pixels >= u64::from(w) * u64::from(h) {
            row[..4].copy_from_slice(&w.to_le_bytes());
            row[4..8].copy_from_slice(&h.to_le_bytes());
        }
    }
    p.replace(PRESETS, presets);
    p.replace(OUTPUT_SIZE, output_size(output));
    p.replace(
        FALLBACK_SIZE,
        [(w as f32).to_le_bytes(), (h as f32).to_le_bytes()].concat(),
    );
    p.redirect(SCREEN_RECT, OUTPUT);

    // The stock back-buffer pool (64 MiB) holds two 3440x1440 buffers (42 MiB), but the title stops
    // when more than 2 MiB of it is left over: jbe -> jmp.
    p.replace(POOL_ASSERT, vec![0xeb, 0x01]);
    // Past 16:9 the title narrows the UI to a centred window: skipped always, jbe -> jmp.
    p.replace(UI_WINDOW, vec![0xeb, 0x2c]);
    // 1/width and 1/height of a UI pixel are the authored size's. VI-Ultrawide points these at the
    // title's own 4K UI size, whose value on Series X is not known from its code: a constant of ours.
    p.set(data::AUTHORED, &[3840, 2160]);
    p.redirect(UI_PIXEL_W, p.of(data::AUTHORED));
    p.redirect(UI_PIXEL_H, p.of(data::AUTHORED + 4));

    // The scene at the output's own size, where the title draws 2/3 each way and scales up. Its
    // temporal pass runs as before, at 1:1.
    let mut scale = Asm::new(SCENE_SCALE.at);
    scale.hex("c78190000000").u32(1f32.to_bits()); // mov dword [rcx+90h], 1.0
    p.replace(SCENE_SCALE, scale.code().to_vec());

    p.replace(TARGET_HEAP, output.target_heap().to_le_bytes().to_vec());
    if let Some(pages) = output.target_pages() {
        page_pool(p, pages);
    }
}

/// The per-frame pool's page count, and its page array (0x2c60 entries in the title's data, which
/// more pages would overrun) moved behind our block.
fn page_pool(p: &mut Plan, pages: u32) {
    const RESERVE: usize = 0x5eb_2780;
    let mut a = Asm::new(PAGE_POOL.at);
    a.bytes(&[0x90; 7]);
    a.hex("be").u32(pages); // mov esi, pages
    a.hex("4889f1").hex("48c1e110"); // mov rcx, rsi ; shl rcx, 16
    a.to("e8", RESERVE);
    p.replace(PAGE_POOL, a.code().to_vec());
    for site in PAGE_ARRAY {
        p.redirect(site, p.of(FIXED));
    }
}
