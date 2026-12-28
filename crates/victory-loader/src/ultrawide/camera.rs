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

//! The real aspect ratio for the scene and cutscene cameras, a wider view of the same height (Hor+),
//! and for what must agree with that view: view volumes, targeting, the off-screen arrow.

use super::plan::{Plan, data};
use super::sites::{ASPECT_CALL, ASPECTS, FOV_BASE, FOV_SNAP};

/// The entry of the aspect table that gives way, 1.25 (5:4), when none is the output's.
const SPARE: usize = 5;

pub fn plan(p: &mut Plan) {
    let aspect = p.output.aspect();
    let mut table = p.stock(ASPECTS);
    let known = table
        .as_chunks::<4>().0.iter()
        .any(|t| (f32::from_le_bytes([t[0], t[1], t[2], t[3]]) - aspect).abs() < 0.005);
    if !known {
        table[4 * SPARE..4 * SPARE + 4].copy_from_slice(&aspect.to_le_bytes());
    }
    p.replace(ASPECTS, table);

    p.set(data::ASPECT, &[aspect.to_bits()]);
    let constant = p.of(data::ASPECT);
    let getter = p.asm.here();
    p.asm.to("c5fa1005", constant).hex("c3").end(); // vmovss xmm0, [aspect] ; ret
    for call in ASPECT_CALL {
        p.redirect(call, getter);
    }
    // The field of view is multiplied by 16:9 over the aspect snapped to the table. With the
    // multiply by the real aspect and no snap (32:9 snaps to 16:9), the factor is exactly 1.
    p.redirect(FOV_BASE, constant);
    p.replace(FOV_SNAP, vec![0x90; FOV_SNAP.len]);
}
