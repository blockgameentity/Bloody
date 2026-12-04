//! BC4 and BC5: one or two 8-byte blocks of two endpoints and 16 three-bit
//! selectors, in the specification's two modes.
//!
//! The mode is the endpoint order. With `a0 > a1` the eight selectors are the
//! endpoints and six interpolations between them, `((8 - i) a0 + (i - 1) a1)/7`
//! for selector `i` in 2..=7. With `a0 <= a1` there are only six colours,
//! `((6 - i) a0 + (i - 1) a1)/5`, and selectors 6 and 7 are exactly `0` and the
//! format's largest value — a decoder that ignores the second mode hands back
//! two interpolations where every D3D height field, roughness map or normal's
//! z wants an endpoint.
//!
//! BC4 writes its single channel to red and leaves green and blue zero (the
//! Vulkan BC4 image is R8, so that is what sampling gives); BC5 writes red and
//! green from its two blocks. SNORM endpoints are two's complement and the
//! channel is `v / 127`, clamped.

use super::{Texels, snorm, unorm};

/// The eight endpoints-and-interpolations of one alpha block, as the -128..=255
/// the format's endpoints are.
fn palette(a0: i32, a1: i32, signed: bool) -> [i32; 8] {
    let mut p = [0i32; 8];
    p[0] = a0;
    p[1] = a1;
    if a0 > a1 {
        for i in 2..8i32 {
            p[i as usize] = ((8 - i) * a0 + (i - 1) * a1 + 3) / 7;
        }
    } else {
        for i in 2..6i32 {
            p[i as usize] = ((6 - i) * a0 + (i - 1) * a1 + 2) / 5;
        }
        // Selectors 6 and 7 are the ends of the range, not interpolations.
        p[6] = if signed { -127 } else { 0 };
        p[7] = if signed { 127 } else { 255 };
    }
    p
}

fn endpoints(block: &[u8], signed: bool) -> (i32, i32) {
    if signed {
        (i32::from(block[0] as i8), i32::from(block[1] as i8))
    } else {
        (i32::from(block[0]), i32::from(block[1]))
    }
}

/// The eight channel values of one 8-byte block, in the format's own range.
pub(super) fn alphas(block: &[u8], signed: bool) -> [f32; 8] {
    let (a0, a1) = endpoints(block, signed);
    palette(a0, a1, signed).map(|v| {
        if signed {
            snorm(v as i8 as u8)
        } else {
            unorm(v as u8)
        }
    })
}

/// The 16 selectors, three bits each, low bits first.
pub(super) fn selectors(block: &[u8]) -> [u8; 16] {
    let bits = u64::from(block[2])
        | u64::from(block[3]) << 8
        | u64::from(block[4]) << 16
        | u64::from(block[5]) << 24
        | u64::from(block[6]) << 32
        | u64::from(block[7]) << 40;
    let mut s = [0u8; 16];
    for (texel, slot) in s.iter_mut().enumerate() {
        *slot = (bits >> (texel * 3)) as u8 & 7;
    }
    s
}

/// One 8-byte BC4 block, its channel in red.
pub(super) fn single(block: &[u8], out: &mut Texels, signed: bool) {
    let value = alphas(block, signed);
    let sel = selectors(block);
    for (texel, slot) in out.iter_mut().enumerate() {
        *slot = [value[usize::from(sel[texel])], 0.0, 0.0, 1.0];
    }
}

/// One 16-byte BC5 block: red's block then green's.
pub(super) fn two(block: &[u8], out: &mut Texels, signed: bool) {
    let red = alphas(&block[..8], signed);
    let red_sel = selectors(&block[..8]);
    let green = alphas(&block[8..], signed);
    let green_sel = selectors(&block[8..]);
    for (texel, slot) in out.iter_mut().enumerate() {
        *slot = [
            red[usize::from(red_sel[texel])],
            green[usize::from(green_sel[texel])],
            0.0,
            1.0,
        ];
    }
}
