//! BC1, BC2 and BC3 colour blocks: two RGB565 endpoints and 16 two-bit
//! selector indices, in the D3D block-compression specification's order
//! (selector 0 is the low two bits of the fifth byte).
//!
//! BC1 picks its palette from the endpoint order: with `c0 > c1` there are
//! four opaque colours, and with `c0 <= c1` three opaque ones plus
//! `(0, 0, 0, 0)` — the punch-through alpha a decoder that always reads four
//! colours silently loses. BC2 and BC3 always have four colours; their alpha
//! is its own block, 4 bits per texel for BC2 and 8 for BC3.

use super::{Texels, bc4, unorm};

/// One RGB565 endpoint as the 8-bit channels it names: the low bits are
/// repeated, so `0xffff` is exactly 255 in all three.
fn rgb565(c: u16) -> [u8; 3] {
    let (r, g, b) = ((c >> 11) & 0x1f, (c >> 5) & 0x3f, c & 0x1f);
    [
        ((r << 3) | (r >> 2)) as u8,
        ((g << 2) | (g >> 4)) as u8,
        ((b << 3) | (b >> 2)) as u8,
    ]
}

/// The specification's integer interpolation `(a_parts * a + (den - a_parts)
/// * b) / den`, rounded down — the arithmetic D3D's hardware does, not a
/// float blend rounded to nearest.
fn mix(a: u8, b: u8, a_parts: u32, den: u32) -> u8 {
    ((u32::from(a) * a_parts + u32::from(b) * (den - a_parts)) / den) as u8
}

/// The four colours a block's endpoints define.
fn palette(c0: u16, c1: u16, four: bool) -> [[f32; 4]; 4] {
    let a = rgb565(c0);
    let b = rgb565(c1);
    let mut p = [[0.0f32; 4]; 4];
    p[0][3] = 1.0;
    p[1][3] = 1.0;
    p[2][3] = 1.0;
    // Three-colour mode: selector 3 is transparent black, not a colour.
    p[3][3] = if four { 1.0 } else { 0.0 };
    for ch in 0..3 {
        p[0][ch] = unorm(a[ch]);
        p[1][ch] = unorm(b[ch]);
        if four {
            p[2][ch] = unorm(mix(a[ch], b[ch], 2, 3));
            p[3][ch] = unorm(mix(a[ch], b[ch], 1, 3));
        } else {
            p[2][ch] = unorm(mix(a[ch], b[ch], 1, 2));
        }
    }
    p
}

/// The 16 two-bit selectors, low bits first.
fn selectors(block: &[u8], at: usize) -> u32 {
    u32::from(block[at])
        | u32::from(block[at + 1]) << 8
        | u32::from(block[at + 2]) << 16
        | u32::from(block[at + 3]) << 24
}

fn store(p: &[[f32; 4]; 4], sel: u32, out: &mut Texels) {
    for (texel, slot) in out.iter_mut().enumerate() {
        *slot = p[(sel >> (texel * 2)) as usize & 3];
    }
}

/// One 8-byte BC1 block.
pub(super) fn bc1(block: &[u8], out: &mut Texels) {
    let c0 = u16::from(block[0]) | u16::from(block[1]) << 8;
    let c1 = u16::from(block[2]) | u16::from(block[3]) << 8;
    store(&palette(c0, c1, c0 > c1), selectors(block, 4), out);
}

/// One 16-byte BC2 block: 4-bit alpha per texel, then a four-colour BC1 block.
pub(super) fn bc2(block: &[u8], out: &mut Texels) {
    let c0 = u16::from(block[8]) | u16::from(block[9]) << 8;
    let c1 = u16::from(block[10]) | u16::from(block[11]) << 8;
    store(&palette(c0, c1, true), selectors(block, 12), out);
    for (texel, slot) in out.iter_mut().enumerate() {
        let nibble = block[texel / 2] >> (4 * (texel % 2)) & 0x0f;
        // 4 bits expand to 8 by repeating them (nibble * 17).
        slot[3] = unorm(nibble << 4 | nibble);
    }
}

/// One 16-byte BC3 block: an 8-bit alpha block, then a four-colour BC1 block.
pub(super) fn bc3(block: &[u8], out: &mut Texels) {
    let c0 = u16::from(block[8]) | u16::from(block[9]) << 8;
    let c1 = u16::from(block[10]) | u16::from(block[11]) << 8;
    store(&palette(c0, c1, true), selectors(block, 12), out);
    let alpha = bc4::alphas(block, false);
    let alpha_sel = bc4::selectors(block);
    for (texel, slot) in out.iter_mut().enumerate() {
        slot[3] = alpha[usize::from(alpha_sel[texel])];
    }
}
