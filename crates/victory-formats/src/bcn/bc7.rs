//! BC7 blocks.
//!
//! Only mode 6 is decoded: one subset, 8-bit endpoints with a P-bit each and
//! 4-bit selectors. Every other mode is refused by number — modes 0-3 carry
//! several subsets, modes 4-5 carry rotations and index selection, and mode 7
//! has 6-bit indices at a different bit offset, each of which decodes to a
//! plausible-but-wrong picture if guessed. A refusal is a `String`, never a
//! block of zeros.

use super::{Texels, unorm};

/// The 16 four-bit selectors of mode 6, from bit 65 upward.
fn selectors(bits: u128) -> [u8; 16] {
    let mut s = [0u8; 16];
    for (texel, slot) in s.iter_mut().enumerate() {
        *slot = (bits >> (65 + texel * 4)) as u8 & 0x0f;
    }
    s
}

/// A 7-bit endpoint channel grown to 8 bits by its endpoint's P-bit.
fn endpoint(v: u128, p: u8) -> u8 {
    ((v as u32 & 0x7f) << 1 | u32::from(p & 1)) as u8
}

/// One 16-byte BC7 block.
pub(super) fn block(block: &[u8; 16], out: &mut Texels) -> Result<(), String> {
    let bits = u128::from_le_bytes(*block);
    // The mode is the position of the lowest set bit: mode 6 sets bit 6.
    let mode = (bits as u8).trailing_zeros();
    if mode != 6 {
        return Err(format!(
            "BC7 mode {mode} is not decoded (this crate decodes mode 6 only)"
        ));
    }
    let (p0, p1) = ((bits >> 63) as u8, (bits >> 64) as u8);
    let e0 = [
        endpoint(bits >> 7, p0),
        endpoint(bits >> 14, p0),
        endpoint(bits >> 21, p0),
        endpoint(bits >> 28, p0),
    ];
    let e1 = [
        endpoint(bits >> 35, p1),
        endpoint(bits >> 42, p1),
        endpoint(bits >> 49, p1),
        endpoint(bits >> 56, p1),
    ];
    let sel = selectors(bits);
    for (texel, slot) in out.iter_mut().enumerate() {
        // A mode-6 index is four bits of a six-bit weight: `(i << 2) | (i >> 2)`
        // is the specification's expansion, so 15 is 63/64 of the way to the
        // far endpoint and not all of it.
        let ix = u32::from(sel[texel]);
        let w = (ix << 2) | (ix >> 2);
        for (ch, value) in slot.iter_mut().enumerate() {
            let blended = ((64 - w) * u32::from(e0[ch]) + w * u32::from(e1[ch]) + 32) >> 6;
            *value = unorm(blended as u8);
        }
    }
    Ok(())
}
