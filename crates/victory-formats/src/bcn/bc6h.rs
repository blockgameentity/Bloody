//! BC6H: HDR endpoints in half-float encodings across 14 modes (0-13).
//!
//! Modes 0-9 partition the 4x4 block into two subsets with 3-bit indices (2 bits
//! at each subset's anchor texel) and a 5-bit partition shape. Modes 10-13 use
//! one subset with 4-bit indices (3 bits at texel 0).
//!
//! Transformed modes store endpoint 0 (`w`) at `base_bits` precision and deltas
//! (`x`, `y`, `z`) that are ALWAYS sign-extended from their delta bit-width,
//! added modulo `2^base_bits` to `w`, and then unquantized at `base_bits`
//! precision — never at the delta's bit-width.

mod modes;

#[cfg(test)]
#[path = "tests_bc6h.rs"]
mod tests_bc6h;

#[cfg(test)]
#[path = "tests_bc6h_two.rs"]
mod tests_bc6h_two;

use super::bc7::Bits;
use super::bc7::tables::{PARTITION2, WEIGHT3, WEIGHT4};
use super::{BcFormat, Texels};
use modes::{Mode, parse_mode, read_fields};

/// Decodes one 16-byte `BC6H_UF16` or `BC6H_SF16` block into 16 RGBA texels.
pub(super) fn block(fmt: BcFormat, block: &[u8], out: &mut Texels) -> Result<(), String> {
    let signed = fmt.is_signed();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&block[..16]);
    let mut bits = Bits::new(&bytes);
    let mode = parse_mode(&mut bits)?;
    let (raw, partition) = read_fields(mode, &mut bits);
    let endpoints = unquantize_endpoints(mode, raw, signed);

    let subsets = usize::from(mode.subsets);
    let (index_bits, weights): (u32, &[u32]) = if subsets == 2 {
        (3, &WEIGHT3)
    } else {
        (4, &WEIGHT4)
    };
    for (texel, slot) in out.iter_mut().enumerate() {
        let (subset, anchor) = if subsets == 2 {
            let entry = PARTITION2[partition][texel];
            (usize::from(entry & 1), entry & 0x80 != 0)
        } else {
            (0, texel == 0)
        };
        let index = bits.get(index_bits - u32::from(anchor)) as usize;
        let weight = weights[index];
        let e0 = endpoints[subset * 2];
        let e1 = endpoints[subset * 2 + 1];
        for ch in 0..3 {
            let interp = lerp(e0[ch], e1[ch], weight);
            let half = finish_unquantize(interp, signed);
            slot[ch] = f16_to_f32(half);
        }
        slot[3] = 1.0;
    }
    Ok(())
}

fn sign_extend(value: u32, bits: u8) -> i32 {
    let shift = 32 - u32::from(bits);
    ((value << shift) as i32) >> shift
}

fn unquantize_endpoints(mode: &Mode, raw: [[u32; 3]; 4], signed: bool) -> [[i32; 3]; 4] {
    let prec = mode.base_bits;
    let mask = (1u32 << prec) - 1;
    let count = usize::from(mode.subsets) * 2;
    let mut out = [[0i32; 3]; 4];
    for ch in 0..3 {
        let w_raw = raw[0][ch];
        let w = if signed { sign_extend(w_raw, prec) } else { w_raw as i32 };
        out[0][ch] = unquantize(w, prec, signed);
        for e in 1..count {
            let val = if mode.transformed {
                let delta = sign_extend(raw[e][ch], mode.delta_bits[ch]);
                let sum = w_raw.wrapping_add(delta as u32) & mask;
                if signed { sign_extend(sum, prec) } else { sum as i32 }
            } else if signed {
                sign_extend(raw[e][ch], prec)
            } else {
                raw[e][ch] as i32
            };
            out[e][ch] = unquantize(val, prec, signed);
        }
    }
    out
}

/// D3D11/12 BC6H `Unquantize` at `prec` (base endpoint bit-width).
pub(super) fn unquantize(comp: i32, prec: u8, signed: bool) -> i32 {
    if !signed {
        if prec >= 15 {
            comp
        } else if comp == 0 {
            0
        } else if comp == (1 << prec) - 1 {
            0xFFFF
        } else {
            ((comp << 15) + 0x4000) >> (prec - 1)
        }
    } else if prec >= 16 {
        comp
    } else {
        let (neg, abs) = if comp < 0 { (true, -comp) } else { (false, comp) };
        let max = (1 << (prec - 1)) - 1;
        let u = if abs == 0 {
            0
        } else if abs >= max {
            0x7FFF
        } else {
            ((abs << 15) + 0x4000) >> (prec - 1)
        };
        if neg { -u } else { u }
    }
}

fn lerp(e0: i32, e1: i32, weight: u32) -> i32 {
    let w = weight as i32;
    ((64 - w) * e0 + w * e1 + 32) >> 6
}

/// D3D11/12 BC6H `FinishUnquantize` after interpolation -> IEEE binary16 bits.
pub(super) fn finish_unquantize(val: i32, signed: bool) -> u16 {
    if !signed {
        ((val * 31) >> 6) as u16
    } else {
        let scaled = if val < 0 {
            -(((-val) * 31) >> 5)
        } else {
            (val * 31) >> 5
        };
        if scaled < 0 {
            (((-scaled) as u16) & 0x7FFF) | 0x8000
        } else {
            scaled as u16
        }
    }
}

/// Converts IEEE 754 binary16 bits to `f32`.
pub(super) fn f16_to_f32(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exp = u32::from((half >> 10) & 0x1F);
    let mant = u32::from(half & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x3FF) << 13))
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}
