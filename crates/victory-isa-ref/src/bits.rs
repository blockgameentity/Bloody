//! The bit-level primitives the instructions are defined in terms of.
//!
//! All of these follow the manual's definition: a shift count of 32 or more
//! produces zero (`lshr`/`shl`) or a full sign fill (`ashr`), never a masked
//! count. This is the one place a host `<<` would silently differ: Rust's
//! `<<` panics or masks in debug/release, the GPU defines it.

/// `a << b`, zero when `b >= 32`.
pub(crate) fn shl32(a: u32, b: u32) -> u32 {
    if b >= 32 { 0 } else { a << b }
}

/// `a >> b` with the top filled by zeros, zero when `b >= 32`.
pub(crate) fn lshr32(a: u32, b: u32) -> u32 {
    if b >= 32 { 0 } else { a >> b }
}

/// `a >> b` with the top filled by the sign bit; `b >= 32` gives all ones for a
/// negative `a` and zero otherwise.
pub(crate) fn ashr32(a: i32, b: u32) -> i32 {
    if b >= 32 {
        if a < 0 { -1 } else { 0 }
    } else {
        a >> b
    }
}

/// Six bits of a 32-bit offset: counts are taken modulo 64 here, and callers
/// use the full value where the manual says out-of-range is out-of-range.
pub(crate) fn reverse_bits32(a: u32) -> u32 {
    a.reverse_bits()
}

/// `a << b` on 64 bits, zero when `b >= 64`.
pub(crate) fn shl64(a: u64, b: u32) -> u64 {
    if b >= 64 { 0 } else { a << b }
}

/// `a >> b` on 64 bits, zero when `b >= 64`.
pub(crate) fn lshr64(a: u64, b: u32) -> u64 {
    if b >= 64 { 0 } else { a >> b }
}

/// `a >> b` on 64 bits with the top filled by the sign bit: `b >= 64` gives all
/// ones for a negative `a` and zero otherwise.
pub(crate) fn ashr64(a: i64, b: u32) -> i64 {
    if b >= 64 {
        if a < 0 { -1 } else { 0 }
    } else {
        a >> b
    }
}

/// `s_absdiff_i32`: `|a - b|` of two signed words. The subtraction is done at
/// 64 bits because the difference of two `i32`s is one bit wider than either,
/// and `INT_MAX - INT_MIN` has to come out as `0xffff_ffff`, not as a wrap.
pub(crate) fn absdiff_i32(a: i32, b: i32) -> u32 {
    (i64::from(a) - i64::from(b)).unsigned_abs() as u32
}

/// AMD RDNA2 `v_perm_b32(S0=a, S1=b, S2=sel)`: concatenates `{a, b}` (`b` =
/// low bytes `0..3`, `a` = high bytes `4..7`). For each output byte `n`:
/// - `0x00..=0x03`: byte `s` of `b` (`S1`)
/// - `0x04..=0x07`: byte `s - 4` of `a` (`S0`)
/// - `0x08`: `(b >> 15) & 1 != 0 ? 0xff : 0x00`
/// - `0x09`: `(b >> 31) & 1 != 0 ? 0xff : 0x00`
/// - `0x0A`: `(a >> 15) & 1 != 0 ? 0xff : 0x00`
/// - `0x0B`: `(a >> 31) & 1 != 0 ? 0xff : 0x00`
/// - `0x0C`: `0x00`
/// - `>= 0x0D`: `0xFF`
pub(crate) fn perm_b32(a: u32, b: u32, sel: u32) -> u32 {
    let low = b.to_le_bytes();
    let high = a.to_le_bytes();
    let mut out = [0u8; 4];
    for (n, slot) in out.iter_mut().enumerate() {
        let s = (sel >> (8 * n)) & 0xff;
        *slot = match s {
            0x00..=0x03 => low[s as usize],
            0x04..=0x07 => high[(s - 4) as usize],
            0x08 => if (b >> 15) & 1 != 0 { 0xff } else { 0x00 },
            0x09 => if (b >> 31) & 1 != 0 { 0xff } else { 0x00 },
            0x0a => if (a >> 15) & 1 != 0 { 0xff } else { 0x00 },
            0x0b => if (a >> 31) & 1 != 0 { 0xff } else { 0x00 },
            0x0c => 0x00,
            _ => 0xff,
        };
    }
    u32::from_le_bytes(out)
}

/// `sign_extend(value[m-1:0], dest_bits)`: `v_bfe_i32` and `s_bfe_i32` sign the
/// extracted field into bits 31..m.
pub(crate) fn sign_extend(value: u32, bits: u32) -> u32 {
    // A width of zero extracts nothing, and a width of 32 is the whole word:
    // both are defined, and neither is a shift by 32.
    if bits == 0 {
        return 0;
    }
    if bits >= 32 {
        return value;
    }
    let shift = 32 - bits;
    (((value << shift) as i32) >> shift) as u32
}

/// `v_alignbit_b32(S0=a, S1=b, S2=shift)`: the 64-bit pair `{a, b}` shifted
/// right by `shift & 31`, taking the low 32 bits.
pub(crate) fn alignbit_b32(a: u32, b: u32, shift: u32) -> u32 {
    let pair = ((a as u64) << 32) | b as u64;
    (pair >> (shift & 31)) as u32
}

/// `v_alignbyte_b32(S0=a, S1=b, S2=shift)`: the 64-bit pair `{a, b}` shifted
/// right by `(shift & 3) * 8` bits, taking the low 32 bits.
pub(crate) fn alignbyte_b32(a: u32, b: u32, shift: u32) -> u32 {
    alignbit_b32(a, b, (shift & 3) * 8)
}

/// `v_bfm_b32`: `((1 << size) - 1) << offset`, with `size >= 32` giving all
/// ones shifted by `offset`'s bits set.
pub(crate) fn bfm_b32(size: u32, offset: u32) -> u32 {
    let mask = if size >= 32 {
        u32::MAX
    } else {
        (1u32 << size) - 1
    };
    mask << (offset & 31)
}

/// The 5-bit offset in `[4:0]` and 7-bit width in `[22:16]` of a `*_bfe` control
/// word, with the width capped at the register's own width.
pub(crate) fn bfe(control: u32) -> (u32, u32) {
    let offset = control & 0x1f;
    let size = (control >> 16) & 0x7f;
    (offset, size.min(32))
}

/// The median of three unsigned values.
pub(crate) fn med_u32(a: u32, b: u32, c: u32) -> u32 {
    a.max(b).min(a.min(b).max(c))
}
