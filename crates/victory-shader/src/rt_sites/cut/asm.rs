//! The few GFX10 encodings a cut walk is written with. Each is decoded back in
//! `cut_tests` and compared as text.

pub const VCC: u32 = 106;
pub const EXEC: u32 = 126;
const LITERAL: u32 = 255;

/// A 9-bit source operand: a VGPR.
pub fn v(reg: u8) -> u32 {
    256 + u32::from(reg)
}

/// An inline integer constant 0..=64.
pub fn int(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}

const fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}

const fn sopp(op: u32, imm: u16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u32
}

pub const S_NOP: u32 = sopp(0, 0);

pub fn s_mov(dst: u32, src: u32) -> u32 {
    sop1(0x03, dst, src)
}

pub fn s_mov_b64(dst: u32, src: u32) -> u32 {
    sop1(0x04, dst, src)
}

pub fn s_and_saveexec(dst: u32, src: u32) -> u32 {
    sop1(0x3c, dst, src)
}

pub fn s_and(dst: u32, a: u32, b: u32) -> u32 {
    sop2(0x0e, dst, a, b)
}

/// `words` is the signed distance from the next instruction, in dwords.
pub fn s_branch(words: i32) -> u32 {
    sopp(0x02, words as u16)
}

pub fn s_cbranch_execz(words: i32) -> u32 {
    sopp(0x08, words as u16)
}

pub fn v_mov(dst: u8, src: u32) -> u32 {
    0x7E00_0000 | u32::from(dst) << 17 | 0x01 << 9 | src
}

const fn vop2(op: u32, dst: u8, src0: u32, src1: u8) -> u32 {
    op << 25 | (dst as u32) << 17 | (src1 as u32) << 9 | src0
}

pub fn v_and(dst: u8, src0: u32, src1: u8) -> u32 {
    vop2(0x1b, dst, src0, src1)
}

pub fn v_lshlrev(dst: u8, src0: u32, src1: u8) -> u32 {
    vop2(0x1a, dst, src0, src1)
}

pub fn v_cmp_ne_u32(src0: u32, src1: u8) -> u32 {
    0x7C00_0000 | 0xc5 << 17 | u32::from(src1) << 9 | src0
}

/// EXEC = `src0 != src1` of the lanes running: VCC and SCC are kept.
pub fn v_cmpx_ne_u32(src0: u32, src1: u8) -> u32 {
    0x7C00_0000 | 0xd5 << 17 | u32::from(src1) << 9 | src0
}

/// `v_add_nc_u32 dst, literal, src`: the carrier of an operation the emitter
/// lowers itself. It reads `src` and writes `dst`, and no analysis can fold it
/// where `src` differs per lane.
pub fn carrier(dst: u8, src: u8, literal: u32) -> [u32; 2] {
    [vop2(0x25, dst, LITERAL, src), literal]
}

/// `s_load_dwordx4 dst, base, offset` (a byte offset).
pub fn s_load_x4(dst: u32, base: u32, offset: u32) -> [u32; 2] {
    [0xF400_0000 | 0x02 << 18 | dst << 6 | base >> 1, u32::from(crate::gfx10::NULL) << 25 | offset]
}
