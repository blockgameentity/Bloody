//! PS_PedTexturedCutOutTint_Zero, ten builds: the console's primitive-ordered
//! pixel shading (rasterizer-ordered views), decoded as "nothing to wait for".
//!
//! Ported from vodka (GPL-3.0, `larp-shader/src/emit/by_hash/code.rs`
//! `POPS_NOTHING_TO_WAIT_FOR` and its ten entries; the words verbatim).
//!
//! Their SPI_SHADER_PGM_RSRC2_PS has LOAD_COLLISION_WAVEID (bit 25), the only ten
//! of the title's pixel programs with it, so the hardware loads the collision wave
//! id into s18, the register after the user registers. The stretch (at 0x2d3c in
//! the builds of 12,544 bytes of code, at 0x2f94 in those of 13,120; the same words
//! in all ten) decodes it: bits 28-29 the packer (written to HW_REG_POPS_PACKER),
//! bits 0-9 the wave's own id, bits 16-25 the newest earlier wave that covers a
//! pixel of this one, bit 31 whether there is one. With bit 31 clear, s[0:1] = EXEC
//! and the branch at +0x80 skips the wait; else the wave sleeps and reads
//! `src_pops_exiting_wave_id` (operand 239) until the overlapped wave has gone.
//!
//! The host has neither value. Ours loads nothing into s18 (an undefined dword) and
//! reads operand 239 as 0, with which the loop, once entered, never leaves before
//! the loop bound. The replacement decodes the collision wave id 1 (wave 1, packer
//! 0, nothing overlapping) and reads 1 for the exiting wave: for a wave with
//! nothing to wait for that is the title's own path. What differs is only in values
//! nothing reads behind the stretch (s1, s2, s4, s5, SCC, the packer field); with an
//! exiting id of 1 the loop, if it were entered, leaves after one round. The three
//! UAVs the section reads and writes are not ordered on the host (vodka declares
//! them rasterizer ordered, `ORDERED_VIEWS`; ours has no fragment interlock yet).

use super::Code;

/// The stretch's replacement (vodka's words).
const NOTHING_TO_WAIT_FOR: &[u32] = &[
    0xBE81_0380, // +0x00 s_mov_b32 s1, 0 (s_bfe_u32 s1, s18, 28, 2 in the title's code: the packer)
    0xBF80_0000, // +0x04 s_nop 0 (the literal of the s_bfe_u32)
    0x7E18_0F0C, // +0x08 v_cvt_u32_f32 v12, v12
    0x7E1C_0F0E, // +0x0c v_cvt_u32_f32 v14, v14
    0xBE82_0381, // +0x10 s_mov_b32 s2, 1 (s_bfe_u32 s2, s18, 0, 10: the wave's own id)
    0xBF80_0000, // +0x14 s_nop 0
    0x7E16_0F0B, // +0x18 v_cvt_u32_f32 v11, v11
    0x8F01_8101, // +0x1c s_lshl_b32 s1, s1, 1
    0x3418_1886, // +0x20 v_lshlrev_b32 v12, 6, v12
    0x341C_1C8B, // +0x24 v_lshlrev_b32 v14, 11, v14
    0xBE85_0380, // +0x28 s_mov_b32 s5, 0 (s_bfe_u32 s5, s18, 16, 10: the newest overlapped wave's id)
    0xBF80_0000, // +0x2c s_nop 0
    0xBE84_0702, // +0x30 s_not_b32 s4, s2
    0xBE80_0380, // +0x34 s_mov_b32 s0, 0 (s_lshr_b32 s0, s18, 31: whether an earlier wave overlaps)
    0x8801_8101, // +0x38 s_or_b32 s1, s1, 1
    0x8105_0405, // +0x3c s_add_i32 s5, s5, s4
    0xD772_000B, // +0x40 v_or3_b32 v11, v12, v11, v14
    0x043A_170C, // +0x44
    0x7E08_0F04, // +0x48 v_cvt_u32_f32 v4, v4
    0xBF06_8000, // +0x4c s_cmp_eq_u32 s0, 0
    0xB981_1019, // +0x50 s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s1
    0x8580_807E, // +0x54 s_cselect_b64 s[0:1], exec, 0
    0x8102_0481, // +0x58 s_add_i32 s2, 1, s4 (src_pops_exiting_wave_id for the 1)
    0x3418_1690, // +0x5c v_lshlrev_b32 v12, 16, v11
    0x3616_08FF, // +0x60 v_and_b32 v11, lit(0x0000ffff), v4
    0x0000_FFFF, // +0x64
    0xBF08_0502, // +0x68 s_cmp_gt_u32 s2, s5
    0x8582_807E, // +0x6c s_cselect_b64 s[2:3], exec, 0
    0xD76F_0004, // +0x70 v_lshl_or_b32 v4, v11, 4, 15
    0x023D_090B, // +0x74
    0x8880_0200, // +0x78 s_or_b64 s[0:1], s[0:1], s[2:3]
    0x87EA_007E, // +0x7c s_and_b64 vcc, exec, s[0:1]
    0xBF87_0004, // +0x80 s_cbranch_vccnz to +0x94 (past the wait)
    0xBF8E_FFFF, // +0x84 s_sleep 0xffff
    0x8100_0481, // +0x88 s_add_i32 s0, 1, s4 (src_pops_exiting_wave_id for the 1)
];

/// `s_bfe_u32 s1, s18, lit`: the stretch's first word in the title's code.
const BFE_PACKER: u32 = 0x9381_FF12;

const fn at(len: usize, fnv: u64) -> Code {
    let from = if len == 12544 { 0x2d3c } else { 0x2f94 };
    Code {
        len,
        fnv,
        from,
        to: from + 0x8c,
        words: NOTHING_TO_WAIT_FOR,
        every_host: true,
        opt_in: false,
        was: &[BFE_PACKER],
    }
}

/// The ten builds (vodka 8c5ae9ea0f2158eb, a76619e2dcb45652, aafcf40b30b9df18,
/// c1dacd75698a5db8, c94ff21793ffd81e, f0296ce9fbe481cb; 09cee52e3ebbdf51,
/// 1b1bee1ab00a82b5, 5ac9e7769a54e90c, bb3f113d13bd2788).
pub(super) const POPS: &[Code] = &[
    at(12544, 0xc0b5_fee4_8189_eac6),
    at(12544, 0x0d3d_a701_c314_2bfc),
    at(12544, 0x9dae_2159_b3ba_f2da),
    at(12544, 0x360c_f888_fda3_ba53),
    at(12544, 0xb9e3_5213_7512_6957),
    at(12544, 0x6e52_c079_642e_05b6),
    at(13120, 0xafe8_a8de_c021_bf16),
    at(13120, 0x666d_e27d_4f9d_bbb1),
    at(13120, 0x05f9_7ee1_33cf_94b3),
    at(13120, 0x3865_f318_9dcb_baa7),
];
