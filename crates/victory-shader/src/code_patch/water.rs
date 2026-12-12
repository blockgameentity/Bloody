//! The water programs' code rules (`water_shading:*`), with their reasons.
//!
//! Ported from vodka (GPL-3.0, `larp-shader/src/emit/by_hash/code.rs`), entry by
//! entry; offsets, keys and words are vodka's, the `was` words ours (checked on
//! the archive by `victory-shaders/tests/code_patch.rs`).

use super::Code;

/// `v_cmpx_eq_u32 exec, 0, v19`.
const CMPX_V19: u32 = 0x7DA4_2680;
/// `v_cmpx_eq_u32 exec, 0, v20`.
const CMPX_V20: u32 = 0x7DA4_2880;
/// `v_cmpx_eq_i32 exec, s14, v6`: the election of a tile-list allocation.
const ELECT: u32 = 0x7D24_0C0E;

/// One `v_cmpx` that keeps thread 0 alone for the tile's LDS identities, made
/// an `s_nop` (see [`WATER`]).
const fn every_lane(len: usize, fnv: u64, from: usize, was: &'static [u32]) -> Code {
    Code { len, fnv, from, to: from + 4, words: &[super::S_NOP], every_host: true, opt_in: false, was }
}

/// The table.
///
/// The transmission volumetrics for water (8x8 groups, one console wave). The lanes
/// taken out of EXEC on the way in (outside the image, dry pixels, all-zero texels) are
/// never put back before the LDS accesses. Thread 0 alone (`v_or_b32 v19, v1, v0`,
/// `v_cmpx_eq_u32 exec, 0, v19`, EXEC put back after the store) writes LDS[0] = 0 and
/// LDS[4] = -1 (`ds_write2_b32`): the identities of the `ds_max_u32` into LDS[0] and the
/// `ds_min_u32` into LDS[4] (f16 depth over the lane's y and x bytes), which a
/// `ds_read2_b32` reads back to pick the tile's min and max lanes. Nothing else touches
/// LDS. When thread 0 of a tile is a dry pixel and other lanes are water, nothing writes
/// the two words: the min, the max and the two lanes picked come from whatever the memory
/// held, undefined on the host (zero-initialised, LDS[4] = 0 is the wrong identity for
/// the min), stale on the console. vodka saw it as black 16x16 blocks of render pixels
/// along the waterline (CS_Transmission finds no weight at its taps). The replacement is
/// the `v_cmpx`, so that every lane writes the same two constants to the same two dwords;
/// EXEC at the min, max and read is a part of EXEC at the store, so every tile that uses
/// the words has them. Nothing between the `v_cmpx` and the EXEC restore reads EXEC but
/// the store; v19/v20 are written again before any read; the `v_cmpx` writes no other
/// register. Where thread 0 is water the words are what they were. Valid console code
/// with the same result.
pub(super) const WATER: &[Code] = &[
    // CS_TransmissionVolumetrics_Tiled (ours 9c1b9eba2ed60a8d, vodka 5dc3b25986622949):
    // the `v_cmpx` at 0x224 before the `ds_write2_b32` at 0x230; v19/v20 written again at
    // 0x24c and 0x254.
    every_lane(14528, 0xdd96_a4a9_16a1_62b7, 0x224, &[CMPX_V19]),
    // CS_TransmissionVolumetrics_Tiled_LocalLights (ours 75e5d4a9ba704312, vodka
    // 6f225b641c5b0708): the same tile, `v_cmpx` at 0x238, store 0x244, v19/v20 written
    // again at 0x260 and 0x268.
    every_lane(22592, 0x8ea4_3934_218a_8a8f, 0x238, &[CMPX_V19]),
    // CS_TransmissionVolumetrics (ours eafaa1e48defad03, vodka 6871d6e4b3ac9a10), run over
    // the whole half-size image: two copies of the body, the dry-first-gather lanes in the
    // first (0x194..0x587c), the water lanes in the second (from 0x5880). Each copy begins
    // with the tile's thread-0 store; a group whose thread 0 is dry runs the second copy
    // with nothing having written the words. Both `v_cmpx` (v20 here), as above; no group
    // runs both copies, so none inherits words from the other.
    every_lane(44800, 0x19f9_5310_bb6c_3a94, 0x1c0, &[CMPX_V20]),
    every_lane(44800, 0x19f9_5310_bb6c_3a94, 0x58b8, &[CMPX_V20]),
    // CS_TransmissionVolumetrics_VolumePortalsOnly (ours 78a1547e5327a659, vodka
    // a10179ab7eda0dc3): the same two copies (v19; stores at 0x1cc and 0x5734).
    every_lane(44032, 0x3167_8bb5_96b1_579e, 0x1c0, &[CMPX_V19]),
    every_lane(44032, 0x3167_8bb5_96b1_579e, 0x5728, &[CMPX_V19]),
    // CS_TransmissionVolumetrics_Tiled_LocalLights again, 32-lane hosts, opt-in: the loop
    // over the light bits of one word (0x3038-0x48bc). The compiler carries the bits still to
    // visit through a VGPR (`v_mov_b32 v105, s0` at 0x3030 or `v_mov_b32 v105, s6` at
    // 0x3038) and back with `v_readfirstlane_b32 s88, v105` (0x3040); the loop ends when one
    // bit is left. In vodka's split-wave lowering a host wave with no lane of the region read
    // a thread whose v105 was never written, and the loop ran to the iteration limit. The
    // replacement moves the scalar itself (s_mov_b32 s88, s0 / s6) and drops the read; v105
    // is written again at 0x3054 under the same EXEC before any other read. Same s88 on the
    // console. Ours runs `v_readfirstlane` over the whole console wave, so it is opt-in.
    Code {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        from: 0x3030,
        to: 0x3044,
        words: &[
            0xBED8_0300, // 3030 s_mov_b32 s88, s0 (v_mov_b32 v105, s0 in the title's code)
            0xBF82_0002, // 3034 s_branch 2 (to 0x3040, as in the title's code)
            0xBED8_0306, // 3038 s_mov_b32 s88, s6 (v_mov_b32 v105, s6)
                         // 303c s_nop 0; 3040 s_nop 0 (v_readfirstlane_b32 s88, v105)
        ],
        every_host: false,
        opt_in: true,
        was: &[0x7ED2_0200, 0xBF82_0002, 0x7ED2_0206],
    },
    // CS_TransmissionVolumetrics_GenerateTiles (ours 1104342644cb7aa0, vodka
    // 1aa247ed3653b616), 32-lane hosts, opt-in: each of its two tile-list allocations
    // (`buffer_atomic_add` of the counter buffer's dwords 0 and 8) elects one lane
    // (`v_cmpx_eq_i32 exec, s14, v6`, s14 the first lane of EXEC), adds the lane count
    // (`s_bcnt1_i32_b64`) and hands each lane base + its rank (`v_readfirstlane_b32`,
    // `v_mbcnt`). In vodka's split-wave lowering the lanes of one console wave reached the
    // allocation on different loop passes, a part without the elected lane took slots
    // another part reserved (dark blocks on the water). Here every lane takes its own slot:
    // no election, an add of 1, the atomic's own result as its slot. Stretches keep their
    // lengths, so no branch moves. Same set of slots on the console, in another order.
    Code {
        len: 2112,
        fnv: 0x377a_8d97_4fb8_631f,
        from: 0x6c8,
        to: 0x700,
        words: &[
            0xBF80_0000, // 6c8 s_nop 0 (v_cmpx_eq_i32 exec, s14, v6: the election)
            0xBF88_0005, // 6cc s_cbranch_execz
            0xBE82_0381, // 6d0 s_mov_b32 s2, 1 (s_bcnt1_i32_b64 s2, s[2:3])
            0x7E0A_0202, // 6d4 v_mov_b32 v5, s2
            0xBF80_0000, // 6d8 s_nop 0
            0xE0C8_4000, // 6dc buffer_atomic_add v5, off, s[36:39], 0 glc (dword 0)
            0x8009_0500, // 6e0
            0xBEFE_040C, // 6e4 s_mov_b64 exec, s[12:13]
            0x7E0C_0280, // 6e8 v_mov_b32 v6, 0 (v_mbcnt_lo_u32_b32 v6, exec_lo, 0)
            0xBF80_0000, // 6ec s_nop 0
            0xBF8C_3F70, // 6f0 s_waitcnt vmcnt(0)
            0xBE82_0380, // 6f4 s_mov_b32 s2, 0 (v_readfirstlane_b32 s2, v5)
            0x7E0A_0305, // 6f8 v_mov_b32 v5, v5 (v_mbcnt_hi_u32_b32 v5, exec_hi, v6)
                         // 6fc s_nop 0; 700 v_add_nc_u32 v5, s2, v5: the lane's own slot
        ],
        every_host: false,
        opt_in: true,
        was: &[ELECT],
    },
    // GenerateTiles' second allocation (dword 8): see the first.
    Code {
        len: 2112,
        fnv: 0x377a_8d97_4fb8_631f,
        from: 0x72c,
        to: 0x76c,
        words: &[
            0xBF80_0000, // 72c s_nop 0 (v_cmpx_eq_i32 exec, s14, v6: the election)
            0xBF88_0005, // 730 s_cbranch_execz
            0xBE82_0381, // 734 s_mov_b32 s2, 1 (s_bcnt1_i32_b64 s2, s[2:3])
            0x7E0A_0202, // 738 v_mov_b32 v5, s2
            0xBF80_0000, // 73c s_nop 0
            0xE0C8_4020, // 740 buffer_atomic_add v5, off, s[36:39], 0 offset:32 glc (dword 8)
            0x8009_0500, // 744
            0xBEFE_040C, // 748 s_mov_b64 exec, s[12:13]
            0xF420_008E, // 74c s_buffer_load_dword s2, s[28:31], 0xbc
            0xFA00_00BC, // 750
            0x7E0C_0280, // 754 v_mov_b32 v6, 0 (v_mbcnt_lo_u32_b32 v6, exec_lo, 0)
            0xBF80_0000, // 758 s_nop 0
            0xBF8C_3F70, // 75c s_waitcnt vmcnt(0)
            0xBE83_0380, // 760 s_mov_b32 s3, 0 (v_readfirstlane_b32 s3, v5)
            0x7E0A_0305, // 764 v_mov_b32 v5, v5 (v_mbcnt_hi_u32_b32 v5, exec_hi, v6)
                         // 768 s_nop 0; 76c v_add_nc_u32 v5, s3, v5: the lane's own slot
        ],
        every_host: false,
        opt_in: true,
        was: &[ELECT],
    },
];
