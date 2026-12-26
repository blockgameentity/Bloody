//! Stretches of single programs' GFX10 code replaced before decoding.
//!
//! A rule belongs here when the title's code is valid on the console but asks
//! the host for something the console never does, and only that program does
//! it. The title is never updated, so a program's code never changes and a
//! rule holds for good. The key is the length and the FNV-1a (64-bit) of the
//! code as stored (containers that differ only around the code share a rule);
//! a rule replaces `from..to` with its words, then `s_nop` up to `to`.
//! [`crate::native::NativeProgram::patched_code`] applies them, which every
//! translation path builds its IR from.
//!
//! Ported from vodka (GPL-3.0, `larp-shader/src/emit/by_hash.rs` `CODE` and
//! `by_hash/code.rs`), entry by entry with its reason. `VICTORY_CODE_PATCH=0`
//! decodes every program as stored, `=all` adds the opt-in rules (keyed in the
//! shader caches). The water programs' rules are in `code_patch/water.rs`; `water_reject.rs`
//! has a switch of its own (`VICTORY_WATER_REJECT`, default on) and is not in the table; nor are
//! `taa_width.rs` (`VICTORY_OUTPUT`) and `pyramid_4x3.rs` (`VICTORY_PYRAMID_4X3=1`).

/// A stretch of one program's code replaced by other code.
pub struct Code {
    /// The key: the code's length in bytes and its FNV-1a (64-bit).
    pub len: usize,
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, then `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// What the title's code there is, word for word (the rule applies only to
    /// these words, so a key collision changes nothing).
    pub was: &'static [u32],
    /// Whether the rule holds on every host, or only on one of 32-lane waves (code
    /// with no form there; a host with the console's waves runs the title's code).
    pub every_host: bool,
    /// Applied only with `VICTORY_CODE_PATCH=all`: a rule for a fault vodka's lowering
    /// had that ours is not shown to have (the result is the same either way).
    pub opt_in: bool,
}

const S_NOP: u32 = 0xBF80_0000;

/// The table.
pub const CODE: &[Code] = &[
    // meshlet_tessellation:CS_CalcChunkOffsets (ours 9881dad7309f821a, vodka 792af18f4ca4c474):
    // the mesh dispatch record it writes. A console mesh dispatch has one dimension: its
    // indirect signature is one 12-byte mesh argument, its direct call is always (x, 1, 1),
    // and the console's mesh programs read the group's x alone, so a record means x groups
    // whatever its second and third dwords hold. On the host the same 12 bytes are the three
    // counts of `vkCmdDrawMeshTasksIndirectEXT` (x * y * z groups). Every writer of mesh
    // records stores (x, 1, 1) (the batch cull's InitArgs, the frame heap's defaults) but
    // this program: at 0x24c it stores v[4:7] = (the groups of the three chunk sizes summed
    // at 0x224, 0, 0, 0), the record `pass_meshlet_tess_draw_groups_q` executes, which on
    // the host is x * 0 * 0 groups: every tessellated draw empty.
    //
    // The replacement stores (x, 1, 1, 0): the moves of 0 into v5 and v6 at 0x1c4 and 0x1c8
    // become moves of 1. Nothing reads v5 or v6 between them and the store at 0x24c (the
    // stores at 0x230-0x240 take v[14:17], v[0:3] and v[10:13]), and v7, the record's fourth
    // dword, stays 0. On the console the code is as valid and draws the same.
    Code {
        len: 768,
        fnv: 0x89a2_528d_b866_59d0,
        from: 0x1c4,
        to: 0x1cc,
        words: &[
            0x7E0A_0281, // 1c4 v_mov_b32 v5, 1
            0x7E0C_0281, // 1c8 v_mov_b32 v6, 1
        ],
        every_host: true,
        opt_in: false,
        was: &[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ],
    },
    // CS_DefragHeap_ComputeRelocations (ours ff50dc44dd404070 vfx_triangleClip, vodka
    // 02384a60fda6f2d0; and 207f9f0000cfb4b0 vfx_proj_decal_trail, vodka 22338086ea4c5364):
    // groups of 128 threads, two console waves, LDS. Its scan (0xcc..0x5dc) needs a wave of
    // 64: wave 0 (threads 0..63, `v_cmpx_gt_u32 64, v0` at 0xcc) walks the heap's blocks up
    // and lists the free ones (tag to LDS[0x2024 + 4n], footer to LDS[0x3024 + 4n], count in
    // LDS[4]), wave 1 walks down and lists the used ones (LDS[0x24 + 4n], LDS[0x1024 + 4n],
    // LDS[0]). Each round lane i holds block i of the round, the qualifying lanes take list
    // slots by `v_mbcnt`, and lane 63 steps to block 64, which `v_readlane_b32 .., 63` hands
    // the next round: on a 32-lane host the lower host wave has no lane 63, and no exchange
    // can give it one (the two console waves run different loops for different numbers of
    // rounds, so a group barrier inside either would wait for threads that never come). The
    // translator refuses it at wave 32 (`v_readlane_b32 of lane 63`: 2 of the 3 refusals of
    // the wave-32 gate). The two waves share nothing in the scan but constants thread 0 wrote
    // before the first barrier; from the barrier at 0x5e4 the program is right a lane at a
    // time.
    //
    // The replacement is that serial walk done once by one lane per console wave (thread 0
    // for wave 0, thread 64 for wave 1; the others skip it): the same blocks' tags loaded,
    // the same words to the same LDS dwords, the same final counts, the console's rounds
    // kept (an inner loop of 64, an outer one), no cross-lane instruction; itself valid
    // console code with the same result. It writes v5..v12, s2, s3 (set again after 0x5dc
    // before any read) and reads v0, v4, v24, v25 and the heap's descriptor s8..s11. vodka
    // checked it by interpreting both codes (console's in waves of 64, the replacement a
    // lane at a time) on well-formed and arbitrary heaps: identical LDS, heap reads and
    // outputs wherever the order of the atomics is fixed. Only on 32-lane hosts.
    Code {
        len: 2880,
        fnv: 0xbb0a_7864_d480_5479,
        from: 0xcc,
        to: 0x5dc,
        words: DEFRAG_SCAN,
        every_host: false,
        opt_in: false,
        was: &[
            0x7DA8_00C0, // 0cc v_cmpx_gt_u32 exec, 64, v0
        ],
    },
    // The same program in another build: outside 0xcc..0x5dc the same words but for two
    // `v_nop` payloads; inside, independent instructions in another order (moves at
    // 0x130/0x138, 0x208/0x20c, 0x3d4/0x3d8 swapped, `s_and_b64` at 0x230 commuted). What the
    // replacement reads and what the code after 0x5dc reads of it are the same.
    Code {
        len: 2880,
        fnv: 0xd18d_1f34_9527_02ae,
        from: 0xcc,
        to: 0x5dc,
        words: DEFRAG_SCAN,
        every_host: false,
        opt_in: false,
        was: &[
            0x7DA8_00C0, // 0cc v_cmpx_gt_u32 exec, 64, v0
        ],
    },
    // vodka #2998 / #404: CS_GenerateRayCoords (022eb4531da1421b), the atmospheric fog's
    // classifier. Each group emits a 2x2 block of fog reconstruction tiles into one of two
    // compacted lists; partial groups on edge tiles must not reserve list slots for out-of-bounds
    // padded lanes. Masks lanes past s[12:13] (width, height from cb at 0xb90) after barriers and
    // texture writes, before the atomic reservation. Keep 0x7b4 offset invariant because earlier
    // instructions use a PC-relative table load.
    Code {
        len: 2240,
        fnv: 0x344d_95a2_00f6_26b7,
        from: 0x708,
        to: 0x718,
        every_host: true,
        opt_in: false,
        words: &[
            0xBF88_002A, // 708 s_cbranch_execz 0x7b4 (the same exit, after the last barrier)
            0xF424_0318, // 70c s_buffer_load_dwordx2 s[12:13], s[48:51], 0xb90 (width, height)
            0xFA00_0B90, // 710
            0xBF8C_C07F, // 714 s_waitcnt lgkmcnt(0)
        ],
        was: &[],
    },
    Code {
        len: 2240,
        fnv: 0x344d_95a2_00f6_26b7,
        from: 0x750,
        to: 0x75c,
        every_host: true,
        opt_in: false,
        words: FOG_TILE_BOUNDS,
        was: &[],
    },
    Code {
        len: 2240,
        fnv: 0x344d_95a2_00f6_26b7,
        from: 0x76c,
        to: 0x780,
        every_host: true,
        opt_in: false,
        words: &[
            0xD501_0002, // 76c v_cndmask_b32 v2, 1, 0, s4 (folds the list-select XOR)
            0x0011_0081, // 770
            0xD76F_0000, // 774 v_lshl_or_b32 v0, v0, 16, v5 (packs x:y)
            0x0415_2100, // 778
            0x7E02_0280, // 77c v_mov_b32 v1, 0 (an unused output channel)
        ],
        was: &[],
    },
    Code {
        len: 2240,
        fnv: 0x344d_95a2_00f6_26b7,
        from: 0x798,
        to: 0x79c,
        every_host: true,
        opt_in: false,
        words: &[
            0x9304_0D0C, // 798 s_mul_i32 s4, s12, s13 (the list stride)
        ],
        was: &[],
    },
];

/// The replacement of CS_DefragHeap_ComputeRelocations' scan (0xcc..0x5dc).
const DEFRAG_SCAN: &[u32] = include!("code_patch/defrag_scan.rs");
/// The bounds guard of CS_GenerateRayCoords' fog tile classifier (0x750..0x75c).
const FOG_TILE_BOUNDS: &[u32] = include!("code_patch/fog_tile_bounds.rs");

mod pops;
pub mod pyramid_4x3;
pub mod taa_width;
mod water;
pub mod water_reject;

/// Every rule: [`CODE`], the water programs' ([`water::WATER`]), the POPS stretch ([`pops::POPS`]).
pub fn all() -> impl Iterator<Item = &'static Code> {
    CODE.iter().chain(water::WATER).chain(pops::POPS)
}

/// The FNV-1a (64-bit) of a program's code as stored.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// `VICTORY_CODE_PATCH` (on unless `0`; `all` adds the [`Code::opt_in`] rules).
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_CODE_PATCH").is_none_or(|v| v != "0")
}

/// `VICTORY_CODE_PATCH=all`.
pub fn opt_in() -> bool {
    std::env::var_os("VICTORY_CODE_PATCH").is_some_and(|v| v == "all")
}

fn word_at(code: &[u8], at: usize) -> Option<u32> {
    code.get(at..at + 4).map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")))
}

/// `s_branch` at byte `at` to byte `to`.
fn branch(at: usize, to: usize) -> Option<u32> {
    let words = (i64::try_from(to).ok()? - i64::try_from(at).ok()? - 4) / 4;
    Some(0xBF82_0000 | u32::from(i16::try_from(words).ok()? as u16))
}

/// The rules for `code` (as stored) whose replaced words are the title's own,
/// on this host and with this switch.
pub fn rules(code: &[u8]) -> impl Iterator<Item = &'static Code> + '_ {
    let (len, fnv) = (code.len(), code_key(code));
    let (wave32, opt_in) = (crate::emit::host_max_wave() == 32, opt_in());
    all().filter(move |r| {
        (r.every_host || wave32)
            && (!r.opt_in || opt_in)
            && r.len == len
            && r.fnv == fnv
            && r.to <= len
            && r.was.iter().enumerate().all(|(k, &w)| word_at(code, r.from + 4 * k) == Some(w))
    })
}

/// `code` with what [`CODE`] replaces in it, or with the change of the one rule with a switch of
/// its own that is for it ([`water_reject`], [`taa_width`], [`pyramid_4x3`]).
pub fn apply(code: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if water_reject::enabled() && water_reject::matches(code) {
        water_reject::reroute(code, water_reject::SITES);
        return; // The program has no rule in the table.
    }
    if let Some(width) = taa_width::reference_width()
        && taa_width::matches(code)
    {
        taa_width::set(code, width);
        return;
    }
    if pyramid_4x3::enabled()
        && let Some(program) = pyramid_4x3::program(code)
    {
        pyramid_4x3::read_all(code, program);
        return;
    }
    let rules: Vec<&Code> = rules(code).collect();
    for rule in rules {
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rule_replaces_inside_the_code_and_keeps_its_length() {
        for r in all() {
            assert!(r.from < r.to && r.to <= r.len, "{:#x}..{:#x} of {}", r.from, r.to, r.len);
            assert_eq!(r.from % 4, 0);
            assert!(r.words.len() * 4 <= r.to - r.from);
            assert!(r.was.len() * 4 <= r.to - r.from);
        }
    }

    #[test]
    fn a_program_that_is_not_keyed_is_left_alone() {
        let mut code = vec![0u8; 768];
        let before = code.clone();
        apply(&mut code);
        assert_eq!(code, before);
    }

    /// A code with the key but other words where the rule replaces is left
    /// alone (no blind writes on a collision).
    #[test]
    fn a_key_match_with_other_words_is_left_alone() {
        let mut code = vec![0u8; 768];
        code[0x1c4..0x1c8].copy_from_slice(&0x7E0A_0280u32.to_le_bytes());
        assert_eq!(rules(&code).count(), 0, "the key does not match a zero program");
    }

    #[test]
    fn fnv_is_the_64_bit_fnv1a() {
        assert_eq!(code_key(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(code_key(b"a"), 0xaf63_dc4c_8601_ec8c);
    }
}
