//! `VICTORY_PYRAMID_4X3` (on with a `VICTORY_OUTPUT` that is not 16:9; CPU-proved at 3440x1440, `archdiff/tests_pyramid.rs`; no
//! run yet): the 4x3 start of the depth pyramid reads all 12 depth texels of a tile.
//!
//! `depth_pyramid:CS_InitDepthPyramid4x3` (ours 3935a8f814c8dd55) and
//! `CS_InitDepthPyramidWithCpuOcclusion4x3` (3a614259d280901e) reduce 4x3 depth texels to one, the
//! farthest (reverse Z: the smallest), which the occlusion culls test boxes against. The title runs
//! them only for a scene of such a width (3440x1440, not 2560x1440). Texels (3, 0) and (3, 1) are
//! never sampled: ten samples, the missing two being those a `y * 3 + x` index into the row of four
//! overwrites with (0, 1) and (0, 2). The console's code does this too: its fault, not the
//! translation's. A gap that shows only through one of the two is lost, the tile reads nearer than
//! it is, and what is seen through the gap can be culled. At 3440x1440 the first level is 1024x512,
//! so tiles overlap in what they sample: only things one depth texel wide and at most two high are
//! lost to every tile.
//!
//! The rule branches at the first sample to code appended behind the program, which samples the two
//! texels as the title samples the others (issued before them, so each `s_waitcnt vmcnt` of the
//! title covers them), then makes them count: in the first program by a second detour in front of
//! the last `min`, in the second by naming them in the two `v_max_f32(depth, cpu)` that pair the
//! wrong depth with the CPU occlusion of (3, 0) and (3, 1). The registers written are used by
//! neither program at that point; SCC, VCC and EXEC are left alone.

use super::{S_NOP, branch, code_key, word_at};

/// Words put in front of the title's `was` at byte `at`, by a branch behind the program and back.
pub struct Detour {
    pub at: usize,
    pub was: &'static [u32],
    pub extra: &'static [u32],
}

/// What makes one program read all twelve.
pub struct Program {
    /// The key: the code's length in bytes and its FNV-1a (64-bit), as stored.
    len: usize,
    fnv: u64,
    pub detours: &'static [Detour],
    /// Single words replaced in place: `(at, was, now)`.
    pub words: &'static [(usize, u32, u32)],
}

/// The two programs.
pub const PROGRAMS: &[Program] = &[
    // 3935a8f814c8dd55. At 0xb8: v2 the tile's left edge, v6 and v8 rows 0 and 1, s8 a texel's width.
    Program {
        len: 832,
        fnv: 0xf3ac_db6b_8372_002c,
        detours: &[
            Detour {
                at: 0xb8,
                was: &[0xF09C_0108, 0x00C3_0905], // image_sample_lz v9, v[5:6]: texel (0, 0)
                extra: &[
                    0x7E16_0302, // v_mov_b32 v11, v2
                    0xD52B_000B, 0x0000_10FF, 0x4060_0000, // v_fmac_f32 v11, 3.5, s8
                    0xF09C_010A, 0x00C3_0C0B, 0x0000_0006, // image_sample_lz v12, [v11, v6]: (3, 0)
                    0xF09C_010A, 0x00C3_0F0B, 0x0000_0008, // image_sample_lz v15, [v11, v8]: (3, 1)
                ],
            },
            Detour {
                at: 0x168,
                was: &[0xD551_0004, 0x040A_1B03], // v_min3_f32 v4, v3, v13, v2, all samples waited for
                extra: &[0xD551_0003, 0x043E_1903], // v_min3_f32 v3, v3, v12, v15
            },
        ],
        words: &[],
    },
    // 3a614259d280901e. At 0xe0: v2 column 3, v6 and v4 rows 0 and 1. v27 and v28 are nowhere used.
    Program {
        len: 3584,
        fnv: 0x8563_19a9_80cd_8b1d,
        detours: &[Detour {
            at: 0xe0,
            was: &[0xF09C_0108, 0x0027_1103], // image_sample_lz v17, v[3:4]: texel (0, 1)
            extra: &[
                0xF09C_010A, 0x0027_1B02, 0x0000_0006, // image_sample_lz v27, [v2, v6]: (3, 0)
                0xF09C_010A, 0x0027_1C02, 0x0000_0004, // image_sample_lz v28, [v2, v4]: (3, 1)
            ],
        }],
        words: &[
            (0x580, 0x2026_2B11, 0x2026_2B1B), // v_max_f32 v19, v17 -> v27, v21 (CPU occlusion of (3, 0))
            (0x8cc, 0x201C_2106, 0x201C_211C), // v_max_f32 v14, v6 -> v28, v16 (of (3, 1))
        ],
    },
];

/// `VICTORY_PYRAMID_4X3`: on with a `VICTORY_OUTPUT` that is not 16:9 (only there does the title run these programs), `=1` on, `=0` off.
pub const SWITCH: &str = "VICTORY_PYRAMID_4X3";

/// [`enabled`] by `get` (an env lookup).
pub fn enabled_in(get: impl Fn(&str) -> Option<String>) -> bool {
    match get(SWITCH).as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => super::taa_width::wide_in(get),
    }
}

/// What a cache key holds for the switch: its answer, so a plain run and a 16:9 one share theirs.
pub fn key_in(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    enabled_in(get).then(|| "1".to_owned())
}

pub fn enabled() -> bool {
    enabled_in(|n| std::env::var(n).ok())
}

/// Which program `code` (as stored) is, by its length and its hash.
pub fn program(code: &[u8]) -> Option<&'static Program> {
    PROGRAMS.iter().find(|p| p.len == code.len() && p.fnv == code_key(code))
}

/// Makes `code` read all twelve; leaves it alone and answers `false` when a place does not hold the
/// title's words.
pub fn read_all(code: &mut Vec<u8>, program: &Program) -> bool {
    let holds = |at: usize, was: &[u32]| was.iter().enumerate().all(|(k, &w)| word_at(code, at + 4 * k) == Some(w));
    if code.len() % 4 != 0
        || !program.detours.iter().all(|d| holds(d.at, d.was))
        || !program.words.iter().all(|&(at, was, _)| holds(at, &[was]))
    {
        return false;
    }
    let mut out = code.clone();
    let put = |out: &mut Vec<u8>, at: usize, word: u32| out[at..at + 4].copy_from_slice(&word.to_le_bytes());
    for d in program.detours {
        let start = out.len();
        out.extend(d.extra.iter().chain(d.was).flat_map(|w| w.to_le_bytes()));
        let (Some(there), Some(back)) = (branch(d.at, start), branch(out.len(), d.at + 4 * d.was.len())) else {
            return false;
        };
        out.extend(back.to_le_bytes());
        put(&mut out, d.at, there);
        for k in 1..d.was.len() {
            put(&mut out, d.at + 4 * k, S_NOP);
        }
    }
    for &(at, _, now) in program.words {
        put(&mut out, at, now);
    }
    *code = out;
    true
}

/// The words of `program` inside the stored code that the rule replaces, by byte offset.
pub fn replaced(program: &Program) -> impl Iterator<Item = usize> + '_ {
    let detours = program.detours.iter().flat_map(|d| (0..d.was.len()).map(|k| d.at + 4 * k));
    detours.chain(program.words.iter().map(|w| w.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(p: &Program) -> Vec<u8> {
        let mut code = vec![0u8; p.len];
        let words = p.detours.iter().flat_map(|d| d.was.iter().enumerate().map(|(k, &w)| (d.at + 4 * k, w)));
        for (at, w) in words.chain(p.words.iter().map(|&(at, was, _)| (at, was))) {
            code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        code
    }

    #[test]
    fn the_detours_go_behind_the_program_and_back() {
        for p in PROGRAMS {
            let before = stored(p);
            let mut code = before.clone();
            assert!(read_all(&mut code, p));
            let target = |at: usize| {
                let word = word_at(&code, at).expect("inside");
                assert_eq!(word >> 16, 0xBF82, "s_branch at {at:#x}");
                (at as i64 + 4 + 4 * i64::from(word as u16 as i16)) as usize
            };
            let mut at = p.len;
            for d in p.detours {
                assert_eq!(target(d.at), at);
                at += 4 * (d.extra.len() + d.was.len());
                assert_eq!(target(at), d.at + 4 * d.was.len());
                at += 4;
            }
            assert_eq!(at, code.len(), "nothing else is appended");
            for a in (0..p.len).step_by(4).filter(|a| !replaced(p).any(|r| r == *a)) {
                assert_eq!(word_at(&code, a), word_at(&before, a), "{a:#x}");
            }
        }
    }

    #[test]
    fn other_words_change_nothing() {
        for p in PROGRAMS {
            for at in replaced(p) {
                let mut code = stored(p);
                code[at] ^= 1;
                let before = code.clone();
                assert!(!read_all(&mut code, p));
                assert_eq!(code, before);
            }
        }
    }
}
