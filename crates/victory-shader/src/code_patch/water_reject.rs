//! `VICTORY_WATER_REJECT=1` (off by default): `sr_denoising:CS_TemporalResolve2_Water` (ours
//! 220dec4770fa2d94) takes no radiance from texels whose reflection ray is invalid.
//!
//! The rule is vodka's (GPL-3.0, `larp-shader/src/emit/by_hash.rs`; TibixDev, iceboerg00/larp-amd
//! #720), which patches the emitted program; this is our own form of it, in GFX10 code.
//!
//! Bit 29 of a ray's ID (image at table 1 + 0xc0) says the ray is invalid. The program tests it
//! for the centre texel (0x5f8) and for its guided taps, but not in the two 5-tap searches it
//! falls back to (0x12210.. and the second copy at 0x12438..): those take any radiance that is
//! not zero, and the ray pass writes the ID of an invalid texel without writing its radiance.
//! The console's code does this too: the rule improves on it.
//!
//! Each of the searches' ten radiance loads (`image_load v[21:23], .., s[24:31]`) becomes an
//! `s_branch` to code appended behind the program (the constant table before it does not move):
//! the ray ID at the same texel, the title's own load, then `v21..v23 &= bit 29 ? 0 : -1`. The
//! title's searches already skip a zero texel. The appended code writes s[32:39] and v28, which
//! nothing after 0x121d8 reads before writing, and leaves SCC, VCC and EXEC alone.

use super::{S_NOP, code_key, word_at};

/// The key: the code's length in bytes and its FNV-1a (64-bit), as stored.
const LEN: usize = 78528;
const FNV: u64 = 0x50dd_1599_dd20_8467;

/// A radiance load to reroute: where it is and the title's words there.
pub type Site = (usize, &'static [u32]);

/// `image_load v[21:23], [v19, v24], s[24:31]`
pub const LOAD_19_24: &[u32] = &[0xF000_170A, 0x0006_1513, 0x0000_0018];
/// `image_load v[21:23], v[20:21], s[24:31]`
pub const LOAD_20_21: &[u32] = &[0xF000_1708, 0x0006_1514];
/// `image_load v[21:23], [v20, v24], s[24:31]`
pub const LOAD_20_24: &[u32] = &[0xF000_170A, 0x0006_1514, 0x0000_0018];
/// `image_load v[21:23], [v19, v21], s[24:31]`
pub const LOAD_19_21: &[u32] = &[0xF000_170A, 0x0006_1513, 0x0000_0015];

/// The ten loads of the two searches.
pub const SITES: &[Site] = &[
    (0x12244, LOAD_19_24),
    (0x12294, LOAD_20_21),
    (0x122d0, LOAD_20_24),
    (0x12314, LOAD_19_21),
    (0x1236c, LOAD_20_21),
    (0x1246c, LOAD_19_24),
    (0x124bc, LOAD_20_21),
    (0x124f8, LOAD_20_24),
    (0x1253c, LOAD_19_21),
    (0x12594, LOAD_20_21),
];

/// `VICTORY_WATER_REJECT=1`.
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_WATER_REJECT").is_some_and(|v| v == "1")
}

/// Whether `code` (as stored) is the program, by its length and its hash.
pub fn matches(code: &[u8]) -> bool {
    code.len() == LEN && code_key(code) == FNV
}

/// `s_branch` at byte `at` to byte `to`.
fn branch(at: usize, to: usize) -> Option<u32> {
    let words = (i64::try_from(to).ok()? - i64::try_from(at).ok()? - 4) / 4;
    Some(0xBF82_0000 | u32::from(i16::try_from(words).ok()? as u16))
}

/// The words that take the place of `load`, but for the branch back.
fn checked(load: &[u32]) -> Vec<u32> {
    // The title's load with one channel (dmask 1), into v28, from s[32:39].
    let id = [load[0] & !0xF00 | 0x100, load[1] & 0xFF | 0x0008_1C00];
    let mut words = vec![
        0xF40C_0824, // s_load_dwordx8 s[32:39], s[72:73], 0xc0 (the ray IDs)
        0xFA00_00C0,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    // The ID first: the title's load overwrites its own address in v21.
    words.extend(id);
    words.extend(&load[2..]);
    words.extend(load);
    words.extend([
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xD548_001C, // v_bfe_u32 v28, v28, 29, 1
        0x0205_3B1C,
        0x4A38_38C1, // v_add_nc_u32 v28, -1, v28 (invalid: 0, valid: -1)
    ]);
    // v_and_b32 vN, vN, v28
    words.extend((21..24u32).map(|v| 0x3600_0000 | v << 17 | 28 << 9 | 0x100 | v));
    words
}

/// Reroutes `sites` through code appended to `code`; leaves `code` alone and answers `false` when
/// one of them does not hold the words named or a branch would not reach.
pub fn reroute(code: &mut Vec<u8>, sites: &[Site]) -> bool {
    let titles = |&(at, was): &Site| was.iter().enumerate().all(|(k, &w)| word_at(code, at + 4 * k) == Some(w));
    if code.len() % 4 != 0 || !sites.iter().all(titles) {
        return false;
    }
    let mut out = code.clone();
    for &(at, was) in sites {
        let start = out.len();
        for word in checked(was) {
            out.extend(word.to_le_bytes());
        }
        let (Some(there), Some(back)) = (branch(at, start), branch(out.len(), at + 4 * was.len())) else {
            return false;
        };
        out.extend(back.to_le_bytes());
        for k in 0..was.len() {
            let word = if k == 0 { there } else { S_NOP };
            out[at + 4 * k..at + 4 * k + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    *code = out;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> Vec<u8> {
        let mut code = vec![0u8; LEN];
        for &(at, was) in SITES {
            for (k, w) in was.iter().enumerate() {
                code[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        code
    }

    fn target(code: &[u8], at: usize) -> usize {
        let word = word_at(code, at).expect("inside");
        assert_eq!(word >> 16, 0xBF82, "s_branch at {at:#x}");
        (at as i64 + 4 + 4 * i64::from(word as u16 as i16)) as usize
    }

    #[test]
    fn each_load_branches_behind_the_program_and_back() {
        let before = stored();
        let mut code = before.clone();
        assert!(reroute(&mut code, SITES));
        let mut at = LEN;
        for &(site, was) in SITES {
            assert_eq!(target(&code, site), at);
            at += 4 * checked(was).len();
            assert_eq!(target(&code, at), site + 4 * was.len());
            at += 4;
        }
        assert_eq!(at, code.len(), "nothing else is appended");
        let replaced = |a: usize| SITES.iter().any(|&(s, was)| (s..s + 4 * was.len()).contains(&a));
        assert!((0..LEN).all(|a| replaced(a) || code[a] == before[a]));
    }

    #[test]
    fn other_words_or_another_program_change_nothing() {
        let mut code = stored();
        assert!(!matches(&code), "the length alone is not the program");
        code[SITES[9].0] ^= 1;
        let before = code.clone();
        assert!(!reroute(&mut code, SITES));
        assert_eq!(code, before);
    }
}
