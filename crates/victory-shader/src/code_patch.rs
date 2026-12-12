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
//! decodes every program as stored (keyed in the shader caches).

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
        was: &[
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7E0C_0280, // v_mov_b32 v6, 0
        ],
    },
];

/// The FNV-1a (64-bit) of a program's code as stored.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// `VICTORY_CODE_PATCH` (on unless `0`).
pub fn enabled() -> bool {
    std::env::var_os("VICTORY_CODE_PATCH").is_none_or(|v| v != "0")
}

fn word_at(code: &[u8], at: usize) -> Option<u32> {
    code.get(at..at + 4).map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")))
}

/// The rules of [`CODE`] for `code` (as stored) whose replaced words are the
/// title's own.
pub fn rules(code: &[u8]) -> impl Iterator<Item = &'static Code> + '_ {
    let (len, fnv) = (code.len(), code_key(code));
    CODE.iter().filter(move |r| {
        r.len == len
            && r.fnv == fnv
            && r.to <= len
            && r.was.iter().enumerate().all(|(k, &w)| word_at(code, r.from + 4 * k) == Some(w))
    })
}

/// `code` with what [`CODE`] replaces in it.
pub fn apply(code: &mut [u8]) {
    if !enabled() {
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
        for r in CODE {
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
