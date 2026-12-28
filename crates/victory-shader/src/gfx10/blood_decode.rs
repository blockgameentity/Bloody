//! Blood-accelerated GFX10 instruction stream pre-scanner wired into [`super::decode`].
//!
//! Enabled by default (`VICTORY_BLOOD_GFX10_DECODE=0` restores the original Rust `BTreeMap` loop).

use std::sync::OnceLock;

use victory_blood::gfx10_decode::{DecodedInst, decode_stream};

use super::{Encoding, Flow, Instruction, control, instruction, isa};
use crate::ShaderError;

/// Whether the Blood GFX10 pre-scanner is enabled (`VICTORY_BLOOD_GFX10_DECODE=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLOOD_GFX10_DECODE").is_none_or(|v| v != "0"))
}

#[inline]
fn encoding_from_u8(v: u8) -> Encoding {
    match v {
        0 => Encoding::Sop2,
        1 => Encoding::Sopk,
        2 => Encoding::Sop1,
        3 => Encoding::Sopc,
        4 => Encoding::Sopp,
        5 => Encoding::Smem,
        6 => Encoding::Vop2,
        7 => Encoding::Vop1,
        8 => Encoding::Vopc,
        9 => Encoding::Vop3,
        10 => Encoding::Vop3p,
        11 => Encoding::Vintrp,
        12 => Encoding::Ds,
        13 => Encoding::Mubuf,
        14 => Encoding::Mtbuf,
        15 => Encoding::Mimg,
        16 => Encoding::Exp,
        17 => Encoding::Flat,
        18 => Encoding::Global,
        _ => Encoding::Scratch,
    }
}

/// Decodes every instruction reachable from offset 0, sorted by offset, using
/// `victory_blood::gfx10_decode::decode_stream` to pre-scan straight-line runs
/// in a single zero-trap pass before following control flow.
pub(crate) fn decode(code: &[u8]) -> Result<Vec<Instruction>, ShaderError> {
    if !code.len().is_multiple_of(4) {
        return Err(isa(code.len(), "code size is not a multiple of 4"));
    }
    if code.is_empty() {
        return Err(isa(0, "instruction runs past the end of the code"));
    }
    let words: Vec<u32> = code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let word_count = words.len();

    // Linearly pre-scan from offset 0. Any constant data after `s_endpgm` (or between
    // a far jump and its target) simply terminates the pre-scan early; CFG traversal
    // below decodes any reachable region past that point on demand.
    let mut recs = vec![DecodedInst::default(); word_count];
    let mut offs = vec![0u32; word_count];
    let (prescanned, _status) = decode_stream(&words, &mut recs, &mut offs);

    // Maps dword offset -> (index + 1) in `recs`, 0 if not pre-scanned.
    let mut by_word = vec![0u32; word_count];
    for (idx, &w_off) in offs[..prescanned].iter().enumerate() {
        by_word[w_off as usize] = (idx + 1) as u32;
    }

    let mut visited = vec![false; word_count];
    let mut out: Vec<Instruction> = Vec::with_capacity(prescanned.max(16));
    let mut pending = vec![0usize];
    // Fast lookup of the highest-offset visited instruction below `at` for rare `s_setpc_b64`.
    fn find_before(list: &[Instruction], at: usize) -> Option<&Instruction> {
        list.iter().filter(|i| i.offset < at).max_by_key(|i| i.offset)
    }

    while let Some(mut offset) = pending.pop() {
        loop {
            if !offset.is_multiple_of(4) {
                return Err(isa(offset, "instruction runs past the end of the code"));
            }
            let w_idx = offset / 4;
            if w_idx >= word_count {
                return Err(isa(offset, "instruction runs past the end of the code"));
            }
            if visited[w_idx] {
                break;
            }
            let inst = match by_word[w_idx] {
                0 => instruction(code, offset)?,
                entry => {
                    let rec = recs[(entry - 1) as usize];
                    let len = rec.word_len() as usize;
                    if w_idx + len > word_count {
                        return Err(isa(offset, "instruction runs past the end of the code"));
                    }
                    Instruction {
                        offset,
                        encoding: encoding_from_u8(rec.encoding()),
                        opcode: rec.opcode(),
                        words: words[w_idx..w_idx + len].to_vec(),
                    }
                }
            };
            let next = offset + 4 * inst.words.len();
            let flow = control(&inst, code.len(), |at| find_before(&out, at))?;
            visited[w_idx] = true;
            out.push(inst);
            match flow {
                Flow::Next => offset = next,
                Flow::Stop => break,
                Flow::Jump(target) => offset = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    offset = next;
                }
            }
        }
    }

    out.sort_unstable_by_key(|i| i.offset);
    if let Some(w) = out
        .windows(2)
        .find(|w| w[0].offset + 4 * w[0].words.len() > w[1].offset)
    {
        return Err(isa(w[1].offset, "a branch lands inside an instruction"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::decode_rust;
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn blood_decode_matches_rust_decode_including_gaps_and_errors() {
        let cases = [
            vec![],
            vec![0xBF81_0000],
            vec![
                0xBE80_03FF, 0x3F80_0000,
                0x0600_0000,
                0xD54B_0000, 0x03FE_0000, 0x4000_0000,
                0xF080_0F0A, 0, 0,
                0xF800_080F, 0,
                0xBF81_0000,
            ],
            // Mid-program invalid dword skipped by far jump.
            vec![
                0xBE88_1F00,
                0x8008_FF08, 20,
                0x8209_8009,
                0xBE80_2008,
                0xFFFF_FFFF,
                0xBF81_0000,
            ],
            // Branch into literal (must error identically).
            vec![0xBF84_0001, 0xBE80_03FF, 0xBF81_0000, 0xBF81_0000],
            // Unknown encoding, reserved flat segment, truncated literal.
            vec![0xE400_0000, 0],
            vec![0xDC00_C000, 0],
            vec![0xBE80_03FF],
        ];
        for c in cases {
            let b = bytes(&c);
            assert_eq!(decode(&b), decode_rust(&b), "case={c:x?}");
        }
        assert_eq!(decode(&[0; 3]), decode_rust(&[0; 3]));
    }
}
