//! Finding a signature in a file, which is how a run's signature file gets
//! written in the first place.
//!
//! A signature is not a fact about a title — it is a fact about one build of
//! one title. So this module does not carry a table of them; it answers the
//! two questions a person writing one asks:
//!
//! * *what is at this offset?* — [`bytes_at`], as IDA-style text, with the
//!   bytes of an instruction that move between builds already wildcarded.
//! * *does this signature match once?* — [`verify`], through the same
//!   [`Signature`] the patcher uses, so what this prints is exactly what a run
//!   will search for.
//!
//! The bytes are the title's file as it sits on disk, and the addresses are
//! **offsets into that file**: turning an offset into the address a loaded
//! image has is the image's section header's job, and belongs to whoever knows
//! which image is mapped where.

use std::path::Path;

use crate::pattern::{Found, Signature};

const HEX: &[u8; 16] = b"0123456789ABCDEF";

/// `len` bytes of `bytes` from `offset`, as IDA-style text.
///
/// `offset` is clamped to the file, so an offset past the end is an empty
/// string rather than an error: a person typing offsets into a tool is going to
/// be off by one, and that is not worth a failure.
pub fn bytes_at(bytes: &[u8], offset: usize, len: usize) -> String {
    let start = offset.min(bytes.len());
    let end = start.saturating_add(len).min(bytes.len());
    let slice = &bytes[start..end];
    if slice.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(slice.len() * 3 - 1);
    for (i, &b) in slice.iter().enumerate() {
        if i != 0 {
            out.push(' ');
        }
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// The same, with every byte of a `call`/`jmp` displacement or an absolute
/// address wildcarded, which is what makes a signature survive a rebuild.
///
/// It wildcards conservatively: a `rel32` after `E8`/`E9`/`0F 8x`, and an
/// 8-byte immediate after `48 B8`..`48 BF` (a `mov` of a 64-bit constant,
/// which is how a global's address is usually formed). Everything else is kept,
/// so the signature still distinguishes one function from another.
pub fn signature_at(bytes: &[u8], offset: usize, len: usize) -> String {
    let start = offset.min(bytes.len());
    let end = start.saturating_add(len).min(bytes.len());
    let slice = &bytes[start..end];
    if slice.is_empty() {
        return String::new();
    }
    let mut wild = vec![false; slice.len()];
    let mut i = 0;
    while i < slice.len() {
        let mut mark = |from: usize, count: usize| {
            let stop = (from + count).min(wild.len());
            wild[from..stop].fill(true);
        };
        match slice[i] {
            0xE8 | 0xE9 => {
                mark(i + 1, 4);
                i += 5;
            }
            0x0F if matches!(slice.get(i + 1), Some(0x80..=0x8F)) => {
                mark(i + 2, 4);
                i += 6;
            }
            0x48 if matches!(slice.get(i + 1), Some(0xB8..=0xBF)) => {
                mark(i + 2, 8);
                i += 10;
            }
            _ => i += 1,
        }
    }
    let mut out = String::with_capacity(slice.len() * 3 - 1);
    for (i, (&b, &is_wild)) in slice.iter().zip(&wild).enumerate() {
        if i != 0 {
            out.push(' ');
        }
        if is_wild {
            out.push_str("??");
        } else {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// What `signature` finds in `bytes`.
pub fn verify(signature: &Signature, bytes: &[u8]) -> Found {
    signature.find(bytes)
}

/// Reads `path` and answers what `signature` finds in it.
pub fn verify_file(signature: &Signature, path: &Path) -> std::io::Result<Found> {
    let bytes = std::fs::read(path)?;
    Ok(verify(signature, &bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_printed_as_ida_would() {
        assert_eq!(bytes_at(&[0x48, 0x8B, 0x0D, 0x00], 0, 4), "48 8B 0D 00");
        assert_eq!(
            bytes_at(&[0x48, 0x8B], 1, 4),
            "8B",
            "past the end is clamped"
        );
        assert_eq!(
            bytes_at(&[0x48], 9, 4),
            "",
            "an offset past the file is empty"
        );
        assert_eq!(bytes_at(&[], 0, 0), "");
    }

    #[test]
    fn a_relative_call_displacement_is_wildcarded_and_nothing_else_is() {
        // `48 8B 0D xx xx xx xx` then `E8 d d d d`, then `90`.
        let bytes = [
            0x48, 0x8B, 0x0D, 0x11, 0x22, 0x33, 0x44, 0xE8, 0x55, 0x66, 0x77, 0x88, 0x90,
        ];
        let signature = signature_at(&bytes, 0, bytes.len());
        assert_eq!(
            signature, "48 8B 0D 11 22 33 44 E8 ?? ?? ?? ?? 90",
            "the call's displacement moves between builds; its opcode does not"
        );
        // And it still matches the same function when the displacement changes.
        let mut moved = bytes;
        moved[8..12].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let signature = Signature::parse(&signature, "a call", 0).expect("parses");
        assert_eq!(verify(&signature, &moved), Found::One(0));
    }

    #[test]
    fn a_conditional_jump_and_a_movabs_are_wildcarded_too() {
        let bytes = [0x0F, 0x84, 1, 2, 3, 4, 0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8];
        let signature = signature_at(&bytes, 0, bytes.len());
        assert_eq!(signature, "0F 84 ?? ?? ?? ?? 48 B8 ?? ?? ?? ?? ?? ?? ?? ??");
    }

    #[test]
    fn a_signature_that_matches_twice_is_reported_as_two() {
        let bytes = [0xAA, 0xBB, 0xCC, 0xDD, 0x00, 0xAA, 0xBB, 0xCC, 0xDD];
        let signature = Signature::parse(&bytes_at(&bytes, 0, 4), "twice", 0).expect("parses");
        assert_eq!(verify(&signature, &bytes), Found::Ambiguous(vec![0, 5]));
    }

    #[test]
    fn a_file_that_is_not_there_is_an_io_error() {
        let signature = Signature::parse("AA BB CC DD", "x", 0).expect("parses");
        assert!(verify_file(&signature, Path::new("/nonexistent/title.exe")).is_err());
    }
}
