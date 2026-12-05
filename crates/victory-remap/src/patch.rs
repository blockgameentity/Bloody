//! Writing into a title's own memory, and the rules that make that safe.
//!
//! This crate modifies game code in memory: a title is a user's file, loaded
//! and running, and a remapper that writes the wrong byte crashes it. So every
//! write goes through [`Patch::apply`], which refuses rather than guesses:
//!
//! * a patch whose signature did not resolve to exactly one address is
//!   [`Refused::Missing`] or [`Refused::Ambiguous`], never applied at zero;
//! * a patch whose expected bytes are not there is [`Refused::Mismatch`], and
//!   the bytes it found are reported. This is what catches a title update that
//!   moved the code: the signature still matched, the code behind it did not.
//! * a range that is not readable, or not writable, is [`Refused::NotReadable`]
//!   or [`Refused::NotWritable`] before anything is written.
//!
//! [`Target`] is the seam a run uses: an implementation over a real process
//! belongs to the platform layer (`victory-linux` for the Linux side), and the
//! tests here use an in-memory one. That keeps the decisions — locate, verify,
//! remember what was there — testable on any machine, which is the same split
//! as `victory-linux`'s region table.

use std::collections::BTreeMap;

use crate::pattern::{Found, Signature};

/// The bytes at an address, and whether they can be written.
pub trait Target {
    /// Whether `[address, address + len)` is readable.
    fn readable(&self, address: u64, len: usize) -> bool;
    /// Whether `[address, address + len)` can be written.
    fn writable(&self, address: u64, len: usize) -> bool;
    /// The bytes at `address`, or `None` when they are not readable.
    fn read(&self, address: u64, len: usize) -> Option<Vec<u8>>;
    /// Writes `bytes` at `address`, refusing rather than faulting.
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), Refused>;
}

/// Why a patch was not applied.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refused {
    #[error("the signature matched nowhere")]
    Missing,
    #[error("the signature matched at {0:#x?}, so the address is ambiguous")]
    Ambiguous(Vec<u64>),
    #[error("{len} byte(s) at {address:#x} are not readable")]
    NotReadable { address: u64, len: usize },
    #[error("{len} byte(s) at {address:#x} are not writable")]
    NotWritable { address: u64, len: usize },
    #[error("expected {expected:02x?} at {address:#x} and found {found:02x?}")]
    Mismatch {
        address: u64,
        expected: Vec<u8>,
        found: Vec<u8>,
    },
}

/// One write: where the signature says it is, what must be there, and what
/// replaces it.
#[derive(Debug, Clone)]
pub struct Patch {
    /// What this patch is for, for a report.
    pub what: String,
    /// The signature that locates the code.
    pub signature: Signature,
    /// The bytes that must be at the address before the patch.
    pub expected: Vec<u8>,
    /// The bytes that replace them.
    pub replacement: Vec<u8>,
}

impl Patch {
    /// A patch that expects `expected` and writes `replacement` where
    /// `signature` points.
    pub fn new(
        what: impl Into<String>,
        signature: Signature,
        expected: Vec<u8>,
        replacement: Vec<u8>,
    ) -> Patch {
        Patch {
            what: what.into(),
            signature,
            expected,
            replacement,
        }
    }

    /// Locates the patch in `range` without writing anything.
    pub fn locate(&self, range: &[u8]) -> Result<u64, Refused> {
        match self.signature.find(range) {
            Found::One(at) => Ok(at),
            Found::Missing => Err(Refused::Missing),
            Found::Ambiguous(all) => Err(Refused::Ambiguous(all)),
        }
    }

    /// Applies the patch at the address `locate` answered.
    ///
    /// Answers the bytes that were replaced, so a run can undo it: a remapper
    /// that cannot restore a title is a remapper you have to restart Steam for.
    pub fn apply(&self, target: &mut impl Target, address: u64) -> Result<Vec<u8>, Refused> {
        let len = self.expected.len();
        if len != self.replacement.len() {
            // A patch that changes a length would move everything after it.
            // Refusing is the only safe answer, and it is a programming error
            // rather than a runtime one, so the message says so.
            return Err(Refused::Mismatch {
                address,
                expected: self.expected.clone(),
                found: Vec::new(),
            });
        }
        if !target.readable(address, len) {
            return Err(Refused::NotReadable { address, len });
        }
        let found = target
            .read(address, len)
            .ok_or(Refused::NotReadable { address, len })?;
        if found != self.expected {
            return Err(Refused::Mismatch {
                address,
                expected: self.expected.clone(),
                found,
            });
        }
        if !target.writable(address, len) {
            return Err(Refused::NotWritable { address, len });
        }
        target.write(address, &self.replacement)?;
        Ok(found)
    }
}

/// The patches a run applied, so it can put them back.
#[derive(Debug, Default)]
pub struct Applied {
    /// Address to the bytes that were there, in the order applied.
    original: BTreeMap<u64, Vec<u8>>,
    /// What each address was for, for a report.
    reasons: BTreeMap<u64, String>,
}

impl Applied {
    pub fn len(&self) -> usize {
        self.original.len()
    }

    pub fn is_empty(&self) -> bool {
        self.original.is_empty()
    }

    /// Records one applied patch.
    pub fn record(&mut self, address: u64, was: Vec<u8>, what: impl Into<String>) {
        self.original.entry(address).or_insert(was);
        self.reasons.entry(address).or_insert_with(|| what.into());
    }

    /// The addresses, and what each is for.
    pub fn list(&self) -> Vec<(u64, &str)> {
        self.reasons
            .iter()
            .map(|(address, what)| (*address, what.as_str()))
            .collect()
    }

    /// Puts every patch back, newest first, and answers how many were undone.
    pub fn undo(&self, target: &mut impl Target) -> usize {
        let mut undone = 0;
        for (address, was) in self.original.iter().rev() {
            if target.writable(*address, was.len()) && target.write(*address, was).is_ok() {
                undone += 1;
            } else {
                tracing::warn!(address = *address, "a patch could not be undone");
            }
        }
        undone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A target over a `Vec`, where a byte of `0x00` is unmapped: a stand-in
    /// for a page the process cannot read.
    struct Memory {
        bytes: Vec<u8>,
        writable: bool,
    }

    impl Memory {
        fn new(bytes: Vec<u8>) -> Memory {
            Memory {
                bytes,
                writable: true,
            }
        }
    }

    impl Target for Memory {
        fn readable(&self, address: u64, len: usize) -> bool {
            let end = address as usize + len;
            end <= self.bytes.len() && address as usize <= end
        }

        fn writable(&self, address: u64, len: usize) -> bool {
            self.writable && self.readable(address, len)
        }

        fn read(&self, address: u64, len: usize) -> Option<Vec<u8>> {
            self.bytes
                .get(address as usize..address as usize + len)
                .map(<[u8]>::to_vec)
        }

        fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), Refused> {
            if !self.writable(address, bytes.len()) {
                return Err(Refused::NotWritable {
                    address,
                    len: bytes.len(),
                });
            }
            self.bytes[address as usize..address as usize + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
    }

    fn memory() -> Memory {
        // `AA BB CC DD` at 0x10, which a patch turns into `AA BB 00 00`.
        let mut bytes = vec![0x11u8; 0x40];
        bytes[0x10..0x14].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        Memory::new(bytes)
    }

    fn patch() -> Patch {
        Patch::new(
            "nop the controller read",
            Signature::parse("AA BB CC DD", "the read", 0).expect("a signature"),
            vec![0xCC, 0xDD],
            vec![0x00, 0x00],
        )
    }

    #[test]
    fn a_located_patch_is_applied_and_can_be_undone() {
        let mut memory = memory();
        let patch = patch();
        let at = patch.locate(&memory.bytes).expect("located");
        assert_eq!(at, 0x10);
        let mut applied = Applied::default();
        let was = patch.apply(&mut memory, at + 2).expect("applied");
        assert_eq!(was, vec![0xCC, 0xDD]);
        applied.record(at + 2, was, "nop the controller read");
        assert_eq!(&memory.bytes[0x10..0x14], &[0xAA, 0xBB, 0x00, 0x00]);
        assert_eq!(applied.list(), vec![(0x12, "nop the controller read")]);
        assert_eq!(applied.undo(&mut memory), 1);
        assert_eq!(&memory.bytes[0x10..0x14], &[0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn expected_bytes_that_are_not_there_are_refused_and_named() {
        let memory = memory();
        let mut target = memory;
        // A patch that still finds its code — the signature matches — but whose
        // expected bytes are from a different build.
        let stale = Patch::new(
            "a patch from an older title",
            Signature::parse("AA BB CC DD", "the read", 0).expect("a signature"),
            vec![0x34, 0x56],
            vec![0x00, 0x00],
        );
        let at = stale.locate(&target.bytes).expect("located");
        let error = stale.apply(&mut target, at + 2).expect_err("refused");
        match error {
            Refused::Mismatch {
                found, expected, ..
            } => {
                assert_eq!(found, vec![0xCC, 0xDD], "the bytes it found are reported");
                assert_eq!(expected, vec![0x34, 0x56]);
            }
            other => panic!("expected a mismatch, got {other}"),
        }
        // And nothing was written.
        assert_eq!(&target.bytes[0x12..0x14], &[0xCC, 0xDD]);
    }

    #[test]
    fn an_ambiguous_signature_is_never_a_choice() {
        let mut memory = memory();
        memory.bytes[0x20..0x24].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let patch = patch();
        assert_eq!(
            patch.locate(&memory.bytes),
            Err(Refused::Ambiguous(vec![0x10, 0x20]))
        );
    }

    #[test]
    fn a_signature_that_matches_nothing_is_missing() {
        let memory = Memory::new(vec![0u8; 0x40]);
        assert_eq!(patch().locate(&memory.bytes), Err(Refused::Missing));
    }

    #[test]
    fn an_unwritable_page_is_refused_before_anything_is_written() {
        let mut memory = memory();
        memory.writable = false;
        let patch = patch();
        let at = patch.locate(&memory.bytes).expect("located");
        assert_eq!(
            patch.apply(&mut memory, at + 2),
            Err(Refused::NotWritable {
                address: 0x12,
                len: 2
            })
        );
        assert_eq!(memory.bytes[0x12], 0xCC, "nothing changed");
    }

    #[test]
    fn an_unreadable_range_is_refused_by_name() {
        let mut memory = memory();
        let patch = patch();
        assert_eq!(
            patch.apply(&mut memory, 0x1000),
            Err(Refused::NotReadable {
                address: 0x1000,
                len: 2
            })
        );
    }

    #[test]
    fn a_patch_that_changes_a_length_is_refused() {
        let mut memory = memory();
        let patch = Patch::new(
            "a longer replacement",
            Signature::parse("AA BB CC DD", "the read", 0).unwrap(),
            vec![0xCC, 0xDD],
            vec![0x00, 0x00, 0x00],
        );
        let at = patch.locate(&memory.bytes).expect("located");
        assert!(patch.apply(&mut memory, at + 2).is_err());
        assert_eq!(&memory.bytes[0x10..0x14], &[0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn the_first_write_of_an_address_wins_the_undo() {
        let mut memory = memory();
        let patch = patch();
        let at = patch.locate(&memory.bytes).expect("located");
        let mut applied = Applied::default();
        let was = patch.apply(&mut memory, at + 2).expect("applied");
        applied.record(at + 2, was, "first");
        // A second patch over the same bytes records the same original, not
        // the bytes the first one left.
        applied.record(at + 2, vec![0x00, 0x00], "second");
        assert_eq!(applied.len(), 1);
        assert_eq!(applied.list()[0].1, "first");
        assert_eq!(applied.undo(&mut memory), 1);
        assert_eq!(&memory.bytes[0x12..0x14], &[0xCC, 0xDD]);
    }
}
