//! The pipeline book's parser against arbitrary bytes.
//!
//! `known-pipelines.bin` is a file a killed run leaves half-written, and the
//! only thing standing between it and a wrong pipeline is `Recording::parse`.
//! So the property is not "it reads what it wrote" (the unit tests have that)
//! but "it never reads past the end, never panics, and never invents a stage":
//! a parser that answers `None` for a torn entry is fine, one that panics or
//! returns a shader it did not read is not.
//!
//! The case that matters most is truncation — every prefix of a good entry —
//! because that is exactly the shape a torn write leaves.

use proptest::prelude::*;
use victory_gpu::pipeline::record::Recording;

/// A whole entry: a key, a stage count, that many `stage + hash` pairs, then
/// a state flag.
fn entry(count: u8, flag: u8) -> Vec<u8> {
    let mut entry = Vec::new();
    entry.extend([0x5Au8; 16]);
    entry.push(count);
    for _ in 0..count {
        entry.push(0);
        entry.extend([0x33u8; 32]);
    }
    entry.push(flag);
    entry
}

proptest! {
    /// No byte string makes the parser panic.
    #[test]
    fn arbitrary_bytes_never_panic(bytes in proptest::collection::vec(any::<u8>(), 0..512)) {
        let _ = Recording::parse(&bytes);
    }

    /// Every prefix of a valid entry is refused or read as a *shorter* entry,
    /// never as one claiming more shaders than the bytes hold.
    #[test]
    fn every_prefix_of_an_entry_is_safe(count in 0u8..6u8) {
        let whole = entry(count, 0);
        for at in 0..whole.len() {
            let prefix = &whole[..at];
            if let Some(recording) = Recording::parse(prefix) {
                prop_assert!(recording.shaders.len() <= usize::from(count));
            }
        }
        let recording = Recording::parse(&whole).expect("a whole entry");
        prop_assert_eq!(recording.shaders.len(), usize::from(count));
    }

    /// A stage count larger than the bytes could hold is refused rather than
    /// read past the end: the count is a length, and lengths are what a torn
    /// file gets wrong.
    #[test]
    fn an_impossible_stage_count_is_refused(count in 200u8..=255u8) {
        let mut bytes = Vec::new();
        bytes.extend([0u8; 16]);
        bytes.push(count);
        bytes.extend([0u8; 8]);
        prop_assert!(Recording::parse(&bytes).is_none());
    }
}
