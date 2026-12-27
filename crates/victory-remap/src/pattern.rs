//! IDA-style signatures over a title's memory.
//!
//! The scanning itself is a kernel in Blood (`blood/kernels/probe_reduce.blood`, AVX2) that looks for the two rarest
//! bytes of a signature at 128 places at once; `coolfindpattern` where the processor has no AVX2 or with
//! `VICTORY_BLOOD_PROBE_REDUCE=0`. That crate misses a signature over 16 bytes with a wildcard at byte 16.
//! What lives here is the part
//! neither can do — a **signature file**, and the rules that make a
//! signature safe to patch through:
//!
//! * a signature that matches twice is a mistake, not a choice: the offset
//!   into the title is ambiguous, so [`Signature::find`] answers
//!   [`Found::Ambiguous`] with every offset and the caller decides nothing.
//!   A silent "first match wins" is how a remapper patches the wrong function
//!   on the next build of a title.
//! * a signature that matches nowhere is [`Found::Missing`], and the caller
//!   must fall back rather than write at offset zero.
//! * `??` is a wildcard, so a signature survives a changed displacement but
//!   not a changed instruction. `Pattern::new` takes the mask precomputed,
//!   which is why [`Signature`] keeps it: a rescan of the same signature costs
//!   no parsing.
//!
//! A title is a user's own file, so the signatures here are found by running
//! `victory-remap sigscan` against that file and copying what it prints. There
//! is deliberately no table of "known" signatures: a signature for one build
//! of one title is not a fact about the console.

use std::path::Path;
use std::sync::LazyLock;

use coolfindpattern::PatternSearcher;
use victory_blood::probe_reduce::{self, Needle};

use crate::button::Button;

/// A signature, parsed once.
#[derive(Debug, Clone)]
pub struct Signature {
    /// The bytes and mask, owned so a signature can outlive the text it was
    /// parsed from. `coolfindpattern` takes a `&[Option<u8>]`, where `None` is
    /// a wildcard and `Some(b)` is a byte that must match.
    pattern: Vec<Option<u8>>,
    /// How many bytes it covers, kept because the pattern is a slice of
    /// options and a signature has to be able to say its own length.
    len: usize,
    /// The text it was parsed from, so a report names what was searched for.
    text: String,
    /// What it is meant to find, for a report.
    pub note: String,
    /// The adjustment applied to a match: the field an instruction reads is
    /// usually a few bytes into the instruction, not at its first byte.
    pub adjust: isize,
}

/// What a signature found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// Exactly one match, at this address after the adjustment.
    One(u64),
    /// More than one: every match, after the adjustment.
    Ambiguous(Vec<u64>),
    /// None.
    Missing,
}

impl Found {
    /// The address, or `None` when it is not exactly one.
    pub fn address(&self) -> Option<u64> {
        match self {
            Found::One(at) => Some(*at),
            _ => None,
        }
    }

    /// Whether patching through this is safe.
    pub fn is_unique(&self) -> bool {
        matches!(self, Found::One(_))
    }
}

/// Why a signature could not be built or read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PatternError {
    #[error("`{0}` is not a hex byte, a `??` wildcard, or an `x` question mark")]
    BadByte(String),
    #[error("a signature has to be at least 4 bytes long to mean anything, and `{0}` is {1}")]
    TooShort(String, usize),
}

/// How one scan looks: a kernel in Blood, or `coolfindpattern`.
enum Search<'a> {
    Blood(Needle, (usize, usize)),
    Rust(&'a [Option<u8>]),
}

impl<'a> Search<'a> {
    /// `range` is all that will be looked at, so that every thread looks for the same two bytes.
    fn new(pattern: &'a [Option<u8>], range: &[u8]) -> Search<'a> {
        static BLOOD: LazyLock<bool> = LazyLock::new(|| {
            probe_reduce::supported()
                && std::env::var_os("VICTORY_BLOOD_PROBE_REDUCE").is_none_or(|value| value != "0")
        });
        match Needle::new(pattern).filter(|_| *BLOOD) {
            Some(needle) => {
                let anchors = needle.anchors(range);
                Search::Blood(needle, anchors)
            }
            None => Search::Rust(pattern),
        }
    }

    /// Every offset in `slice` the pattern stands at.
    fn offsets(&self, slice: &[u8]) -> Vec<usize> {
        match self {
            Search::Blood(needle, anchors) => needle.find_all_by(slice, *anchors),
            Search::Rust(pattern) => PatternSearcher::new(slice, pattern).collect(),
        }
    }
}

impl Signature {
    /// The smallest signature that can be a signature: four bytes.
    ///
    /// A one- or two-byte signature matches somewhere in any title, and a
    /// remapper that patches on that is a remapper that crashes.
    pub const MIN: usize = 4;

    /// A signature from IDA-style text: `48 8B 0D ?? ?? ?? ?? E8`, with `??`
    /// or `?` as a wildcard.
    pub fn parse(
        text: &str,
        note: impl Into<String>,
        adjust: isize,
    ) -> Result<Signature, PatternError> {
        // `None` is a wildcard, `Some(byte)` must match: the shape
        // `coolfindpattern` searches with, built once at parse time.
        let mut pattern: Vec<Option<u8>> = Vec::with_capacity(text.len().div_ceil(3));
        for token in text.split_whitespace() {
            match token {
                "??" | "?" | "**" => pattern.push(None),
                token => {
                    let byte = u8::from_str_radix(token, 16)
                        .map_err(|_| PatternError::BadByte(token.to_owned()))?;
                    pattern.push(Some(byte));
                }
            }
        }
        if pattern.len() < Signature::MIN {
            return Err(PatternError::TooShort(text.to_owned(), pattern.len()));
        }
        let len = pattern.len();
        Ok(Signature {
            pattern,
            len,
            text: text.to_owned(),
            note: note.into(),
            adjust,
        })
    }

    /// How many bytes the signature covers.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The text it was parsed from.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Every match in `range`, adjusted, sorted, without duplicates.
    ///
    /// Where it is `coolfindpattern` that searches: a SIMD compare over the
    /// pattern's first 16-byte chunk, then the rest. It reports every match
    /// including one at the final legal offset, and a range shorter than the
    /// pattern is an empty iterator rather than a panic — the two things
    /// `aobscan` got wrong.
    pub fn find_all(&self, range: &[u8]) -> Vec<u64> {
        let mut out = Vec::new();
        for offset in Search::new(&self.pattern, range).offsets(range) {
            let adjusted = offset as isize + self.adjust;
            if adjusted >= 0 {
                out.push(adjusted as u64);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Every match in `range`, split across every core.
    ///
    /// `coolfindpattern`'s searcher is single-threaded, and a title's code
    /// section is hundreds of megabytes, so the only thing this adds is the
    /// split. Each chunk begins `len - 1` bytes before its own start, so a
    /// match straddling a boundary is still inside one chunk; the `len - 1`
    /// overlap is why a match near a boundary is reported twice and the result
    /// is deduplicated.
    ///
    /// The scanning itself is the crate's: [`PatternSearcher`] over a slice.
    /// A range too small to be worth a thread is searched once.
    pub fn find_all_parallel(&self, range: &[u8]) -> Vec<u64> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let per_core = range.len() / cores;
        // A chunk has to be much larger than a pattern, or the overlap is most
        // of it and the splitting is pure overhead.
        if cores == 1 || per_core < self.len * 64 {
            return self.find_all(range);
        }
        let overlap = self.len - 1;
        // (where the chunk's slice starts in `range`, that slice)
        let windows: Vec<(usize, &[u8])> = (0..range.len())
            .step_by(per_core)
            .map(|from| {
                let began = from.saturating_sub(overlap);
                let ends = (from + per_core).min(range.len());
                (began, &range[began..ends])
            })
            .collect();
        let search = &Search::new(&self.pattern, range);
        let mut found = Vec::new();
        std::thread::scope(|scope| {
            let handles: Vec<_> = windows
                .iter()
                .map(|(began, slice)| {
                    let began = *began;
                    scope.spawn(move || {
                        search.offsets(slice).into_iter().map(|offset| offset + began).collect::<Vec<usize>>()
                    })
                })
                .collect();
            for handle in handles {
                match handle.join() {
                    Ok(offsets) => found.extend(offsets),
                    // A worker cannot panic here — the scanner has no
                    // panic path on a slice — but a missing chunk would be a
                    // silently incomplete answer, which is worse than a
                    // failure. Say so.
                    Err(_) => tracing::error!("a scan worker panicked; the result is incomplete"),
                }
            }
        });
        found.sort_unstable();
        found.dedup();
        found
            .into_iter()
            .filter_map(|offset| {
                let adjusted = offset as isize + self.adjust;
                (adjusted >= 0).then_some(adjusted as u64)
            })
            .collect()
    }

    /// What the signature found in `range`.
    pub fn find(&self, range: &[u8]) -> Found {
        match self.find_all_parallel(range) {
            found if found.is_empty() => Found::Missing,
            found if found.len() == 1 => Found::One(found[0]),
            found => Found::Ambiguous(found),
        }
    }
}

/// A signature file: a name, a pattern, an adjustment, and why.
///
/// ```text
/// # comments start with a hash
/// [glyph.left_bumper]
/// pattern = 00 01 02 ?? ?? 07
/// adjust = 0
/// note = the left bumper's glyph in the button atlas
///
/// [glyph.right_bumper]
/// pattern = ...
/// ```
#[derive(Debug, Clone, Default)]
pub struct Signatures {
    entries: Vec<(String, Signature)>,
    /// Lines that were not understood, with the reason.
    pub complaints: Vec<String>,
}

impl Signatures {
    /// Parses a signature file's text.
    pub fn parse(text: &str) -> Signatures {
        let mut signatures = Signatures::default();
        let mut name: Option<String> = None;
        let mut pattern: Option<String> = None;
        let mut adjust = 0isize;
        let mut note = String::new();
        let flush = |signatures: &mut Signatures,
                     name: &mut Option<String>,
                     pattern: &mut Option<String>,
                     adjust: &mut isize,
                     note: &mut String| {
            let (Some(name), Some(text)) = (name.take(), pattern.take()) else {
                *note = String::new();
                *adjust = 0;
                return;
            };
            match Signature::parse(&text, std::mem::take(note), *adjust) {
                Ok(signature) => signatures.entries.push((name, signature)),
                Err(e) => signatures.complaints.push(format!("[{name}]: {e}")),
            }
            *adjust = 0;
        };
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                flush(
                    &mut signatures,
                    &mut name,
                    &mut pattern,
                    &mut adjust,
                    &mut note,
                );
                name = Some(rest.trim().to_owned());
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                signatures
                    .complaints
                    .push(format!("`{line}` is not `key = value`"));
                continue;
            };
            let value = value.trim();
            match key.trim() {
                "pattern" => pattern = Some(value.to_owned()),
                "adjust" => match value.parse() {
                    Ok(n) => adjust = n,
                    Err(_) => signatures
                        .complaints
                        .push(format!("`{value}` is not an adjustment")),
                },
                "note" => note = value.to_owned(),
                other => signatures
                    .complaints
                    .push(format!("`{other}` is not a field")),
            }
        }
        flush(
            &mut signatures,
            &mut name,
            &mut pattern,
            &mut adjust,
            &mut note,
        );
        signatures
    }

    /// Reads a signature file.
    pub fn load(path: &Path) -> Signatures {
        match std::fs::read_to_string(path) {
            Ok(text) => Signatures::parse(&text),
            Err(e) => Signatures {
                entries: Vec::new(),
                complaints: vec![format!("{}: {e}", path.display())],
            },
        }
    }

    /// The signature called `name`.
    pub fn get(&self, name: &str) -> Option<&Signature> {
        self.entries
            .iter()
            .find(|(entry, _)| entry == name)
            .map(|(_, signature)| signature)
    }

    /// The signature for a button's glyph, by the name `glyph.<button>`.
    pub fn glyph(&self, button: Button) -> Option<&Signature> {
        let name = button.name();
        self.entries
            .iter()
            .find(|(entry, _)| {
                entry
                    .strip_prefix("glyph.")
                    .is_some_and(|rest| rest == name)
            })
            .map(|(_, signature)| signature)
    }

    /// Every name in the file, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(name, _)| name.as_str())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer with `needle` at `at`, padded so a scan has somewhere to look.
    fn with(needle: &[u8], at: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0xCCu8; len];
        buf[at..at + needle.len()].copy_from_slice(needle);
        buf
    }

    #[test]
    fn the_parallel_scan_finds_the_same_matches_as_the_single_one() {
        // A buffer large enough that `find_all_parallel` really splits it:
        // 2 MiB with four needles, one at each end and one on a chunk boundary's
        // edge, which is what the overlap exists for.
        let mut bytes = vec![0x90u8; 2 * 1024 * 1024];
        let needle = [0x48u8, 0x8B, 0x0D, 0x11, 0x22, 0x33, 0x44, 0xE8];
        // Two on a chunk boundary's edge — one straddling it, one just after —
        // which is what the overlap exists for. They must not overlap each
        // other, or writing the second would erase the first.
        let places = [
            0usize,
            1024 * 1024 - 4,
            1024 * 1024 + 8,
            bytes.len() - needle.len(),
        ];
        for at in places {
            bytes[at..at + needle.len()].copy_from_slice(&needle);
        }
        let signature = Signature::parse("48 8B 0D ?? ?? ?? ?? E8", "a call", 0).expect("parses");
        let serial = signature.find_all(&bytes);
        let parallel = signature.find_all_parallel(&bytes);
        assert_eq!(serial, parallel, "splitting must not change the answer");
        assert_eq!(parallel, places.map(|at| at as u64).to_vec());
    }

    #[test]
    fn a_small_range_is_never_split_and_still_answers() {
        let bytes = [0xAAu8, 0xBB, 0xCC, 0xDD];
        let signature = Signature::parse("AA BB CC DD", "four", 0).expect("parses");
        // One match at the very last legal offset of a buffer the size of the
        // pattern: the case `aobscan` used to miss.
        assert_eq!(signature.find_all_parallel(&bytes), vec![0]);
    }

    #[test]
    fn a_signature_finds_the_bytes_it_names() {
        let signature = Signature::parse("48 8B 0D ?? ?? ?? ?? E8", "a call", 0).unwrap();
        assert_eq!(signature.len(), 8, "four bytes, four wildcards, one opcode");
        let mut buf = with(b"\x48\x8B\x0D\x11\x22\x33\x44\xE8", 0x40, 0x100);
        assert_eq!(signature.find(&buf), Found::One(0x40));
        // The wildcards really are wildcards: a different displacement still
        // matches, which is the point of writing them.
        buf[0x43] = 0x99;
        assert_eq!(signature.find(&buf), Found::One(0x40));
        // And a changed instruction does not.
        buf[0x40] = 0x4C;
        assert_eq!(signature.find(&buf), Found::Missing);
    }

    #[test]
    fn two_matches_are_ambiguous_not_a_choice() {
        let signature = Signature::parse("DE AD BE EF", "twice", 0).unwrap();
        let mut buf = with(b"\xDE\xAD\xBE\xEF", 0x10, 0x100);
        buf[0x80..0x84].copy_from_slice(b"\xDE\xAD\xBE\xEF");
        assert_eq!(signature.find(&buf), Found::Ambiguous(vec![0x10, 0x80]));
        assert!(!signature.find(&buf).is_unique());
        assert_eq!(
            signature.find(&buf).address(),
            None,
            "no address to patch at"
        );
    }

    #[test]
    fn a_short_or_malformed_signature_is_refused() {
        assert_eq!(
            Signature::parse("48 8B", "too short", 0).err(),
            Some(PatternError::TooShort("48 8B".into(), 2))
        );
        assert_eq!(
            Signature::parse("48 8B 0D ZZZZ", "bad byte", 0).err(),
            Some(PatternError::BadByte("ZZZZ".into()))
        );
        assert!(Signature::parse("48 8B 0D 00", "four is enough", 0).is_ok());
    }

    #[test]
    fn the_adjustment_moves_the_address_into_the_field() {
        let signature = Signature::parse("E8 ?? ?? ?? ??", "a relative call", 1).unwrap();
        let buf = with(b"\xE8\x10\x00\x00\x00", 0x20, 0x100);
        // The displacement starts one byte into the instruction.
        assert_eq!(signature.find(&buf), Found::One(0x21));
        // An adjustment that would leave the buffer is dropped rather than
        // wrapping around to a huge address.
        let backwards = Signature::parse("E8 ?? ?? ?? ??", "a relative call", -0x100).unwrap();
        assert_eq!(backwards.find(&buf), Found::Missing);
    }

    #[test]
    fn a_signature_file_parses_and_names_its_complaints() {
        let signatures = Signatures::parse(
            "\
# the atlas
[glyph.left_bumper]
pattern = 11 22 33 44
adjust = 2
note = the left bumper's glyph

[glyph.right_bumper]
pattern = 11 22
",
        );
        assert_eq!(signatures.len(), 1, "the short one is refused");
        let left = signatures.glyph(Button::LeftBumper).expect("parsed");
        assert_eq!(left.text(), "11 22 33 44");
        assert_eq!(left.adjust, 2);
        assert_eq!(left.note, "the left bumper's glyph");
        assert!(signatures.glyph(Button::RightBumper).is_none());
        assert_eq!(signatures.complaints.len(), 1);
        assert!(signatures.complaints[0].contains("right_bumper"));
        assert!(
            signatures.complaints[0].contains("at least 4 bytes"),
            "{:?}",
            signatures.complaints
        );
    }

    #[test]
    fn a_file_of_junk_is_all_complaints_and_no_signatures() {
        let signatures = Signatures::parse("this is not a signature file\n");
        assert!(signatures.is_empty());
        assert_eq!(signatures.complaints.len(), 1);
    }

    #[test]
    fn a_missing_file_is_no_signatures() {
        let signatures = Signatures::load(Path::new("/nonexistent/signatures.txt"));
        assert!(signatures.is_empty());
        assert_eq!(signatures.complaints.len(), 1);
    }

    #[test]
    /// Catches a kernel whose answer differs from the crate it stands in for. Short signatures only: see the next test.
    fn the_kernel_finds_what_the_crate_finds() {
        if !probe_reduce::supported() {
            return;
        }
        let bytes: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 27) as u8).collect();
        for text in ["03 ?? 05 06", "00 00 00 00", "1F ?? ?? 02 ?? 1D", "FF FF FF FF", "0A 0B ?? ??"] {
            let signature = Signature::parse(text, "", 0).expect("parses");
            let rust = Search::Rust(&signature.pattern).offsets(&bytes);
            let needle = Needle::new(&signature.pattern).expect("not only wildcards");
            assert_eq!(needle.find_all(&bytes), rust, "{text}");
        }
    }

    #[test]
    /// `coolfindpattern` takes a wildcard at byte 16 for a zero it has to find, and misses the signature.
    fn the_kernel_finds_a_long_signature_with_a_wildcard_at_byte_16() {
        if !probe_reduce::supported() {
            return;
        }
        let mut signature = Signature::parse(&"11 22 33 44 55 ".repeat(4), "", 0).expect("parses");
        let needle: Vec<u8> = signature.pattern.iter().flatten().copied().collect();
        signature.pattern[16] = None;
        let bytes = with(&needle, 60, 200);
        let kernel = Needle::new(&signature.pattern).expect("not only wildcards");
        assert_eq!(kernel.find_all(&bytes), vec![60]);
    }
}
