//! The specialization constants of a translated shader that name literal S#
//! (`VICTORY_SAMPLER_STATE=1`).
//!
//! The emitter makes one `OpSpecConstant` per literal S# (and comparison
//! flag) with an `OpName` of `victory.sampler.<SpecId>.<c>.<w0>.<w1>.<w2>.<w3>`
//! (`c` 1 for a comparison sample, the words are the canonical S# in hex).
//! At pipeline creation the host reads the names back ([`entries`]), asks the
//! in-process registry for each S#'s dense index ([`values`]) and passes it in
//! `VkSpecializationInfo`. The SPIR-V therefore carries no index that another
//! process could number differently.

use crate::sampler_state::{COMPARE_HALF, DENSE_BASE};

/// The `OpName` prefix.
pub const PREFIX: &str = "victory.sampler.";

/// The name of the spec constant for `spec` naming canonical words `w`.
pub fn name(spec: u32, compare: bool, w: [u32; 4]) -> String {
    format!("{PREFIX}{spec}.{}.{:08x}.{:08x}.{:08x}.{:08x}", u8::from(compare), w[0], w[1], w[2], w[3])
}

/// One literal S# a module specializes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub spec_id: u32,
    pub compare: bool,
    pub canonical: [u32; 4],
}

fn parse(text: &str) -> Option<Entry> {
    let mut it = text.strip_prefix(PREFIX)?.split('.');
    let spec_id = it.next()?.parse().ok()?;
    let compare = it.next()? == "1";
    let mut canonical = [0u32; 4];
    for w in &mut canonical {
        *w = u32::from_str_radix(it.next()?, 16).ok()?;
    }
    it.next().is_none().then_some(Entry { spec_id, compare, canonical })
}

/// The entries of a SPIR-V module's words (a raw scan for `OpName`).
pub fn entries(words: &[u32]) -> Vec<Entry> {
    let mut out = Vec::new();
    let mut at = 5; // past the header
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        if count == 0 || at + count > words.len() {
            break;
        }
        // OpName: target id, then the nul-terminated string.
        if op == 5 && count > 2 {
            let bytes: Vec<u8> = words[at + 2..at + count].iter().flat_map(|w| w.to_le_bytes()).collect();
            let text = bytes.split(|b| *b == 0).next().unwrap_or(&[]);
            if text.starts_with(PREFIX.as_bytes()) {
                if let Some(e) = std::str::from_utf8(text).ok().and_then(parse) {
                    out.push(e);
                }
            }
        }
        at += count;
    }
    out
}

/// The value of each entry's constant in this process: its dense index in
/// Set 1's array (the compare half for a comparison sample); the default
/// slot 0 of the half when the registry is full.
pub fn values(entries: &[Entry]) -> Vec<(u32, u32)> {
    entries
        .iter()
        .map(|e| {
            let half = if e.compare { COMPARE_HALF } else { 0 };
            let at = crate::sampler_map::dense(e.canonical).map_or(half, |n| DENSE_BASE + n + half);
            (e.spec_id, at)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_round_trips() {
        let w = [0x92, 0xc0_0000, 0x1450_0000, 0];
        assert_eq!(parse(&name(3, true, w)), Some(Entry { spec_id: 3, compare: true, canonical: w }));
        assert_eq!(parse("victory.sampler.x"), None);
        assert_eq!(parse("other"), None);
    }

    #[test]
    fn values_are_dense_and_the_compare_half_is_offset() {
        let a = Entry { spec_id: 0, compare: false, canonical: [11, 12, 13, 14] };
        let b = Entry { spec_id: 1, compare: true, canonical: [21, 22, 23, 24] };
        let v = values(&[a, b, a]);
        assert!(v[0].1 >= DENSE_BASE && v[0].1 < COMPARE_HALF);
        assert!(v[1].1 >= COMPARE_HALF + DENSE_BASE);
        assert_eq!(v[0], (0, v[2].1));
        assert_ne!(v[0].1, v[1].1);
    }
}
