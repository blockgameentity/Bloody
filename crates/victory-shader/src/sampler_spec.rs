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

use crate::sampler_state::dense_index;
#[cfg(test)]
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

/// The value of each entry's constant: a pure function of its words
/// (`dense_index`), the same in every process.
pub fn values(entries: &[Entry]) -> Vec<(u32, u32)> {
    entries.iter().map(|e| (e.spec_id, dense_index(e.canonical, e.compare))).collect()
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

    /// The 13 distinct literal S# words of the title's 1,201 sampling shaders
    /// (census of `shaders.rpf`, the plain and the comparison use of each).
    const CENSUS: [[u32; 4]; 13] = [
        [0x92, 0xc0_0000, 0x1450_0000, 0],
        [0x92, 0xc0_0000, 0x1850_0000, 0],
        [0, 0xc0_0000, 0x1850_0000, 0],
        [0x3092, 0xc0_0000, 0x1850_0000, 0],
        [0x1b6, 0xc0_0000, 0x1850_0000, 0],
        [0, 0xc0_0000, 0x1450_0000, 0],
        [0x180, 0xc0_0000, 0x1450_0000, 0],
        [0x1b6, 0xc0_0000, 0x1450_0000, 0],
        [0x492, 0xc0_0000, 0x18f0_0000, 0],
        [0x400, 0xc0_0000, 0x18f0_0000, 0],
        [0x692, 0xc0_0000, 0x18f0_0000, 0],
        [0, 0xc0_0000, 0x1850_3f80, 0],
        [0x32, 0xc0_0000, 0x1850_0000, 0],
    ];

    fn entries_of(order: &[usize]) -> Vec<Entry> {
        order
            .iter()
            .enumerate()
            .flat_map(|(spec, k)| {
                let w = CENSUS[*k];
                [false, true].map(|c| Entry { spec_id: spec as u32 * 2 + u32::from(c), compare: c, canonical: crate::sampler_state::canonical(w, c) })
            })
            .collect()
    }

    /// Two independent processes (a warm and a run) that meet the same S# in
    /// other orders compute the same value for each: nothing is first-come.
    #[test]
    fn values_do_not_depend_on_order_or_process() {
        let forward: Vec<usize> = (0..13).collect();
        let backward: Vec<usize> = (0..13).rev().collect();
        let by_words = |order: &[usize]| {
            let e = entries_of(order);
            let v = values(&e);
            let mut m: Vec<(([u32; 4], bool), u32)> = e.iter().zip(&v).map(|(e, (_, v))| ((e.canonical, e.compare), *v)).collect();
            m.sort();
            m
        };
        assert_eq!(by_words(&forward), by_words(&backward));
        let again = by_words(&[5, 2, 9, 0, 12, 7, 1, 11, 3, 10, 6, 4, 8]);
        assert_eq!(by_words(&forward), again);
        // Same words, another spec id: same value.
        let a = Entry { spec_id: 0, compare: false, canonical: CENSUS[0] };
        let b = Entry { spec_id: 9, ..a };
        assert_eq!(values(&[a])[0].1, values(&[b])[0].1);
    }

    #[test]
    fn values_stay_in_the_literal_part_and_the_compare_half_is_offset() {
        for (e, (_, v)) in entries_of(&(0..13).collect::<Vec<_>>()).iter().zip(values(&entries_of(&(0..13).collect::<Vec<_>>()))) {
            let base = if e.compare { COMPARE_HALF } else { 0 };
            assert!(v >= base + DENSE_BASE && v < base + COMPARE_HALF, "{v:#x}");
        }
    }

    /// The collision rate on the title's literals: none of the distinct keys (13 S# x plain
    /// and comparison) share an index in the 16,384-entry literal table
    /// (expected for 26 keys: ~2%).
    #[test]
    fn dense_table_collisions() {
        let e = entries_of(&(0..13).collect::<Vec<_>>());
        let mut seen = std::collections::HashMap::new();
        let mut collisions = 0;
        for (e, (_, v)) in e.iter().zip(values(&e)) {
            // `0x3092` and `0x92` are one plain sampler: the compare function is
            // masked off unless the sample compares.
            if seen.insert(v, (e.canonical, e.compare)).is_some_and(|k| k != (e.canonical, e.compare)) {
                collisions += 1;
            }
        }
        assert_eq!(collisions, 0);
    }
}
