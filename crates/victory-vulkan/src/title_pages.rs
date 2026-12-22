//! The host half of `VICTORY_TITLE_ADDR`: a two-level page table from title address to device address
//! (`victory_shader::emit::TITLE_*`), which a shader walks for a stamped address carrying `TITLE_ADDR_TAG`.
//!
//! Why: a stamp that writes the title address is a pure function of the record, so a copy of a stamped
//! record never needs the CPU again, whatever imports move or tiles promote. What moves is this table.
//! Nothing publishes it yet (`docs/status/table-stamp-structural-2026-12-22.md`, stage 1): this is the
//! format, the walk the shader must agree with ([`TitlePages::translate`]) and its serialisation.
//!
//! An entry is the device address of its granule's first byte. Only whole granules are mapped: an entry for
//! a part would translate the rest of the granule into whatever lies beside the mapping. A span that is not
//! [`TitlePages::covers`]-ed must be stamped with a device address as before.
//!
//! Serialised: the root (`4096` `u64` leaf addresses, 0 = none), then the leaves in use.

use std::collections::BTreeMap;

use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_LEAF_BITS, TITLE_PAGE_BITS, TITLE_SPAN_BITS};

/// Bytes one entry maps.
pub const GRANULE: u64 = 1 << TITLE_PAGE_BITS;
const LEAF: usize = 1 << TITLE_LEAF_BITS;
/// Root entries.
pub const ROOT: usize = 1 << (TITLE_SPAN_BITS - TITLE_PAGE_BITS - TITLE_LEAF_BITS);

/// The table, host side.
#[derive(Default)]
pub struct TitlePages {
    /// By root index.
    leaves: BTreeMap<usize, Box<[u64; LEAF]>>,
}

fn split(title: u64) -> (usize, usize) {
    let page = title >> TITLE_PAGE_BITS;
    ((page >> TITLE_LEAF_BITS) as usize, (page as usize) & (LEAF - 1))
}

/// The whole granules inside `title .. title + len`, below the span.
fn whole(title: u64, len: u64) -> std::ops::Range<u64> {
    let end = title.saturating_add(len).min(1 << TITLE_SPAN_BITS) & !(GRANULE - 1);
    let start = title.saturating_add(GRANULE - 1) & !(GRANULE - 1);
    start..end.max(start)
}

impl TitlePages {
    /// Maps the whole granules of `title .. title + len` to `device ..`; a later call wins.
    pub fn map(&mut self, title: u64, device: u64, len: u64) {
        for at in whole(title, len).step_by(GRANULE as usize) {
            let (root, leaf) = split(at);
            self.leaves.entry(root).or_insert_with(|| Box::new([0; LEAF]))[leaf] = device.wrapping_add(at - title);
        }
    }

    /// Unmaps every granule that `title .. title + len` touches.
    pub fn unmap(&mut self, title: u64, len: u64) {
        let end = title.saturating_add(len).min(1 << TITLE_SPAN_BITS);
        for at in (title & !(GRANULE - 1)..end).step_by(GRANULE as usize) {
            let (root, leaf) = split(at);
            if let Some(entries) = self.leaves.get_mut(&root) {
                entries[leaf] = 0;
            }
        }
    }

    /// Whether every byte of `title .. title + len` translates, to one contiguous device range.
    pub fn covers(&self, title: u64, len: u64) -> bool {
        let tagged = TITLE_ADDR_TAG | title;
        let first = self.translate(tagged);
        let last = title.saturating_add(len.max(1) - 1);
        first != 0
            && (title & !(GRANULE - 1)..=last).step_by(GRANULE as usize).all(|at| {
                let at = at.max(title);
                self.translate(TITLE_ADDR_TAG | at) == first.wrapping_add(at - title)
            })
    }

    /// What the shader makes of a stamped address: itself untagged, else the walk (0 = unmapped).
    pub fn translate(&self, stamped: u64) -> u64 {
        if stamped & TITLE_ADDR_TAG == 0 {
            return stamped;
        }
        let title = stamped & !TITLE_ADDR_TAG;
        if title >> TITLE_SPAN_BITS != 0 {
            return 0;
        }
        let (root, leaf) = split(title);
        match self.leaves.get(&root).map_or(0, |e| e[leaf]) {
            0 => 0,
            entry => entry.wrapping_add(title & (GRANULE - 1)),
        }
    }

    /// The table as the shader reads it, placed at device address `base`.
    pub fn words(&self, base: u64) -> Vec<u64> {
        let mut words = vec![0u64; ROOT];
        for (&root, entries) in &self.leaves {
            words[root] = base + 8 * words.len() as u64;
            words.extend_from_slice(&entries[..]);
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_granules_translate() {
        let mut t = TitlePages::default();
        // Starts and ends mid-granule, crosses a leaf boundary (2^28).
        let title = (1 << 28) - 2 * GRANULE + 0x100;
        t.map(title, 0x5_0000_0100, 4 * GRANULE);
        let tag = |a: u64| t.translate(TITLE_ADDR_TAG | a);
        assert_eq!(tag(title), 0, "the partial first granule");
        let first = (1 << 28) - GRANULE;
        assert_eq!(tag(first + 5), 0x5_0000_0100 + (first + 5 - title));
        assert_eq!(tag((1 << 28) + 7), 0x5_0000_0100 + ((1 << 28) + 7 - title));
        assert_eq!(tag(title + 4 * GRANULE - 1), 0, "the partial last granule");
        assert!(t.covers(first, 2 * GRANULE));
        assert!(!t.covers(title, GRANULE));
        assert_eq!(t.translate(0x1234), 0x1234, "an untagged address is itself");
        assert_eq!(tag(1 << 40), 0, "past the span");
    }

    #[test]
    fn unmap_and_remap() {
        let mut t = TitlePages::default();
        t.map(0x10_0000, 0x9000_0000, 2 * GRANULE);
        t.map(0x10_0000 + GRANULE, 0xA000_0000, GRANULE);
        assert!(!t.covers(0x10_0000, 2 * GRANULE), "two device ranges are not one view");
        t.unmap(0x10_0000 + 5, 1);
        assert_eq!(t.translate(TITLE_ADDR_TAG | 0x10_0000), 0);
        assert_eq!(t.translate(TITLE_ADDR_TAG | (0x10_0000 + GRANULE)), 0xA000_0000);
    }
}
