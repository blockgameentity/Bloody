//! The sampler heap's word (`VICTORY_SAMPLER_HEAP`, slot 55) of the captured parameter slices.
//!
//! It is a device address of the capturing process: of a mirror of ours or of an import, both captured as
//! memory ranges. Relocation of the ring follows it only as it follows any word, and not at all with
//! `--no-relocate`; a heap the capture does not hold would keep an address that names something else here.
//! So the slot is written on its own: where the heap is now, or 0, which the pointer guard reads as zeros.

use std::collections::BTreeMap;

use victory_vulkan::capture::slots::SAMPLER_HEAP_SLOT;
use victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES;

use super::reloc::{self, Moves};

const AT: usize = SAMPLER_HEAP_SLOT as usize * 8;

/// What each slice's slot has to hold in this process, taken from the ring before it is relocated.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Samplers {
    words: Vec<u64>,
    /// Slices that name a heap the capture holds, and slices whose heap it does not hold.
    pub kept: usize,
    pub lost: usize,
}

/// `None` when the capture (`env`) ran without the slot, which is then the title's own. A capture names
/// the switch since it is on by default; one that does not is older, from when unset meant off.
/// `captured`: device `(base, length)` of the memory the capture holds.
pub(super) fn of(env: &BTreeMap<String, String>, ring: &[u8], captured: &[(u64, u64)], moves: &Moves) -> Option<Samplers> {
    if !env.contains_key("VICTORY_SAMPLER_HEAP") || !victory_shader::emit::sampler_heap_in(|k| env.get(k).cloned()) {
        return None;
    }
    let mut out = Samplers { words: Vec::new(), kept: 0, lost: 0 };
    let mut known: BTreeMap<u64, Option<u64>> = BTreeMap::new();
    for slice in ring.chunks_exact(PARAMETERS_SLICE_BYTES as usize) {
        let was = u64::from_le_bytes(slice[AT..AT + 8].try_into().unwrap_or_default());
        // A word this small is where a root argument's inline constants start in the slice.
        if was < PARAMETERS_SLICE_BYTES / 8 {
            out.words.push(was);
            continue;
        }
        let now = *known.entry(was).or_insert_with(|| {
            let held = captured.iter().any(|&(base, len)| was >= base && was - base < len);
            held.then(|| reloc::lookup(moves, was).unwrap_or(was))
        });
        match now {
            Some(_) => out.kept += 1,
            None => out.lost += 1,
        }
        out.words.push(now.unwrap_or(0));
    }
    Some(out)
}

impl Samplers {
    /// Writes the slot of every slice of `ring`, the one they were taken from.
    pub(super) fn write(&self, ring: &mut [u8]) {
        for (slice, word) in ring.chunks_exact_mut(PARAMETERS_SLICE_BYTES as usize).zip(&self.words) {
            slice[AT..AT + 8].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(words: &[u64]) -> Vec<u8> {
        let mut r = vec![0u8; words.len() * PARAMETERS_SLICE_BYTES as usize];
        for (s, w) in r.chunks_exact_mut(PARAMETERS_SLICE_BYTES as usize).zip(words) {
            s[AT..AT + 8].copy_from_slice(&w.to_le_bytes());
        }
        r
    }

    fn slots(ring: &[u8]) -> Vec<u64> {
        ring.chunks_exact(PARAMETERS_SLICE_BYTES as usize).map(|s| u64::from_le_bytes(s[AT..AT + 8].try_into().unwrap())).collect()
    }

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn the_sampler_heap_follows_the_replays_memory_or_is_cleared() {
        let _serial = crate::test_serial::lock();
        // Two captured ranges: the first moved into where the second was, the second stayed out of the way.
        let captured = [(0x10_0000u64, 0x1000u64), (0x20_0000, 0x1000), (0x40_0000, 0x1000)];
        let moves = reloc::moved(vec![(0x10_0000, 0x1000, 0x20_0000), (0x20_0000, 0x1000, 0x30_0000), (0x40_0000, 0x1000, 0x40_0000)]);
        let mut r = ring(&[0x10_0400, 0x20_0400, 0x40_0400, 0x77_0000, 0, 70]);
        let on = env(&[("VICTORY_SAMPLER_HEAP", "1")]);
        let s = of(&on, &r, &captured, &moves).unwrap();
        assert_eq!((s.kept, s.lost), (3, 1));
        let expect = [0x20_0400, 0x30_0400, 0x40_0400, 0, 0, 70];
        let mut unrelocated = r.clone();
        s.write(&mut unrelocated);
        assert_eq!(slots(&unrelocated), expect, "--no-relocate");
        reloc::words(&mut r, &moves);
        s.write(&mut r);
        assert_eq!(slots(&r), expect, "moved once, not twice");
    }

    #[test]
    fn a_capture_without_the_slot_is_left_alone() {
        let _serial = crate::test_serial::lock();
        let r = ring(&[0x77_0000]);
        assert_eq!(of(&env(&[]), &r, &[], &Vec::new()), None, "a capture from before the default");
        assert_eq!(of(&env(&[("VICTORY_SAMPLER_HEAP", "0")]), &r, &[], &Vec::new()), None);
        let unguarded = env(&[("VICTORY_SAMPLER_HEAP", "1"), ("VICTORY_PTR_CHECK", "0")]);
        assert_eq!(of(&unguarded, &r, &[], &Vec::new()), None, "the switch has no effect without the guard");
    }
}
