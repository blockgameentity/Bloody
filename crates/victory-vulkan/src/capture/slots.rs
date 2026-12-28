//! Process-local words in a captured parameter ring.
//!
//! Every slice of the ring (`pipeline::PARAMETERS_SLICE_BYTES`) is 64 `u64`
//! slots. Most hold title data or device addresses of title memory, which
//! relocation (`framereplay::reloc`) moves. Two hold addresses of objects the
//! *capturing process* made, which no captured range covers and relocation
//! never sees:
//!
//! - `POINTER_CHECK_SLOT` (62): the `VICTORY_PTR_CHECK` guard's table header
//!   (`sanitize::table_address`). Every guarded load reads its range table
//!   through it. Replayed verbatim, it names memory the replay never made.
//! - `RESOURCE_HEAP_SLOT` (60) names the title's descriptor heap, which is
//!   title memory (an import): relocation covers it; [`audit`] says so.
//!
//! `SAMPLER_HEAP_SLOT` (55) names the sampler heap, a mirror or an import, captured as memory either way:
//! `framereplay::samplers` writes where it is now, or 0.

use std::collections::BTreeMap;

use crate::pipeline::{POINTER_CHECK_SLOT, PARAMETERS_SLICE_BYTES};

/// The resource heap slot (`victory_shader::emit::RESOURCE_HEAP_SLOT`).
pub const RESOURCE_HEAP_SLOT: u32 = 60;

/// The sampler heap slot (`victory_shader::emit::SAMPLER_HEAP_SLOT`), 0 with `VICTORY_SAMPLER_HEAP=0`.
pub const SAMPLER_HEAP_SLOT: u32 = 55;

/// The word at `slot` of every whole slice of `ring`, with how many slices hold it.
pub fn values(ring: &[u8], slot: u32) -> BTreeMap<u64, usize> {
    let mut out = BTreeMap::new();
    let at = slot as usize * 8;
    for s in ring.as_chunks::<{ PARAMETERS_SLICE_BYTES as usize }>().0 {
        let w = u64::from_le_bytes(s[at..at + 8].try_into().unwrap_or_default());
        *out.entry(w).or_default() += 1;
    }
    out
}

/// The non-zero value most slices hold at `slot`, if any.
pub fn most_common(ring: &[u8], slot: u32) -> Option<u64> {
    values(ring, slot).into_iter().filter(|(v, _)| *v != 0).max_by_key(|(_, n)| *n).map(|(v, _)| v)
}

/// Writes `to` into `slot` of every slice whose word there is `from`; answers how many.
pub fn restamp(ring: &mut [u8], slot: u32, from: u64, to: u64) -> usize {
    let at = slot as usize * 8;
    let mut n = 0;
    for s in ring.as_chunks_mut::<{ PARAMETERS_SLICE_BYTES as usize }>().0 {
        if s[at..at + 8] == from.to_le_bytes() {
            s[at..at + 8].copy_from_slice(&to.to_le_bytes());
            n += 1;
        }
    }
    n
}

/// Writes `to` into `slot` of every whole slice; answers how many words changed.
pub fn set_all(ring: &mut [u8], slot: u32, to: u64) -> usize {
    let at = slot as usize * 8;
    let mut n = 0;
    for s in ring.as_chunks_mut::<{ PARAMETERS_SLICE_BYTES as usize }>().0 {
        if s[at..at + 8] != to.to_le_bytes() {
            s[at..at + 8].copy_from_slice(&to.to_le_bytes());
            n += 1;
        }
    }
    n
}

/// The capturing process's guard table header: the one `meta` recorded, else (older captures) the
/// slot's most common non-zero word, which is what `pipeline::write_slice` puts in every slice.
pub fn captured_table(meta_value: Option<u64>, ring: &[u8]) -> Option<u64> {
    meta_value.or_else(|| most_common(ring, POINTER_CHECK_SLOT))
}

/// One line per slot: distinct values, the most common one, and whether a captured device range
/// (`(device base, len)`) holds it (only those are relocated by a replay).
pub fn audit(ring: &[u8], ranges: &[(u64, u64)]) -> Vec<String> {
    let inside = |v: u64| ranges.iter().any(|(b, l)| v >= *b && v < b + l);
    [(POINTER_CHECK_SLOT, "pointer-check table"), (RESOURCE_HEAP_SLOT, "resource heap"), (SAMPLER_HEAP_SLOT, "sampler heap")]
        .iter()
        .map(|(slot, what)| {
            let vals = values(ring, *slot);
            let nonzero: Vec<(u64, usize)> = vals.iter().filter(|(v, _)| **v != 0).map(|(v, n)| (*v, *n)).collect();
            let slices: usize = nonzero.iter().map(|(_, n)| n).sum();
            let covered = nonzero.iter().filter(|(v, _)| inside(*v)).map(|(_, n)| n).sum::<usize>();
            let top = nonzero.iter().max_by_key(|(_, n)| *n).map_or("-".to_owned(), |(v, n)| format!("{v:#x} x{n}"));
            format!(
                "slot {slot} ({what}): {slices} slices non-zero, {} distinct, most {top}; {covered} of them inside a captured device range (relocated), {} not",
                nonzero.len(),
                slices - covered
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(words: &[(u32, u64)], slices: usize) -> Vec<u8> {
        let mut r = vec![0u8; slices * PARAMETERS_SLICE_BYTES as usize];
        for (i, s) in r.as_chunks_mut::<{ PARAMETERS_SLICE_BYTES as usize }>().0.iter_mut().enumerate() {
            for (slot, v) in words {
                let v = if i == 0 && *slot == 0 { 0 } else { *v };
                s[*slot as usize * 8..*slot as usize * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        r
    }

    #[test]
    fn the_guard_header_is_found_and_restamped_in_every_slice_that_holds_it() {
        let mut r = ring(&[(POINTER_CHECK_SLOT, 0xdead_0000), (3, 0xdead_0000)], 4);
        assert_eq!(captured_table(None, &r), Some(0xdead_0000));
        assert_eq!(captured_table(Some(0x77), &r), Some(0x77), "the recorded value wins");
        assert_eq!(restamp(&mut r, POINTER_CHECK_SLOT, 0xdead_0000, 0xbeef_0000), 4);
        assert_eq!(values(&r, POINTER_CHECK_SLOT), BTreeMap::from([(0xbeef_0000, 4)]));
        assert_eq!(values(&r, 3), BTreeMap::from([(0xdead_0000, 4)]), "other slots keep the same word");
        assert_eq!(restamp(&mut r, POINTER_CHECK_SLOT, 0xdead_0000, 1), 0, "nothing left to move");
    }

    #[test]
    fn the_audit_says_which_slot_relocation_cannot_reach() {
        let r = ring(&[(POINTER_CHECK_SLOT, 0x5_0000_0000), (RESOURCE_HEAP_SLOT, 0x1_0000_0100), (SAMPLER_HEAP_SLOT, 0x1_0000_0200)], 3);
        let lines = audit(&r, &[(0x1_0000_0000, 0x1000)]);
        assert!(lines[0].contains("3 slices non-zero") && lines[0].contains("0 of them inside") && lines[0].ends_with("3 not"), "{lines:?}");
        assert!(lines[1].contains("3 of them inside") && lines[1].ends_with("0 not"), "{lines:?}");
        assert!(lines[2].contains("sampler heap") && lines[2].contains("3 of them inside"), "{lines:?}");
    }
}
