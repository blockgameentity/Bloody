//! Which heap descriptor slots were stamped with which placed texture, so that evicting the texture
//! (`target::residency`, P6) can ask for those slots to be stamped again. Without this a bindless slot
//! stays `Done` with its Set 1 slot cleared to the stand-in forever: the title never rewrites a
//! descriptor that did not change, and nothing else looks at it again.

use std::collections::BTreeMap;

use parking_lot::Mutex;

/// Per texture, at most this many slots are remembered (a texture is rarely in more descriptors).
const PER_TEXTURE: usize = 16;

static OWNERS: Mutex<BTreeMap<u64, Vec<u64>>> = Mutex::new(BTreeMap::new());

/// Slot `slot_addr` was stamped for the placed texture at `tex_addr`.
pub(super) fn note(slot_addr: u64, tex_addr: u64) {
    let mut m = OWNERS.lock();
    let v = m.entry(tex_addr).or_default();
    if !v.contains(&slot_addr) && v.len() < PER_TEXTURE {
        v.push(slot_addr);
    }
}

/// The slots stamped for the texture at `tex_addr`, forgotten (a new stamp notes them again).
pub(crate) fn take(tex_addr: u64) -> Vec<u64> {
    OWNERS.lock().remove(&tex_addr).unwrap_or_default()
}

/// An evicted texture's slots, handed to the heap scan to be stamped again. Returns how many.
pub(crate) fn reopen_for(tex_addr: u64) -> usize {
    let slots = take(tex_addr);
    for &s in &slots {
        super::heap_roots::retry(s);
    }
    slots.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_remembered_per_texture_bounded_and_taken_once() {
        let _serial = crate::test_serial::lock();
        let tex = 0x7000_0000_0001;
        for i in 0..40u64 {
            note(0x1000 + i * 32, tex);
        }
        note(0x1000, tex);
        assert_eq!(take(tex).len(), PER_TEXTURE, "bounded, no duplicates");
        assert!(take(tex).is_empty(), "taken once");
        note(0x2000, tex);
        assert_eq!(take(tex), vec![0x2000], "a new stamp notes it again");
    }
}
