//! Which heap descriptor slots were stamped with which placed texture, so that evicting the texture
//! (`target::residency`, P6) can ask for those slots to be stamped again. Without this a bindless slot
//! stays `Done` with its Set 1 slot cleared to the stand-in forever: the title never rewrites a
//! descriptor that did not change, and nothing else looks at it again.
//!
//! Every placed-texture stamp notes its slot here, from every recording and heap-scan thread, so
//! the map is split by texture address into shards (one lock for all was a queue every stamp joined).

use super::stamp_recent::{Recent, Versions};
static VERSIONS: Versions = Versions::new();
thread_local! {
    static RECENT: Recent = const { Recent::new() };
}

use std::collections::BTreeMap;

use parking_lot::Mutex;

/// Per texture, at most this many slots are remembered (a texture is rarely in more descriptors).
const PER_TEXTURE: usize = 16;
const SHARDS: usize = 64;
static OWNER_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("heap_owners");

static OWNERS: [Mutex<BTreeMap<u64, Vec<u64>>>; SHARDS] = [const { Mutex::new(BTreeMap::new()) }; SHARDS];

fn bucket(tex_addr: u64) -> usize {
    ((tex_addr >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51) as usize
}

fn shard(tex_addr: u64) -> &'static Mutex<BTreeMap<u64, Vec<u64>>> {
    &OWNERS[bucket(tex_addr) >> 7]
}

/// Slot `slot_addr` was stamped for the placed texture at `tex_addr`.
pub(crate) fn note(slot_addr: u64, tex_addr: u64) {
    let bucket = bucket(tex_addr);
    if RECENT.with(|r| VERSIONS.seen(r, bucket, tex_addr, slot_addr)) {
        return;
    }
    let mut m = OWNER_LOCK.lock(shard(tex_addr));
    let v = m.entry(tex_addr).or_default();
    if !v.contains(&slot_addr) && v.len() < PER_TEXTURE {
        v.push(slot_addr);
    }
    // A full list also stays full until take invalidates this bucket.
    RECENT.with(|r| VERSIONS.remember(r, bucket, tex_addr, slot_addr));
}

/// The slots stamped for the texture at `tex_addr`, forgotten (a new stamp notes them again).
pub(crate) fn take(tex_addr: u64) -> Vec<u64> {
    let mut owners = shard(tex_addr).lock();
    VERSIONS.invalidate(bucket(tex_addr));
    owners.remove(&tex_addr).unwrap_or_default()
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
