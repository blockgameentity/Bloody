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
    static RECENT: Recent = Recent::new();
}

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Per texture, at most this many slots are remembered (a texture is rarely in more descriptors).
const PER_TEXTURE: usize = 16;
const SHARDS: usize = 64;
static OWNER_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("heap_owners");

type OwnerMap = FxHashMap<u64, SmallVec<[u64; 4]>>;

#[repr(align(64))]
struct OwnerShard(Mutex<Option<OwnerMap>>);

static OWNERS: [OwnerShard; SHARDS] = [const { OwnerShard(Mutex::new(None)) }; SHARDS];

fn bucket(tex_addr: u64) -> usize {
    ((tex_addr >> 8).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51) as usize
}

#[inline]
fn shard_of_bucket(b: usize) -> &'static Mutex<Option<OwnerMap>> {
    &OWNERS[b >> 7].0
}

/// Slot `slot_addr` was stamped for the placed texture at `tex_addr`.
pub(crate) fn note(slot_addr: u64, tex_addr: u64) {
    let b = bucket(tex_addr);
    if RECENT.with(|r| VERSIONS.seen(r, b, tex_addr, slot_addr)) {
        return;
    }
    let mut g = OWNER_LOCK.lock(shard_of_bucket(b));
    let m = g.get_or_insert_with(FxHashMap::default);
    let v = m.entry(tex_addr).or_default();
    if v.len() < PER_TEXTURE && !v.contains(&slot_addr) {
        v.push(slot_addr);
    }
    // A full list also stays full until take invalidates this bucket.
    RECENT.with(|r| VERSIONS.remember(r, b, tex_addr, slot_addr));
}

/// Whether a slot of the heap shows the texture at `tex_addr`.
pub(crate) fn has(tex_addr: u64) -> bool {
    OWNER_LOCK.lock(shard_of_bucket(bucket(tex_addr))).as_ref().is_some_and(|m| m.contains_key(&tex_addr))
}

/// The slots stamped for the texture at `tex_addr`, forgotten (a new stamp notes them again).
pub(crate) fn take(tex_addr: u64) -> Vec<u64> {
    let b = bucket(tex_addr);
    let mut g = OWNER_LOCK.lock(shard_of_bucket(b));
    VERSIONS.invalidate(b);
    g.as_mut()
        .and_then(|owners| owners.remove(&tex_addr))
        .map(SmallVec::into_vec)
        .unwrap_or_default()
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
    fn shards_are_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<OwnerShard>(), 64);
        assert_eq!(std::mem::size_of::<OwnerShard>() % 64, 0);
    }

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

    #[test]
    fn concurrent_notes_across_threads_stay_inline_bounded_and_unique() {
        let _serial = crate::test_serial::lock();
        let base_tex = 0x7200_0000_0000u64;
        let tex_count = 32u64;
        let threads = 4u64;
        // First verify inline (<=4 slots) round-trip without spillover.
        let small_tex = base_tex + 0xF000_0000;
        for i in 0..4u64 {
            note(0x8000 + i * 32, small_tex);
        }
        let mut small_slots = take(small_tex);
        small_slots.sort_unstable();
        assert_eq!(small_slots, vec![0x8000, 0x8020, 0x8040, 0x8060]);

        std::thread::scope(|s| {
            for t in 0..threads {
                s.spawn(move || {
                    for idx in 0..tex_count {
                        let tex = base_tex + idx * 0x1000;
                        // Deliberately mix overlapping and distinct slots per texture.
                        for slot in 0..10u64 {
                            note(0x4000 + (t * 4 + slot) * 32, tex);
                        }
                    }
                });
            }
        });

        for idx in 0..tex_count {
            let tex = base_tex + idx * 0x1000;
            let mut slots = take(tex);
            let raw_len = slots.len();
            assert!(raw_len > 0 && raw_len <= PER_TEXTURE, "len {raw_len} out of bounds");
            slots.sort_unstable();
            slots.dedup();
            assert_eq!(slots.len(), raw_len, "duplicate slots stored for {tex:#x}");
            assert!(take(tex).is_empty(), "taken once");
        }
    }
}
