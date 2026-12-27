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

/// Whether a descriptor noted for the texture at `tex_addr` still names it. Yes when that cannot be told: a slot that cannot be read, or
/// as many notes as are kept. A descriptor the title let go but did not write over counts as well.
pub(crate) fn named(tex_addr: u64) -> bool {
    let slots = OWNER_LOCK.lock(shard_of_bucket(bucket(tex_addr))).as_ref().and_then(|m| m.get(&tex_addr).cloned()).unwrap_or_default();
    slots.len() >= PER_TEXTURE
        || slots.into_iter().any(|slot| {
            !super::tex_lazy::slot_readable(slot)
                || match crate::descriptor::record_at(slot).and_then(crate::descriptor::view_of_record) {
                    Some(crate::descriptor::View::Placed(_, _, view)) => u64::from(view[10]) | u64::from(view[11]) << 32 == tex_addr,
                    // A view of another kind, or none this side can read.
                    _ => true,
                }
        })
}

/// Makes the images and sampled slots the heap's descriptors of the texture at `tex_addr` ask for, so that stamping those again finds them.
pub(crate) fn make_views(tex_addr: u64) {
    for (desc, first, plane, format, shape) in views(tex_addr) {
        crate::pipeline::vulkan::bind_placed_texture(tex_addr, &desc, first, plane, format, shape);
    }
}

type Wanted = (crate::resource::ResourceDesc, u32, crate::target::Plane, u32, victory_vulkan::view_shape::ViewShape);

/// What those descriptors show of it, each once, as a stamp reads it (`stamp`, `View::Placed`).
fn views(tex_addr: u64) -> Vec<Wanted> {
    let slots = OWNER_LOCK.lock(shard_of_bucket(bucket(tex_addr))).as_ref().and_then(|m| m.get(&tex_addr).cloned()).unwrap_or_default();
    let mut out: Vec<Wanted> = Vec::new();
    for slot in slots.into_iter().filter(|&s| super::tex_lazy::slot_readable(s)) {
        let Some(crate::descriptor::View::Placed(false, res, view)) = crate::descriptor::record_at(slot).and_then(crate::descriptor::view_of_record) else {
            continue;
        };
        // The title may have put another texture there since.
        if u64::from(view[10]) | u64::from(view[11]) << 32 != tex_addr {
            continue;
        }
        let desc = crate::resource::ResourceDesc::from_words(res);
        if desc.vulkan_image().is_err() {
            continue;
        }
        let shape = super::stamp::resolved_shape(false, Some(&view[..]), Some(&desc));
        let want = (desc, crate::resource::first_mip(&view), crate::target::Plane::from_dxgi(view[0]), view[0], shape);
        if !out.contains(&want) {
            out.push(want);
        }
    }
    out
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
    fn the_views_of_a_texture_are_those_its_descriptors_hold_now() {
        use crate::descriptor::{View, test_record};
        let _serial = crate::test_serial::lock();
        let tex = 0x7_3000_0000u64;
        let mem = vec![[0u64; 4]; 5];
        let at = |i: u64| ((mem.as_ptr() as u64 + 31) & !31) + i * 32;
        // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
        let res: [u32; 14] = unsafe { std::mem::transmute(crate::resource::ResourceDesc::sampled(28, 64, 64).with_mips_and_flags(7, 0)) };
        let view = |addr: u64, first: u32| {
            let mut v = [0u32; 16];
            (v[0], v[1], v[2], v[4], v[5]) = (28, 4, 0x1688, first, u32::MAX);
            (v[10], v[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res, v)
        };
        for (i, v) in [view(tex, 0), view(tex, 2), view(tex, 2), view(tex + 0x10000, 0)].into_iter().enumerate() {
            test_record(at(i as u64), v);
            note(at(i as u64), tex);
        }
        assert_eq!(views(tex).iter().map(|v| v.1).collect::<Vec<_>>(), [0, 2]);
        assert!(named(tex));
        for i in 0..3 {
            test_record(at(i), view(tex + 0x10000, 0));
        }
        assert!(!named(tex), "all of them were given to another texture");
        assert_eq!(take(tex).len(), 4, "they stay noted until they are taken");
        assert!(views(tex).is_empty());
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
