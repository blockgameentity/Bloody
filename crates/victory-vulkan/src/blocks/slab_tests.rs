//! A slot is never handed out twice, never freed for another image, and keeps what the driver asked for.

use ash::vk;
use ash::vk::Handle as _;

use super::slab::{SLAB, slot_size};
use super::*;

const SLABS: Policy = Policy { slabs: true, ..Policy::DEFAULT };

fn request(size: u64, alignment: u64) -> Request {
    Request {
        size,
        alignment,
        granularity: 1024,
        kind: Kind::Optimal,
        prefers_dedicated: false,
        dedicated_allocation: false,
    }
}

/// What [`place`] does, with numbered blocks and no device.
fn place_cpu(pool: &mut Pool, memory_type: u32, request: &Request, policy: &Policy) -> Placed {
    if let Some(placed) = pool.find(memory_type, request, policy) {
        return placed;
    }
    let size = policy.block_size(pool.reserved(memory_type), size_class(policy.ask(request).size, CLASS));
    let block = Block::new(vk::DeviceMemory::from_raw(pool.next_id + 1), size);
    pool.grow(memory_type, block, request, policy).expect("a new block holds its first image")
}

fn below(state: &mut u64, n: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) % n
}

#[test]
fn only_a_small_loosely_aligned_optimal_image_takes_a_slot() {
    assert_eq!(slot_size(&request(1, 1)), Some(4096));
    assert_eq!(slot_size(&request(4097, 1024)), Some(8192));
    assert_eq!(slot_size(&request(4097, 16384)), Some(16384), "a multiple of the alignment");
    assert_eq!(slot_size(&request(60 << 10, 1024)), Some(60 << 10));
    assert_eq!(slot_size(&request((60 << 10) + 1, 1024)), None, "that is a whole class");
    assert_eq!(slot_size(&request(4096, CLASS)), None, "64 KiB alignment");
    assert_eq!(slot_size(&request(4096, 3)), None, "no power of two");
    assert_eq!(slot_size(&request(u64::MAX, 1)), None);
    assert_eq!(slot_size(&Request { kind: Kind::Linear, ..request(4096, 1024) }), None);
    assert_eq!(slot_size(&Request { dedicated_allocation: true, ..request(4096, 1024) }), None);
    assert_eq!(Policy::DEFAULT.slot(&request(4096, 1024)), None, "a bare policy has none");
    let on = Policy::DEFAULT.with_slabs(None);
    assert_eq!((on.slabs, on.after), (true, 1 << 30));
    assert_eq!(Policy { after: 7, ..Policy::DEFAULT }.with_slabs(Some("1")).after, 7, "a limit that was set stays");
    assert_eq!(Policy::DEFAULT.with_slabs(Some("1")), on);
    for off in [Some("0"), Some(" 0 ")] {
        assert_eq!(Policy::DEFAULT.with_slabs(off), Policy::DEFAULT, "{off:?}");
    }
}

#[test]
fn a_random_run_never_shares_a_byte_and_ends_with_nothing() {
    for (seed, policy) in [(1u64, SLABS), (77, SLABS), (3, Policy::DEFAULT)] {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut pool = Pool::default();
        // Every live range by memory and offset: images in use, and images in flight, are both just live.
        let mut live: BTreeMap<(u64, u64), (Placed, Request)> = BTreeMap::new();
        let mut needed = 0;
        for step in 0..30_000u32 {
            let growing = step < 12_000 || (step / 3000) % 2 == 0;
            if live.is_empty() || below(&mut state, 100) < if growing { 65 } else { 30 } {
                let size = match below(&mut state, 10) {
                    0 => 1 + below(&mut state, 3 << 20),
                    1 => 1 + below(&mut state, 200 << 10),
                    _ => 1 + below(&mut state, 70 << 10),
                };
                let ask = request(size, 1 << below(&mut state, 18));
                let ty = below(&mut state, 2) as u32;
                let placed = place_cpu(&mut pool, ty, &ask, &policy);
                let block = &pool.blocks[&placed.key];
                assert_eq!((placed.key.memory_type, placed.memory), (ty, block.memory));
                assert!(placed.size >= size && placed.offset % ask.alignment == 0, "{placed:?} for {ask:?}");
                assert!(placed.offset + placed.size <= block.size);
                let at = (placed.memory.as_raw(), placed.offset);
                if let Some((_, (before, _))) = live.range(..=at).next_back().filter(|(k, _)| k.0 == at.0) {
                    assert!(before.offset + before.size <= placed.offset, "{before:?} under {placed:?}");
                }
                if let Some((_, (after, _))) = live.range(at..).next().filter(|(k, _)| k.0 == at.0) {
                    assert!(placed.offset + placed.size <= after.offset, "{after:?} over {placed:?}");
                }
                needed += size;
                live.insert(at, (placed, ask));
            } else {
                let from = below(&mut state, live.len() as u64) as usize;
                let at = *live.keys().nth(from).expect("in range");
                let (placed, ask) = live.remove(&at).expect("live");
                needed -= ask.size;
                let gone = pool.give_back(&placed).expect("a live range");
                let others = live.keys().any(|k| k.0 == at.0);
                assert_eq!(gone.is_some(), !others, "a block goes back with its last image and not before");
                assert!(pool.give_back(&placed).is_err(), "a second free is refused");
            }
            if step % 500 == 0 {
                let s = pool.stats();
                assert_eq!(s.used, live.values().map(|(p, _)| p.size).sum::<u64>());
                assert_eq!(s.needed, needed);
                assert_eq!(s.slabs > 0, s.slab_images > 0);
            }
        }
        for (placed, _) in live.into_values() {
            pool.give_back(&placed).expect("a live range");
        }
        let s = pool.stats();
        assert_eq!((s.blocks, s.bytes, s.used, s.needed, s.slabs, s.slab_images), (0, 0, 0, 0, 0, 0));
        assert_eq!(s.made, s.freed);
    }
}

#[test]
fn a_slab_stays_until_its_last_image_and_a_wrong_free_changes_nothing() {
    let mut pool = Pool::default();
    let ask = request(12 << 10, 1024);
    let slots = SLAB / (12 << 10);
    let images: Vec<Placed> = (0..slots).map(|_| place_cpu(&mut pool, 0, &ask, &SLABS)).collect();
    assert_eq!((pool.stats().slabs, pool.stats().blocks), (1, 1), "all in one slab");
    let more = place_cpu(&mut pool, 0, &ask, &SLABS);
    assert_eq!(pool.stats().slabs, 2);

    let (first, before) = (images[0], pool.stats());
    for wrong in [
        Placed { offset: first.offset + 4096, ..first },
        Placed { size: first.size + 4096, ..first },
        Placed { offset: slots * first.size, ..first },
        Placed { offset: 0, size: SLAB, ..first },
        Placed { memory: vk::DeviceMemory::from_raw(99), ..first },
        Placed { key: Key { memory_type: 0, id: 99 }, ..first },
    ] {
        assert!(pool.give_back(&wrong).is_err(), "{wrong:?}");
        assert_eq!(pool.stats(), before);
    }

    // All but one leave: its slab, and the offsets around it, stay reserved.
    for image in &images[1..] {
        assert!(pool.give_back(image).expect("live").is_none());
    }
    assert_eq!(pool.stats().slabs, 2);
    let whole = place_cpu(&mut pool, 0, &request(SLAB, CLASS), &SLABS);
    assert!(whole.offset >= 2 * SLAB, "nothing else lands in a slab that holds an image: {whole:?}");
    pool.give_back(&first).expect("live");
    assert_eq!(pool.stats().slabs, 1);
    let whole = place_cpu(&mut pool, 0, &request(SLAB, CLASS), &SLABS);
    assert_eq!(whole.offset, 0, "an empty slab is room for anything");
    pool.give_back(&more).expect("live");
    assert_eq!(pool.stats().slabs, 0);
}
