//! A slot is never handed out twice, never freed for another image, and keeps what the driver asked for.

use ash::vk;
use ash::vk::Handle as _;

use super::slab::{
    EXTENDED_MAX, MEDIUM_MAX, SLAB, V3_EXTENDED_MAX, slab_span_for, slab_span_for_mode,
    slab_span_for_v3, slot_size, slot_size_for, slot_size_v3, slot_size_with,
};
use super::*;

const SLABS: Policy = Policy { slabs: true, ..Policy::DEFAULT };
const MEDIUM_SLABS: Policy = Policy { slabs: true, medium_slabs: true, ..Policy::DEFAULT };
const COMPACT_4K_SLABS: Policy = Policy {
    slabs: true,
    medium_slabs: true,
    compact_4k: true,
    order: policy::Order::Oldest,
    after: 512 << 20,
    ..Policy::DEFAULT
};
const MEM_SLIM_V3_SLABS: Policy = Policy {
    initial: 128 << 20,
    small: 32 << 20,
    after: 256 << 20,
    order: policy::Order::Fullest,
    slabs: true,
    medium_slabs: true,
    compact_4k: true,
    mem_slim_v3: true,
};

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
fn medium_slabs_cover_64k_to_512k_with_exact_alignment_and_zero_tail() {
    assert_eq!(slot_size_with(&request(88 << 10, 1024), false), None);
    assert_eq!(slot_size_with(&request(64 << 10, 1024), true), None, "exact 64 KiB lands in block");
    assert_eq!(slot_size_with(&request(128 << 10, 1024), true), None, "exact 128 KiB lands in block");
    assert_eq!(slot_size_with(&request(68 << 10, 1024), true), Some(72 << 10));
    assert_eq!(slot_size_with(&request(88 << 10, 1024), true), Some(88 << 10));
    assert_eq!(slot_size_with(&request(132 << 10, 1024), true), Some(136 << 10));
    assert_eq!(slot_size_with(&request(176 << 10, 1024), true), Some(176 << 10));
    assert_eq!(slot_size_with(&request(344 << 10, 1024), true), Some(352 << 10));
    assert_eq!(slot_size_with(&request(MEDIUM_MAX, 1024), true), None);
    assert_eq!(slot_size_with(&request(70 << 10, 16 << 10), true), Some(80 << 10));
    assert_eq!(slot_size_with(&request(70 << 10, CLASS), true), None);
    assert_eq!(slot_size_with(&Request { dedicated_allocation: true, ..request(88 << 10, 1024) }, true), None);
    assert_eq!(slot_size_with(&Request { kind: Kind::Linear, ..request(88 << 10, 1024) }, true), None);

    // Every 8 KiB step in [64 KiB, 256 KiB) and 16 KiB step in [256 KiB, 512 KiB) has 0 % tail waste.
    for slot in ((CLASS + (8 << 10))..(256 << 10)).step_by(8 << 10).filter(|s| s % CLASS != 0) {
        let span = slab_span_for(slot);
        assert_eq!(span % CLASS, 0, "64 KiB aligned block span for {slot}");
        assert_eq!(span % slot, 0, "zero tail waste for {slot} (span={span})");
    }
    for slot in ((256 << 10)..MEDIUM_MAX).step_by(16 << 10).filter(|s| s % CLASS != 0) {
        let span = slab_span_for(slot);
        assert_eq!(span % CLASS, 0, "64 KiB aligned block span for {slot}");
        assert_eq!(span % slot, 0, "zero tail waste for {slot} (span={span})");
    }

    assert!(Policy::DEFAULT.with_slabs(None).with_medium_slabs(None, None).medium_slabs);
    assert!(!Policy::DEFAULT.with_slabs(None).with_medium_slabs(None, Some("0")).medium_slabs);
    assert!(Policy::DEFAULT.with_slabs(None).with_medium_slabs(Some("1"), None).medium_slabs);
    assert!(Policy::DEFAULT.with_slabs(None).with_medium_slabs(None, Some("1")).medium_slabs);
    assert!(!Policy::DEFAULT.with_slabs(None).with_medium_slabs(Some("0"), Some("1")).medium_slabs);
    assert!(!Policy::DEFAULT.with_slabs(Some("0")).with_medium_slabs(Some("1"), Some("1")).medium_slabs);
}

#[test]
fn medium_slab_variable_span_never_aliases_and_frees_cleanly() {
    let mut pool = Pool::default();
    let ask88 = request(88 << 10, 1024);
    let span88 = slab_span_for(88 << 10);
    let count88 = span88 / (88 << 10);
    let images: Vec<Placed> = (0..count88).map(|_| place_cpu(&mut pool, 0, &ask88, &MEDIUM_SLABS)).collect();
    assert_eq!(pool.stats().slabs, 1);
    assert_eq!(pool.stats().slab_free, 0);
    let next = place_cpu(&mut pool, 0, &request(176 << 10, 1024), &MEDIUM_SLABS);
    assert!(next.offset >= span88, "second slab must not overlap first variable-span slab");
    let before = pool.stats();
    assert_eq!(before.slab_free + before.block_holes, before.bytes - before.used);
    assert!(pool.give_back(&Placed { offset: images[0].offset + 4096, ..images[0] }).is_err());
    for img in images {
        pool.give_back(&img).expect("live");
    }
    assert_eq!(pool.stats().slabs, 1);
    pool.give_back(&next).expect("live");
    let end = pool.stats();
    assert_eq!((end.blocks, end.slabs, end.used, end.slab_free, end.block_holes), (0, 0, 0, 0, 0));
}

#[test]
fn a_random_run_never_shares_a_byte_and_ends_with_nothing() {
    for (seed, policy) in [
        (1u64, SLABS),
        (77, SLABS),
        (99, MEDIUM_SLABS),
        (123, COMPACT_4K_SLABS),
        (456, MEM_SLIM_V3_SLABS),
        (3, Policy::DEFAULT),
    ] {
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
                assert!(placed.size >= size && placed.offset.is_multiple_of(ask.alignment), "{placed:?} for {ask:?}");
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
                assert_eq!(s.slab_free + s.block_holes, s.bytes - s.used);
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

#[test]
fn compact_4k_slabs_are_smaller_zero_tail_and_cover_extended_medium_range() {
    // Every small slot [4, 60] KiB is exact CLASS-aligned (0 tail waste) and strictly <= 1 MiB.
    for slot in (4096..CLASS).step_by(4096) {
        let span = slab_span_for_mode(slot, true);
        let old_span = slab_span_for_mode(slot, false);
        assert!(span <= old_span, "compact span {span} <= legacy {old_span} for {slot}");
        assert_eq!(span % CLASS, 0, "64 KiB aligned span for {slot}");
        assert_eq!(span % slot, 0, "zero tail waste for {slot} (span={span})");
        assert!(span / slot >= 4, "at least 4 slots per slab for {slot}");
    }
    // Extended [512, 1024) KiB images with 32 KiB steps get 2-slot zero-tail slabs.
    assert_eq!(slot_size_for(&request(660 << 10, 1024), true, false), None);
    assert_eq!(slot_size_for(&request(660 << 10, 1024), true, true), Some(672 << 10));
    assert_eq!(slot_size_for(&request(688 << 10, 1024), true, true), None, "rounds to 704 KiB (11 * 64 KiB), goes to block");
    assert_eq!(slot_size_for(&request(672 << 10, 1024), true, true), Some(672 << 10));
    assert_eq!(slot_size_for(&request(672 << 10, 1024), true, true).map(|s| slab_span_for_mode(s, true)), Some(1344 << 10));
    assert_eq!(slot_size_for(&request(EXTENDED_MAX, 1024), true, true), None);
    assert_eq!(slot_size_for(&request(640 << 10, 1024), true, true), None, "exact 64 KiB multiple goes to block");
    for slot in ((MEDIUM_MAX + (32 << 10))..EXTENDED_MAX).step_by(32 << 10).filter(|s| s % CLASS != 0) {
        let span = slab_span_for_mode(slot, true);
        assert_eq!(span % CLASS, 0, "64 KiB aligned extended span for {slot}");
        assert_eq!(span % slot, 0, "zero tail waste for extended {slot} (span={span})");
        assert_eq!(span / slot, 2, "extended slots use fast-draining 2-slot slabs for {slot}");
    }
    // Sparse 12 KiB slab pins 192 KiB instead of 1 MiB (832 KiB saved per sparse slab).
    let mut legacy = Pool::default();
    let mut compact = Pool::default();
    let ask12 = request(12 << 10, 1024);
    let _a = place_cpu(&mut legacy, 0, &ask12, &SLABS);
    let _b = place_cpu(&mut compact, 0, &ask12, &COMPACT_4K_SLABS);
    assert_eq!(legacy.slabs.tail_bytes(), 4096, "legacy 1 MiB slab wastes 4 KiB tail on 12 KiB slots");
    assert_eq!(compact.slabs.tail_bytes(), 0, "compact slab has zero tail waste");
    assert_eq!(legacy.stats().slab_free - compact.stats().slab_free, (1024 - 192) << 10);
    // Policy parsing: default OFF, accepts 1|on|true.
    let base = Policy::DEFAULT.with_slabs(None);
    assert!(!base.with_compact_4k(None).compact_4k);
    assert!(!base.with_compact_4k(Some("0")).compact_4k);
    for on in ["1", "on", "true", "TRUE"] {
        let p = base.with_compact_4k(Some(on));
        assert!(p.compact_4k && p.medium_slabs);
        assert_eq!(p.order, policy::Order::Oldest);
        assert_eq!(p.after, 512 << 20);
    }
    // Empty block trimming returns empty blocks cleanly.
    let mut trim_pool = Pool::default();
    trim_pool.insert(0, Block::new(vk::DeviceMemory::from_raw(7), BLOCK));
    assert_eq!(trim_pool.trim_empty().len(), 1);
    assert_eq!(trim_pool.stats().blocks, 0);
}

#[test]
fn mem_slim_v3_slabs_are_zero_tail_across_2k_to_2m_and_scale_by_gpu_tier() {
    // Every small slot [2, 62] KiB is exact CLASS-aligned (0 tail waste), <= 2 MiB, <= 256 slots.
    for slot in (2048..CLASS).step_by(2048) {
        let span = slab_span_for_v3(slot, true, true);
        assert_eq!(span % CLASS, 0, "64 KiB aligned span for {slot}");
        assert_eq!(span % slot, 0, "zero tail waste for small {slot} (span={span})");
        assert!((4..=256).contains(&(span / slot)), "slot count fits bitmap for {slot}: {}", span / slot);
    }
    // Every medium/extended slot [64, 2048) KiB has 0% tail waste and 2..=16 slots.
    for (lo, hi, step) in [
        (CLASS + (4 << 10), 256 << 10, 4 << 10),
        ((256 << 10) + (8 << 10), MEDIUM_MAX, 8 << 10),
        (MEDIUM_MAX + (16 << 10), EXTENDED_MAX, 16 << 10),
        (EXTENDED_MAX + (32 << 10), V3_EXTENDED_MAX, 32 << 10),
    ] {
        for slot in (lo..hi).step_by(step as usize).filter(|s| s % CLASS != 0) {
            let span = slab_span_for_v3(slot, true, true);
            assert_eq!(span % CLASS, 0, "64 KiB aligned span for {slot}");
            assert_eq!(span % slot, 0, "zero tail waste for {slot} (span={span})");
            assert!((2..=16).contains(&(span / slot)), "slot count 2..=16 for {slot}: {}", span / slot);
        }
    }
    // Fine rounding halves waste vs compact_4k across all tiers.
    assert_eq!(slot_size_v3(&request(10 << 10, 1024), true, true, true), Some(10 << 10));
    assert_eq!(slot_size_v3(&request(10 << 10, 4096), true, true, true), Some(12 << 10));
    assert_eq!(slot_size_v3(&request(66 << 10, 1024), true, true, true), Some(68 << 10));
    assert_eq!(slot_size_v3(&request(260 << 10, 1024), true, true, true), Some(264 << 10));
    assert_eq!(slot_size_v3(&request(520 << 10, 1024), true, true, true), Some(528 << 10));
    assert_eq!(slot_size_v3(&request(1040 << 10, 1024), true, true, true), Some(1056 << 10));
    assert_eq!(slot_size_v3(&request(V3_EXTENDED_MAX, 1024), true, true, true), None);

    // Budget profile auto-scaling: 6 GB GTX 1060 / 16 GB Steam Deck UMA / 24 GB RTX 4090 / OFF.
    assert_eq!(BudgetProfile::for_gpu(false, 6 << 30, false), BudgetProfile::LEGACY);
    let g6 = BudgetProfile::for_gpu(false, 6 << 30, true);
    assert_eq!((g6.class, g6.initial_block_bytes, g6.small_block_bytes, g6.staging_ring_mib, g6.staging_overflow_mib),
        (GpuClass::SmallDiscrete, 64 << 20, 16 << 20, 32, 128));
    let uma = BudgetProfile::for_gpu(true, 16 << 30, true);
    assert_eq!((uma.class, uma.initial_block_bytes, uma.small_block_bytes, uma.staging_ring_mib, uma.staging_overflow_mib),
        (GpuClass::Uma, 64 << 20, 32 << 20, 32, 128));
    let g24 = BudgetProfile::for_gpu(false, 24 << 30, true);
    assert_eq!((g24.class, g24.initial_block_bytes, g24.small_block_bytes, g24.staging_ring_mib, g24.staging_overflow_mib),
        (GpuClass::LargeDiscrete, 128 << 20, 32 << 20, 64, 256));

    // Switch parsing: default OFF, accepts 1|on|true ASCII case-insensitive.
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("nope")] {
        assert!(!parse_mem_slim_v3(off), "{off:?}");
    }
    for on in [Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
        assert!(parse_mem_slim_v3(on), "{on:?}");
    }

    // Explicit env overrides win over mem_slim_v3 defaults.
    let base = Policy::DEFAULT.with_slabs(None);
    let overridden = base.with_mem_slim_v3(true, g6, true, true, true);
    assert_eq!((overridden.small, overridden.after, overridden.order), (base.small, base.after, base.order));
    assert!(overridden.mem_slim_v3);
}

#[test]
fn trim_empty_reclaims_zombie_empty_slabs_and_blocks_with_exact_accounting() {
    let mut pool = Pool::default();
    let mem1 = vk::DeviceMemory::from_raw(11);
    let key1 = pool.insert(0, Block::new(mem1, 64 << 20));
    let span = slab_span_for_v3(12 << 10, true, true);

    // Place a live image in one slab.
    let live_img = pool.find(0, &request(12 << 10, 1024), &MEM_SLIM_V3_SLABS).expect("live");

    // Simulate a zombie empty (`live == 0`) slab holding a range inside the same block.
    let zombie_ask = Request {
        size: span,
        alignment: CLASS,
        granularity: 1024,
        kind: Kind::Optimal,
        prefers_dedicated: false,
        dedicated_allocation: false,
    };
    let zombie_offset = pool.blocks.get_mut(&key1).unwrap().place(&zombie_ask).expect("zombie");
    pool.slabs.open(
        Placed {
            key: key1,
            memory: mem1,
            offset: zombie_offset,
            size: span,
            need: span,
        },
        12 << 10,
    );
    assert_eq!(pool.stats().slabs, 2);

    // Also insert a second block pinned solely by a zombie empty slab.
    let mem2 = vk::DeviceMemory::from_raw(22);
    let key2 = pool.insert(0, Block::new(mem2, 32 << 20));
    let z2_off = pool.blocks.get_mut(&key2).unwrap().place(&zombie_ask).expect("z2");
    pool.slabs.open(
        Placed {
            key: key2,
            memory: mem2,
            offset: z2_off,
            size: span,
            need: span,
        },
        16 << 10,
    );
    assert_eq!(pool.stats().blocks, 2);
    assert_eq!(pool.stats().slabs, 3);

    // Trim must reclaim BOTH zombie slabs and block 2, while leaving block 1 and `live_img` intact.
    let freed_blocks = pool.trim_empty();
    assert_eq!(freed_blocks.len(), 1);
    assert_eq!(freed_blocks[0].memory, mem2);
    assert_eq!(freed_blocks[0].size, 32 << 20);
    assert_eq!(pool.slabs_trimmed, 2);
    assert_eq!(pool.slabs_trimmed_bytes, 2 * span);
    assert_eq!(pool.blocks_trimmed, 1);
    assert_eq!(pool.blocks_trimmed_bytes, 32 << 20);
    assert_eq!(pool.freed_bytes, 32 << 20);

    let mid = pool.stats();
    assert_eq!(mid.blocks, 1);
    assert_eq!(mid.slabs, 1);
    assert_eq!(mid.slab_images, 1);
    assert_eq!(mid.slab_free + mid.block_holes, mid.bytes - mid.used);

    // Releasing the last live image frees block 1 synchronously and updates `freed_bytes` exactly.
    let gone = pool.give_back(&live_img).expect("live");
    assert_eq!(gone.unwrap().size, 64 << 20);
    assert_eq!(pool.freed, 2);
    assert_eq!(pool.freed_bytes, 96 << 20);
    let end = pool.stats();
    assert_eq!((end.blocks, end.slabs, end.used, end.slab_free, end.block_holes), (0, 0, 0, 0, 0));
}
