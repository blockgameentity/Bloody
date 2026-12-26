//! Unit tests of the Set 1 slot books.

use super::*;

#[test]
fn placed_cache_rejects_another_live_alias_and_recycled_slots() {
    let _serial = crate::test_serial::lock();
    let slot = PLACED_BASE + 12;
    let binding = PlacedBinding { slot, owner: 111, view: 222 };
    record_slot_view(slot, 222);
    assert!(binding.current(111));
    assert!(!binding.current(333));
    record_slot_view(slot, 444);
    assert!(!binding.current(111));
    clear_sampled_slot_if(slot, 444);
    assert!(!binding.current(111));
}

#[test]
fn clear_sampled_slot_if_only_clears_matching_view_raw() {
    let _serial = crate::test_serial::lock();
    let slot = PLACED_BASE + 7;
    record_slot_view(slot, 0x1111_2222);
    clear_sampled_slot_if(slot, 0x9999_0000);
    assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0x1111_2222);
    clear_sampled_slot_if(slot, 0x1111_2222);
    assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0);
}

#[test]
fn placed_slots_hold_multiple_first_views_and_forget_clears_them() {
    let _serial = crate::test_serial::lock();
    let addr = 0x4000_0000u64;
    let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
    {
        let mut guard = placed_slots(addr).write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(addr).or_default();
        entries.push((0, Plane::Default, 0, PlacedBinding { slot: PLACED_BASE + 1, owner: addr as usize, view: 0 }, desc));
        entries.push((2, Plane::Default, 0, PlacedBinding { slot: PLACED_BASE + 2, owner: addr as usize, view: 0 }, desc));
    }
    let guard = placed_slots(addr).read();
    let entries = guard.as_ref().unwrap().get(&addr).unwrap();
    assert_eq!(entries.len(), 2);
    drop(guard);

    forget_texture_slots(addr as usize);
    assert!(placed_slots(addr).read().as_ref().is_none_or(|m| !m.contains_key(&addr)));
}

#[test]
fn sampled_slots_separate_planes_and_view_formats_for_same_resource() {
    let _serial = crate::test_serial::lock();
    let res = 0x5555_0000usize;
    {
        let mut guard = SLOTS.write();
        let entries = guard.get_or_insert_with(FxHashMap::default).entry(res).or_default();
        entries.push((Plane::Depth, 0, 11, None));
        entries.push((Plane::Stencil, 0, 12, None));
        entries.push((Plane::Default, 42, 13, None));
        entries.push((Plane::Default, 41, 14, None));
    }
    {
        let guard = SLOTS.read();
        let entries = guard.as_ref().unwrap().get(&res).unwrap();
        assert_eq!(entries.iter().find(|e| e.0 == Plane::Depth).map(|e| e.2), Some(11));
        assert_eq!(entries.iter().find(|e| e.0 == Plane::Stencil).map(|e| e.2), Some(12));
        assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 42).map(|e| e.2), Some(13));
        assert_eq!(entries.iter().find(|e| e.0 == Plane::Default && e.1 == 41).map(|e| e.2), Some(14));
    }
    forget_texture_slots(res);
    assert!(SLOTS.read().as_ref().is_none_or(|m| !m.contains_key(&res)));
}

#[test]
fn placed_cache_concurrent_hits_and_sharded_counters_agree() {
    let _serial = crate::test_serial::lock();
    let addr = 0x6000_0000u64;
    let slot = PLACED_BASE + 33;
    let desc = crate::resource::ResourceDesc::sampled(71, 128, 128);
    record_slot_view(slot, 0xABCD_EF01);
    test_seed_placed_slot(addr, &desc, 0, 0, slot);
    let hits_before = HITS.get();
    let absent_before = MISS_ABSENT.get();
    let threads: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(move || {
                for _ in 0..64 {
                    assert_eq!(placed_texture_cached(addr, &desc, 0, Plane::Default, 0, ViewShape::PLAIN), Some(slot));
                }
                assert_eq!(placed_texture_cached(addr + 0x10000, &desc, 0, Plane::Default, 0, ViewShape::PLAIN), None);
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(HITS.get() - hits_before, 4 * 64);
    assert_eq!(MISS_ABSENT.get() - absent_before, 4);
    forget_texture_slots(addr as usize);
    clear_sampled_slot_if(slot, 0xABCD_EF01);
}

/// A lookup whose texture is due hashes it with neither the slot shard nor the record book locked,
/// and a second lookup in that time is not handed the image of the old bytes (the old order's answer).
#[test]
fn a_lookup_during_the_comparison_is_not_given_the_old_texels() {
    use super::super::placed_volatile::{self as volatile, TEST_HASHED, TEST_ORDERED};
    use std::{cell::Cell, rc::Rc};

    let _serial = crate::test_serial::lock();
    let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
    for (ordered, slot) in [(false, PLACED_BASE + 21), (true, PLACED_BASE + 22)] {
        TEST_ORDERED.with(|t| t.set(Some(ordered)));
        let mut memory = vec![0u8; size];
        let addr = memory.as_mut_ptr() as u64;
        let look = move || placed_texture_cached(addr, &desc, 0, Plane::Default, 71, ViewShape::PLAIN);
        record_slot_view(slot, 0x7000 + u64::from(slot));
        test_seed_placed_slot(addr, &desc, 0, 71, slot);
        volatile::made(addr, &desc, &volatile::before(addr, &desc), true);

        // Nothing rewritten: compared once in the new frame, and still the image's slot.
        crate::frame::test_advance();
        assert_eq!(look(), Some(slot));
        assert_eq!(volatile::status(addr, &desc), Status::Same);

        // SAFETY: `memory` lives to the end of this pass and nothing else borrows it.
        unsafe { std::ptr::write_volatile((addr as *mut u8).add(100), 1) };
        crate::frame::test_advance();
        let second = Rc::new(Cell::new(None));
        let told = Rc::clone(&second);
        TEST_HASHED.with(|t| {
            *t.borrow_mut() = Some(Box::new(move || {
                assert!(placed_slots(addr).try_write().is_some(), "the shard is locked while hashing");
                told.set(Some(look()));
            }));
        });
        assert_eq!(look(), None, "the rewritten texture has to be made again");
        assert_eq!(second.get(), Some(if ordered { None } else { Some(slot) }));

        crate::target::take_remake_pending(addr as usize);
        volatile::forget(addr, volatile::seen(addr));
        forget_texture_slots(addr as usize);
        clear_sampled_slot_if(slot, 0x7000 + u64::from(slot));
        drop(memory);
    }
    TEST_ORDERED.with(|t| t.set(None));
}
