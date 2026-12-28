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
fn cleared_then_recycled_placed_slot_invalidates_table_cache() {
    let _serial = crate::test_serial::lock();
    super::super::placed_slot_pool::TEST_ON.with(|c| c.set(Some(true)));
    let slot = PLACED_BASE + 8;
    record_slot_view(slot, 0xAAAA_1111);
    clear_sampled_slot_if(slot, 0xAAAA_1111);
    assert_eq!(slot_views()[slot as usize].load(Ordering::Acquire), 0);
    // Use a tiny global pool where `slot` is already recycled into `free`.
    let mut small = super::super::placed_slot_pool::Pool::new(slot, slot + 1);
    let h = small.acquire(0, 0).unwrap();
    assert!(small.release_ready(h.slot, Some(h.generation)));
    let mg_before = crate::list::table_cache::meaning_generation();
    let table_addr = 0x5000_0000u64;
    let recycled = super::super::placed_slot_pool::test_with_pool(small, || {
        super::super::placed_slot_pool::reserve()
    });
    assert_eq!(recycled, Some(slot));
    // Even though SLOT_VIEWS[slot] was 0 before `record_slot_view`, table_cache
    // was invalidated when `reserve()` handed out the recycled slot.
    record_slot_view(slot, 0xBBBB_2222);
    assert!(!crate::list::table_cache::meaning_untouched(table_addr, 256, mg_before));
    clear_sampled_slot_if(slot, 0xBBBB_2222);
    super::super::placed_slot_pool::TEST_ON.with(|c| c.set(None));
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

/// Flips one byte of title memory the way the CPU does: no call says so.
fn rewrite(addr: u64) {
    // SAFETY: the callers pass live buffers of more than 100 bytes that nothing else borrows.
    unsafe { std::ptr::write_volatile((addr as *mut u8).add(100), std::ptr::read_volatile((addr as *const u8).add(100)) ^ 1) };
}

/// A bind handed an image another address filled before the rewrite shows the new bytes at once: no
/// lookup in between refuses it. Run without the switch, and with `=0`.
#[test]
fn a_bind_handed_an_image_of_old_bytes_makes_its_own_at_once() {
    use super::super::placed_volatile::{self as volatile, TEST_ORDERED};
    use crate::target::shared_bytes::fake;
    use std::rc::Rc;

    let _serial = crate::test_serial::lock();
    let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
    for rules in [Some(false), None] {
        TEST_ORDERED.with(|t| t.set(rules));
        let mut memory = vec![0u8; size];
        let addr = memory.as_mut_ptr() as u64;
        let mut uploads = 0;
        let mut bind = || {
            let mut before = volatile::before(addr, &desc);
            view_of_memory_now(addr, &desc, &mut before, |uploaded| {
                let image = fake::cached().unwrap_or_else(|| {
                    uploads += 1;
                    *uploaded = true;
                    fake::Image::default()
                });
                fake::cache(Some(&image));
                fake::hold(addr as usize, &image);
                Some(image)
            })
            .expect("a view")
        };
        let first = bind();
        // This address lets go of it; the cache still hands it out.
        volatile::forget(addr, volatile::seen(addr));
        fake::release(addr as usize);
        assert!(Rc::ptr_eq(&bind(), &first), "the memory is as it was: shared");
        volatile::forget(addr, volatile::seen(addr));
        fake::release(addr as usize);
        rewrite(addr);
        let second = bind();
        assert_eq!(!Rc::ptr_eq(&second, &first), rules.is_none());
        assert_eq!(uploads, if rules.is_none() { 2 } else { 1 });
        assert_eq!(volatile::status(addr, &desc), Status::Same, "the next lookup does not refuse it");

        volatile::forget(addr, volatile::seen(addr));
        fake::release(addr as usize);
        fake::cache(None);
        drop(memory);
    }
    TEST_ORDERED.with(|t| t.set(None));
}

/// Both ways a rewritten image is given up take it out of the physical cache first, else the make
/// that follows is handed it again. While a worker writes it again, a lookup asks for no second remake.
#[test]
fn a_rewritten_image_leaves_the_cache_and_is_asked_for_once() {
    use super::super::placed_volatile as volatile;
    use crate::target::shared_bytes::fake;

    let _serial = crate::test_serial::lock();
    let desc = crate::resource::ResourceDesc::sampled(71, 256, 256);
    let other = crate::resource::ResourceDesc::sampled(71, 128, 128);
    let size = crate::resource::texture_layout(&desc).expect("BC1 layout").size as usize;
    let slot = PLACED_BASE + 41;
    for by_lookup in [false, true] {
        let mut memory = vec![0u8; size];
        let addr = memory.as_mut_ptr() as u64;
        let key = addr as usize;
        let look = |desc: &crate::resource::ResourceDesc| placed_texture_cached(addr, desc, 0, Plane::Default, 71, ViewShape::PLAIN);
        let image = fake::Image::default();
        fake::hold(key, &image);
        fake::cache(Some(&image));
        record_slot_view(slot, 0x7100);
        test_seed_placed_slot(addr, &desc, 0, 71, slot);
        volatile::made(addr, &desc, &volatile::before(addr, &desc), true);
        assert_ne!(image.get(), 0, "the image carries its hash");

        rewrite(addr);
        crate::frame::test_advance();
        assert_eq!(look(&desc), None);
        assert_eq!(volatile::status(addr, &desc), Status::Dirty);
        if crate::target::remake_in_place_enabled() {
            let running = crate::target::take_remake_pending(key).expect("asked for");
            assert_eq!(look(&desc), None);
            assert!(!crate::target::is_remake_pending(key), "one upload, not two");
            drop(running);
            assert!(fake::cached().is_some());
        }
        if by_lookup {
            assert_eq!(look(&other), None, "another description: retired by the lookup");
        } else {
            give_up_image(addr, volatile::seen(addr));
        }
        assert!(fake::cached().is_none());
        assert_eq!(volatile::seen(addr), None);

        crate::target::take_remake_pending(key);
        fake::release(key);
        fake::cache(None);
        forget_texture_slots(key);
        clear_sampled_slot_if(slot, 0x7100);
        drop(memory);
    }
}
