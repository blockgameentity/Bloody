use super::*;
use crate::list::roots::tests::{RECORDING, WRITTEN};
use crate::list::roots::{clear_list, ensure_published, flush_if_dirty, reset_list, set_constants_for, set_root_signature};

/// Publishes `list` and answers the sampler heap words of the slice written, or `None` for no slice.
fn published(list: This, compute: bool) -> Option<Vec<u64>> {
    WRITTEN.with(|w| w.borrow_mut().clear());
    RECORDING.with(|r| r.set(true));
    let wrote = flush_if_dirty(list, compute).is_some();
    RECORDING.with(|r| r.set(false));
    let slices = WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()));
    assert_eq!(slices.len(), usize::from(wrote));
    slices.first().map(|(_, words, uncached)| {
        assert_eq!(words, uncached);
        words.iter().filter(|(s, _)| *s == SAMPLER_HEAP_SLOT).map(|(_, v)| *v).collect()
    })
}

const A: u64 = 0x7_0000_0000;
const B: u64 = 0x7_0001_0000;

#[test]
fn both_bind_points_read_the_lists_own_heap_and_a_switch_republishes() {
    let _serial = crate::test_serial::lock();
    let (x, y) = (0x5a3b_1000usize as This, 0x5a3b_2000usize as This);
    clear_list(x);
    clear_list(y);
    for compute in [false, true] {
        set_constants_for(x, compute, 0, 0, &[1]);
        set_constants_for(y, compute, 0, 0, &[1]);
        assert_eq!(published(x, compute), Some(vec![]), "no heap: the slot is left out");
    }
    set(x, A);
    set(y, B);
    for compute in [false, true] {
        assert_eq!(published(x, compute), Some(vec![A]));
        assert_eq!(published(y, compute), Some(vec![B]), "each list its own");
        assert_eq!(published(x, compute), None, "clean");
    }
    set(x, A);
    assert_eq!(published(x, false), None, "the same heap again changes nothing");
    set(x, B);
    // A pipeline bind between the switch and the draw must not take the new heap for published.
    ensure_published(x, true);
    if super::super::bind_lazy::enabled() {
        assert_eq!(published(x, true), Some(vec![B]));
    }
    assert_eq!(published(x, false), Some(vec![B]));
    set(x, 0);
    assert_eq!(published(x, false), Some(vec![]), "a call without a sampler heap unbinds it");
    clear_list(x);
    clear_list(y);
}

#[test]
fn the_heap_outlives_a_root_signature_and_not_a_reset() {
    let _serial = crate::test_serial::lock();
    let l = 0x5a3b_3000usize as This;
    clear_list(l);
    set(l, 0);
    assert!(with_list(l as usize, |t| !t.contains_key(&(l as usize))), "nothing to unbind makes no entry");
    set(l, A);
    set_root_signature(l, false, 0x51usize as This);
    set_constants_for(l, false, 0, 0, &[1]);
    assert_eq!(published(l, false), Some(vec![A]));
    set_root_signature(l, false, 0x52usize as This);
    set_constants_for(l, false, 0, 0, &[1]);
    assert_eq!(published(l, false), Some(vec![A]));
    reset_list(l);
    set_constants_for(l, false, 0, 0, &[1]);
    assert_eq!(published(l, false), Some(vec![]));
    // With the metadata shared (another thread's cache) Reset makes a new one.
    set(l, A);
    let held = with_list(l as usize, |t| std::sync::Arc::clone(&t[&(l as usize)].meta));
    reset_list(l);
    set_constants_for(l, false, 0, 0, &[1]);
    assert_eq!(published(l, false), Some(vec![]));
    drop(held);
    clear_list(l);
}

/// The heap words of the graphics and compute slices that belong to no list.
fn of_no_list() -> [Option<u64>; 2] {
    [0, 1].map(|w| {
        let (_, _, words) = crate::list::roots::last_words(w);
        words.iter().find(|(s, _)| *s == SAMPLER_HEAP_SLOT).map(|(_, v)| *v)
    })
}

/// Which of several recording threads set a heap last says nothing about the roots set last: such a slice names
/// no heap, and each list's own slice names its own.
#[test]
fn a_heap_set_on_another_thread_reaches_no_slice_but_its_lists() {
    let _serial = crate::test_serial::lock();
    let (x, y) = (0x5a3b_4000usize, 0x5a3b_4100usize);
    clear_list(x as This);
    clear_list(y as This);
    set(x as This, A);
    std::thread::spawn(move || set(y as This, B)).join().unwrap();
    assert_eq!(of_no_list(), [None, None]);
    for compute in [false, true] {
        assert_eq!(published(x as This, compute), Some(vec![A]));
        assert_eq!(published(y as This, compute), Some(vec![B]));
    }
    clear_list(x as This);
    clear_list(y as This);
}

/// A released heap's address is in no slice written after its list is gone, though its memory is still imported.
#[test]
fn a_released_heap_is_named_by_no_later_slice() {
    let _serial = crate::test_serial::lock();
    let l = 0x5a3b_6000usize as This;
    clear_list(l);
    let no_import = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let mem = vec![0u8; 0x3_0000];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    crate::resource::hold_import_at(base, 0x1_0000, 43, 0xd500_0000_0000, 0);
    crate::descriptor::with_placed_sampler_heap(base, 100, |heap| {
        set(l, named(&[heap]));
        assert_eq!(published(l, false), Some(vec![0xd500_0000_0000]));
    });
    clear_list(l);
    assert_eq!(of_no_list(), [None, None]);
    crate::resource::retire_imports(base, base + 0x1_0000);
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(no_import));
}

/// A heap in the title's own memory is published at its import's device address, looked up each time.
#[test]
fn a_placed_heap_is_published_through_its_import() {
    let _serial = crate::test_serial::lock();
    let l = 0x5a3b_5000usize as This;
    clear_list(l);
    let no_import = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let mem = vec![0u8; 0x3_0000];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    let start = base + 0x400;
    set(l, start | PLACED);
    let missing = NO_DEVICE.get();
    assert_eq!(published(l, false), Some(vec![]), "no import: 0, never the title's pointer");
    assert!(NO_DEVICE.get() > missing);
    for device in [0xd300_0000_0000u64, 0xd400_0000_0000] {
        crate::resource::hold_import_at(base, 0x1_0000, 42, device, 0);
        set(l, 0);
        set(l, start | PLACED);
        assert_eq!(published(l, false), Some(vec![device + 0x400]));
        assert_eq!(published(l, true), Some(vec![device + 0x400]));
        crate::resource::retire_imports(base, base + 0x1_0000);
    }
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(no_import));
    clear_list(l);
}

/// With nothing else set on the list, its slices follow the import: made late, moved, retired.
#[test]
fn a_placed_heap_that_moves_under_clean_roots_is_published_again() {
    let _serial = crate::test_serial::lock();
    let (l, other) = (0x5a3b_7000usize as This, 0x5a3b_7100usize as This);
    clear_list(l);
    clear_list(other);
    let no_import = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let mem = vec![0u8; 0x3_0000];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    let heap = (base + 0x400) | PLACED;
    set(l, heap);
    set(other, A);
    let expect = |want: Vec<u64>| {
        for compute in [false, true] {
            assert_eq!(published(l, compute), Some(want.clone()));
            let missing = NO_DEVICE.get();
            assert_eq!(published(l, compute), None, "clean");
            assert_eq!(NO_DEVICE.get(), missing, "a refused import is not asked for again by a clean draw");
        }
    };
    expect(vec![]);
    for (n, device) in [0xd600_0000_0000u64, 0xd700_0000_0000].into_iter().enumerate() {
        crate::resource::retire_imports(base, base + 0x1_0000);
        crate::resource::hold_import_at(base, 0x1_0000, 44 + n as u64, device, 0);
        // The same heap named again is no change of the list's, and must not hide the import's.
        set(l, heap);
        // Once from the thread's last list, once through the list's entry (another list published between).
        if n == 1 {
            published(other, false);
        }
        expect(vec![device + 0x400]);
    }
    crate::resource::retire_imports(base, base + 0x1_0000);
    expect(vec![]);
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(no_import));
    clear_list(l);
    clear_list(other);
}

#[test]
fn a_root_argument_in_the_slot_is_kept() {
    let mut words: SmallVec<[(u32, u64); 16]> = SmallVec::from_slice(&[(0, 1), (SAMPLER_HEAP_SLOT, 7)]);
    assert_eq!(add(&mut words, A), A, "the address is remembered, or every draw would publish again");
    assert_eq!(words.as_slice(), &[(0, 1), (SAMPLER_HEAP_SLOT, 7)]);
}

/// Every slot the host or the emitter gives a meaning of its own, against this one.
#[test]
fn the_slot_is_nobody_elses() {
    use victory_shader::emit::{RESOURCE_HEAP_SLOT, TABLE_INDEX_BASE};
    use victory_vulkan::pipeline::POINTER_CHECK_SLOT;
    assert!(!(TABLE_INDEX_BASE..=TABLE_INDEX_BASE + 20).contains(&SAMPLER_HEAP_SLOT));
    assert!(!(56..=63).contains(&SAMPLER_HEAP_SLOT), "mesh fallback, heap, probe, guard, stamp");
    assert!((56..=63).contains(&RESOURCE_HEAP_SLOT) && (56..=63).contains(&POINTER_CHECK_SLOT));
    assert_eq!(SAMPLER_HEAP_SLOT, victory_vulkan::capture::slots::SAMPLER_HEAP_SLOT);
}
