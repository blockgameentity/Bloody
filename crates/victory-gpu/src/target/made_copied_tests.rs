use super::*;
use crate::resource::ResourceDesc;
use crate::target::copied::begin_with;
use crate::target::made::{memory_changed, retire, stale, uploaded_with_phys};
use crate::target::prep;

const LEN: u64 = 0x4000;

/// A texture made from its memory, and the title's write into it.
fn with_texture(key: usize, f: impl FnOnce(&dyn Fn(u8), &dyn Fn())) {
    let _serial = crate::test_serial::lock();
    let mut memory = vec![3u8; LEN as usize];
    let start = memory.as_mut_ptr() as u64;
    if content_hash::of(start, start + LEN).is_none() {
        return;
    }
    let make = || uploaded_with_phys(key, start, LEN, &ResourceDesc::sampled(77, 128, 128), None, false);
    make();
    let write = |to: u8| {
        // SAFETY: `memory` lives to the end of this function and nothing else borrows it.
        unsafe { std::ptr::write_volatile((start as *mut u8).add(0x2000), to) };
        memory_changed(start + 0x2000, start + 0x2100);
    };
    f(&write, &make);
    retire(key);
    drop(memory);
}

/// Past the dirty quiet time (`target::dirty`, 40 ms).
fn settled_stale(key: usize) -> bool {
    std::thread::sleep(std::time::Duration::from_millis(60));
    stale(key)
}

/// The black head: the mark is older than the copy and was judged after it.
#[test]
fn a_change_before_the_copy_does_not_undo_it() {
    let key = 0xC0DE_2001;
    with_texture(key, |write, make| {
        write(0);
        assert!(before(key), "no copy yet: made again first");
        retire(key);
        make();
        assert!(!before(key));
        assert!(!settled_stale(key), "nothing changed since");
    });
}

#[test]
fn a_change_between_two_copies_keeps_the_first() {
    let key = 0xC0DE_2002;
    with_texture(key, |write, _| {
        assert!(!before(key));
        write(0);
        assert!(!before(key), "the image holds a copy: not made again");
        assert!(!settled_stale(key));
        // The same bytes written again say nothing new either.
        write(0);
        assert!(!settled_stale(key));
    });
}

#[test]
fn a_change_after_the_copy_still_makes_the_texture_again() {
    let key = 0xC0DE_2003;
    with_texture(key, |write, make| {
        assert!(!before(key));
        assert!(is_copied(key));
        write(9);
        assert!(settled_stale(key));
        make();
        assert!(!is_copied(key), "a new fill holds no copy");
    });
}

#[test]
fn a_mark_over_the_same_bytes_costs_no_remake() {
    let key = 0xC0DE_2004;
    with_texture(key, |write, _| {
        write(3);
        assert!(!before(key));
        assert!(!settled_stale(key));
    });
    assert!(!before(0xC0DE_2005), "no record, no memory behind it");
}

/// The defect itself: without [`before`] the older mark makes the texture again after the copy, and that is counted.
#[test]
fn the_old_order_loses_the_copy_and_says_so() {
    let key = 0xC0DE_2006;
    with_texture(key, |write, _| {
        write(0);
        note_only(key);
        let lost = REMADE_AFTER.load(Relaxed);
        assert!(settled_stale(key));
        assert_eq!(REMADE_AFTER.load(Relaxed), lost + 1);
    });
}

/// The image is made again once, before the copy, with the texture held; it counts as copied after that.
#[test]
fn a_rebuild_comes_before_the_copy_and_only_once() {
    let key = 0xC0DE_2007;
    with_texture(key, |write, make| {
        write(0);
        let mut made = 0;
        let held = begin_with(key, || {
            assert!(super::super::span_of_made(key).is_none(), "the old image is gone first");
            assert!(std::thread::scope(|s| s.spawn(|| !prep::quiet(key)).join().unwrap()), "held for the remake");
            make();
            made += 1;
        });
        assert_eq!(made, 1);
        assert!(is_copied(key));
        drop(held);
        assert!(!settled_stale(key));
    });
}

/// Level 0 is copied after a rebuild, the memory changes, level 1 is copied: level 0 stays.
#[test]
fn a_rebuilt_texture_keeps_its_first_copy_at_the_second() {
    let key = 0xC0DE_2008;
    with_texture(key, |write, make| {
        write(0);
        drop(begin_with(key, make));
        write(7);
        drop(begin_with(key, || panic!("level 0 is lost")));
        assert!(!settled_stale(key));
    });
}

#[test]
fn a_write_during_the_rebuild_does_not_undo_the_copy() {
    let key = 0xC0DE_2009;
    with_texture(key, |write, make| {
        write(0);
        drop(begin_with(key, || {
            make();
            write(5);
        }));
        assert!(!settled_stale(key));
        write(6);
        assert!(settled_stale(key), "one after the copy still counts");
    });
}

#[test]
fn a_copy_waits_for_an_upload_of_another_thread() {
    use std::sync::atomic::AtomicBool;
    let key = 0xC0DE_200A;
    with_texture(key, |_, _| {
        let uploaded = AtomicBool::new(false);
        let (started, wait) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let uploaded = &uploaded;
            s.spawn(move || {
                let claim = prep::claim(key);
                assert!(matches!(claim, prep::Claim::Mine(_)));
                started.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(20));
                uploaded.store(true, Relaxed);
                drop(claim);
            });
            wait.recv().unwrap();
            let held = begin_with(key, || panic!("nothing changed"));
            assert!(uploaded.load(Relaxed), "the copy came before the upload ended");
            assert!(s.spawn(|| !prep::quiet(key)).join().unwrap(), "held until the copy is recorded");
            drop(held);
            assert!(prep::quiet(key));
        });
    });
}

/// Also between the pick of a victim and its end: both evictions ask `still_evictable` last.
#[test]
fn a_copied_texture_is_not_evicted() {
    use crate::target::{UPLOADED, readonly_cap::still_evictable};
    let key = 0xC0DE_200B;
    with_texture(key, |_, _| {
        UPLOADED.insert(key);
        assert!(!must_stay(key) && still_evictable(key));
        drop(begin_with(key, || panic!("nothing changed")));
        assert!(must_stay(key) && !still_evictable(key));
        UPLOADED.remove(key);
    });
}
