use super::*;
use crate::resource::ResourceDesc;
use crate::target::made::{memory_changed, retire, stale, uploaded_with_phys};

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
