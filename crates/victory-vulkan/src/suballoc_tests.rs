//! The placement rules of [`super::suballoc`], with no device in sight.
//!
//! These are the properties the memory layer would rest on if it served a
//! suballocation from a reservation it already holds: an offset that
//! satisfies the alignment, no two live ranges sharing a byte, a free that
//! joins its neighbours, and a second free of one range refused.

use super::suballoc::Suballoc;

#[test]
fn a_zero_size_request_is_one_byte_and_never_aliases() {
    let mut sub = Suballoc::new(16);
    let first = sub
        .allocate(0, 0)
        .expect("a heap with room serves anything");
    let second = sub.allocate(0, 0).expect("and the next");
    assert_ne!(first, second, "a zero-byte range is not another range");
    assert_eq!(sub.used(), 2, "each took a byte");
    assert_eq!(sub.live_spans()[0].size, 1);
}

#[test]
fn an_allocation_of_the_whole_reservation_fits_exactly_once() {
    let mut sub = Suballoc::new(4096);
    assert_eq!(sub.allocate(4096, 0), Some(0), "the whole thing, at zero");
    assert_eq!(sub.free_bytes(), 0);
    assert_eq!(sub.allocate(1, 0), None, "nothing is left");
}

#[test]
fn a_request_larger_than_the_reservation_is_refused() {
    let mut sub = Suballoc::new(1024);
    assert_eq!(sub.allocate(1025, 0), None);
    assert_eq!(sub.allocate(u64::MAX / 2, 1), None, "no wrapping placement");
    assert_eq!(sub.free_bytes(), 1024, "a refusal costs nothing");
    assert_eq!(sub.allocate(1024, 0), Some(0), "and the heap is untouched");
}

#[test]
fn a_range_that_only_fits_after_a_smaller_one_is_freed() {
    let mut sub = Suballoc::new(1024);
    let a = sub.allocate(256, 1).expect("a");
    let b = sub.allocate(512, 1).expect("b");
    let c = sub.allocate(256, 1).expect("c");
    assert_eq!((a, b, c), (0, 256, 768));
    assert_eq!(sub.allocate(512, 1), None, "full, and fragmented");
    assert!(sub.free(b, 512), "free the middle");
    assert_eq!(sub.allocate(512, 1), Some(256), "the hole is first-fit");
}

#[test]
fn alignment_zero_and_one_mean_no_requirement() {
    let mut sub = Suballoc::new(64);
    let a = sub.allocate(8, 0).expect("zero alignment is one byte");
    let b = sub.allocate(8, 1).expect("one alignment is one byte");
    let c = sub.allocate(8, 0).expect("and the next");
    assert_eq!((a, b, c), (0, 8, 16));
}

#[test]
fn an_alignment_larger_than_the_request_is_satisfied_without_overlap() {
    let capacity = 64 * 4096;
    let mut sub = Suballoc::new(capacity);
    let mut last_end = 0;
    for _ in 0..64 {
        let offset = sub
            .allocate(4, 4096)
            .expect("64 aligned slots hold 64 words");
        assert_eq!(offset % 4096, 0, "the offset satisfies the alignment");
        assert!(offset >= last_end, "no range overlaps the one before it");
        last_end = offset + 4;
    }
    assert_eq!(sub.allocate(4, 4096), None, "64 words used every slot");
    assert_eq!(sub.used(), 64 * 4);
}

#[test]
fn a_free_coalesces_with_both_neighbours() {
    let mut sub = Suballoc::new(1024);
    let a = sub.allocate(100, 1).expect("a");
    let b = sub.allocate(100, 1).expect("b");
    let c = sub.allocate(100, 1).expect("c");
    assert!(sub.free(a, 100));
    assert!(sub.free(c, 100));
    assert_eq!(sub.free_spans().len(), 2, "the tail joined the third range");
    assert!(sub.free(b, 100));
    let spans = sub.free_spans();
    assert_eq!(spans.len(), 1, "both neighbours joined the middle");
    assert_eq!(spans[0].offset, 0);
    assert_eq!(spans[0].size, 1024);
    assert_eq!(sub.allocate(1024, 1), Some(0), "the whole heap is one hole");
}

#[test]
fn fragmentation_refuses_one_big_request() {
    let mut sub = Suballoc::new(1024);
    let mut blocks = Vec::new();
    for _ in 0..8 {
        blocks.push(sub.allocate(128, 1).expect("128 of 1024"));
    }
    assert_eq!(sub.allocate(1, 1), None, "full");
    for (i, offset) in blocks.iter().enumerate() {
        if i % 2 == 0 {
            assert!(sub.free(*offset, 128));
        }
    }
    assert_eq!(sub.free_bytes(), 4 * 128, "half of it is free");
    assert_eq!(sub.largest_free(), 128, "but in 128-byte pieces");
    assert_eq!(sub.allocate(256, 1), None, "a big request is refused");
    assert_eq!(sub.allocate(128, 1), Some(0), "a small one still fits");
}

#[test]
fn a_double_free_is_refused() {
    let mut sub = Suballoc::new(256);
    let offset = sub.allocate(64, 1).expect("64 bytes");
    assert!(sub.free(offset, 64), "the first free is the live range");
    assert!(!sub.free(offset, 64), "the second is not");
    assert_eq!(sub.free_bytes(), 256, "the refusal changed nothing");
    assert_eq!(sub.live_spans().len(), 0);

    // A range that was never handed out, and a part of one that was.
    let other = sub.allocate(64, 1).expect("64 bytes again");
    assert!(!sub.free(other, 65), "a size never allocated is not a free");
    assert!(!sub.free(other + 1, 64), "nor is a shifted range");
    assert!(!sub.free(4096, 16), "nor is one past the end");
    assert_eq!(sub.used(), 64, "the live range survived every refusal");
    assert!(sub.free(other, 64));
}

#[test]
fn a_floor_skips_the_holes_below_it_and_nothing_above() {
    let mut sub = Suballoc::new(1024);
    let a = sub.allocate(256, 1).expect("a");
    let b = sub.allocate(256, 1).expect("b");
    assert_eq!((a, b), (0, 256));
    assert!(sub.free(a, 256), "the low hole is back");
    assert!(sub.free(b, 256), "and so is the middle");
    assert_eq!(sub.free_spans().len(), 1, "they joined");
    // The joined hole runs 0..512: a floor past its start still serves the
    // part of it above the floor.
    assert_eq!(sub.allocate_from(0, 256, 1), Some(0), "below the floor");
    assert!(sub.free(0, 256));
    assert_eq!(sub.allocate_from(256, 256, 1), Some(256), "at it");
    assert_eq!(sub.allocate_from(4096, 16, 1), None, "past the reservation");
}
