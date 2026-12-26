use super::super::{Status, TEST_ORDERED, before, compare, forget, made, seen, status};
use super::*;

fn desc() -> ResourceDesc {
    // The CPU occlusion buffer's shape: R32_FLOAT, 128x72.
    ResourceDesc::sampled(41, 128, 72)
}

/// Two frames recorded within one frame count: the bind of the second sees nothing, the look
/// before the submission does.
#[test]
fn a_rewrite_after_the_frame_was_compared_is_seen_before_the_submission() {
    let _serial = crate::test_serial::lock();
    TEST_ORDERED.with(|t| t.set(Some(true)));
    let desc = desc();
    let size = crate::resource::texture_layout(&desc).expect("R32 layout").size as usize;
    let mut memory = vec![0u8; size];
    let addr = memory.as_mut_ptr() as u64;
    // SAFETY: `memory` lives to the end of the test and nothing else borrows it.
    let write = |v: u8| unsafe { std::ptr::write_volatile((addr as *mut u8).add(100), v) };
    made(addr, &desc, &before(addr, &desc), true);
    crate::frame::test_advance();
    let Status::Due(due) = status(addr, &desc) else { panic!("a new frame asks for a check") };
    compare(addr, &desc, due);
    assert!(!differs(addr, &desc), "nothing was written");
    write(1);
    assert_eq!(status(addr, &desc), Status::Same, "the bind's rule: compared this frame already");
    assert!(differs(addr, &desc));
    assert_eq!(status(addr, &desc), Status::Dirty, "a refused remake is left to the next bind");
    // The image is written again: the record is of the new bytes.
    made(addr, &desc, &before(addr, &desc), true);
    assert!(!differs(addr, &desc));
    forget(addr, seen(addr));
    assert!(!differs(addr, &desc), "no image, nothing to compare");
    TEST_ORDERED.with(|t| t.set(None));
}

#[test]
fn a_texture_is_hot_after_repeated_rewrites_of_one_description() {
    let mut h = Hot(Vec::new());
    let other = ResourceDesc::sampled(41, 64, 64);
    h.note(0x1000, &desc(), 1);
    h.note(0x1000, &desc(), 2);
    assert!(h.due(2).is_empty());
    h.note(0x1000, &desc(), 3);
    assert_eq!(h.due(3).len(), 1);
    assert_eq!(h.due(3 + KEEP).len(), 1, "a still camera does not end it");
    assert!(h.due(4 + KEEP).is_empty());
    h.note(0x1000, &other, 4);
    assert!(h.due(4).is_empty(), "another texture in the same memory starts over");
}

#[test]
fn streamed_textures_do_not_push_out_a_hot_one() {
    let mut h = Hot(Vec::new());
    for f in 1..=u64::from(HOT_AFTER) {
        h.note(0x1000, &desc(), f);
    }
    for i in 0..100u64 {
        h.note(0x10_0000 + i * 0x1_0000, &desc(), 10 + i);
    }
    assert_eq!(h.0.len(), MAX);
    let due = h.due(110);
    assert_eq!(due.iter().map(|d| d.0).collect::<Vec<_>>(), [0x1000]);
}
