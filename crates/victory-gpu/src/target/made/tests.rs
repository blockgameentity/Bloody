use super::*;

/// An image a storage bind made GPU-written is not stale because title
/// memory changed (its content is the GPU's); a plain one still is.
#[test]
fn a_gpu_written_image_is_not_stale_because_memory_changed() {
    let _serial = crate::test_serial::lock();
    use crate::hazard::{Side, note_bind, stale as hazard_stale};
    let desc = ResourceDesc::sampled(41, 64, 64);
    let (written, plain) = (0x7101usize, 0x7102usize);
    uploaded(written, 0x70_0000, 0x4000, &desc);
    uploaded(plain, 0x71_0000, 0x4000, &desc);
    note_bind(Side::Storage, written, 0x70_0000, &desc, "test");
    note_bind(Side::Sampled, written, 0x70_0000, &desc, "test");
    assert_eq!(memory_changed(0x70_0000, 0x70_0100), 1);
    assert_eq!(memory_changed(0x71_0000, 0x71_0100), 1);
    // Past the dirty quiet time (`target::dirty`, 40 ms): a mark is taken only once writes stop.
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(!hazard_stale(written), "the GPU wrote it: keep the image");
    assert!(hazard_stale(plain), "a CPU-made image is remade");
    crate::hazard::forget(written);
}

/// A change to memory an image was made from marks it once; a change
/// beside it does not; a retired key is forgotten.
#[test]
fn a_change_marks_the_images_made_from_it_once() {
    let _serial = crate::test_serial::lock();
    let plain = ResourceDesc::sampled(41, 64, 64);
    uploaded(7, 0x1000, 0x1000, &plain);
    uploaded(8, 0x4000, 0x1000, &plain);
    assert_eq!(memory_changed(0x2000, 0x3000), 0, "beside both");
    assert!(!stale(7));
    assert_eq!(memory_changed(0x1800, 0x1900), 1);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(stale(7), "marked");
    assert!(!stale(7), "taken once");
    assert!(!stale(8));
    retire(8);
    assert_eq!(
        memory_changed(0x4000, 0x5000),
        0,
        "retired: no longer made from it"
    );
}

/// A write that leaves the bytes as they were costs no remake; one that changes them does; a write
/// landing after the check keeps its mark.
#[test]
fn a_rewrite_of_the_same_bytes_keeps_the_image() {
    let _serial = crate::test_serial::lock();
    let mut buf = vec![3u8; 0x4000];
    let start = buf.as_ptr() as u64;
    let end = start + 0x4000;
    let Some(hash) = crate::target::content_hash::of(start, end) else { return };
    let desc = ResourceDesc::sampled(41, 64, 64);
    let key = 0xC0DE_0001usize;
    uploaded(key, start, 0x4000, &desc);
    insert_made(key, start, end, None, true, false, Some(hash));
    assert_eq!(memory_changed(start, start + 0x100), 1);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(!stale(key), "same bytes: the image stays");
    assert!(!crate::target::dirty::is_dirty(key), "and the mark is gone");
    buf[0x2000] = 9;
    assert_eq!(memory_changed(start, start + 0x3000), 1);
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(stale(key), "different bytes: made again");
    retire(key);
}

#[test]
fn the_abandoned_sweep_drops_unchanged_marks_and_retires_changed_ones() {
    let _serial = crate::test_serial::lock();
    let mut buf = vec![5u8; 0x2000];
    let start = buf.as_ptr() as u64;
    let end = start + 0x2000;
    let Some(hash) = crate::target::content_hash::of(start, end) else { return };
    let (same, diff) = (0xC0DE_0002usize, 0xC0DE_0003usize);
    insert_made(same, start, end, None, true, false, Some(hash));
    insert_made(diff, start, end, None, true, false, Some(hash ^ 1));
    crate::target::dirty::mark_at([same, diff], 1, 1);
    let marks = abandoned_dirty(1);
    // A sweep spends a bounded time and leaves the rest of the marks for the next one, so on a loaded
    // machine one call may decide only one of the two: sweep until both are decided.
    let mut kept = Vec::new();
    while crate::target::dirty::is_dirty(same) || !kept.contains(&diff) {
        let left = marks.iter().filter(|m| !kept.contains(&m.0) && crate::target::dirty::is_dirty(m.0)).copied().collect::<Vec<_>>();
        assert!(!left.is_empty(), "a mark was dropped that should have been retired: {kept:?}");
        kept.extend(sweep_abandoned(left, 2));
    }
    assert!(kept.contains(&diff) && !kept.contains(&same));
    assert!(!crate::target::dirty::is_dirty(same));
    // A write between the read of the marks and the drop keeps the mark.
    crate::target::dirty::mark_at([diff], 3, 3);
    let (k, _, seq) = marks.into_iter().find(|m| m.0 == diff).unwrap();
    assert!(!crate::target::dirty::forget_if_quiet(k, seq));
    assert!(crate::target::dirty::is_dirty(diff));
    buf[0] = 0;
    retire(same);
    retire(diff);
    crate::target::dirty::forget(diff);
}

#[test]
fn writable_phys_targets_ignore_writes_and_retire_on_remap() {
    let _serial = crate::test_serial::lock();
    let pk = PhysKey {
        backing: crate::phys::PhysBacking::Contiguous {
            backing: 9,
            offset: 0x20000,
        },
        desc: super::phys_cache::PhysDescKey::from_desc(&ResourceDesc::sampled(28, 128, 128).with_mips_and_flags(1, 1)),
    };
    track_writable_phys(99, 0x9000_0000, 0x1_0000, pk);
    // Content write does not mark writable target dirty for CPU re-upload.
    assert_eq!(memory_changed_kind(0x9000_0000, 0x9000_1000, true), 0);
    assert!(!stale(99));
    // Remap detaches/retires the writable entry cleanly without marking dirty.
    assert_eq!(memory_changed_kind(0x9000_0000, 0x9000_1000, false), 0);
    assert!(span_of_made(99).is_none());
}

#[test]
fn overlapping_deduplicates_multi_bucket_textures() {
    let _serial = crate::test_serial::lock();
    let key = 0xBEEF_0042usize;
    // Spans 3 consecutive 4 MiB buckets (0x0040_0000..0x00C0_0000).
    insert_made(key, 0x0030_0000, 0x00D0_0000, None, true, false, None);
    // Re-inserting the exact same span must not duplicate bucket entries.
    insert_made(key, 0x0030_0000, 0x00D0_0000, None, true, false, Some(7));
    let hits = overlapping_made(0x0020_0000, 0x00E0_0000);
    assert_eq!(hits.iter().filter(|h| h.0 == key).count(), 1);
    assert_eq!(hash_of_made(key), Some((0x0030_0000, 0x00D0_0000, Some(7))));
    // Moving the span removes the old bucket entries cleanly.
    insert_made(key, 0x0130_0000, 0x0140_0000, None, true, false, Some(8));
    assert!(overlapping_made(0x0020_0000, 0x00E0_0000).iter().all(|h| h.0 != key));
    assert_eq!(overlapping_made(0x0130_0000, 0x0140_0000).iter().filter(|h| h.0 == key).count(), 1);
    retire(key);
    assert!(overlapping_made(0x0130_0000, 0x0140_0000).iter().all(|h| h.0 != key));
}
