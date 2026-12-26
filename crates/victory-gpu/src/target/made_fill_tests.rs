use super::*;
use crate::pipeline::placed_volatile::TEST_ORDERED;
use crate::target::made::{hash_of_made, memory_changed, retire, stale};

const LEN: u64 = 0x4000;

/// Title memory with a texture over it, made again for each order (`None` = no override).
fn with_orders(key: usize, mut f: impl FnMut(bool, &mut dyn FnMut(), u64, &ResourceDesc)) {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(41, 64, 64);
    for rules in [Some(false), None] {
        TEST_ORDERED.with(|t| t.set(rules));
        let mut memory = vec![3u8; LEN as usize];
        let start = memory.as_mut_ptr() as u64;
        if content_hash::of(start, start + LEN).is_some() {
            // The title writes other bytes and says so.
            let mut write = || {
                // SAFETY: `memory` lives to the end of this pass and nothing else borrows it.
                unsafe {
                    let at = (start as *mut u8).add(0x2000);
                    std::ptr::write_volatile(at, std::ptr::read_volatile(at).wrapping_add(1));
                }
                memory_changed(start + 0x2000, start + 0x2100);
            };
            f(rules.is_none(), &mut write, start, &desc);
        }
        retire(key);
        TEST_ORDERED.with(|t| t.set(None));
        drop(memory);
    }
}

/// Past the dirty quiet time (`target::dirty`, 40 ms).
fn settled_stale(key: usize) -> bool {
    std::thread::sleep(std::time::Duration::from_millis(60));
    stale(key)
}

#[test]
fn a_write_during_a_new_images_upload_is_not_lost() {
    let key = 0xC0DE_1001;
    with_orders(key, |ordered, write, start, desc| {
        let fill = filling(key, start, LEN, desc, None, false);
        // The upload has read the old bytes.
        write();
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(!stale(key), "judged when the upload is over");
        assert_eq!(dirty::is_dirty(key), ordered, "the mark is kept");
        fill.done();
        filled_with_phys(key, start, LEN, desc, None, false);
        assert_eq!(settled_stale(key), ordered);
    });
}

#[test]
fn a_write_during_a_remake_in_place_is_not_taken_for_the_same_bytes() {
    let key = 0xC0DE_1002;
    with_orders(key, |ordered, write, start, desc| {
        uploaded_with_phys(key, start, LEN, desc, None, false);
        write();
        assert!(settled_stale(key), "the first write is seen in either order");
        assert!(crate::target::inplace::rewrite(key, start, LEN, desc, None, false, || {
            write();
            true
        }));
        assert_eq!(settled_stale(key), ordered);
    });
}

#[test]
fn a_write_before_the_upload_costs_nothing_more() {
    let key = 0xC0DE_1003;
    with_orders(key, |_, write, start, desc| {
        write();
        uploaded_with_phys(key, start, LEN, desc, None, true);
        assert!(!settled_stale(key));
        memory_changed(start, start + 0x100);
        assert!(!settled_stale(key), "same bytes: the image stays");
    });
}

/// The image is older than the write; hashing the memory now would call it current.
#[test]
fn a_reused_image_is_not_given_the_hash_of_now() {
    let key = 0xC0DE_1004;
    with_orders(key, |ordered, _, start, desc| {
        reused_with_phys(key, start, LEN, desc, None, true, || true);
        assert!(!dirty::is_dirty(key));
        assert_eq!(hash_of_made(key).unwrap().2.is_none(), ordered);
        memory_changed(start, start + 0x100);
        assert_eq!(settled_stale(key), ordered);
        retire(key);
        // The cache let go of the image before the record was in.
        reused_with_phys(key, start, LEN, desc, None, true, || false);
        assert_eq!(dirty::is_dirty(key), ordered);
        retire(key);
        // Its own image, found again.
        uploaded_with_phys(key, start, LEN, desc, None, true);
        let hash = hash_of_made(key).unwrap().2;
        reused_with_phys(key, start, LEN, desc, None, true, || true);
        assert!(hash.is_some());
        assert_eq!(hash_of_made(key).unwrap().2, hash);
    });
}

#[test]
fn failed_and_doubled_uploads_have_no_hash() {
    let key = 0xC0DE_1005;
    with_orders(key, |ordered, write, start, desc| {
        if !ordered {
            return;
        }
        drop(filling(key, start, LEN, desc, None, true));
        assert_eq!(hash_of_made(key), Some((start, start + LEN, None)));
        assert!(!running(key));

        let first = filling(key, start, LEN, desc, None, true);
        write();
        let second = filling(key, start, LEN, desc, None, true);
        second.done();
        first.done();
        assert!(!running(key));
        assert!(settled_stale(key), "the first may have landed last");

        // A fill whose image was retired leaves no record behind.
        let late = filling(key, start, LEN, desc, None, true);
        retire(key);
        drop(late);
        assert_eq!(hash_of_made(key), None);
    });
}

#[test]
fn an_image_written_over_during_its_upload_does_not_stay_in_the_cache() {
    let key = 0xC0DE_1006;
    with_orders(key, |ordered, write, start, desc| {
        let fill = filling(key, start, LEN, desc, None, true);
        assert!(!rewritten(key));
        write();
        fill.done();
        assert_eq!(rewritten(key), ordered);
        retire(key);
        assert_eq!(rewritten(key), ordered, "retired during the upload");
    });
}

/// No call reports a write into a mapped texture: only its shadow can find it.
#[test]
fn a_write_into_a_mapped_texture_during_its_upload_is_found() {
    let key = 0xC0DE_1007;
    with_orders(key, |ordered, write, start, desc| {
        let desc = &desc.with_layout(1);
        mapped::note_mapped(key);
        let fill = filling(key, start, LEN, desc, None, false);
        write();
        // The upload takes the copy, which the write cannot reach.
        assert_eq!(fill.copy(LEN).map(|b| b[0x2000]), ordered.then_some(3));
        assert!(fill.copy(LEN / 2).is_none(), "not the bytes the upload needs");
        fill.done();
        filled_with_phys(key, start, LEN, desc, None, false);
        assert_eq!(mapped::next_write(key), ordered.then_some(Some((0x2000, 0x2000))));
        mapped::forget_mapped(key);
    });
}

#[test]
fn a_mapped_image_of_unknown_bytes_is_written_whole() {
    let key = 0xC0DE_1008;
    with_orders(key, |ordered, write, start, desc| {
        if !ordered {
            return;
        }
        let desc = &desc.with_layout(1);
        crate::target::UPLOADED.insert(key);
        // Mapped while the upload ran.
        let fill = filling(key, start, LEN, desc, None, false);
        mapped::note_mapped(key);
        write();
        fill.done();
        assert_eq!(mapped::next_write(key), Some(None));
        // Two uploads at once.
        let first = filling(key, start, LEN, desc, None, false);
        let second = filling(key, start, LEN, desc, None, false);
        second.done();
        first.done();
        assert_eq!(mapped::next_write(key), Some(None));
        // An image filled for another address, some time ago.
        retire(key);
        assert_eq!(mapped::next_write(key), None);
        crate::target::UPLOADED.insert(key);
        mapped::reused(key, start, LEN, desc);
        assert_eq!(mapped::next_write(key), Some(None));
        // One upload, no write: nothing to do. A failed one leaves the shadow as it was.
        filling(key, start, LEN, desc, None, false).done();
        assert_eq!(mapped::next_write(key), None);
        drop(filling(key, start, LEN, desc, None, false));
        assert_eq!(mapped::next_write(key), None);
        mapped::forget_mapped(key);
    });
}

/// `tex-prep` made the image before the title mapped the texture to write it.
#[test]
fn a_texture_first_mapped_after_its_upload_is_refreshed() {
    let key = 0xC0DE_1009;
    with_orders(key, |_, write, start, desc| {
        let desc = &desc.with_layout(1);
        uploaded_with_phys(key, start, LEN, desc, None, false);
        mapped::note_map(key, desc);
        write();
        assert_eq!(mapped::next_write(key), Some(None));
        mapped::forget_mapped(key);
    });
}

/// A map to read back what the GPU wrote must not put the memory over it.
#[test]
fn a_first_map_of_an_image_the_gpu_wrote_leaves_it_alone() {
    let key = 0xC0DE_100A;
    with_orders(key, |_, _, start, desc| {
        let linear = &desc.with_layout(1);
        uploaded_with_phys(key, start, LEN, linear, None, false);
        crate::target::copied::written_by_copy(key);
        mapped::note_map(key, linear);
        assert_eq!(mapped::next_write(key), None);
        mapped::forget_mapped(key);
        retire(key);
        // The copy comes after the map, before the first check.
        uploaded_with_phys(key, start, LEN, linear, None, false);
        mapped::note_map(key, linear);
        crate::target::copied::written_by_copy(key);
        assert_eq!(mapped::next_write(key), None);
        mapped::forget_mapped(key);
        retire(key);
        // A render target: its memory is never what it shows.
        let target = &linear.with_mips_and_flags(1, 1);
        insert_made(key, start, start + LEN, None, false, true, None);
        crate::target::UPLOADED.insert(key);
        mapped::note_map(key, target);
        assert_eq!(mapped::next_write(key), None);
        mapped::forget_mapped(key);
    });
}
