//! The per-hook cuts of the job threads: the same words land in the record, the same slots reach the
//! texture-prep queue.

use super::*;

fn aligned(mem: &mut [u8]) -> u64 {
    (mem.as_mut_ptr() as u64 + 31) & !31
}

/// A placed view named through the shape memo is the record the table lookup names, repeat or not,
/// and the memo does not confuse two shapes one word apart.
#[test]
fn a_placed_view_gets_the_same_record_with_the_shape_memo_and_without() {
    let _serial = crate::test_serial::lock();
    let mut mem = vec![0u8; 4096];
    let base = aligned(&mut mem);
    let make = |res_w: u32, address: u64| {
        let mut res = [0u32; 14];
        res[0] = 3;
        res[2] = res_w;
        let mut desc = [0u32; 16];
        desc[0] = 71;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        View::Placed(false, res, desc)
    };
    for round in 0..3 {
        for (n, res_w) in [64u32, 65, 64, 66].into_iter().enumerate() {
            let view = make(res_w, 0x5000_0000 + (n as u64) * 0x10000);
            let words = words_for(view.clone());
            let want = {
                let View::Placed(u, r, d) = &view else { unreachable!() };
                let (shape, address) = shape_of(*u, r, d);
                let at = views_read().shape_index.get(&shape).copied().unwrap();
                placed_words(at, address)
            };
            assert_eq!(words, want, "round {round} view {n}");
            let slot = base + (n as u64) * 32;
            record(slot, view.clone());
            assert_eq!(super::view(slot), Some(view), "round {round} view {n} reads back");
        }
    }
}

/// Only a table entry's record can name a texture to make ahead.
#[test]
fn only_table_entry_records_reach_the_prep_queue() {
    let _serial = crate::test_serial::lock();
    let mut mem = vec![0u8; 4096];
    let base = aligned(&mut mem);
    let buf = crate::resource::test_buffer(0x1000);
    create_srv(std::ptr::null(), buf as This, std::ptr::null(), base);
    create_cbv(std::ptr::null(), &[0x6000_0000, 0, 256, 0], base + 32);
    assert!(names_table_entry(base), "a view of a resource is an entry");
    assert!(!names_table_entry(base + 32), "a constant buffer view is named whole");
    assert!(!names_table_entry(base + 64), "zero memory names nothing");
}

/// A view of a resource keeps its record words from the memo until the resource is released, then the
/// words are the table's new ones, as without the memo.
#[test]
fn an_entry_view_memo_follows_the_release_of_its_resource() {
    let _serial = crate::test_serial::lock();
    let buf = crate::resource::test_buffer(0x1000) as usize;
    let view = View::Shader(buf, None);
    let first = words_for(view.clone());
    for _ in 0..3 {
        assert_eq!(words_for(view.clone()), first, "a repeat names the same entry");
    }
    assert_eq!(entry_cache::get(&view), Some(first), "the memo holds it");
    let other = View::Unordered(buf, 0, None);
    let second = words_for(other.clone());
    assert_ne!(second[0], first[0], "another view is another entry");
    forget(buf);
    assert_eq!(entry_cache::get(&view), None, "released: the memo does not answer");
    let again = words_for(view.clone());
    assert_ne!(again, first, "the entry has a new generation or place");
    assert_eq!(super::view_at(again[0], again[1]), Some(view.clone()));
    assert_eq!(super::view_at(first[0], first[1]).filter(|v| *v == view), None, "the old words are stale");
}

/// `wrote` (heap dirty note, prep filter) sees the words a copy leaves, not the ones it replaces.
#[test]
fn a_copied_slot_is_named_by_its_new_words() {
    let _serial = crate::test_serial::lock();
    let mut mem = vec![0u8; 4096];
    let base = aligned(&mut mem);
    let buf = crate::resource::test_buffer(0x1000);
    create_srv(std::ptr::null(), buf as This, std::ptr::null(), base);
    assert!(!names_table_entry(base + 128));
    copy_simple(std::ptr::null(), 1, base + 128, base, 0);
    assert!(names_table_entry(base + 128), "the copy's words are a table entry's");
}
