use std::ffi::OsStr;

use super::*;

const G: u64 = GRANULE;
const VA: u64 = 0x50_0000_0000;

#[test]
fn seam_wt_defaults_on_and_respects_zero() {
    assert!(enabled_for(None));
    assert!(enabled_for(Some(OsStr::new("1"))));
    assert!(!enabled_for(Some(OsStr::new("0"))));
}

#[test]
fn coverable_edge_only_allows_clean_aligned_seam_boundaries() {
    // View spans [VA + 0x200, VA + 3*G + 0x400): pages 0 and 3 are seams; pages 1 and 2 are interior.
    let start = VA + 0x200;
    let len = 3 * G + 0x200;
    assert!(coverable_edge(start, len, VA, true, false, false, false, false));
    assert!(coverable_edge(start, len, VA + 3 * G, true, false, false, false, false));
    assert!(!coverable_edge(start, len, VA + G, true, false, false, false, false), "interior page");
    assert!(!coverable_edge(start, len, VA, false, false, false, false, false), "unaligned backing offset");
    assert!(!coverable_edge(start, len, VA, true, true, false, false, false), "heap overlap");
    assert!(!coverable_edge(start, len, VA, true, false, true, false, false), "va excluded");
    assert!(!coverable_edge(start, len, VA, true, false, false, true, false), "view rejected");
    assert!(!coverable_edge(start, len, VA, true, false, false, false, true), "pinned/written/shadowed");
}

#[test]
fn dirty_seam_tracking_transitions_cleanly() {
    let key: PageKey = (0xDEAD_BEEF, 42);
    let bytes = vec![0x11u8; G as usize];
    assert!(!is_dirty(key));
    {
        let mut m = SEAMS.lock();
        m.entry(key).or_default().begin_write(&bytes);
        recount(&m);
    }
    assert!(is_dirty(key));
    {
        let mut m = SEAMS.lock();
        m.remove(&key);
        recount(&m);
    }
    assert!(!is_dirty(key));
}
