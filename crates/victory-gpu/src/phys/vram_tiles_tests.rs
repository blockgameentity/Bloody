use super::*;

#[test]
fn mixed_views_include_both_seam_directions_and_interior_islands() {
    let p = GRANULE;
    let map = TileMap::build([(p, true), (2 * p, false), (4 * p, true)].into_iter(), 0, 0, 8 * p);
    assert!(!mixed(&map, 0, p));
    assert!(!mixed(&map, p, 2 * p));
    assert!(!mixed(&map, p + 77, 2 * p - 77));
    assert!(mixed(&map, p - 1, 2));
    assert!(mixed(&map, 3 * p - 1, 2));
    assert!(mixed(&map, 0, 4 * p));
    assert!(mixed(&map, p, 4 * p));
    assert!(!mixed(&map, 0, 0));
}

#[test]
fn host_range_memo_distinguishes_a_straddling_table_or_mip() {
    let page = 15 * GRANULE;
    assert_eq!(host_pages(page, 8192), host_pages(page + GRANULE - 8192, 8192));
    assert_eq!(host_pages(page + GRANULE - 8192 + 32, 8192), (15, 16));
    assert_eq!(host_pages(page + 256, GRANULE * 2), (15, 17));
    assert_eq!(host_pages(page, GRANULE * 2), (15, 16));
}

#[test]
fn subtract_spans_leaves_only_uncovered_host_gaps() {
    let spans = vec![(0x2000_0000, 0x2010_0000), (0x2030_0000, 0x2050_0000)];
    let gaps = subtract_spans(0x1ff0_0000, 0x2060_0000, &spans);
    assert_eq!(
        gaps,
        vec![
            (0x1ff0_0000, 0x2000_0000),
            (0x2010_0000, 0x2030_0000),
            (0x2050_0000, 0x2060_0000),
        ]
    );
    assert!(subtract_spans(0x2000_0000, 0x2010_0000, &spans).is_empty());
}

#[cfg(unix)]
#[test]
fn memfd_punch_and_repopulate_preserves_nonzero_readback() {
    // SAFETY: creating a temporary anonymous memfd owned exclusively by this test.
    let fd = unsafe { libc::memfd_create(c"vram-tiles-punch-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    assert_eq!(unsafe { libc::ftruncate(fd, (2 * GRANULE) as i64) }, 0);
    let pattern = [0xA5u8; GRANULE as usize];
    assert_eq!(
        unsafe { libc::pwrite(fd, pattern.as_ptr().cast(), pattern.len(), 0) },
        pattern.len() as isize
    );
    assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));

    assert!(super::super::os::punch(fd, 0, GRANULE));
    assert!(super::super::vram_host::is_hole(fd, 0, GRANULE));

    let mut verify = [0xFFu8; 4096];
    assert_eq!(
        unsafe { libc::pread(fd, verify.as_mut_ptr().cast(), verify.len(), 0) },
        verify.len() as isize
    );
    assert!(verify.iter().all(|&b| b == 0), "punched tile reads zero");

    // Simulate demotion readback restoring GPU bytes into punched hole.
    let restored = [0x5Au8; 4096];
    assert_eq!(
        unsafe { libc::pwrite(fd, restored.as_ptr().cast(), restored.len(), 4096) },
        restored.len() as isize
    );
    assert!(!super::super::vram_host::is_hole(fd, 0, GRANULE));
    unsafe { libc::close(fd) };
}

static EYTZ_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn store_map_skips_eytz_rebuild_when_prot_none_gen_unchanged() {
    struct Guard {
        prev_map: Arc<TileMap>,
        prev_live: u64,
        prev_eytz: Arc<(u64, Arc<victory_blood::range_scan::EytzRanges>)>,
        prev_eytz_gen: u64,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            PROT_NONE_EYTZ.store(Arc::clone(&self.prev_eytz));
            PROT_NONE_EYTZ_GEN.store(self.prev_eytz_gen, std::sync::atomic::Ordering::Release);
            PUBLISHED.store(Arc::clone(&self.prev_map));
            LIVE.store(self.prev_live, Relaxed);
            crate::resource::range_blood::set_test_enabled(None);
        }
    }
    let _lock = EYTZ_TEST_LOCK.lock();
    let _guard = Guard {
        prev_map: PUBLISHED.load_full(),
        prev_live: LIVE.load(Relaxed),
        prev_eytz: PROT_NONE_EYTZ.load_full(),
        prev_eytz_gen: PROT_NONE_EYTZ_GEN.load(std::sync::atomic::Ordering::Acquire),
    };
    crate::resource::range_blood::set_test_enabled(Some(true));
    PROT_NONE_EYTZ_GEN.store(u64::MAX, std::sync::atomic::Ordering::Release);

    let p = GRANULE;
    let reg: TileRegistry<Arc<TileState>> = TileRegistry::default();
    let m0 = reg.snapshot_map(0, 0, 16 * p);
    let r0 = PROT_NONE_EYTZ_REBUILDS.load(Relaxed);
    let s0 = PROT_NONE_EYTZ_SKIPS.load(Relaxed);
    store_map(&reg, m0.clone());
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 1);
    assert_eq!(PROT_NONE_EYTZ_SKIPS.load(Relaxed), s0);
    let eytz_ptr0 = Arc::as_ptr(&PROT_NONE_EYTZ.load_full());

    // Same prot_none_gen: skip rebuild and keep identical Arc.
    store_map(&reg, m0);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 1);
    assert_eq!(PROT_NONE_EYTZ_SKIPS.load(Relaxed), s0 + 1);
    assert_eq!(Arc::as_ptr(&PROT_NONE_EYTZ.load_full()), eytz_ptr0);

    // Changed prot_none_gen: rebuild EytzRanges and readable_cap sees the new range.
    let m1 = TileMap::build([(0x100 * p, true)].into_iter(), 0, 0, 0x200 * p);
    assert_ne!(m1.prot_none_gen, PROT_NONE_EYTZ_GEN.load(Relaxed));
    store_map(&reg, m1);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 2);
    assert_eq!(PROT_NONE_EYTZ_SKIPS.load(Relaxed), s0 + 1);
    assert_ne!(Arc::as_ptr(&PROT_NONE_EYTZ.load_full()), eytz_ptr0);
    LIVE.store(1, Relaxed);
    assert_eq!(readable_cap(0x0ff * p, Some(0x102 * p)), Some(0x100 * p));
    assert_eq!(readable_cap(0x101 * p, Some(0x102 * p)), Some(0x102 * p));
}

#[test]
fn store_map_shares_prot_none_eytz_arc_and_falls_back_when_not_identical() {
    struct Guard {
        prev_map: Arc<TileMap>,
        prev_live: u64,
        prev_eytz: Arc<(u64, Arc<victory_blood::range_scan::EytzRanges>)>,
        prev_eytz_gen: u64,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            PROT_NONE_EYTZ.store(Arc::clone(&self.prev_eytz));
            PROT_NONE_EYTZ_GEN.store(self.prev_eytz_gen, std::sync::atomic::Ordering::Release);
            PUBLISHED.store(Arc::clone(&self.prev_map));
            LIVE.store(self.prev_live, Relaxed);
            crate::resource::range_blood::set_test_enabled(None);
        }
    }
    let _lock = EYTZ_TEST_LOCK.lock();
    let _guard = Guard {
        prev_map: PUBLISHED.load_full(),
        prev_live: LIVE.load(Relaxed),
        prev_eytz: PROT_NONE_EYTZ.load_full(),
        prev_eytz_gen: PROT_NONE_EYTZ_GEN.load(std::sync::atomic::Ordering::Acquire),
    };
    crate::resource::range_blood::set_test_enabled(Some(true));
    PROT_NONE_EYTZ_GEN.store(u64::MAX, std::sync::atomic::Ordering::Release);

    let p = GRANULE;
    let reg: TileRegistry<Arc<TileState>> = TileRegistry::default();
    let r0 = PROT_NONE_EYTZ_REBUILDS.load(Relaxed);
    let h0 = PROT_NONE_EYTZ_SHARED.load(Relaxed);
    let s0 = PROT_NONE_EYTZ_SKIPS.load(Relaxed);

    // 15 spans (< BLOOD_EYTZ_MIN_SPANS): fallback rebuild.
    let m15 = TileMap::build((0..15u64).map(|i| ((0x100 + i * 2) * p, true)), 0, 0, 0x1000 * p);
    assert!(m15.prot_none_eytz().is_none());
    store_map(&reg, m15);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 1);
    assert_eq!(PROT_NONE_EYTZ_SHARED.load(Relaxed), h0);

    // 16 spans: share exact Arc<EytzRanges> when prebuilt by TileMap.
    let m16 = TileMap::build((0..16u64).map(|i| ((0x200 + i * 2) * p, true)), 0, 0, 0x1000 * p);
    let prebuilt = m16.prot_none_eytz();
    let ref_eytz = victory_blood::range_scan::EytzRanges::from_spans(m16.prot_none_spans.as_ref().clone());
    store_map(&reg, m16.clone());
    LIVE.store(16, Relaxed);
    let live_snap = PROT_NONE_EYTZ.load_full();
    assert_eq!(live_snap.1.e_bases, ref_eytz.e_bases);
    assert_eq!(live_snap.1.e_ends, ref_eytz.e_ends);
    assert_eq!(live_snap.1.e_devs, ref_eytz.e_devs);
    assert_eq!(live_snap.1.n, ref_eytz.n);
    if let Some(expected) = prebuilt.as_ref() {
        assert_eq!(PROT_NONE_EYTZ_SHARED.load(Relaxed), h0 + 1);
        assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 1);
        assert!(Arc::ptr_eq(&live_snap.1, expected));
    } else {
        assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r0 + 2);
    }
    for probe in [0x1ff * p, 0x200 * p, 0x201 * p, 0x20e * p, 0x220 * p] {
        let end = probe + 4 * p;
        assert_eq!(readable_cap(probe, Some(end)), Some(m16.readable_end(probe, end)));
    }

    // Same prot_none_gen: skip keeps both outer and inner Arc pointers.
    let h1 = PROT_NONE_EYTZ_SHARED.load(Relaxed);
    let r1 = PROT_NONE_EYTZ_REBUILDS.load(Relaxed);
    store_map(&reg, m16.clone());
    assert_eq!(PROT_NONE_EYTZ_SKIPS.load(Relaxed), s0 + 1);
    assert_eq!(PROT_NONE_EYTZ_SHARED.load(Relaxed), h1);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r1);
    assert!(Arc::ptr_eq(&PROT_NONE_EYTZ.load_full(), &live_snap));

    // Replaced pub prot_none_spans with same length: must fall back and keep held snapshot valid.
    let mut m_mut = TileMap::build((0..16u64).map(|i| ((0x200 + i * 2) * p, true)), 0, 0, 0x1000 * p);
    m_mut.prot_none_spans = Arc::new((0..16u64).map(|i| ((0x500 + i * 2) * p, (0x501 + i * 2) * p)).collect());
    assert!(m_mut.prot_none_eytz().is_none());
    store_map(&reg, m_mut);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r1 + 1);
    assert_eq!(PROT_NONE_EYTZ_SHARED.load(Relaxed), h1);
    assert!(!Arc::ptr_eq(&PROT_NONE_EYTZ.load_full().1, &live_snap.1));
    assert_eq!(live_snap.1.cap_one(0x1ff * p, 0x204 * p), 0x200 * p);
    let replaced = PROT_NONE_EYTZ.load_full();
    assert_eq!(replaced.1.cap_one(0x1ff * p, 0x204 * p), 0x204 * p);
    assert_eq!(replaced.1.cap_one(0x4ff * p, 0x504 * p), 0x500 * p);

    // Unsorted TileMap::build input: must not share unsorted Eytz, falls back to sorted from_spans.
    let unsorted: Vec<(u64, bool)> = (0..16u64).rev().map(|i| ((0x700 + i * 2) * p, true)).collect();
    let m_unsorted = TileMap::build(unsorted.into_iter(), 0, 0, 0x1000 * p);
    assert!(m_unsorted.prot_none_eytz().is_none());
    store_map(&reg, m_unsorted);
    assert_eq!(PROT_NONE_EYTZ_REBUILDS.load(Relaxed), r1 + 2);
    assert_eq!(PROT_NONE_EYTZ.load_full().1.cap_one(0x6ff * p, 0x704 * p), 0x700 * p);
}
