use super::*;

fn key(offset: u64) -> PhysKey {
    PhysKey {
        backing: crate::phys::PhysBacking::Contiguous { backing: 1, offset },
        desc: PhysDescKey::from_desc(&ResourceDesc::sampled(28, 256, 256)),
    }
}

#[test]
fn readers_share_hits_and_expiry_cleanup_spares_a_new_upload() {
    let cache = RwLock::new(PhysCache::default());
    let img = Arc::new(1);
    let k = key(0);
    cache.write().record(k.clone(), &img, 0, 0, 1, true, 65536);
    {
        let reader = cache.read();
        assert!(reader.probe(&k, 0, Some(true)).unwrap().is_some());
        assert!(cache.try_read().unwrap().probe(&key(65536), 0, None).unwrap().is_none());
        drop(img);
        assert!(reader.probe(&k, 0, None).is_err());
    }
    let replacement = Arc::new(2);
    let mut writer = cache.write();
    writer.record(k.clone(), &replacement, 0, 0, 2, true, 65536);
    writer.detach_va(&k, 1, false);
    assert_eq!(*writer.probe(&k, 0, None).unwrap().unwrap().0, 2);
    drop(replacement);
    writer.detach_va(&k, 2, false);
    assert!(writer.by_page.is_empty());
}

/// An image of old bytes leaves the cache though another address holds it; one made since stays.
#[test]
fn only_the_image_named_is_dropped() {
    let mut cache = PhysCache::default();
    let (old, new) = (Arc::new(1), Arc::new(2));
    let k = key(0);
    cache.record(k.clone(), &old, 0, 0, 1, true, 65536);
    cache.detach_va(&k, 1, false);
    assert!(cache.probe(&k, 0, None).unwrap().is_some(), "a plain retire leaves it for the remake to find");
    cache.drop_image(&k, &old);
    assert!(cache.probe(&k, 0, None).unwrap().is_none());
    cache.record(k.clone(), &new, 0, 0, 2, true, 65536);
    cache.drop_image(&k, &old);
    assert!(cache.names(&k, &new) && !cache.names(&k, &old));
    assert_eq!(*cache.probe(&k, 0, None).unwrap().unwrap().0, 2);
}

#[test]
fn page_index_shares_one_key_and_unlinks_equal_replacements() {
    let mut cache = PhysCache::default();
    let image = Arc::new(1);
    let mut k = key(0);
    k.backing = crate::phys::PhysBacking::Scatter {
        first_offset: 0,
        pages: Arc::from([(1, 0), (1, 65536), (1, 0)]),
    };
    cache.record(k.clone(), &image, 1, 1, 1, true, 3 << 16);
    let old = cache.by_page[&(1, 0)][0].clone();
    assert!(!cache.by_page[&(1, 0)].spilled());
    assert!(Arc::ptr_eq(&old, &cache.by_page[&(1, 65536)][0]));
    // A more detailed upload replaces an equal key, even with live aliases.
    let replacement = Arc::new(2);
    cache.record(k.clone(), &replacement, 0, 0, 2, true, 3 << 16);
    assert_eq!(cache.by_page[&(1, 0)].len(), 1);
    assert_eq!(Arc::strong_count(&old), 1);
    for va in 3..100 {
        assert_eq!(*cache.probe(&k, 0, Some(true)).unwrap().unwrap().0, 2);
        cache.detach_va(&k, va, false);
    }
    assert_eq!(cache.invalidate_pages(&[(1, 65536)]), (1, 0));
    assert!(cache.by_page.is_empty());
}

#[test]
fn overlapping_pages_invalidate_each_image_once() {
    let mut cache = PhysCache::default();
    let image = Arc::new(1);
    for page in 1..=4 {
        cache.record(key(page << 16), &image, 0, 0, page as usize, true, 2 << 16);
    }
    assert!(!cache.has_any_page(&[(1, 99 << 16)]));
    assert!(cache.has_any_page(&[(1, 2 << 16)]));
    assert_eq!(cache.invalidate_pages(&[(1, 2 << 16), (1, 3 << 16), (1, 2 << 16)]), (3, 0));
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.by_page.len(), 2);
    assert!(cache.probe(&key(4 << 16), 0, Some(true)).unwrap().is_some());
}

#[test]
fn shares_alias_while_live_and_respects_base_and_invalidation() {
    let _serial = crate::test_serial::lock();
    let mut cache = PhysCache::default();
    let img = Arc::new(42u32);
    let k = key(0x10000);
    cache.record(k.clone(), &img, 1, 1, 0xA000, true, 64 << 10);

    assert!(cache.would_skip_record(&k, 1, true));
    assert!(!cache.would_skip_record(&k, 0, true));
    assert!(!cache.would_skip_record(&k, 1, false));
    assert!(!cache.would_detach(&k, false));
    assert!(cache.would_detach(&k, true));

    // Alias with same or higher base hits.
    let (got, from, shift, sro) = cache.probe(&k, 2, Some(true)).unwrap().expect("alias hit");
    assert_eq!((*got, from, shift, sro), (42, 1, 1, true));
    assert!(Arc::ptr_eq(&got, &img));
    drop(got);

    // Layout-mismatched lookup (wanting GENERAL when cached is SHADER_READ_ONLY_OPTIMAL) misses.
    assert!(matches!(cache.probe_detailed(&k, 1, Some(false)), ProbeResult::RoMismatch));

    // Higher-detail request (`base = 0 < from = 1`) misses.
    assert!(matches!(cache.probe_detailed(&k, 0, Some(true)), ProbeResult::FromTooHigh));

    // Unmapping both VAs (`content_changed = false`) retains the entry while `img` lives.
    cache.detach_va(&k, 0xA000, false);
    cache.detach_va(&k, 0xB000, false);
    assert!(cache.probe(&k, 1, Some(true)).unwrap().is_some());

    // Physical page write invalidates even after VAs were unmapped.
    assert_eq!(cache.invalidate_pages(&[(1, 0x10000)]), (1, 0));
    assert_eq!(cache.len(), 0);
    assert!(matches!(cache.probe_detailed(&k, 1, Some(true)), ProbeResult::Absent));

    // Content overwrite (`content_changed = true`) evicts immediately even with live VAs.
    cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
    cache.detach_va(&k, 0xA000, true);
    assert_eq!(cache.len(), 0);

    // Weak expiration cleans up on prune_dead once strong refs drop.
    cache.record(k.clone(), &img, 0, 0, 0xA000, true, 64 << 10);
    drop(img);
    cache.prune_dead();
    assert_eq!(cache.len(), 0);
    assert!(cache.probe(&k, 0, Some(true)).unwrap().is_none());
}

#[test]
fn canonical_desc_ignores_alignment_for_aliasing() {
    let _serial = crate::test_serial::lock();
    let a = ResourceDesc::sampled(28, 512, 512);
    let b = a.with_alignment(65536);
    assert_eq!(PhysDescKey::from_desc(&a), PhysDescKey::from_desc(&b));
    let writable = a.with_mips_and_flags(1, 1);
    assert_ne!(PhysDescKey::from_desc(&a), PhysDescKey::from_desc(&writable));
}

#[test]
fn skip_ro_defaults_on_and_parses_falsy() {
    assert!(counters::skip_ro_from(None));
    assert!(counters::skip_ro_from(Some("")));
    assert!(!counters::skip_ro_from(Some("0")));
    assert!(!counters::skip_ro_from(Some("off")));
    assert!(!counters::skip_ro_from(Some("false")));
    assert!(counters::skip_ro_from(Some("1")));
    assert!(counters::skip_ro_from(Some(" true ")));
    assert!(counters::skip_ro_from(Some("on")));
}
