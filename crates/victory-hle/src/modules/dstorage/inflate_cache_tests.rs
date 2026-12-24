//! Unit tests for the persistent ZLIB DirectStorage inflate cache.

use std::fs;
use std::io::Write;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;
use super::super::exec::INVALID_DATA;

fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len() + 1024];
    let config = zlib_rs::DeflateConfig::default();
    let (done, rc) = zlib_rs::compress_slice(&mut out, bytes, config);
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let n = done.len();
    out.truncate(n);
    out
}

fn sample_payload(seed: u32, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i as u32).wrapping_mul(seed.wrapping_add(17)) >> 3) as u8)
        .collect()
}

#[test]
fn miss_persists_entry_and_reopen_serves_identical_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("dstorage-inflate");
    let plain = sample_payload(7, 32768);
    let packed = deflate(&plain);
    let src_hash = *victory_core::hash::hash(&packed).as_bytes();

    {
        let cache = InflateCache::open(root.clone(), 64 << 20, 0).expect("open cache");
        let mut out = vec![0xa5u8; plain.len() + 64];
        let hits_before = HITS.load(Ordering::Relaxed);
        let written = inflate_zlib_with_cache(Some(&cache), &packed, &mut out, Out::Title).expect("miss inflate");
        assert_eq!(written, plain.len());
        assert_eq!(&out[..written], &plain[..]);
        assert!(out[written..].iter().all(|&b| b == 0xa5), "trailing bytes untouched");
        assert_eq!(HITS.load(Ordering::Relaxed), hits_before);

        cache.flush();
        assert!(cache.entry_path(&src_hash).is_file(), "persisted entry exists");

        // Second lookup in same instance hits disk cache.
        let mut second = vec![0x5au8; plain.len() + 16];
        let written2 = inflate_zlib_with_cache(Some(&cache), &packed, &mut second, Out::Title).expect("hit");
        assert_eq!(written2, plain.len());
        assert_eq!(&second[..written2], &plain[..]);
        assert!(HITS.load(Ordering::Relaxed) > hits_before);
    }

    // Reopen fresh InflateCache over same dir: must still serve persisted bytes.
    let reopened = InflateCache::open(root, 64 << 20, 0).expect("reopen cache");
    let mut third = vec![0u8; plain.len()];
    let hits_before = HITS.load(Ordering::Relaxed);
    let written3 = inflate_zlib_with_cache(Some(&reopened), &packed, &mut third, Out::Title).expect("reopen hit");
    assert_eq!(written3, plain.len());
    assert_eq!(third, plain);
    assert_eq!(HITS.load(Ordering::Relaxed), hits_before + 1);
}

#[test]
fn corrupt_entries_are_rejected_removed_and_healed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("dstorage-inflate");
    let plain = sample_payload(31, 8192);
    let packed = deflate(&plain);
    let src_hash = *victory_core::hash::hash(&packed).as_bytes();

    let cache = InflateCache::open(root, 64 << 20, 0).expect("open cache");
    let mut out = vec![0u8; plain.len()];
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut out, Out::Title),
        Ok(plain.len())
    );
    cache.flush();
    let entry_path = cache.entry_path(&src_hash);
    let original_bytes = fs::read(&entry_path).expect("read cached entry");

    // 1. Corrupt payload byte -> rejected (dst_crc32 mismatch), deleted, and re-inflated.
    let mut bad_payload = original_bytes.clone();
    *bad_payload.last_mut().unwrap() ^= 0xff;
    fs::write(&entry_path, &bad_payload).expect("corrupt payload");
    let corrupt_before = CORRUPT.load(Ordering::Relaxed);
    let mut out2 = vec![0u8; plain.len()];
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut out2, Out::Title),
        Ok(plain.len())
    );
    assert_eq!(out2, plain, "must fall back to real inflate on corruption");
    assert_eq!(CORRUPT.load(Ordering::Relaxed), corrupt_before + 1);
    cache.flush();
    assert_eq!(fs::read(&entry_path).expect("healed entry"), original_bytes);

    // 2. Corrupt header magic -> rejected and deleted.
    let mut bad_magic = original_bytes.clone();
    bad_magic[0] ^= 0x01;
    fs::write(&entry_path, &bad_magic).expect("corrupt magic");
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut out2, Out::Title),
        Ok(plain.len())
    );
    assert_eq!(out2, plain);
    cache.flush();

    // 3. Truncated entry -> rejected cleanly.
    fs::write(&entry_path, &original_bytes[..HEADER_LEN - 5]).expect("truncate entry");
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut out2, Out::Title),
        Ok(plain.len())
    );
    assert_eq!(out2, plain);
    cache.flush();

    // 4. Stale compressed checksum / length mismatch in header -> rejected cleanly.
    let mut stale_src_crc = original_bytes.clone();
    stale_src_crc[28] ^= 0x55;
    fs::write(&entry_path, &stale_src_crc).expect("stale src crc");
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut out2, Out::Title),
        Ok(plain.len())
    );
    assert_eq!(out2, plain);
}

#[test]
fn too_small_output_buffer_fails_without_deleting_valid_entry() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("dstorage-inflate");
    let plain = sample_payload(9, 4096);
    let packed = deflate(&plain);
    let src_hash = *victory_core::hash::hash(&packed).as_bytes();

    let cache = InflateCache::open(root, 64 << 20, 0).expect("open cache");
    let mut full = vec![0u8; plain.len()];
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut full, Out::Title),
        Ok(plain.len())
    );
    cache.flush();

    let mut tiny = vec![0u8; 512];
    assert_eq!(
        inflate_zlib_with_cache(Some(&cache), &packed, &mut tiny, Out::Title),
        Err(INVALID_DATA)
    );
    assert!(cache.entry_path(&src_hash).is_file(), "valid cache entry preserved");
}

#[test]
fn atomic_writes_leave_no_temp_files_and_reconcile_cleans_debris() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("dstorage-inflate");
    let shard = root.join("ab");
    fs::create_dir_all(&shard).expect("create shard");
    let stale_tmp = shard.join("ab0000.tmp.99999.0");
    {
        let mut f = fs::File::create(&stale_tmp).expect("create stale tmp");
        f.write_all(b"partial crashed write").expect("write");
    }
    assert!(stale_tmp.exists());

    let cache = InflateCache::open(root.clone(), 64 << 20, 0).expect("open cache");
    // Concurrent writes from multiple worker threads on overlapping & distinct chunks.
    let samples: Vec<(Vec<u8>, Vec<u8>)> = (0..12u32)
        .map(|i| {
            let p = sample_payload(i % 4, 4096 + (i as usize % 3) * 1024);
            let z = deflate(&p);
            (p, z)
        })
        .collect();
    std::thread::scope(|s| {
        for (plain, packed) in &samples {
            let cache_ref = &cache;
            s.spawn(move || {
                let mut out = vec![0u8; plain.len()];
                let got = inflate_zlib_with_cache(Some(cache_ref), packed, &mut out, Out::Title)
                    .expect("concurrent inflate");
                assert_eq!(got, plain.len());
                assert_eq!(&out[..], &plain[..]);
            });
        }
    });
    cache.flush();

    assert!(!stale_tmp.exists(), "startup reconcile removes leftover .tmp. debris");
    let (_, entries) = scan_entries(&root);
    assert!(!entries.is_empty());
    for entry in fs::read_dir(&shard).into_iter().flatten().flatten() {
        assert!(!is_temp_file(&entry.path()), "no temp files left behind");
    }
}

#[test]
fn env_disable_and_cache_dir_resolution_work_cleanly() {
    assert!(!cache_enabled_value(Some("0")));
    assert!(!cache_enabled_value(Some(" 0 ")));
    assert!(!cache_enabled_value(None), "off unless asked for");
    assert!(!cache_enabled_value(Some("")));
    assert!(cache_enabled_value(Some("1")));
    assert!(cache_enabled_value(Some(" 1 ")));

    assert_eq!(resolve_store_dir(Some("0"), Some("/tmp/unused")), None);
    assert_eq!(resolve_store_dir(None, Some("/tmp/unused")), None);
    assert_eq!(
        resolve_store_dir(Some("1"), Some("/tmp/victory-custom-cache")),
        Some(PathBuf::from("/tmp/victory-custom-cache").join("dstorage-inflate"))
    );

    let plain = sample_payload(55, 4096);
    let packed = deflate(&plain);
    let mut uncached = vec![0u8; plain.len()];
    let mut baseline = vec![0u8; plain.len()];
    assert_eq!(inflate_zlib_with_cache(None, &packed, &mut uncached, Out::Title), Ok(plain.len()));
    assert_eq!(inflate_zlib(&packed, &mut baseline), Ok(plain.len()));
    assert_eq!(uncached, plain);
    assert_eq!(uncached, baseline);
}

#[test]
fn bounded_store_evicts_oldest_entries_above_max_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("dstorage-inflate");
    // Cap at ~2.5 entries so inserting 4 distinct 8 KiB entries triggers eviction.
    let cap = (HEADER_LEN as u64 + 8192) * 2 + 2048;
    let cache = InflateCache::open(root.clone(), cap, 0).expect("open bounded cache");

    for seed in 1..=4u32 {
        let plain = sample_payload(seed, 8192);
        let packed = deflate(&plain);
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate_zlib_with_cache(Some(&cache), &packed, &mut out, Out::Title),
            Ok(plain.len())
        );
        assert_eq!(out, plain);
        cache.flush();
        // Ensure distinct file mtimes for deterministic LRU/oldest eviction ordering.
        std::thread::sleep(Duration::from_millis(15));
    }

    let (disk_bytes, files) = scan_entries(&root);
    assert!(
        disk_bytes <= cap,
        "disk usage ({disk_bytes}) must remain bounded by cap ({cap})"
    );
    assert!(files.len() <= 2, "oldest entries must have been evicted ({} left)", files.len());
}

#[test]
fn a_miss_into_scratch_decodes_in_place_and_persists() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plain = sample_payload(11, 65536);
    let packed = deflate(&plain);
    let cache = InflateCache::open(dir.path().join("c"), 64 << 20, 0).expect("open cache");
    let mut out = vec![0u8; plain.len()];
    assert_eq!(inflate_zlib_with_cache(Some(&cache), &packed, &mut out, Out::Scratch), Ok(plain.len()));
    assert_eq!(out, plain);
    cache.flush();
    assert!(cache.entry_path(victory_core::hash::hash(&packed).as_bytes()).is_file());
}

/// What one 64 KiB chunk costs with no cache, on a miss and on a hit. Prints `inflate bench: ..`
/// (read it with `--no-capture`); nothing is asserted about time.
#[test]
fn bench_plain_miss_and_hit_per_chunk() {
    const CHUNKS: u32 = 256;
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = InflateCache::open(dir.path().join("c"), 1 << 30, 0).expect("open cache");
    // Text-like bytes that compress about 3:1, as the title's chunks do.
    let chunks: Vec<Vec<u8>> = (0..CHUNKS)
        .map(|seed| {
            let mut x = seed.wrapping_mul(0x9e37_79b9) | 1;
            let data: Vec<u8> = (0..65536)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x % 7) as u8
                })
                .collect();
            deflate(&data)
        })
        .collect();
    let mut out = vec![0u8; 65536];
    let mut run = |cache: Option<&InflateCache>, kind: Out| {
        let start = std::time::Instant::now();
        for packed in &chunks {
            assert_eq!(inflate_zlib_with_cache(cache, packed, &mut out, kind), Ok(65536));
        }
        start.elapsed().as_secs_f64() * 1e6 / f64::from(CHUNKS)
    };
    let plain = run(None, Out::Title);
    let miss = run(Some(&cache), Out::Title);
    cache.flush();
    let hit = run(Some(&cache), Out::Title);
    eprintln!("inflate bench: per 64 KiB chunk: no cache {plain:.0} us, miss {miss:.0} us, hit {hit:.0} us");
}
