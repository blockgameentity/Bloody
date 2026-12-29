use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime};

use super::*;
use crate::binary::{Binary, BinaryStore, Corrupt, Entry, Lookup};
use crate::binary_zstd::{self, Mode};

fn driver(tag: u8) -> Driver {
    Driver::identify(&[tag; 16], &[0x7c; 16], b"load-fast-test")
}

fn synthetic_payload(seed: u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    out.resize(seed as usize % 37, seed);
    let mut x = 0x2545_f491_u32;
    while out.len() < len {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push((x >> 24) as u8);
    }
    out.truncate(len);
    out
}

fn make_entry(key: &[u8], data: Vec<u8>) -> Entry {
    Entry {
        pipeline_key: key.to_vec(),
        binaries: vec![Binary { key: b"binary-key-0".to_vec(), data }],
    }
}

fn make_key(i: u32) -> [u8; 8] {
    (i as u64 + 1).to_be_bytes()
}

fn encode_hex_str(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[test]
fn load_fast_switch_defaults_off_and_accepts_truthy_values() {
    assert!(!load_fast_enabled_from(None));
    assert!(!load_fast_enabled_from(Some("")));
    assert!(!load_fast_enabled_from(Some("0")));
    assert!(!load_fast_enabled_from(Some("off")));
    assert!(!load_fast_enabled_from(Some("false")));
    assert!(load_fast_enabled_from(Some("1")));
    assert!(load_fast_enabled_from(Some("on")));
    assert!(load_fast_enabled_from(Some("TRUE")));
    assert!(load_fast_enabled_from(Some(" true \n")));
}

#[test]
fn read_pool_reuses_smallest_fitting_buffer_and_enforces_caps() {
    let pool = ReadPool::new();
    let small = pool.take(16 * 1024);
    let large = pool.take(256 * 1024);
    pool.put(small);
    pool.put(large);
    assert_eq!(pool.occupancy().0, 2);

    let got_small = pool.take(8 * 1024);
    assert!(got_small.capacity() >= 8 * 1024 && got_small.capacity() < 256 * 1024);
    assert!(got_small.is_empty());

    let got_large = pool.take(128 * 1024);
    assert!(got_large.capacity() >= 256 * 1024);
    assert_eq!(pool.occupancy(), (0, 0));

    // Buffers larger than MAX_SINGLE_POOLED_BUF are not retained.
    pool.put(Vec::with_capacity(MAX_SINGLE_POOLED_BUF + 1024));
    assert_eq!(pool.occupancy().0, 0);

    // Count cap is respected.
    for _ in 0..MAX_POOL_BUFFERS + 10 {
        pool.put(Vec::with_capacity(1024));
    }
    assert_eq!(pool.occupancy().0, MAX_POOL_BUFFERS);
}

#[test]
fn read_exact_into_handles_empty_small_and_multi_page_files() {
    let tmp = tempfile::tempdir().unwrap();
    for len in [0usize, 1, 73, 4096, 82_606, 200_000] {
        let p = tmp.path().join(format!("f-{len}.bin"));
        let data = synthetic_payload(len as u8, len);
        fs::write(&p, &data).unwrap();
        let (got, _) = read_uncached_fast(&p).unwrap();
        assert_eq!(got, data, "len={len}");
    }
}

#[test]
fn read_fast_matches_legacy_for_plain_compressed_missing_and_corrupt() {
    let tmp = tempfile::tempdir().unwrap();
    let store = BinaryStore::open(tmp.path().join("binaries")).unwrap();
    let drv = driver(1);
    let hex = drv.to_hex();

    // Plain entry
    let plain_key = make_key(1);
    let plain_entry = make_entry(&plain_key, synthetic_payload(3, 82_606));
    store.publish(&drv, &plain_entry).unwrap();

    // Compressed entry
    let comp_store = store.clone().with_mode(Mode::Write);
    let comp_key = make_key(2);
    let comp_entry = make_entry(&comp_key, synthetic_payload(7, 150_000));
    comp_store.publish(&drv, &comp_entry).unwrap();
    let comp_key2 = make_key(3);
    let comp_entry2 = make_entry(&comp_key2, synthetic_payload(9, 150_000));
    comp_store.publish(&drv, &comp_entry2).unwrap();

    // Backdate mtime to verify deferred refresh.
    let old = SystemTime::now() - Duration::from_secs(7200);
    let plain_path = store.path_for(&drv, &plain_key).unwrap();
    fs::File::options().write(true).open(&plain_path).unwrap().set_modified(old).unwrap();

    let mut path_buf = PathBuf::new();
    let before = load_stats();
    assert_eq!(store.read_fast_with(&drv, &hex, &plain_key, &mut path_buf), Lookup::Hit(plain_entry));
    assert_eq!(store.read_fast_with(&drv, &hex, &comp_key, &mut path_buf), Lookup::Hit(comp_entry));
    assert_eq!(store.read_fast_with(&drv, &hex, &comp_key2, &mut path_buf), Lookup::Hit(comp_entry2));
    assert_eq!(store.read_fast_with(&drv, &hex, &make_key(99), &mut path_buf), Lookup::Miss);
    let after = load_stats();
    assert!(after.pooled_decompress >= before.pooled_decompress + 2);
    assert!(after.pool_hits > before.pool_hits, "second compressed read must reuse pooled scratch buffer");
    assert!(after.mtime_deferred > before.mtime_deferred);

    store.flush_mtime_refreshes();
    let refreshed = fs::metadata(&plain_path).unwrap().modified().unwrap();
    assert!(refreshed > old + Duration::from_secs(3600), "deferred mtime refresh must update file mtime");

    // Corrupt file is deleted and removed from index.
    let indexed = store.warm_index(&drv, 4);
    assert_eq!(indexed, 3);
    let bad_key = make_key(4);
    let bad_path = store.path_for(&drv, &bad_key).unwrap();
    fs::create_dir_all(bad_path.parent().unwrap()).unwrap();
    fs::write(&bad_path, b"not-a-valid-entry").unwrap();
    assert_eq!(store.warm_index(&drv, 4), 4);
    assert_eq!(store.read_fast_with(&drv, &hex, &bad_key, &mut path_buf), Lookup::Corrupt(Corrupt::Magic));
    assert!(!bad_path.exists());
    assert_eq!(store.index.contains(&drv, &bad_key), Some(false));
}

#[test]
fn key_index_tracks_publish_remove_and_isolates_drivers() {
    let tmp = tempfile::tempdir().unwrap();
    let store = BinaryStore::open(tmp.path().join("binaries")).unwrap();
    let d1 = driver(11);
    let d2 = driver(22);
    let k1 = make_key(10);
    let k2 = make_key(20);
    store.publish(&d1, &make_entry(&k1, synthetic_payload(1, 1024))).unwrap();
    assert_eq!(store.warm_index(&d1, 2), 1);
    assert_eq!(store.index.contains(&d1, &k1), Some(true));
    assert_eq!(store.index.contains(&d1, &k2), Some(false));
    assert_eq!(store.index.contains(&d2, &k1), None);

    store.publish(&d1, &make_entry(&k2, synthetic_payload(2, 1024))).unwrap();
    assert_eq!(store.index.contains(&d1, &k2), Some(true));

    store.remove(&d1, &k1);
    assert_eq!(store.index.contains(&d1, &k1), Some(false));
}

#[test]
fn read_batch_preserves_order_and_matches_sequential_reads() {
    let tmp = tempfile::tempdir().unwrap();
    let store = BinaryStore::open(tmp.path().join("binaries")).unwrap().with_mode(Mode::Write);
    let drv = driver(33);
    let mut keys = Vec::new();
    let mut expected = Vec::new();
    for i in 0..32u32 {
        let k = make_key(i);
        keys.push(k);
        if i % 3 == 0 {
            expected.push(Lookup::Miss);
        } else {
            let e = make_entry(&k, synthetic_payload(i as u8, 40_000 + (i as usize * 1_500)));
            store.publish(&drv, &e).unwrap();
            expected.push(Lookup::Hit(e));
        }
    }
    store.warm_index(&drv, 4);
    let key_refs: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
    let got = store.read_batch(&drv, &key_refs, 4);
    assert_eq!(got, expected);
}

#[test]
fn decompress_into_matches_decompress_and_rejects_short_buffer() {
    let dict = binary_zstd::Dict::new(synthetic_payload(1, 150_000));
    let raw = synthetic_payload(5, 150_000);
    let packed = binary_zstd::compress(&raw, &dict).unwrap();
    let want_len = binary_zstd::expected_len(&packed).unwrap();
    assert_eq!(want_len, raw.len());

    let mut out = vec![0u8; want_len];
    let n = binary_zstd::decompress_into(&packed, &dict, &mut out).unwrap();
    assert_eq!(n, raw.len());
    assert_eq!(out, raw);

    let mut short = vec![0u8; want_len - 1];
    assert_eq!(
        binary_zstd::decompress_into(&packed, &dict, &mut short),
        Err(Corrupt::Shape("output buffer too small"))
    );
}

#[test]
fn bench_synthetic_binary_store_legacy_vs_fast() {
    let tmp = tempfile::tempdir().unwrap();
    let store = BinaryStore::open(tmp.path().join("binaries")).unwrap();
    let comp_store = store.clone().with_mode(Mode::Write);
    let drv = driver(55);
    let hex = drv.to_hex();

    // 256 plain (mirroring p50 ~82 KiB / p90 ~310 KiB) + 128 compressed + 128 misses.
    let mut hit_keys = Vec::new();
    let mut all_keys = Vec::new();
    for i in 0..256u32 {
        let k = make_key(i);
        let len = if i % 10 == 0 { 310_000 } else { 82_000 };
        store.publish(&drv, &make_entry(&k, synthetic_payload(i as u8, len))).unwrap();
        hit_keys.push(k);
        all_keys.push(k);
    }
    for i in 256..384u32 {
        let k = make_key(i);
        comp_store.publish(&drv, &make_entry(&k, synthetic_payload(i as u8, 160_000))).unwrap();
        hit_keys.push(k);
        all_keys.push(k);
    }
    for i in 384..512u32 {
        all_keys.push(make_key(i));
    }

    // Legacy sequential reads (no index, read_to_end, no pool).
    let t_legacy = Instant::now();
    let mut legacy_hits = 0usize;
    for k in &all_keys {
        if matches!(store.read(&drv, k), Lookup::Hit(_)) {
            legacy_hits += 1;
        }
    }
    let legacy_ms = t_legacy.elapsed().as_secs_f64() * 1e3;

    // Fast index warm + single-thread fast reads (reused path_buf + pool + read_exact).
    let t_idx = Instant::now();
    let indexed = store.warm_index(&drv, 8);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1e3;

    let t_fast_1t = Instant::now();
    let mut fast_1t_hits = 0usize;
    let mut path_buf = PathBuf::new();
    for k in &all_keys {
        if matches!(store.read_fast_with(&drv, &hex, k, &mut path_buf), Lookup::Hit(_)) {
            fast_1t_hits += 1;
        }
    }
    let fast_1t_ms = t_fast_1t.elapsed().as_secs_f64() * 1e3;

    // Fast parallel batch reads (1, 2, 4, and 8 threads).
    let key_refs: Vec<&[u8]> = all_keys.iter().map(|k| k.as_slice()).collect();
    let plain_refs: Vec<&[u8]> = all_keys[..256].iter().map(|k| k.as_slice()).collect();
    let t_plain_2t = Instant::now();
    store.for_each_batch(&drv, &plain_refs, 2, |_, _| {});
    let plain_2t_ms = t_plain_2t.elapsed().as_secs_f64() * 1e3;

    let mut par_ms_by_t = Vec::new();
    let mut par_hits = 0usize;
    for t in [1usize, 2, 4, 8] {
        let hits = std::sync::atomic::AtomicUsize::new(0);
        let t_par = Instant::now();
        store.for_each_batch(&drv, &key_refs, t, |_, lookup| {
            if matches!(lookup, Lookup::Hit(_)) {
                hits.fetch_add(1, Ordering::Relaxed);
            }
        });
        par_ms_by_t.push((t, t_par.elapsed().as_secs_f64() * 1e3));
        par_hits = hits.load(Ordering::Relaxed);
    }

    assert_eq!(indexed, hit_keys.len());
    assert_eq!(legacy_hits, hit_keys.len());
    assert_eq!(fast_1t_hits, hit_keys.len());
    assert_eq!(par_hits, hit_keys.len());
    eprintln!(
        "bench_synthetic (256 plain + 128 zstd + 128 miss): legacy={legacy_ms:.2} ms | warm_idx={idx_ms:.2} ms | fast_1t={fast_1t_ms:.2} ms ({:.2}x) | plain_2t={plain_2t_ms:.2} ms | batch_1t={:.2} | batch_2t={:.2} | batch_4t={:.2} | batch_8t={:.2}",
        legacy_ms / fast_1t_ms.max(0.001),
        par_ms_by_t[0].1,
        par_ms_by_t[1].1,
        par_ms_by_t[2].1,
        par_ms_by_t[3].1,
    );
}

#[test]
fn bench_real_binary_store_metadata_readonly() {
    let root = Path::new("/home/desu/.cache/victory/cache/vulkan-pipelines/binaries/c8d9cc73eadd5c4fd8328984a755dc42");
    if !root.is_dir() {
        return;
    }
    let drv = driver(0);
    let idx = KeyIndex::default();
    let t_idx = Instant::now();
    let count = idx.warm(drv, root, 8);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1e3;

    // Sample up to 256 real files strictly read-only.
    let mut sample = Vec::new();
    if let Ok(shards) = fs::read_dir(root) {
        'outer: for shard in shards.flatten() {
            let Ok(files) = fs::read_dir(shard.path()) else { continue };
            for file in files.flatten() {
                let p = file.path();
                if p.extension().is_some_and(|e| e == "bin") {
                    sample.push(p);
                    if sample.len() >= 256 {
                        break 'outer;
                    }
                }
            }
        }
    }
    if sample.is_empty() {
        return;
    }

    // Warm OS page cache first for apples-to-apples CPU/syscall comparison.
    let mut warm_bytes = 0u64;
    for p in &sample {
        let mut f = fs::File::open(p).unwrap();
        let meta = f.metadata().unwrap();
        let mut buf = Vec::with_capacity(meta.len() as usize);
        std::io::Read::read_to_end(&mut f, &mut buf).unwrap();
        warm_bytes += buf.len() as u64;
        std::hint::black_box(buf);
    }

    // Legacy read_to_end (best of 5 warm runs)
    let mut old_ms = f64::MAX;
    let mut old_bytes = 0u64;
    for _ in 0..5 {
        let t_old = Instant::now();
        let mut b = 0u64;
        for p in &sample {
            let mut f = fs::File::open(p).unwrap();
            let meta = f.metadata().unwrap();
            let mut buf = Vec::with_capacity(meta.len() as usize);
            std::io::Read::read_to_end(&mut f, &mut buf).unwrap();
            b += buf.len() as u64;
            std::hint::black_box(buf);
        }
        old_bytes = b;
        old_ms = old_ms.min(t_old.elapsed().as_secs_f64() * 1e3);
    }

    // Fast read_exact_into (single pass, no EOF probe, pooled buffer; best of 5 warm runs)
    let pool = ReadPool::new();
    let mut new_ms = f64::MAX;
    let mut new_bytes = 0u64;
    for _ in 0..5 {
        let t_new = Instant::now();
        let mut b = 0u64;
        let mut scratch = pool.take(256 * 1024);
        for p in &sample {
            let mut f = fs::File::open(p).unwrap();
            let len = f.metadata().unwrap().len() as usize;
            read_exact_into(&mut f, len, &mut scratch).unwrap();
            b += len as u64;
        }
        pool.put(scratch);
        new_bytes = b;
        new_ms = new_ms.min(t_new.elapsed().as_secs_f64() * 1e3);
    }
    assert_eq!(warm_bytes, old_bytes);

    // Verify real filename hex round-trip
    let sample_name = sample[0].file_stem().unwrap().to_str().unwrap();
    let key_bytes = KeyBytes::from_hex(sample_name).unwrap();
    assert_eq!(encode_hex_str(&key_bytes.bytes[..key_bytes.len as usize]), sample_name);
    assert_eq!(idx.contains(&drv, &key_bytes.bytes[..key_bytes.len as usize]), Some(true));
    assert_eq!(old_bytes, new_bytes);
    eprintln!(
        "bench_real_store (read-only, warm best-of-5): indexed={count} files in {idx_ms:.2} ms | sample={} files ({:.1} MiB): read_to_end={old_ms:.2} ms | pooled_read_exact={new_ms:.2} ms ({:.2}x)",
        sample.len(),
        old_bytes as f64 / (1024.0 * 1024.0),
        old_ms / new_ms.max(0.001),
    );
}
