//! Exhaustive parity tests and pinned-core (`taskset -c 0`) benchmarks for
//! `victory_blood::table_shared_v2` (W10-05).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use victory_blood::root_args::{RecentProbe, recent_probe, recent_victim};
use victory_blood::table_shared::{BloodTableShared, KEY_BUCKETS, Probe, SharedEntry};
use victory_blood::table_shared_ops::{TsoTex, validate_bucket_raw};
use victory_blood::table_shared_v2::{
    BloodTableSharedV2, EpochsVol, WidePut, WideTagIndex, anchor, recent_probe_line_raw,
    recent_victim_line_raw, supported, validate_epochs_vol_raw,
};

fn rng(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn bkt(key: u64) -> u16 {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as u16
}

fn mk(
    table: u64,
    fg: u32,
    digest: u32,
    mg: u64,
    frame: u64,
    len: u16,
    tex: &[(u16, u32)],
) -> SharedEntry {
    let mut e = SharedEntry {
        table,
        fill_gen: (u64::from(fg) << 32) | u64::from(digest),
        meaning_gen: mg,
        frame,
        len,
        tex_cnt: tex.len() as u16,
        digest,
        ..Default::default()
    };
    if let Some(&(b, ep)) = tex.first() {
        e.b0 = b;
        e.epoch0 = ep;
    }
    if let Some(&(b, ep)) = tex.get(1) {
        e.b1 = b;
        e.epoch1 = ep;
    }
    if let Some(&(b, ep)) = tex.get(2) {
        e.b2 = b;
        e.epoch2 = ep;
    }
    if let Some(&(b, ep)) = tex.get(3) {
        e.b3 = b;
        e.epoch3 = ep;
    }
    e
}

#[test]
fn tsv2_swiss_parity_and_wrap() {
    assert_ne!(anchor(), 0);
    if !supported() {
        eprintln!("skipping AVX2 test on unsupported CPU");
        return;
    }
    for log2 in [5u32, 6, 8, 12] {
        let mut v1 = BloodTableShared::with_log2(log2.max(6));
        let mut v2 = BloodTableSharedV2::with_log2(log2);
        let mut epochs = vec![0u32; KEY_BUCKETS];
        for (i, ep) in epochs.iter_mut().enumerate() {
            *ep = (i as u32).wrapping_mul(3).wrapping_add(1);
        }
        let mut oracle: HashMap<u64, SharedEntry> = HashMap::new();
        let mut seed = 0x517c_c1b7_2722_0a95u64 ^ u64::from(log2);
        let cap = v2.capacity();
        let limit = cap - (cap >> 3);

        for step in 0..8_000u64 {
            let table = 0x7000_0000u64 + (rng(&mut seed) % (cap as u64 * 2)) * 32;
            match rng(&mut seed) % 10 {
                0..=3 => {
                    let fg = 1 + (rng(&mut seed) % 4) as u32;
                    let digest = step as u32;
                    let mg = 1 + (rng(&mut seed) % 3);
                    let frame = 10 + (rng(&mut seed) % 3);
                    let tc = (rng(&mut seed) % 5) as usize;
                    let tex: Vec<(u16, u32)> = (0..tc)
                        .map(|j| {
                            let b = (rng(&mut seed) as usize % KEY_BUCKETS) as u16;
                            let ep = epochs[b as usize].wrapping_sub((j == 0 && step % 17 == 0) as u32);
                            (b, ep)
                        })
                        .collect();
                    let e = mk(table, fg, digest, mg, frame, (step % 64) as u16 + 1, &tex);
                    if v2.occupied() >= limit {
                        v2.clear();
                        oracle.clear();
                    }
                    v2.put(e);
                    if log2 >= 6 {
                        if v1.would_clear_on_put() {
                            v1.clear();
                        }
                        v1.put(e);
                    }
                    oracle.insert(table, e);
                }
                4 => {
                    let exp = oracle.remove(&table).is_some();
                    if exp {
                        assert!(v2.invalidate(table), "log2={log2} step={step}");
                    } else {
                        // Absent key returns false; invalidated key still present with fill_gen=0 returns true once.
                        let _ = v2.invalidate(table);
                    }
                    if log2 >= 6 {
                        let _ = v1.invalidate(table);
                    }
                    // After invalidate, probe must never hit.
                    let qfg = 1u64 << 32;
                    let got = unsafe { v2.probe_raw(table, qfg, 1, 10, epochs.as_ptr()) };
                    assert!(!matches!(got, Probe::Hit(..)), "log2={log2} step={step}");
                }
                _ => {
                    let fg = 1 + (rng(&mut seed) % 4);
                    let mg = 1 + (rng(&mut seed) % 3);
                    let frame = 10 + (rng(&mut seed) % 3);
                    let got = unsafe { v2.probe_raw(table, fg << 32, mg, frame, epochs.as_ptr()) };
                    let expected = match oracle.get(&table) {
                        None => None,
                        Some(e) => {
                            let ok = e.fill_gen != 0
                                && (e.fill_gen >> 32) == fg
                                && e.meaning_gen == mg
                                && (e.tex_cnt == 0 || e.frame == frame)
                                && (e.tex_cnt < 1 || epochs[e.b0 as usize] == e.epoch0)
                                && (e.tex_cnt < 2 || epochs[e.b1 as usize] == e.epoch1)
                                && (e.tex_cnt < 3 || epochs[e.b2 as usize] == e.epoch2)
                                && (e.tex_cnt < 4 || epochs[e.b3 as usize] == e.epoch3);
                            Some(if ok { Probe::Hit(e.len, e.digest) } else { Probe::Stale })
                        }
                    };
                    match expected {
                        Some(exp) => assert_eq!(got, exp, "log2={log2} step={step} table={table:#x}"),
                        None => assert!(!matches!(got, Probe::Hit(..)), "log2={log2} step={step}"),
                    }
                }
            }
        }
    }
}

#[test]
fn tsv2_wide_tag_index_tombstone_chains() {
    if !supported() {
        return;
    }
    for log2 in [5u32, 6, 8, 9] {
        let mut idx = WideTagIndex::with_log2(log2);
        let mut live: HashSet<u64> = HashSet::new();
        let mut slot_of: HashMap<u64, usize> = HashMap::new();
        let mut seed = 0xdead_beef_cafe_babeu64 ^ u64::from(log2);
        let keyspace = (idx.capacity() * 2) as u64;

        for step in 0..25_000u64 {
            let table = 0x8000_0000u64 + (rng(&mut seed) % keyspace) * 32;
            match rng(&mut seed) % 10 {
                0..=4 => {
                    let cleared = idx.needs_clear_before_put();
                    let res = idx.put(table).expect("put must succeed");
                    if cleared {
                        live.clear();
                        slot_of.clear();
                    }
                    let slot = match res {
                        WidePut::Updated(s) => {
                            assert!(live.contains(&table), "log2={log2} step={step}");
                            assert_eq!(slot_of.get(&table), Some(&s));
                            s
                        }
                        WidePut::InsertedEmpty(s) | WidePut::ReusedTombstone(s) => {
                            assert!(!live.contains(&table), "log2={log2} step={step}");
                            s
                        }
                    };
                    live.insert(table);
                    slot_of.insert(table, slot);
                    assert_eq!(idx.find(table), Some(slot));
                }
                5..=7 => {
                    let got = idx.remove(table);
                    if live.remove(&table) {
                        assert_eq!(got, slot_of.remove(&table));
                    } else {
                        assert_eq!(got, None);
                    }
                    assert_eq!(idx.find(table), None);
                }
                _ => {
                    assert_eq!(idx.find(table), slot_of.get(&table).copied(), "log2={log2} step={step}");
                }
            }
        }
    }
}

#[test]
fn tsv2_validate_epochs_vol_exhaustive() {
    if !supported() {
        return;
    }
    let mut epochs = vec![0u32; KEY_BUCKETS];
    for (i, ep) in epochs.iter_mut().enumerate() {
        *ep = (i as u32).wrapping_mul(11).wrapping_add(5);
    }
    for n in 0..=40usize {
        let mut tex: Vec<TsoTex> = (0..n)
            .map(|i| {
                let k = 0x3000_0000 + (i as u64) * 0x1040;
                let b = bkt(k);
                TsoTex { key: k, epoch: epochs[b as usize], volatile: 0, pad: 0, bucket: b }
            })
            .collect();
        let got = unsafe { validate_epochs_vol_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) };
        assert_eq!(got, EpochsVol::ValidClean, "n={n}");

        for vpos in 0..n {
            tex[vpos].volatile = 1;
            let got = unsafe { validate_epochs_vol_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) };
            assert_eq!(got, EpochsVol::ValidVolatile, "n={n} vpos={vpos}");
            tex[vpos].volatile = 0;
        }
        for spos in 0..n {
            let b = tex[spos].bucket as usize;
            epochs[b] = epochs[b].wrapping_add(1);
            let got = unsafe { validate_epochs_vol_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) };
            assert_eq!(got, EpochsVol::Stale, "n={n} spos={spos}");
            epochs[b] = epochs[b].wrapping_sub(1);
        }
    }
}

#[repr(C, align(64))]
struct TestSet {
    keys: [u64; 4],
    frames: [u32; 4],
}

#[test]
fn tsv2_recent_line_matches_root_args_and_scalar() {
    if !supported() {
        return;
    }
    const TABLE_MASK: u64 = (1 << 35) - 1;
    let mut seed = 0x1234_9876_abcd_ef01u64;
    for _ in 0..50_000u64 {
        let mut set = TestSet { keys: [0; 4], frames: [0; 4] };
        let frame = rng(&mut seed) as u32;
        let query_tbl = (rng(&mut seed) % 8) + 1;
        let query_fill = (rng(&mut seed) % 4) + 1;
        let key = query_tbl | (query_fill << 35);
        for w in 0..4 {
            let kind = rng(&mut seed) % 5;
            set.keys[w] = match kind {
                0 => 0,
                1 => key,
                2 => query_tbl | (((query_fill % 4) + 1) << 35),
                _ => ((rng(&mut seed) % 8) + 1) | (((rng(&mut seed) % 4) + 1) << 35),
            };
            set.frames[w] = frame.wrapping_sub((rng(&mut seed) % 500) as u32);
        }
        let ptr = (&raw const set).cast::<u8>();
        let got_probe = unsafe { recent_probe_line_raw(ptr, key, frame) };
        let old_probe = recent_probe(&set.keys, &set.frames, key, frame);
        assert_eq!(got_probe, old_probe, "keys={:?} frames={:?} key={key:#x} frame={frame}", set.keys, set.frames);

        let got_victim = unsafe { recent_victim_line_raw(ptr, key, frame) };
        let old_victim = recent_victim(&set.keys, &set.frames, key, frame);
        assert_eq!(got_victim, old_victim);

        // Cross-check scalar definition.
        let mut best = (0usize, 0u64);
        let mut found = None;
        for w in 0..4 {
            let k = set.keys[w];
            let score = if (k ^ key) & TABLE_MASK == 0 {
                found = Some(w);
                break;
            } else if k == 0 {
                u64::MAX
            } else {
                1 + u64::from(frame.wrapping_add(16).wrapping_sub(set.frames[w]))
            };
            if score > best.1 {
                best = (w, score);
            }
        }
        let scalar_victim = found.unwrap_or(best.0);
        assert_eq!(got_victim, scalar_victim);
        let mut refilled = false;
        let mut scalar_probe = RecentProbe::Absent(scalar_victim);
        for (w, &k) in set.keys.iter().enumerate() {
            if k == key {
                scalar_probe = RecentProbe::Hit(w);
                break;
            } else if (k ^ key) & TABLE_MASK == 0 {
                refilled = true;
            }
        }
        if !matches!(scalar_probe, RecentProbe::Hit(..)) && refilled {
            scalar_probe = RecentProbe::Refilled(scalar_victim);
        }
        assert_eq!(got_probe, scalar_probe);
    }
}

#[test]
#[ignore = "timing: run pinned with taskset -c 0"]
fn bench_table_shared_v2() {
    if !supported() {
        return;
    }
    let epochs = vec![7u32; KEY_BUCKETS];
    let n_live = 256usize;
    let n_absent = 1024usize;
    let mut v1 = BloodTableShared::with_log2(12);
    let mut v2 = BloodTableSharedV2::with_log2(12);
    let mut rust_map: HashMap<u64, SharedEntry> = HashMap::with_capacity(4096);
    let mut live_keys = Vec::with_capacity(n_live);
    for i in 0..n_live {
        let k = 0x7000_0000 + (i as u64) * 128;
        live_keys.push(k);
        let e = mk(k, 3, i as u32, 9, 42, 16, &[(i as u16 * 17, 7), (i as u16 * 31, 7)]);
        v1.put(e);
        v2.put(e);
        rust_map.insert(k, e);
    }
    let absent_keys: Vec<u64> = (0..n_absent).map(|i| 0x9000_0000 + (i as u64) * 128).collect();
    let iters = 2_000_000usize;

    let bench = |name: &str, mut f: Box<dyn FnMut(usize) -> u64>| {
        let mut sink = 0u64;
        for i in 0..50_000 {
            sink = sink.wrapping_add(f(i));
        }
        let t0 = Instant::now();
        for i in 0..iters {
            sink = sink.wrapping_add(f(i));
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!("{name:42}: {ns:6.2} ns/op (sink={sink:#x})");
    };

    // 1. SwissTable hit
    bench("Swiss hit Rust HashMap", Box::new(|i| {
        let k = live_keys[i & (n_live - 1)];
        rust_map.get(&k).map_or(0, |e| e.digest as u64)
    }));
    bench("Swiss hit v1 (16-way Blood)", Box::new(|i| {
        let k = live_keys[i & (n_live - 1)];
        match unsafe { v1.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
    bench("Swiss hit v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = live_keys[i & (n_live - 1)];
        match unsafe { v2.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));

    // 2. SwissTable absent
    bench("Swiss absent Rust HashMap", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        rust_map.get(&k).map_or(0, |e| e.digest as u64)
    }));
    bench("Swiss absent v1 (16-way Blood)", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        match unsafe { v1.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
    bench("Swiss absent v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        match unsafe { v2.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));

    // 3. Wide tag lookup: 2-way scalar vs 32-way AVX2 vpmovmskb
    let mut wide_tags = [0u64; 256];
    let mut wide_v2 = WideTagIndex::with_log2(9);
    for &k in &live_keys {
        let set = (((k >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 57) as usize * 2;
        if wide_tags[set] == 0 {
            wide_tags[set] = k;
        } else {
            wide_tags[set + 1] = k;
        }
        wide_v2.put(k);
    }
    bench("Wide hit 2-way scalar tags[256]", Box::new(|i| {
        let k = live_keys[i & (n_live - 1)];
        let set = (((k >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 57) as usize * 2;
        if wide_tags[set] == k { set as u64 } else if wide_tags[set + 1] == k { (set + 1) as u64 } else { 0 }
    }));
    bench("Wide hit v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = live_keys[i & (n_live - 1)];
        wide_v2.find(k).unwrap_or(0) as u64
    }));
    bench("Wide miss 2-way scalar tags[256]", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        let set = (((k >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 57) as usize * 2;
        if wide_tags[set] == k { set as u64 } else if wide_tags[set + 1] == k { (set + 1) as u64 } else { 0 }
    }));
    bench("Wide miss v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        wide_v2.find(k).unwrap_or(0) as u64
    }));

    // 4. Validate epochs (+ volatile)
    let tex16: Vec<TsoTex> = (0..16)
        .map(|i| TsoTex { key: 0x1000 + i * 64, epoch: 7, volatile: 0, pad: 0, bucket: (i * 19) as u16 })
        .collect();
    bench("Epochs+vol 16 Rust scalar", Box::new(|_| {
        let ok = !tex16.iter().any(|t| unsafe {
            std::sync::atomic::AtomicU32::from_ptr(epochs.as_ptr().add(t.bucket as usize).cast_mut())
                .load(std::sync::atomic::Ordering::Acquire) != t.epoch
        });
        let vol = tex16.iter().any(|t| t.volatile != 0);
        u64::from(ok) + u64::from(vol)
    }));
    bench("Epochs+vol 16 v1 ops + Rust vol", Box::new(|_| {
        let ok = unsafe { validate_bucket_raw(tex16.as_ptr(), tex16.len(), epochs.as_ptr()) };
        let vol = tex16.iter().any(|t| t.volatile != 0);
        u64::from(ok) + u64::from(vol)
    }));
    bench("Epochs+vol 16 v2 fused Blood", Box::new(|_| {
        match unsafe { validate_epochs_vol_raw(tex16.as_ptr(), tex16.len(), epochs.as_ptr()) } {
            EpochsVol::Stale => 0,
            EpochsVol::ValidClean => 1,
            EpochsVol::ValidVolatile => 2,
        }
    }));

    // 5. Recent 4-way probe (miss + victim oldest way — dominant 3.88M live path!)
    let mut sets = Vec::with_capacity(256);
    for i in 0..256u64 {
        sets.push(TestSet {
            keys: [1 + i * 4, 2 + i * 4, 3 + i * 4, 4 + i * 4],
            frames: [10, 8, 5, 11],
        });
    }
    let query_miss = 0x5000u64 | (3u64 << 35);
    let query_hit = (3 + 17 * 4) as u64;
    const TM: u64 = (1 << 35) - 1;
    bench("Recent miss Rust scalar", Box::new(|i| {
        let s = &sets[i & 255];
        let mut best = (0usize, 0u64);
        for w in 0..4 {
            let k = s.keys[w];
            if (k ^ query_miss) & TM == 0 { return w as u64; }
            let sc = if k == 0 { u64::MAX } else { 1 + u64::from(12u32.wrapping_add(16).wrapping_sub(s.frames[w])) };
            if sc > best.1 { best = (w, sc); }
        }
        best.0 as u64
    }));
    bench("Recent miss root_args (v1 Blood)", Box::new(|i| {
        let s = &sets[i & 255];
        match recent_probe(&s.keys, &s.frames, query_miss, 12) {
            RecentProbe::Hit(w) | RecentProbe::Refilled(w) | RecentProbe::Absent(w) => w as u64,
        }
    }));
    bench("Recent miss tsv2 (1-ptr pure-GPR)", Box::new(|i| {
        let s = &sets[i & 255];
        match unsafe { recent_probe_line_raw((&raw const *s).cast::<u8>(), query_miss, 12) } {
            RecentProbe::Hit(w) | RecentProbe::Refilled(w) | RecentProbe::Absent(w) => w as u64,
        }
    }));
    bench("Recent hit root_args (v1 Blood)", Box::new(|_| {
        let s = &sets[17];
        match recent_probe(&s.keys, &s.frames, query_hit, 12) {
            RecentProbe::Hit(w) => w as u64,
            _ => 9,
        }
    }));
    bench("Recent hit tsv2 (1-ptr pure-GPR)", Box::new(|_| {
        let s = &sets[17];
        match unsafe { recent_probe_line_raw((&raw const *s).cast::<u8>(), query_hit, 12) } {
            RecentProbe::Hit(w) => w as u64,
            _ => 9,
        }
    }));
    bench("Recent victim root_args (v1 Blood)", Box::new(|i| {
        let s = &sets[i & 255];
        recent_victim(&s.keys, &s.frames, query_miss, 12) as u64
    }));
    bench("Recent victim tsv2 (1-ptr pure-GPR)", Box::new(|i| {
        let s = &sets[i & 255];
        unsafe { recent_victim_line_raw((&raw const *s).cast::<u8>(), query_miss, 12) as u64 }
    }));

    // 6. SwissTable at 82% load factor (realistic probe chains)
    let mut hi_v1 = BloodTableShared::with_log2(12);
    let mut hi_v2 = BloodTableSharedV2::with_log2(12);
    let mut hi_rust: HashMap<u64, SharedEntry> = HashMap::with_capacity(4096);
    let hi_n = 3400usize;
    let mut hi_keys = Vec::with_capacity(hi_n);
    for i in 0..hi_n {
        let k = 0x7100_0000 + (i as u64) * 32;
        hi_keys.push(k);
        let e = mk(k, 3, i as u32, 9, 42, 16, &[(i as u16 * 17, 7)]);
        hi_v1.put(e);
        hi_v2.put(e);
        hi_rust.insert(k, e);
    }
    bench("Swiss 83% hit Rust HashMap", Box::new(|i| {
        let k = hi_keys[i % hi_n];
        hi_rust.get(&k).map_or(0, |e| e.digest as u64)
    }));
    bench("Swiss 83% hit v1 (16-way Blood)", Box::new(|i| {
        let k = hi_keys[i % hi_n];
        match unsafe { hi_v1.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
    bench("Swiss 83% hit v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = hi_keys[i % hi_n];
        match unsafe { hi_v2.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
    bench("Swiss 83% absent v1 (16-way Blood)", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        match unsafe { hi_v1.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
    bench("Swiss 83% absent v2 (32-way AVX2 vpmovmskb)", Box::new(|i| {
        let k = absent_keys[i & (n_absent - 1)];
        match unsafe { hi_v2.probe_raw(k, 3u64 << 32, 9, 42, epochs.as_ptr()) } {
            Probe::Hit(_, d) => d as u64,
            _ => 0,
        }
    }));
}
