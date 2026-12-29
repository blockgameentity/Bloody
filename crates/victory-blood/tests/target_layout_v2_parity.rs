//! Exhaustive + fuzz parity tests and pinned-core Rust-vs-Blood benchmarks for
//! `blood/kernels/target_layout_v2.blood` (W10-06).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::time::Instant;

use victory_blood::target_layout_v2::{
    CommitParams, DiffResult, InsertSlot, SeenCheck, SubresScan, TL2_CTRL_DELETED, TL2_CTRL_EMPTY,
    TL2_GROUP_WIDTH, TL2_NOT_FOUND, anchor, check_seen_batch, commit_merge_batch,
    diff_layouts_u8, diff_masks_u8, diff_meta_u8x32, effective_writers_batch, enabled,
    insert_probe, lookup_batch, pack_meta, probe_slot, scan_handle_u64x4, scan_subres_dirty_u8,
    supported, tl2_h2, tl2_hash, unpack_meta,
};

#[derive(Clone, Copy, Default)]
struct HandleHasher(u64);
impl Hasher for HandleHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        let m = u128::from(self.0 ^ v) * u128::from(0x9e37_79b9_7f4a_7c15_u64);
        self.0 = m as u64 ^ (m >> 64) as u64;
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
}
type HandleMap<V> = HashMap<u64, V, BuildHasherDefault<HandleHasher>>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, hi: u64) -> u64 {
        if hi == 0 { 0 } else { self.next() % hi }
    }
}

struct FlatTable {
    ctrl: Vec<u8>,
    keys: Vec<u64>,
    meta: Vec<u64>,
    ce: Vec<u64>,
    ge: Vec<u64>,
    mask: u64,
    occupied: usize,
    live: usize,
}

impl FlatTable {
    fn new(cap: usize) -> Self {
        let cap = cap.max(TL2_GROUP_WIDTH).next_power_of_two();
        Self {
            ctrl: vec![TL2_CTRL_EMPTY; cap + TL2_GROUP_WIDTH],
            keys: vec![0; cap],
            meta: vec![0; cap],
            ce: vec![0; cap],
            ge: vec![0; cap],
            mask: (cap - 1) as u64,
            occupied: 0,
            live: 0,
        }
    }

    fn cap(&self) -> usize {
        (self.mask + 1) as usize
    }

    fn max_occupied(&self) -> usize {
        (self.cap() * 7) / 8
    }

    fn set_ctrl(&mut self, slot: usize, val: u8) {
        let cap = self.cap();
        self.ctrl[slot] = val;
        if slot < TL2_GROUP_WIDTH {
            self.ctrl[slot + cap] = val;
        }
    }

    fn insert(&mut self, key: u64, meta: u64, ce: u64, ge: u64) {
        let h2 = tl2_h2(tl2_hash(key));
        let Some(pos) = insert_probe(&self.ctrl, &self.keys, self.mask, key) else {
            panic!("table full");
        };
        match pos {
            InsertSlot::Existing(slot) => {
                self.meta[slot] = meta;
                self.ce[slot] = ce;
                self.ge[slot] = ge;
            }
            InsertSlot::Vacant(slot) => {
                if self.ctrl[slot] == TL2_CTRL_EMPTY {
                    self.occupied += 1;
                }
                self.live += 1;
                self.set_ctrl(slot, h2);
                self.keys[slot] = key;
                self.meta[slot] = meta;
                self.ce[slot] = ce;
                self.ge[slot] = ge;
            }
        }
    }

    fn remove(&mut self, key: u64) -> bool {
        if let Some(slot) = probe_slot(&self.ctrl, &self.keys, self.mask, key) {
            self.set_ctrl(slot, TL2_CTRL_DELETED);
            self.live -= 1;
            true
        } else {
            false
        }
    }
}

fn ref_effective_writer(layout: i32, writer: u8, ce: u64, ge: u64, now_ce: u64, now_ge: u64) -> u8 {
    if layout == 0 {
        return 0;
    }
    let mut w = writer;
    if layout == 1 || layout == 5 {
        if now_ce > ce {
            w |= 4;
        }
        if now_ge > ge {
            w |= 16;
        }
    }
    w
}

#[test]
fn anchor_and_feature_gate() {
    assert_ne!(anchor(), 0);
    if supported() {
        let _ = enabled();
    }
}

#[test]
fn swisstable_probe_insert_delete_and_batch_parity() {
    let mut rng = Rng(0x1020_3040_5060_7080);
    for &cap in &[32usize, 64, 128, 512, 2048] {
        let mut ft = FlatTable::new(cap);
        let mut ref_map: HandleMap<(u64, u64, u64)> = HandleMap::default();
        let target_inserts = (cap * 3) / 4;
        for i in 0..target_inserts {
            let k = if i % 5 == 0 {
                0x7f00_0000_0000 + (i as u64) * 4096
            } else {
                rng.next()
            };
            let meta = pack_meta((rng.range(10)) as i32, rng.range(64) as u8);
            let ce = rng.range(100);
            let ge = rng.range(100);
            ft.insert(k, meta, ce, ge);
            ref_map.insert(k, (meta, ce, ge));
        }

        // Delete ~25% to exercise tombstones across mirrored wraparound groups.
        let all_keys: Vec<u64> = ref_map.keys().copied().collect();
        for (idx, &k) in all_keys.iter().enumerate() {
            if idx % 4 == 0 {
                assert!(ft.remove(k));
                ref_map.remove(&k);
            }
        }

        // Verify every live key and random absent keys.
        let mut queries = Vec::with_capacity(all_keys.len() + 64);
        queries.extend_from_slice(&all_keys);
        for i in 0..64 {
            queries.push(0xdead_0000_0000_0000 ^ rng.next() ^ i);
        }
        let mut out_slots = vec![0u64; queries.len()];
        let hits = lookup_batch(&ft.ctrl, &ft.keys, ft.mask, &queries, &mut out_slots).unwrap();
        let mut ref_hits = 0usize;
        for (i, &q) in queries.iter().enumerate() {
            let single = probe_slot(&ft.ctrl, &ft.keys, ft.mask, q);
            match ref_map.get(&q) {
                Some(&(m, ce, ge)) => {
                    ref_hits += 1;
                    let slot = single.unwrap_or_else(|| panic!("cap={cap} missed key {q:#x}"));
                    assert_eq!(out_slots[i], slot as u64);
                    assert_eq!(ft.keys[slot], q);
                    assert_eq!((ft.meta[slot], ft.ce[slot], ft.ge[slot]), (m, ce, ge));
                }
                None => {
                    assert_eq!(single, None);
                    assert_eq!(out_slots[i], TL2_NOT_FOUND);
                }
            }
        }
        assert_eq!(hits, ref_hits);
    }
}

#[test]
fn diff_layouts_masks_meta_and_subres_fuzz_parity() {
    let mut rng = Rng(0xcafe_babe_d00d_f00d);
    for &n in &[0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 513, 2048] {
        let mut a = vec![0u8; n];
        let mut b = vec![0u8; n];
        for i in 0..n {
            let v = (rng.range(9)) as u8;
            a[i] = v;
            b[i] = if rng.range(7) == 0 { v.wrapping_add(1) } else { v };
        }
        let mut out_idx = vec![0u32; n];
        let ref_idx: Vec<u32> = (0..n).filter(|&i| a[i] != b[i]).map(|i| i as u32).collect();
        let res = diff_layouts_u8(&a, &b, &mut out_idx).unwrap();
        assert_eq!(res, DiffResult { total: ref_idx.len(), written: ref_idx.len() });
        assert_eq!(&out_idx[..res.written], ref_idx.as_slice());

        // Truncated output buffer test.
        let cap_out = n.min(5);
        let mut small = vec![0u32; cap_out];
        let res_small = diff_layouts_u8(&a, &b, &mut small).unwrap();
        assert_eq!(res_small.total, ref_idx.len());
        assert_eq!(res_small.written, ref_idx.len().min(cap_out));
        assert_eq!(&small[..res_small.written], &ref_idx[..res_small.written]);

        // Bitmask parity.
        let words = n.div_ceil(64);
        let mut bits = vec![0xaaaa_aaaa_aaaa_aaaa_u64; words];
        let cnt = diff_masks_u8(&a, &b, &mut bits).unwrap();
        assert_eq!(cnt, ref_idx.len());
        let mut ref_bits = vec![0u64; words];
        for &i in &ref_idx {
            ref_bits[(i as usize) >> 6] |= 1u64 << (i & 63);
        }
        assert_eq!(bits, ref_bits);

        // Packed meta diff parity.
        let mut ma = vec![0u64; n];
        let mut mb = vec![0u64; n];
        for i in 0..n {
            ma[i] = pack_meta(a[i] as i32, (i & 31) as u8);
            mb[i] = pack_meta(b[i] as i32, if rng.range(11) == 0 { 63 } else { (i & 31) as u8 });
        }
        let ref_meta: Vec<u32> = (0..n).filter(|&i| ma[i] != mb[i]).map(|i| i as u32).collect();
        let rm = diff_meta_u8x32(&ma, &mb, &mut out_idx).unwrap();
        assert_eq!(rm, DiffResult { total: ref_meta.len(), written: ref_meta.len() });
        assert_eq!(&out_idx[..rm.written], ref_meta.as_slice());

        // Subresource hazard scan parity (both bitmask and scan-only modes).
        let expected = 1u8;
        let ref_dirty: Vec<usize> = (0..n).filter(|&i| a[i] != expected).collect();
        let ref_first = ref_dirty.first().copied().unwrap_or(n);
        let mut sbits = vec![0x5555_5555_5555_5555_u64; words];
        let s1 = scan_subres_dirty_u8(&a, expected, Some(&mut sbits)).unwrap();
        let s2 = scan_subres_dirty_u8(&a, expected, None).unwrap();
        assert_eq!(s1, SubresScan { first_dirty: ref_first, dirty_count: ref_dirty.len() });
        assert_eq!(s2, s1);
        let mut ref_sbits = vec![0u64; words];
        for &i in &ref_dirty {
            ref_sbits[i >> 6] |= 1u64 << (i & 63);
        }
        assert_eq!(sbits, ref_sbits);

        // Scan handle u64x4 parity.
        let keys: Vec<u64> = (0..n).map(|i| 0x1000_0000 + (i as u64) * 37).collect();
        if n > 0 {
            for &pos in &[0, n / 2, n - 1] {
                assert_eq!(scan_handle_u64x4(&keys, keys[pos]), Some(pos));
            }
        }
        assert_eq!(scan_handle_u64x4(&keys, 0x9999_9999), None);
    }
}

#[test]
fn effective_writers_check_seen_and_commit_merge_parity() {
    let mut rng = Rng(0xfeed_face_cafe_0001);
    let mut ft = FlatTable::new(512);
    let mut ref_map: HandleMap<(i32, u8, u64, u64)> = HandleMap::default();
    for i in 0..300u64 {
        let k = if i == 0 { 0 } else { 0x7f10_0000_0000 + i * 256 };
        let layout = (rng.range(7)) as i32;
        let writer = (rng.range(64)) as u8;
        let ce = rng.range(20);
        let ge = rng.range(20);
        ft.insert(k, pack_meta(layout, writer), ce, ge);
        ref_map.insert(k, (layout, writer, ce, ge));
    }

    let now_ce = 12u64;
    let now_ge = 15u64;
    let mut out_eff = vec![0u8; ft.cap()];
    let cnt = effective_writers_batch(&ft.meta, &ft.ce, &ft.ge, now_ce, now_ge, &mut out_eff).unwrap();
    assert_eq!(cnt, ft.cap());
    for i in 0..ft.cap() {
        let (l, w) = unpack_meta(ft.meta[i]);
        assert_eq!(out_eff[i], ref_effective_writer(l, w, ft.ce[i], ft.ge[i], now_ce, now_ge));
    }

    // Build exact seen queries matching current state.
    let mut q_keys = Vec::new();
    let mut q_seen = Vec::new();
    for (&k, &(l, w, ce, ge)) in &ref_map {
        q_keys.push(k);
        let eff = ref_effective_writer(l, w, ce, ge, now_ce, now_ge);
        q_seen.push(pack_meta(l, eff));
    }
    // Include absent handle expecting (UNDEFINED=0, NONE=0).
    q_keys.push(0xaaaa_bbbb_cccc_dddd);
    q_seen.push(pack_meta(0, 0));

    assert_eq!(
        check_seen_batch(&ft.ctrl, &ft.keys, &ft.meta, &ft.ce, &ft.ge, ft.mask, now_ce, now_ge, &q_keys, &q_seen),
        SeenCheck::Match
    );
    // Mutate one expected writer -> must report Mismatch.
    let last = q_seen.len() - 1;
    q_seen[last] = pack_meta(1, 4);
    assert_eq!(
        check_seen_batch(&ft.ctrl, &ft.keys, &ft.meta, &ft.ce, &ft.ge, ft.mask, now_ce, now_ge, &q_keys, &q_seen),
        SeenCheck::Mismatch
    );

    // Commit merge with skip_zero + epoch rebase.
    let src_keys = vec![0u64, 0x7f10_0000_0100, 0x7f99_0000_0001, 0x7f99_0000_0002];
    let src_meta = vec![pack_meta(1, 4), pack_meta(5, 8), pack_meta(1, 2), pack_meta(3, 1)];
    let src_ce = vec![15, 10, 14, 5]; // last entry has ce < plan_ce=10 -> skipped!
    let src_ge = vec![15, 12, 16, 12];
    let params = CommitParams {
        skip_zero: true,
        rebase: Some((10, 10, 50, 60)),
    };
    let max_occ = ft.max_occupied();
    let merged = commit_merge_batch(
        &mut ft.ctrl, &mut ft.keys, &mut ft.meta, &mut ft.ce, &mut ft.ge, ft.mask,
        &src_keys, &src_meta, &src_ce, &src_ge, params, &mut ft.occupied, max_occ,
    )
    .unwrap();
    assert_eq!(merged, 2); // index 1 (update) and index 2 (new); index 0 skipped (zero), index 3 skipped (ce<10)
    let s1 = probe_slot(&ft.ctrl, &ft.keys, ft.mask, 0x7f10_0000_0100).unwrap();
    assert_eq!((ft.meta[s1], ft.ce[s1], ft.ge[s1]), (pack_meta(5, 8), 50, 62));
    let s2 = probe_slot(&ft.ctrl, &ft.keys, ft.mask, 0x7f99_0000_0001).unwrap();
    assert_eq!((ft.meta[s2], ft.ce[s2], ft.ge[s2]), (pack_meta(1, 2), 54, 66));
    assert_eq!(probe_slot(&ft.ctrl, &ft.keys, ft.mask, 0x7f99_0000_0002), None);
}

#[test]
fn pinned_core_benchmarks_rust_vs_blood() {
    let mut rng = Rng(0x2026_1229_0010_0006);
    println!("\n=== W10-06 target_layout_v2 Benchmark (Rust vs Blood AVX2) ===");
    for &live in &[16usize, 64, 256, 1024, 2048] {
        let cap = (live * 2).max(32).next_power_of_two();
        let mut ft = FlatTable::new(cap);
        let mut hmap: HandleMap<(u64, u64, u64)> = HandleMap::with_capacity_and_hasher(cap, Default::default());
        let mut keys = Vec::with_capacity(live);
        for i in 0..live {
            let k = 0x7f00_0000_0000 + (i as u64) * 4096;
            let meta = pack_meta((i % 6) as i32, (1 << (i % 5)) as u8);
            ft.insert(k, meta, i as u64, i as u64);
            hmap.insert(k, (meta, i as u64, i as u64));
            keys.push(k);
        }
        let q_len = 256usize;
        let queries: Vec<u64> = (0..q_len)
            .map(|i| {
                if i % 4 == 0 {
                    0xdead_0000 + i as u64
                } else {
                    keys[rng.range(live as u64) as usize]
                }
            })
            .collect();
        let mut out_slots = vec![0u64; q_len];
        let iters = (4000usize).max(200_000 / q_len);

        // 1. Lookup batch: HandleMap vs Blood SwissTable batch
        let t0 = Instant::now();
        let mut acc_r = 0usize;
        for _ in 0..iters { for &q in &queries { if hmap.contains_key(&q) { acc_r += 1; } } }
        let rust_lookup_ns = t0.elapsed().as_nanos() as f64 / (iters as f64);
        let t1 = Instant::now();
        let mut acc_b = 0usize;
        for _ in 0..iters { acc_b += lookup_batch(&ft.ctrl, &ft.keys, ft.mask, &queries, &mut out_slots).unwrap(); }
        let blood_lookup_ns = t1.elapsed().as_nanos() as f64 / (iters as f64);
        assert_eq!(black_box(acc_r), black_box(acc_b));

        // 2. Single lookup: HandleMap vs Blood single probe vs u64x4 scan
        let s_iters = 50_000usize;
        let t2 = Instant::now();
        let mut sr = 0usize;
        for it in 0..s_iters { if hmap.contains_key(&queries[it & (q_len - 1)]) { sr += 1; } }
        let rust_single_ns = t2.elapsed().as_nanos() as f64 / (s_iters as f64);
        let t3 = Instant::now();
        let mut sb = 0usize;
        for it in 0..s_iters { if probe_slot(&ft.ctrl, &ft.keys, ft.mask, queries[it & (q_len - 1)]).is_some() { sb += 1; } }
        let blood_single_ns = t3.elapsed().as_nanos() as f64 / (s_iters as f64);
        assert_eq!(black_box(sr), black_box(sb));
        let scan_ns = if live <= 256 {
            let t4 = Instant::now();
            let mut ss = 0usize;
            for it in 0..s_iters { if scan_handle_u64x4(&keys, queries[it & (q_len - 1)]).is_some() { ss += 1; } }
            assert_eq!(black_box(ss), black_box(sr));
            t4.elapsed().as_nanos() as f64 / (s_iters as f64)
        } else { 0.0 };

        // 3. Layout diff u8 (sparse ~2% dirty)
        let old_l: Vec<u8> = (0..live).map(|i| (i % 6) as u8).collect();
        let mut new_l = old_l.clone();
        for i in (0..live).step_by(48) { new_l[i] = new_l[i].wrapping_add(1); }
        let mut out_idx = vec![0u32; live];
        let mut out_bits = vec![0u64; live.div_ceil(64)];
        let d_iters = 20_000usize;
        let t5 = Instant::now();
        let mut dr = 0usize;
        for _ in 0..d_iters {
            let mut w = 0usize;
            for i in 0..live { if old_l[i] != new_l[i] { out_idx[w] = i as u32; w += 1; } }
            dr += black_box(w);
        }
        let rust_diff_ns = t5.elapsed().as_nanos() as f64 / (d_iters as f64);
        let t6 = Instant::now();
        let mut db = 0usize;
        for _ in 0..d_iters { db += diff_layouts_u8(&old_l, &new_l, &mut out_idx).unwrap().written; }
        let blood_diff_ns = t6.elapsed().as_nanos() as f64 / (d_iters as f64);
        assert_eq!(black_box(dr), black_box(db));
        let t7 = Instant::now();
        let mut mb = 0usize;
        for _ in 0..d_iters { mb += diff_masks_u8(&old_l, &new_l, &mut out_bits).unwrap(); }
        let blood_mask_ns = t7.elapsed().as_nanos() as f64 / (d_iters as f64);
        assert_eq!(black_box(dr), black_box(mb));

        // 4. Subresource dirty scan (uniform = common case)
        let subres = vec![1u8; live];
        let t8 = Instant::now();
        let mut sc_r = 0usize;
        for _ in 0..d_iters { sc_r += black_box(subres.iter().position(|&x| x != 1).unwrap_or(live)); }
        let rust_sub_ns = t8.elapsed().as_nanos() as f64 / (d_iters as f64);
        let t9 = Instant::now();
        let mut sc_b = 0usize;
        for _ in 0..d_iters { sc_b += scan_subres_dirty_u8(&subres, 1, None).unwrap().first_dirty; }
        let blood_sub_ns = t9.elapsed().as_nanos() as f64 / (d_iters as f64);
        assert_eq!(black_box(sc_r), black_box(sc_b));

        // 5. Lookahead check_seen_batch (64 reads)
        let n_seen = live.min(64);
        let q_seen_keys: Vec<u64> = keys[..n_seen].to_vec();
        let q_seen_vals: Vec<u64> = q_seen_keys.iter().map(|k| {
            let &(m, ce, ge) = hmap.get(k).unwrap();
            let (l, w) = unpack_meta(m);
            pack_meta(l, ref_effective_writer(l, w, ce, ge, 9999, 9999))
        }).collect();
        let c_iters = 10_000usize;
        let t10 = Instant::now();
        let mut cr = 0usize;
        for _ in 0..c_iters {
            let mut ok = true;
            for i in 0..n_seen {
                let (m, ce, ge) = hmap.get(&q_seen_keys[i]).copied().unwrap_or((0, 0, 0));
                let (l, w) = unpack_meta(m);
                let eff = ref_effective_writer(l, w, ce, ge, 9999, 9999);
                if pack_meta(l, eff) != q_seen_vals[i] { ok = false; break;
                }
            }
            cr += usize::from(ok);
        }
        let rust_check_ns = t10.elapsed().as_nanos() as f64 / (c_iters as f64);

        let t11 = Instant::now();
        let mut cb = 0usize;
        for _ in 0..c_iters {
            cb += usize::from(
                check_seen_batch(
                    &ft.ctrl, &ft.keys, &ft.meta, &ft.ce, &ft.ge, ft.mask, 9999, 9999, &q_seen_keys,
                    &q_seen_vals,
                ) == SeenCheck::Match,
            );
        }
        let blood_check_ns = t11.elapsed().as_nanos() as f64 / (c_iters as f64);
        assert_eq!(black_box(cr), black_box(cb));

        println!(
            "live={live:4} | batch256: R={rust_lookup_ns:6.1}ns B={blood_lookup_ns:6.1}ns ({:.2}x) | \
             single: R={rust_single_ns:4.1}ns B={blood_single_ns:4.1}ns scan={scan_ns:4.1}ns | \
             diff_u8: R={rust_diff_ns:5.1}ns B={blood_diff_ns:5.1}ns mask={blood_mask_ns:5.1}ns | \
             subres: R={rust_sub_ns:5.1}ns B={blood_sub_ns:5.1}ns ({:.2}x) | \
             check{n_seen}: R={rust_check_ns:5.1}ns B={blood_check_ns:5.1}ns ({:.2}x)",
            rust_lookup_ns / blood_lookup_ns,
            rust_sub_ns / blood_sub_ns,
            rust_check_ns / blood_check_ns,
        );

        // 6. diff_meta_u8x32, effective_writers_batch, commit_merge_batch
        let ma: Vec<u64> = (0..live).map(|i| pack_meta((i % 6) as i32, (1 << (i % 5)) as u8)).collect();
        let mut mb = ma.clone();
        for i in (0..live).step_by(48) {
            mb[i] ^= 1;
        }
        let ce_arr: Vec<u64> = (0..live).map(|i| (i & 31) as u64).collect();
        let ge_arr: Vec<u64> = (0..live).map(|i| ((i * 3) & 31) as u64).collect();
        let mut eff_buf = vec![0u8; live];

        let t12 = Instant::now();
        let mut dmr = 0usize;
        for _ in 0..d_iters {
            let mut w = 0usize;
            for i in 0..live {
                if ma[i] != mb[i] {
                    out_idx[w] = i as u32;
                    w += 1;
                }
            }
            dmr += black_box(w);
        }
        let rust_dmeta_ns = t12.elapsed().as_nanos() as f64 / (d_iters as f64);

        let t13 = Instant::now();
        let mut dmb = 0usize;
        for _ in 0..d_iters {
            dmb += diff_meta_u8x32(&ma, &mb, &mut out_idx).unwrap().written;
        }
        let blood_dmeta_ns = t13.elapsed().as_nanos() as f64 / (d_iters as f64);
        assert_eq!(black_box(dmr), black_box(dmb));

        let t14 = Instant::now();
        let mut er = 0usize;
        for _ in 0..d_iters {
            for i in 0..live {
                let (l, w) = unpack_meta(ma[i]);
                eff_buf[i] = ref_effective_writer(l, w, ce_arr[i], ge_arr[i], 16, 20);
            }
            er += black_box(eff_buf[live - 1] as usize);
        }
        let rust_eff_ns = t14.elapsed().as_nanos() as f64 / (d_iters as f64);

        let t15 = Instant::now();
        let mut eb = 0usize;
        for _ in 0..d_iters {
            let _ = effective_writers_batch(&ma, &ce_arr, &ge_arr, 16, 20, &mut eff_buf).unwrap();
            eb += black_box(eff_buf[live - 1] as usize);
        }
        let blood_eff_ns = t15.elapsed().as_nanos() as f64 / (d_iters as f64);
        assert_eq!(black_box(er), black_box(eb));

        let m_iters = 4_000usize;
        let n_src = live.min(64);
        let src_keys = &keys[..n_src];
        let src_meta = &ma[..n_src];
        let src_ce = &ce_arr[..n_src];
        let src_ge = &ge_arr[..n_src];
        let t16 = Instant::now();
        let mut mr = 0usize;
        for _ in 0..m_iters {
            for i in 0..n_src {
                hmap.insert(src_keys[i], (src_meta[i], src_ce[i], src_ge[i]));
            }
            mr += black_box(n_src);
        }
        let rust_merge_ns = t16.elapsed().as_nanos() as f64 / (m_iters as f64);

        let t17 = Instant::now();
        let mut mb2 = 0usize;
        let max_occ = ft.max_occupied();
        let params = CommitParams { skip_zero: true, rebase: None };
        for _ in 0..m_iters {
            mb2 += commit_merge_batch(
                &mut ft.ctrl, &mut ft.keys, &mut ft.meta, &mut ft.ce, &mut ft.ge, ft.mask,
                src_keys, src_meta, src_ce, src_ge, params, &mut ft.occupied, max_occ,
            )
            .unwrap();
        }
        let blood_merge_ns = t17.elapsed().as_nanos() as f64 / (m_iters as f64);
        assert_eq!(black_box(mr), black_box(mb2));

        println!(
            "  extra  | dmeta: R={rust_dmeta_ns:5.1}ns B={blood_dmeta_ns:5.1}ns ({:.2}x) | \
             eff_w: R={rust_eff_ns:5.1}ns B={blood_eff_ns:5.1}ns ({:.2}x) | \
             merge{n_src}: R={rust_merge_ns:5.1}ns B={blood_merge_ns:5.1}ns ({:.2}x)",
            rust_dmeta_ns / blood_dmeta_ns,
            rust_eff_ns / blood_eff_ns,
            rust_merge_ns / blood_merge_ns,
        );
    }
}
