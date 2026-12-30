//! Exhaustive + randomized parity tests and pinned-core benchmarks for `table_store_v2.blood`.

use victory_blood::root_args::{self, RecentProbe};
use victory_blood::table_shared::KEY_BUCKETS;
use victory_blood::table_shared_ops::{TsoTex, validate_bucket_raw};
use victory_blood::table_shared_v2::{
    CTRL_DELETED, CTRL_EMPTY, EpochsVol, recent_probe_line_raw, recent_victim_line_raw,
    validate_epochs_vol_raw,
};
use victory_blood::table_store_v2::{
    self as tsv2, RECENT8_WAYS, WideSlot, recent8_probe, recent8_victim, split_tag,
    validate_epochs_8_raw, validate_epochs_gpr8_raw, wide8_find, wide8_put_slot, wide16_find,
    wide16_put_slot, wide32_ctrl_find,
};

const TABLE_MASK: u64 = (1u64 << 35) - 1;
const FX_K: u64 = 0xf135_7aea_2e62_a9c5;

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn wide_find_ref(tags_lo: &[u32], tags_hi: &[u32], base: usize, ways: usize, table: u64) -> Option<usize> {
    if table == 0 {
        return None;
    }
    let (lo, hi) = split_tag(table);
    (base..base + ways).find(|&i| tags_lo[i] == lo && tags_hi[i] == hi)
}

fn wide_put_slot_ref(
    tags_lo: &[u32],
    tags_hi: &[u32],
    base: usize,
    ways: usize,
    table: u64,
    rr_hint: u32,
) -> Option<WideSlot> {
    if table == 0 {
        return None;
    }
    if let Some(i) = wide_find_ref(tags_lo, tags_hi, base, ways, table) {
        return Some(WideSlot::Existing(i));
    }
    if let Some(i) = (base..base + ways).find(|&i| tags_lo[i] == 0 && tags_hi[i] == 0) {
        return Some(WideSlot::Empty(i));
    }
    Some(WideSlot::Evict(base + (rr_hint as usize & (ways - 1))))
}

fn recent_ref<const W: usize>(keys: &[u64; W], frames: &[u32; W], key: u64, frame: u32) -> (RecentProbe, usize) {
    let victim = {
        let mut best = (0usize, 0u64);
        let mut found = None;
        for w in 0..W {
            let k = keys[w];
            let score = if (k ^ key) & TABLE_MASK == 0 {
                found = Some(w);
                break;
            } else if k == 0 {
                u64::MAX
            } else {
                1 + u64::from(frame.wrapping_add(16).wrapping_sub(frames[w]))
            };
            if score > best.1 {
                best = (w, score);
            }
        }
        found.unwrap_or(best.0)
    };
    let mut refilled = false;
    for (w, &k) in keys.iter().enumerate() {
        if k == key {
            return (RecentProbe::Hit(w), victim);
        } else if (k ^ key) & TABLE_MASK == 0 {
            refilled = true;
        }
    }
    let probe = if refilled {
        RecentProbe::Refilled(victim)
    } else {
        RecentProbe::Absent(victim)
    };
    (probe, victim)
}

#[repr(C, align(64))]
struct Recent4Set {
    keys: [u64; 4],
    frames: [u32; 4],
}

fn bkt(key: u64) -> u16 {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as u16
}

fn epochs_vol_ref(tex: &[TsoTex], key_epochs: &[u32]) -> EpochsVol {
    let mut vol = false;
    for t in tex {
        if key_epochs[t.bucket as usize] != t.epoch {
            return EpochsVol::Stale;
        }
        vol |= t.volatile != 0;
    }
    if vol { EpochsVol::ValidVolatile } else { EpochsVol::ValidClean }
}

#[test]
fn wide8_and_wide16_find_and_put_parity() {
    assert_ne!(tsv2::anchor(), 0);
    if !tsv2::supported() {
        return;
    }
    // Check split_tag bijection including unaligned and high bits.
    for &t in &[1u64, 32, 0x10000, 0x7f00_1234_5678_9020, u64::MAX, 0x8000_0000_0000_001f] {
        let (lo, hi) = split_tag(t);
        let back = (u64::from(lo) | (u64::from(hi) << 32)).rotate_left(5);
        assert_eq!(back, t);
        assert_ne!((lo, hi), (0, 0));
    }
    let mut s = 0xfeed_face_cafe_babeu64;
    for &ways in &[8usize, 16usize] {
        let sets = 4;
        let mut lo = vec![0u32; sets * ways];
        let mut hi = vec![0u32; sets * ways];
        // Short/invalid guards.
        assert_eq!(wide8_find(&lo[..7], &hi[..7], 0, 0x20), None);
        assert_eq!(wide16_find(&lo[..15], &hi[..15], 0, 0x20), None);
        assert_eq!(wide8_find(&lo, &hi, 0, 0), None);
        assert_eq!(wide16_find(&lo, &hi, 0, 0), None);
        assert_eq!(wide8_find(&lo, &hi, sets * ways - 7, 0x20), None);
        assert_eq!(wide16_find(&lo, &hi, sets * ways - 15, 0x20), None);
        for step in 0..10_000u64 {
            let base = (rng(&mut s) as usize % sets) * ways;
            // Craft frequent `lo`-only collisions (different `hi`).
            let base_lo = 0x1234_5600u32 | ((rng(&mut s) & 7) as u32);
            let hi_val = (rng(&mut s) & 7) as u32;
            let table = (u64::from(base_lo) | (u64::from(hi_val) << 32)).rotate_left(5);
            let rr = rng(&mut s) as u32;
            if ways == 8 {
                assert_eq!(wide8_find(&lo, &hi, base, table), wide_find_ref(&lo, &hi, base, ways, table));
                let got = wide8_put_slot(&lo, &hi, base, table, rr);
                assert_eq!(got, wide_put_slot_ref(&lo, &hi, base, ways, table, rr));
                if step % 3 == 0
                    && let Some(WideSlot::Empty(i) | WideSlot::Evict(i)) = got
                {
                    let (tl, th) = split_tag(table);
                    lo[i] = tl;
                    hi[i] = th;
                } else if step % 17 == 0 {
                    let i = base + (rng(&mut s) as usize % ways);
                    lo[i] = 0;
                    hi[i] = 0;
                }
            } else {
                assert_eq!(wide16_find(&lo, &hi, base, table), wide_find_ref(&lo, &hi, base, ways, table));
                let got = wide16_put_slot(&lo, &hi, base, table, rr);
                assert_eq!(got, wide_put_slot_ref(&lo, &hi, base, ways, table, rr));
                if step % 3 == 0
                    && let Some(WideSlot::Empty(i) | WideSlot::Evict(i)) = got
                {
                    let (tl, th) = split_tag(table);
                    lo[i] = tl;
                    hi[i] = th;
                } else if step % 17 == 0 {
                    let i = base + (rng(&mut s) as usize % ways);
                    lo[i] = 0;
                    hi[i] = 0;
                }
            }
        }
    }
}

#[test]
fn wide32_ctrl_find_with_tombstones_parity() {
    if !tsv2::supported() {
        return;
    }
    let cap = 128usize;
    let mask = (cap - 1) as u64;
    let mut ctrl = vec![CTRL_EMPTY; cap + 32];
    let mut tags = vec![0u64; cap];
    let mut map = std::collections::HashMap::<u64, usize>::new();
    let set_ctrl = |ctrl: &mut [u8], slot: usize, val: u8| {
        ctrl[slot] = val;
        if slot < 32 {
            ctrl[slot + cap] = val;
        }
    };
    // Insert with wrap-around, delete some (tombstones 0x80), verify lookup crosses tombstones.
    let mut s = 0x1357_9bdf_2468_ace0u64;
    for i in 0..400u64 {
        let k = 0x7000_0000 + (rng(&mut s) % 90) * 32;
        if i % 3 != 0 && !map.contains_key(&k) && map.len() < 80 {
            let h = k.wrapping_mul(FX_K);
            let tag = (h >> 57) as u8;
            let mut slot = ((h >> 26) & mask) as usize;
            while ctrl[slot] < 0x80 {
                slot = (slot + 1) & (cap - 1);
            }
            set_ctrl(&mut ctrl, slot, tag);
            tags[slot] = k;
            map.insert(k, slot);
        } else if let Some(slot) = map.remove(&k) {
            set_ctrl(&mut ctrl, slot, CTRL_DELETED);
            tags[slot] = 0;
        }
        assert_eq!(wide32_ctrl_find(&ctrl, &tags, mask, k), map.get(&k).copied());
    }
    for (&k, &slot) in &map {
        assert_eq!(wide32_ctrl_find(&ctrl, &tags, mask, k), Some(slot));
    }
    assert_eq!(wide32_ctrl_find(&ctrl, &tags, mask, 0xdead_beef_0000), None);
}

#[test]
fn validate_epochs_8_and_gpr8_parity() {
    if !tsv2::supported() {
        return;
    }
    let mut epochs = vec![0u32; KEY_BUCKETS];
    for (i, e) in epochs.iter_mut().enumerate() {
        *e = (i as u32).wrapping_mul(13).wrapping_add(5);
    }
    let mut s = 0x9988_7766_5544_3322u64;
    for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 23, 32, 64] {
        let mut tex = Vec::with_capacity(len);
        for i in 0..len {
            let k = 0x5_0000_0000 + (i as u64) * 0x1040;
            let b = bkt(k);
            tex.push(TsoTex { key: k, epoch: epochs[b as usize], volatile: 0, pad: 0, bucket: b });
        }
        for mode in 0..4 {
            if len > 0 {
                match mode {
                    1 => tex[len - 1].volatile = 1,
                    2 => tex[0].epoch = tex[0].epoch.wrapping_add(1),
                    3 => {
                        let idx = rng(&mut s) as usize % len;
                        tex[idx].epoch = tex[idx].epoch.wrapping_add(1);
                    }
                    _ => {}
                }
            }
            let want = epochs_vol_ref(&tex, &epochs);
            // SAFETY: `tex` and `epochs` are valid initialized slices.
            unsafe {
                assert_eq!(validate_epochs_8_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()), want, "len={len} mode={mode}");
                assert_eq!(validate_epochs_gpr8_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()), want, "len={len} mode={mode}");
            }
        }
    }
}

#[test]
fn recent4_and_recent8_parity() {
    if !tsv2::supported() {
        return;
    }
    let mut s = 0xabcd_ef01_2345_6789u64;
    for _ in 0..30_000 {
        let mut keys = [0u64; 4];
        let mut frames = [0u32; 4];
        let base_frame = rng(&mut s) as u32;
        for w in 0..4 {
            keys[w] = match rng(&mut s) % 5 {
                0 => 0,
                1 => (1 + rng(&mut s) % 3) | ((1 + rng(&mut s) % 3) << 35),
                _ => (1 + rng(&mut s) % 100) | ((1 + rng(&mut s) % 4) << 35),
            };
            frames[w] = base_frame.wrapping_sub(rng(&mut s) as u32 % 40).wrapping_add(rng(&mut s) as u32 % 20);
        }
        let qkey = match rng(&mut s) % 4 {
            0 => keys[rng(&mut s) as usize % 4],
            1 => (keys[rng(&mut s) as usize % 4] & TABLE_MASK) | ((1 + rng(&mut s) % 4) << 35),
            _ => (1 + rng(&mut s) % 100) | ((1 + rng(&mut s) % 4) << 35),
        };
        let (want_p, want_v) = recent_ref(&keys, &frames, qkey, base_frame);
        let set = Recent4Set { keys, frames };
        let set_ptr = (&raw const set).cast::<u8>();
        // SAFETY: `Recent4Set` starts with `[u64; 4]` followed by `[u32; 4]` (48 B).
        unsafe {
            assert_eq!(tsv2::recent4_probe_avx2_raw(set_ptr, qkey, base_frame), want_p);
            assert_eq!(tsv2::recent4_probe_gpr_raw(set_ptr, qkey, base_frame), want_p);
            assert_eq!(tsv2::recent4_victim_gpr_raw(set_ptr, qkey, base_frame), want_v);
            assert_eq!(recent_probe_line_raw(set_ptr, qkey, base_frame), want_p);
            assert_eq!(recent_victim_line_raw(set_ptr, qkey, base_frame), want_v);
        }
    }
    for _ in 0..30_000 {
        let mut keys = [0u64; RECENT8_WAYS];
        let mut frames = [0u32; RECENT8_WAYS];
        let base_frame = rng(&mut s) as u32;
        for w in 0..RECENT8_WAYS {
            keys[w] = match rng(&mut s) % 5 {
                0 => 0,
                1 => (1 + rng(&mut s) % 4) | ((1 + rng(&mut s) % 3) << 35),
                _ => (1 + rng(&mut s) % 100) | ((1 + rng(&mut s) % 4) << 35),
            };
            frames[w] = base_frame.wrapping_sub(rng(&mut s) as u32 % 40).wrapping_add(rng(&mut s) as u32 % 20);
        }
        let qkey = match rng(&mut s) % 4 {
            0 => keys[rng(&mut s) as usize % RECENT8_WAYS],
            1 => (keys[rng(&mut s) as usize % RECENT8_WAYS] & TABLE_MASK) | ((1 + rng(&mut s) % 4) << 35),
            _ => (1 + rng(&mut s) % 100) | ((1 + rng(&mut s) % 4) << 35),
        };
        let (want_p, want_v) = recent_ref(&keys, &frames, qkey, base_frame);
        assert_eq!(recent8_probe(&keys, &frames, qkey, base_frame), want_p);
        assert_eq!(recent8_victim(&keys, &frames, qkey, base_frame), want_v);
    }
}

#[cfg(target_os = "linux")]
fn pin_core0() {
    // SAFETY: valid cpu_set_t passed to sched_setaffinity for calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(0, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn bench_ns<F: FnMut(usize) -> u64>(iters: usize, mut f: F) -> f64 {
    let mut acc = 0u64;
    for i in 0..10_000 {
        acc = acc.wrapping_add(f(i));
    }
    std::hint::black_box(acc);
    let t0 = std::time::Instant::now();
    for i in 0..iters {
        acc = acc.wrapping_add(f(i));
    }
    let dt = t0.elapsed().as_nanos() as f64;
    std::hint::black_box(acc);
    dt / iters as f64
}

fn rust_wide_find_scalar(tags: &[u64], base: usize, ways: usize, table: u64) -> Option<usize> {
    (base..base + ways).find(|&i| tags[i] == table)
}

#[test]
#[ignore = "pinned-core timing benchmark"]
fn bench_table_store_v2_pinned() {
    #[cfg(target_os = "linux")]
    pin_core0();
    let iters = 2_000_000usize;
    let mut s = 0x1234_5678_9abc_def1u64;
    let sets = 64usize;

    // 1. Wide tag lookup: Rust scalar vs Blood wide8/wide16 `vmovmskps` (hits + misses).
    let mut tags64_8 = vec![0u64; sets * 8];
    let mut lo8 = vec![0u32; sets * 8];
    let mut hi8 = vec![0u32; sets * 8];
    let mut tags64_16 = vec![0u64; sets * 16];
    let mut lo16 = vec![0u32; sets * 16];
    let mut hi16 = vec![0u32; sets * 16];
    let mut queries = Vec::with_capacity(1024);
    for set in 0..sets {
        for w in 0..8 {
            let t = 0x7f00_0000_0000u64 + ((set * 32 + w) as u64) * 0x140;
            tags64_8[set * 8 + w] = t;
            let (l, h) = split_tag(t);
            lo8[set * 8 + w] = l;
            hi8[set * 8 + w] = h;
        }
        for w in 0..16 {
            let t = 0x7f00_0000_0000u64 + ((set * 32 + w) as u64) * 0x140;
            tags64_16[set * 16 + w] = t;
            let (l, h) = split_tag(t);
            lo16[set * 16 + w] = l;
            hi16[set * 16 + w] = h;
        }
    }
    for i in 0..1024 {
        let set = i & (sets - 1);
        let t = if i & 3 == 0 {
            0x7f00_9999_0000u64 + (i as u64) * 0x40
        } else {
            tags64_8[set * 8 + (rng(&mut s) as usize & 7)]
        };
        queries.push((set, t));
    }
    let ns_w8_rs = bench_ns(iters, |i| {
        let (set, t) = queries[i & 1023];
        rust_wide_find_scalar(&tags64_8, set * 8, 8, t).unwrap_or(99) as u64
    });
    let ns_w8_bl = bench_ns(iters, |i| {
        let (set, t) = queries[i & 1023];
        wide8_find(&lo8, &hi8, set * 8, t).unwrap_or(99) as u64
    });
    let ns_w16_rs = bench_ns(iters, |i| {
        let (set, t) = queries[i & 1023];
        rust_wide_find_scalar(&tags64_16, set * 16, 16, t).unwrap_or(99) as u64
    });
    let ns_w16_bl = bench_ns(iters, |i| {
        let (set, t) = queries[i & 1023];
        wide16_find(&lo16, &hi16, set * 16, t).unwrap_or(99) as u64
    });
    println!("wide8  find (75% hit): rust={ns_w8_rs:.2} ns  blood_vmovmskps={ns_w8_bl:.2} ns  speedup={:.2}x", ns_w8_rs / ns_w8_bl);
    println!("wide16 find (75% hit): rust={ns_w16_rs:.2} ns  blood_vmovmskps={ns_w16_bl:.2} ns  speedup={:.2}x", ns_w16_rs / ns_w16_bl);

    // 2. Wide epoch validation (24 textures, matching `table_shared_wide::bench_table_wide`).
    let mut epochs = vec![1u32; KEY_BUCKETS];
    let tex: Vec<TsoTex> = (0..24u64)
        .map(|i| {
            let k = 0x7_0000_0000 + i * 0x1040;
            let b = bkt(k);
            epochs[b as usize] = (i as u32) + 1;
            TsoTex { key: k, epoch: (i as u32) + 1, volatile: 0, pad: 0, bucket: b }
        })
        .collect();
    let ns_ep_rs = bench_ns(iters, |_| {
        let mut ok = true;
        for t in &tex {
            if epochs[t.bucket as usize] != t.epoch {
                ok = false;
                break;
            }
        }
        u64::from(ok)
    });
    let ns_ep_tso = bench_ns(iters, |_| unsafe {
        u64::from(validate_bucket_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()))
    });
    let ns_ep_v2_4 = bench_ns(iters, |_| unsafe {
        validate_epochs_vol_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) as u64
    });
    let ns_ep_v2_8 = bench_ns(iters, |_| unsafe {
        validate_epochs_8_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) as u64
    });
    let ns_ep_gpr8 = bench_ns(iters, |_| unsafe {
        validate_epochs_gpr8_raw(tex.as_ptr(), tex.len(), epochs.as_ptr()) as u64
    });
    println!(
        "epochs(24): rust={ns_ep_rs:.2} ns  tso4={ns_ep_tso:.2} ns  tshv2_4={ns_ep_v2_4:.2} ns  tsv2_avx8={ns_ep_v2_8:.2} ns  tsv2_gpr8={ns_ep_gpr8:.2} ns"
    );

    // 3. Recent 4-way probe: root_args AVX2 vs tshv2 GPR vs tsv2 AVX2 vmovmskps vs tsv2 GPR.
    let set4 = Recent4Set {
        keys: [0x100 | (1 << 35), 0x200 | (2 << 35), 0x300 | (3 << 35), 0x400 | (4 << 35)],
        frames: [10, 12, 11, 13],
    };
    let q4 = [
        set4.keys[3],
        0x200 | (9 << 35), // refilled
        0x999 | (5 << 35), // absent
        set4.keys[0],
    ];
    let p4 = (&raw const set4).cast::<u8>();
    let ns_r4_ra = bench_ns(iters, |i| unsafe {
        match root_args::recent_probe_raw(set4.keys.as_ptr(), set4.frames.as_ptr(), q4[i & 3], 15) {
            RecentProbe::Hit(w) => w as u64,
            RecentProbe::Refilled(w) => 8 + w as u64,
            RecentProbe::Absent(w) => 16 + w as u64,
        }
    });
    let ns_r4_v2a = bench_ns(iters, |i| unsafe {
        match tsv2::recent4_probe_avx2_raw(p4, q4[i & 3], 15) {
            RecentProbe::Hit(w) => w as u64,
            RecentProbe::Refilled(w) => 8 + w as u64,
            RecentProbe::Absent(w) => 16 + w as u64,
        }
    });
    let ns_r4_v2g = bench_ns(iters, |i| unsafe {
        match tsv2::recent4_probe_gpr_raw(p4, q4[i & 3], 15) {
            RecentProbe::Hit(w) => w as u64,
            RecentProbe::Refilled(w) => 8 + w as u64,
            RecentProbe::Absent(w) => 16 + w as u64,
        }
    });
    let ns_r4_rs = bench_ns(iters, |i| {
        match recent_ref(&set4.keys, &set4.frames, q4[i & 3], 15).0 {
            RecentProbe::Hit(w) => w as u64,
            RecentProbe::Refilled(w) => 8 + w as u64,
            RecentProbe::Absent(w) => 16 + w as u64,
        }
    });
    println!(
        "recent4 probe: rust={ns_r4_rs:.2} ns  root_args_avx2={ns_r4_ra:.2} ns  tsv2_avx2_vmovmskps={ns_r4_v2a:.2} ns  tsv2_gpr={ns_r4_v2g:.2} ns"
    );

    // 4. Recent 4-way victim: root_args AVX2 vs tsv2 GPR vs Rust.
    let ns_v4_rs = bench_ns(iters, |i| recent_ref(&set4.keys, &set4.frames, q4[i & 3], 15).1 as u64);
    let ns_v4_ra = bench_ns(iters, |i| unsafe {
        root_args::recent_victim_raw(set4.keys.as_ptr(), set4.frames.as_ptr(), q4[i & 3], 15) as u64
    });
    let ns_v4_v2g = bench_ns(iters, |i| unsafe {
        tsv2::recent4_victim_gpr_raw(p4, q4[i & 3], 15) as u64
    });
    println!("recent4 victim: rust={ns_v4_rs:.2} ns  root_args_avx2={ns_v4_ra:.2} ns  tsv2_gpr={ns_v4_v2g:.2} ns");
    // 5. Recent 8-way probe: Blood AVX2 vs Rust.
    let k8 = [
        0x100 | (1 << 35), 0x200 | (2 << 35), 0x300 | (3 << 35), 0x400 | (4 << 35),
        0x500 | (5 << 35), 0x600 | (6 << 35), 0x700 | (7 << 35), 0x800 | (8 << 35),
    ];
    let f8 = [10, 12, 11, 13, 9, 14, 8, 15];
    let q8 = [k8[7], 0x500 | (9 << 35), 0x999 | (5 << 35), k8[2]];
    let ns_r8_rs = bench_ns(iters, |i| match recent_ref(&k8, &f8, q8[i & 3], 16).0 {
        RecentProbe::Hit(w) => w as u64,
        RecentProbe::Refilled(w) => 8 + w as u64,
        RecentProbe::Absent(w) => 16 + w as u64,
    });
    let ns_r8_bl = bench_ns(iters, |i| match recent8_probe(&k8, &f8, q8[i & 3], 16) {
        RecentProbe::Hit(w) => w as u64,
        RecentProbe::Refilled(w) => 8 + w as u64,
        RecentProbe::Absent(w) => 16 + w as u64,
    });
    println!("recent8 probe: rust={ns_r8_rs:.2} ns  blood_avx2={ns_r8_bl:.2} ns  speedup={:.2}x", ns_r8_rs / ns_r8_bl);
}
