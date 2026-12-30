//! Parity & pinned-core (`taskset -c 0`) benchmark tests for `root_args_v2.blood`.

use victory_blood::root_args_v2::{
    self as ra2, RA2_MAX_SLOTS, RA2_MISS, RA2_ROOT_BYTES, RA2_ROOT_SLOTS, RA2_ROOT_U64_WORDS,
    RA2_SAMPLE_WORDS,
};
use victory_blood::roots_flush_v2 as rf2;

fn next_rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn rust_addr_mask(roots: &[u64; RA2_ROOT_U64_WORDS]) -> u64 {
    let mut m = 0u64;
    for slot in 0..RA2_ROOT_SLOTS {
        if roots[slot * 2] == 1 {
            m |= 1u64 << slot;
        }
    }
    m
}

fn rust_diff_mask(prev: &[u64; RA2_ROOT_U64_WORDS], cur: &[u64; RA2_ROOT_U64_WORDS]) -> u64 {
    let mut m = 0u64;
    for slot in 0..RA2_ROOT_SLOTS {
        let b = slot * 2;
        if prev[b] != cur[b] || prev[b + 1] != cur[b + 1] {
            m |= 1u64 << slot;
        }
    }
    m
}

fn rust_pack_constants(slot_ids: &[u32], slot_lens: &[u32], words: &[u32]) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    let mut cursor = 64u32;
    let mut woff = 0usize;
    for (&slot, &raw_len) in slot_ids.iter().zip(slot_lens.iter()) {
        let len = (raw_len as usize).min(64);
        let pairs = (len as u32).div_ceil(2);
        if pairs == 0 || cursor + pairs > 128 {
            woff += raw_len as usize;
            continue;
        }
        out.push((slot, u64::from(cursor)));
        for p in 0..pairs as usize {
            let lo = words[woff + p * 2];
            let hi = if p * 2 + 1 < len { words[woff + p * 2 + 1] } else { 0 };
            out.push((cursor + p as u32, u64::from(lo) | (u64::from(hi) << 32)));
        }
        cursor += pairs;
        woff += raw_len as usize;
    }
    out
}

fn rust_desc_size_mask(words: &[u32], slots: usize, most: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    let mut hits = 0u32;
    for s in 0..slots.min(RA2_MAX_SLOTS) {
        let sz = words[s * 8 + 3];
        if sz != 0 && sz <= most {
            mask[s / 64] |= 1u64 << (s % 64);
            hits += 1;
        }
    }
    (mask, hits)
}

fn rust_desc_size_and_tag_mask(
    words: &[u32],
    slots: usize,
    most: u32,
    tag: u32,
) -> ([u64; 4], [u64; 4], u32, u32) {
    let mut sm = [0u64; 4];
    let mut zm = [0u64; 4];
    let mut sh = 0u32;
    let mut zh = 0u32;
    for s in 0..slots.min(RA2_MAX_SLOTS) {
        let sz = words[s * 8 + 3];
        if sz == 0 {
            if words[s * 8] == tag {
                zm[s / 64] |= 1u64 << (s % 64);
                zh += 1;
            }
        } else if sz <= most {
            sm[s / 64] |= 1u64 << (s % 64);
            sh += 1;
        }
    }
    (sm, zm, sh, zh)
}

fn rust_desc_exact_mask(words: &[u32], slots: usize, exact: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    let mut hits = 0u32;
    for s in 0..slots.min(RA2_MAX_SLOTS) {
        if words[s * 8 + 3] == exact {
            mask[s / 64] |= 1u64 << (s % 64);
            hits += 1;
        }
    }
    (mask, hits)
}

fn rust_pending_match(slots: &[u64], before: usize, news: &[u64], nc: usize) -> Vec<u32> {
    let mut out = vec![RA2_MISS; nc];
    for q in 0..nc {
        let q_at = news[q * 6];
        let q_rt = (news[q * 6 + 5] >> 32) & 0xff;
        for s in 0..before {
            if slots[s * 6] == q_at && ((slots[s * 6 + 5] >> 32) & 0xff) == q_rt {
                out[q] = s as u32;
                break;
            }
        }
    }
    out
}

#[test]
fn ra2_anchor_and_flag_parsing() {
    assert_eq!(ra2::anchor(), 0x5241_325f_5632_3031u64);
    assert!(ra2::parse_flag(None));
    assert!(ra2::parse_flag(Some("1")));
    assert!(ra2::parse_flag(Some("true")));
    assert!(!ra2::parse_flag(Some("0")));
    assert!(!ra2::parse_flag(Some("off")));
    assert!(!ra2::parse_flag(Some("false")));
    assert!(!ra2::parse_flag(Some(" off ")));
}

#[test]
fn ra2_addr_mask_and_diff_mask_parity() {
    if !ra2::supported() {
        return;
    }
    let mut rng = 0x1234_5678_9abc_def1u64;
    for _ in 0..200 {
        let mut prev = [0u64; RA2_ROOT_U64_WORDS];
        for slot in 0..RA2_ROOT_SLOTS {
            let tag = match next_rng(&mut rng) % 5 {
                0 => 0u64,
                1 | 2 => 1u64,
                3 => 2u64,
                _ => (1u64 << 32) | 1u64,
            };
            prev[slot * 2] = tag;
            prev[slot * 2 + 1] = next_rng(&mut rng);
        }
        let got_mask = unsafe { ra2::addr_mask_raw(prev.as_ptr()) };
        assert_eq!(got_mask, rust_addr_mask(&prev));
        assert_eq!(unsafe { ra2::diff_mask_64_raw(prev.as_ptr(), prev.as_ptr()) }, 0);
        let mut cur = prev;
        let flips = (next_rng(&mut rng) % 10) as usize;
        for _ in 0..flips {
            let s = (next_rng(&mut rng) as usize) % RA2_ROOT_SLOTS;
            let w = (next_rng(&mut rng) as usize) % 2;
            cur[s * 2 + w] ^= 1u64 << (next_rng(&mut rng) % 64);
        }
        assert_eq!(unsafe { ra2::diff_mask_64_raw(prev.as_ptr(), cur.as_ptr()) }, rust_diff_mask(&prev, &cur));
    }
}

#[test]
fn ra2_hash_64_deterministic_and_sensitive() {
    if !ra2::supported() {
        return;
    }
    let mut buf = [0u8; RA2_ROOT_BYTES];
    let mut rng = 0xcafe_babe_u64;
    for b in &mut buf {
        *b = next_rng(&mut rng) as u8;
    }
    let h0 = ra2::hash_64(&buf);
    assert_eq!(h0, ra2::hash_64(&buf));
    for pos in [0usize, 1, 15, 16, 127, 255, 511, 1022, 1023] {
        buf[pos] ^= 1;
        let h1 = ra2::hash_64(&buf);
        assert_ne!(h0, h1, "flip at byte {pos} did not change hash");
        buf[pos] ^= 1;
    }
}

#[test]
fn ra2_pack_block_and_pack_constants_parity() {
    if !ra2::supported() {
        return;
    }
    let mut rng = 0xfeed_face_1234_5678u64;
    for _ in 0..100 {
        let mut roots = [0u64; RA2_ROOT_U64_WORDS];
        for s in 0..RA2_ROOT_SLOTS {
            roots[s * 2] = next_rng(&mut rng) % 3;
            roots[s * 2 + 1] = next_rng(&mut rng);
        }
        let mask = next_rng(&mut rng);
        for slot_first in [true, false] {
            let mut out = vec![0xdead_beef_u64; RA2_ROOT_SLOTS * 2];
            let n = unsafe {
                ra2::pack_block_raw(roots.as_ptr(), mask, out.as_mut_ptr(), RA2_ROOT_SLOTS, slot_first)
            };
            let mut expected = Vec::new();
            for s in 0..RA2_ROOT_SLOTS {
                if (mask & (1u64 << s)) != 0 && roots[s * 2] == 1 {
                    expected.push((s as u32, roots[s * 2 + 1]));
                }
            }
            assert_eq!(n, expected.len());
            for (i, &(s, v)) in expected.iter().enumerate() {
                if slot_first {
                    assert_eq!((out[i * 2], out[i * 2 + 1]), (u64::from(s), v));
                } else {
                    assert_eq!((out[i * 2], out[i * 2 + 1]), (v, u64::from(s)));
                }
            }
        }
    }

    for _ in 0..100 {
        let scount = 1 + (next_rng(&mut rng) as usize % 6);
        let mut slot_ids = Vec::with_capacity(scount);
        let mut slot_lens = Vec::with_capacity(scount);
        let mut words = Vec::new();
        for _ in 0..scount {
            let slot = (next_rng(&mut rng) as u32) % 64;
            let len = (next_rng(&mut rng) as u32) % 25;
            slot_ids.push(slot);
            slot_lens.push(len);
            for _ in 0..len {
                words.push(next_rng(&mut rng) as u32);
            }
        }
        let want = rust_pack_constants(&slot_ids, &slot_lens, &words);
        for slot_first in [true, false] {
            let cap = want.len() + 4;
            let mut out = vec![0xaaaa_bbbb_u64; cap * 2];
            let n = unsafe {
                ra2::pack_constants_pairs_raw(&slot_ids, &slot_lens, &words, out.as_mut_ptr(), cap, slot_first)
            };
            assert_eq!(n, want.len());
            for (i, &(s, v)) in want.iter().enumerate() {
                if slot_first {
                    assert_eq!((out[i * 2], out[i * 2 + 1]), (u64::from(s), v));
                } else {
                    assert_eq!((out[i * 2], out[i * 2 + 1]), (v, u64::from(s)));
                }
            }
        }
    }
}

#[test]
fn ra2_desc_masks_parity() {
    if !ra2::supported() {
        return;
    }
    let tag = u32::from_le_bytes(*b"vVIE");
    let mut rng = 0x00ab_cdef_0123_4567_u64;
    for slots in [0usize, 1, 7, 8, 9, 15, 16, 31, 63, 64, 65, 128, 199, 255, 256] {
        let mut words = vec![0u32; slots * 8];
        for s in 0..slots {
            words[s * 8] = if next_rng(&mut rng).is_multiple_of(3) { tag } else { next_rng(&mut rng) as u32 };
            words[s * 8 + 3] = match next_rng(&mut rng) % 6 {
                0 => 0,
                1 => 480,
                2 => 4096,
                3 => u32::MAX,
                _ => (next_rng(&mut rng) as u32) % 2000,
            };
        }
        for most in [0u32, 1, 480, 1024, u32::MAX] {
            assert_eq!(ra2::desc_size_mask(&words, slots, most), rust_desc_size_mask(&words, slots, most));
            assert_eq!(ra2::desc_size_mask(&words, slots, most), rf2::desc_size_mask(&words, slots, most));
            assert_eq!(
                ra2::desc_size_and_tag_mask(&words, slots, most, tag),
                rust_desc_size_and_tag_mask(&words, slots, most, tag),
            );
            assert_eq!(
                ra2::desc_size_and_tag_mask(&words, slots, most, tag),
                rf2::desc_size_and_tag_mask(&words, slots, most, tag),
            );
        }
        for exact in [0u32, 480, 4096, u32::MAX] {
            assert_eq!(ra2::desc_exact_mask(&words, slots, exact), rust_desc_exact_mask(&words, slots, exact));
            assert_eq!(ra2::desc_exact_mask(&words, slots, exact), rf2::desc_exact_mask(&words, slots, exact));
        }
    }
}

#[test]
fn ra2_pairs_eq_and_pending_match_parity() {
    if !ra2::supported() {
        return;
    }
    let mut rng = 0x55aa_1122_3344_5566u64;
    for count in [0usize, 1, 2, 3, 4, 7, 15, 16, 17, 32, 64] {
        for slot_first in [true, false] {
            let mut a = vec![0u64; count * 2];
            let mut b = vec![0u64; count * 2];
            for i in 0..count {
                let slot = next_rng(&mut rng) as u32;
                let val = next_rng(&mut rng);
                let pa = u64::from(next_rng(&mut rng) as u32) << 32;
                let pb = u64::from(next_rng(&mut rng) as u32) << 32;
                if slot_first {
                    a[i * 2] = u64::from(slot) | pa;
                    a[i * 2 + 1] = val;
                    b[i * 2] = u64::from(slot) | pb;
                    b[i * 2 + 1] = val;
                } else {
                    a[i * 2] = val;
                    a[i * 2 + 1] = u64::from(slot) | pa;
                    b[i * 2] = val;
                    b[i * 2 + 1] = u64::from(slot) | pb;
                }
            }
            assert!(unsafe { ra2::pairs_eq_raw(a.as_ptr(), b.as_ptr(), count, slot_first) });
            assert!(unsafe { rf2::pairs_eq_raw(a.as_ptr(), b.as_ptr(), count, slot_first) });
            if count > 0 {
                let idx = (next_rng(&mut rng) as usize) % count;
                let word = (next_rng(&mut rng) as usize) % 2;
                b[idx * 2 + word] ^= 1;
                assert!(!unsafe { ra2::pairs_eq_raw(a.as_ptr(), b.as_ptr(), count, slot_first) });
            }
        }
    }

    for (before, nc) in [(0, 4), (1, 1), (15, 3), (16, 4), (37, 11), (64, 17)] {
        let mut slots = vec![0u64; before * RA2_SAMPLE_WORDS];
        let mut news = vec![0u64; nc * RA2_SAMPLE_WORDS];
        for s in 0..before {
            slots[s * 6] = (next_rng(&mut rng) % 12) * 32;
            slots[s * 6 + 5] = (next_rng(&mut rng) % 2) << 32;
        }
        for q in 0..nc {
            news[q * 6] = (next_rng(&mut rng) % 16) * 32;
            news[q * 6 + 5] = (next_rng(&mut rng) % 2) << 32;
        }
        let mut out_ra2 = vec![0u32; nc];
        let mut out_rf2 = vec![0u32; nc];
        let want = rust_pending_match(&slots, before, &news, nc);
        unsafe {
            ra2::pending_match_samples_raw(slots.as_ptr(), before, news.as_ptr(), nc, &mut out_ra2);
            rf2::pending_match_samples_raw(slots.as_ptr(), before, news.as_ptr(), nc, &mut out_rf2);
        }
        assert_eq!(out_ra2, want);
        assert_eq!(out_rf2, want);
    }
}

/// `taskset -c 0 cargo test --release -p victory-blood --test root_args_v2_parity bench_ra2 -- --ignored --nocapture`
#[test]
#[ignore = "benchmark: run pinned with taskset -c 0 in --release"]
fn bench_ra2_vs_rust_and_rf2() {
    if !ra2::supported() {
        println!("AVX2/BMI1/BMI2 not supported");
        return;
    }
    use std::hint::black_box;
    use std::time::Instant;

    let mut rng = 0x9e37_79b9_u64;
    let mut roots = [0u64; RA2_ROOT_U64_WORDS];
    for s in 0..RA2_ROOT_SLOTS {
        roots[s * 2] = if s % 3 == 0 { 1 } else { 0 };
        roots[s * 2 + 1] = 0x7000_0000_0000 + (s as u64) * 256;
    }
    let mut roots_dirty = roots;
    roots_dirty[51 * 2 + 1] ^= 0x100;
    let roots_bytes: [u8; RA2_ROOT_BYTES] = unsafe { std::mem::transmute(roots) };

    let iters = 200_000u64;
    let bench = |name: &str, mut f: Box<dyn FnMut()>| {
        for _ in 0..2000 { f(); }
        let t0 = Instant::now();
        for _ in 0..iters { f(); }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!("{name:40}: {ns:7.2} ns/call");
        ns
    };

    let r = bench("addr_mask (Rust)", Box::new(|| { black_box(rust_addr_mask(black_box(&roots))); }));
    let v1 = bench("addr_mask (root_args v1)", Box::new(|| { black_box(unsafe { victory_blood::root_args::addr_mask_raw(black_box(&roots).as_ptr()) }); }));
    let v2 = bench("addr_mask (root_args_v2)", Box::new(|| { black_box(unsafe { ra2::addr_mask_raw(black_box(&roots).as_ptr()) }); }));
    println!("  => ra2 vs Rust: {:.2}x, vs v1: {:.2}x", r / v2, v1 / v2);

    let r = bench("diff_mask_64 clean (Rust)", Box::new(|| { black_box(rust_diff_mask(black_box(&roots), black_box(&roots))); }));
    let v2 = bench("diff_mask_64 clean (ra2)", Box::new(|| { black_box(unsafe { ra2::diff_mask_64_raw(black_box(&roots).as_ptr(), black_box(&roots).as_ptr()) }); }));
    println!("  => ra2 vs Rust: {:.2}x", r / v2);

    let r = bench("diff_mask_64 dirty (Rust)", Box::new(|| { black_box(rust_diff_mask(black_box(&roots), black_box(&roots_dirty))); }));
    let v2 = bench("diff_mask_64 dirty (ra2)", Box::new(|| { black_box(unsafe { ra2::diff_mask_64_raw(black_box(&roots).as_ptr(), black_box(&roots_dirty).as_ptr()) }); }));
    println!("  => ra2 vs Rust: {:.2}x", r / v2);

    let r = bench("hash_64 (Rust FNV-ish)", Box::new(|| {
        let mut h = 0x9e37_79b9u64;
        for &w in black_box(&roots).iter() { h = h.wrapping_mul(0x85eb_ca6b) ^ w; }
        black_box(h);
    }));
    let v2 = bench("hash_64 (ra2 AVX2)", Box::new(|| { black_box(ra2::hash_64(black_box(&roots_bytes))); }));
    println!("  => ra2 vs Rust: {:.2}x", r / v2);

    let slot_ids = [1u32, 3, 5, 7];
    let slot_lens = [4u32, 8, 5, 12];
    let cwords: Vec<u32> = (0..29u32).map(|i| i * 17 + 3).collect();
    let mut out_pairs = vec![0u64; 64];
    let mut out_s = [0u32; 64];
    let mut out_v = [0u64; 64];
    let r = bench("pack_constants (Rust)", Box::new(|| { black_box(rust_pack_constants(&slot_ids, &slot_lens, &cwords)); }));
    let v1 = bench("pack_constants (hooks_fast)", Box::new(|| { black_box(victory_blood::hooks_fast::root_pack_constants(&slot_ids, &slot_lens, &cwords, &mut out_s, &mut out_v)); }));
    let v2 = bench("pack_constants_pairs (ra2)", Box::new(|| { black_box(unsafe { ra2::pack_constants_pairs_raw(&slot_ids, &slot_lens, &cwords, out_pairs.as_mut_ptr(), 32, true) }); }));
    println!("  => ra2 vs Rust: {:.2}x, vs hooks_fast: {:.2}x", r / v2, v1 / v2);

    let tag = u32::from_le_bytes(*b"vVIE");
    let mut desc = vec![0u32; 256 * 8];
    for s in 0..256 {
        desc[s * 8] = if s % 4 == 0 { tag } else { 7 };
        desc[s * 8 + 3] = match next_rng(&mut rng) % 8 { 0 => 0, 1 => 480, _ => 4096 };
    }
    let r = bench("desc_size_mask 256 (Rust)", Box::new(|| { black_box(rust_desc_size_mask(black_box(&desc), 256, 512)); }));
    let v1 = bench("desc_size_mask 256 (rf2)", Box::new(|| { black_box(rf2::desc_size_mask(black_box(&desc), 256, 512)); }));
    let v2 = bench("desc_size_mask 256 (ra2)", Box::new(|| { black_box(ra2::desc_size_mask(black_box(&desc), 256, 512)); }));
    println!("  => ra2 vs Rust: {:.2}x, vs rf2: {:.2}x", r / v2, v1 / v2);

    let r = bench("desc_size_and_tag 256 (Rust)", Box::new(|| { black_box(rust_desc_size_and_tag_mask(black_box(&desc), 256, 512, tag)); }));
    let v1 = bench("desc_size_and_tag 256 (rf2)", Box::new(|| { black_box(rf2::desc_size_and_tag_mask(black_box(&desc), 256, 512, tag)); }));
    let v2 = bench("desc_size_and_tag 256 (ra2)", Box::new(|| { black_box(ra2::desc_size_and_tag_mask(black_box(&desc), 256, 512, tag)); }));
    println!("  => ra2 vs Rust: {:.2}x, vs rf2: {:.2}x", r / v2, v1 / v2);

    let r = bench("desc_exact_mask 256 (Rust)", Box::new(|| { black_box(rust_desc_exact_mask(black_box(&desc), 256, 480)); }));
    let v1 = bench("desc_exact_mask 256 (rf2)", Box::new(|| { black_box(rf2::desc_exact_mask(black_box(&desc), 256, 480)); }));
    let v2 = bench("desc_exact_mask 256 (ra2)", Box::new(|| { black_box(ra2::desc_exact_mask(black_box(&desc), 256, 480)); }));
    println!("  => ra2 vs Rust: {:.2}x, vs rf2: {:.2}x", r / v2, v1 / v2);

    let a = vec![0x1111_2222u64; 64];
    let b = a.clone();
    let v1 = bench("pairs_eq 32 (rf2)", Box::new(|| { black_box(unsafe { rf2::pairs_eq_raw(a.as_ptr(), b.as_ptr(), 32, true) }); }));
    let v2 = bench("pairs_eq 32 (ra2)", Box::new(|| { black_box(unsafe { ra2::pairs_eq_raw(a.as_ptr(), b.as_ptr(), 32, true) }); }));
    println!("  => ra2 vs rf2: {:.2}x", v1 / v2);

    let mut slots = vec![0u64; 64 * 6];
    let mut news = vec![0u64; 16 * 6];
    for s in 0..64 { slots[s * 6] = (s as u64) * 32; }
    for q in 0..16 { news[q * 6] = ((q * 3 + 1) as u64) * 32; }
    let mut out1 = [0u32; 16];
    let mut out2 = [0u32; 16];
    let r = bench("pending_match 64x16 (Rust)", Box::new(|| { black_box(rust_pending_match(&slots, 64, &news, 16)); }));
    let v1 = bench("pending_match 64x16 (rf2)", Box::new(|| { black_box(unsafe { rf2::pending_match_samples_raw(slots.as_ptr(), 64, news.as_ptr(), 16, &mut out1) }); }));
    let v2 = bench("pending_match 64x16 (ra2)", Box::new(|| { black_box(unsafe { ra2::pending_match_samples_raw(slots.as_ptr(), 64, news.as_ptr(), 16, &mut out2) }); }));
    println!("  => ra2 vs Rust: {:.2}x, vs rf2: {:.2}x", r / v2, v1 / v2);
}
