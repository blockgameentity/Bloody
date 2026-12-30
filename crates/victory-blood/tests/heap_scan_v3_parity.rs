//! Exhaustive parity tests and pinned-core benchmarks for `blood/kernels/heap_scan_v3.blood`
//! (W12-06: AVX2 `vmovmskps` + `vpblendvb` vs Rust, `heap_scan` v1 SSE2, `placed_fast` u64x4,
//! and `heap_scan_v2` `vpmovmskb`).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::heap_scan::{self, HeapJob, SeenSlot};
use victory_blood::heap_scan_v2;
use victory_blood::heap_scan_v3;
use victory_blood::placed_fast;

fn make_rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn rust_scan_unmasked(heap: &[u8], seen: &[SeenSlot], base_idx: usize, jobs: &mut Vec<HeapJob>) -> usize {
    let mut high = 0usize;
    for (i, s) in seen.iter().enumerate() {
        let p = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
        let idx = base_idx + i;
        if (p[0] | p[1] | p[2]) != 0 {
            high = idx + 1;
        }
        if s.words != p || s.state == 0 {
            jobs.push(HeapJob { idx: idx as u32, w0: p[0], w1: p[1], w2: p[2] });
        }
    }
    high
}

fn rust_scan_masked(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits: &[u64],
    base_idx: usize,
    jobs: &mut Vec<HeapJob>,
) -> usize {
    let mut high = 0usize;
    for (i, s) in seen.iter().enumerate() {
        let idx = base_idx + i;
        let skip = skip_bits.get(idx >> 6).is_some_and(|w| (w >> (idx & 63)) & 1 != 0);
        if skip {
            continue;
        }
        let p = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
        if (p[0] | p[1] | p[2]) != 0 {
            high = idx + 1;
        }
        if s.words != p || s.state == 0 {
            jobs.push(HeapJob { idx: idx as u32, w0: p[0], w1: p[1], w2: p[2] });
        }
    }
    high
}

fn rust_nonzero_tag(
    heap: &[u8],
    base_idx: usize,
    count: usize,
    tag: u32,
    out_nz: &mut [u64],
    out_tags: &mut [u32],
) -> (usize, u64, u64, bool) {
    out_nz.fill(0);
    let mut high = 0usize;
    let mut nz_count = 0u64;
    let mut tag_count = 0u64;
    let mut overflow = false;
    for i in 0..count {
        let p = unsafe { heap.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
        if (p[0] | p[1] | p[2]) != 0 {
            nz_count += 1;
            high = base_idx + i + 1;
            if !out_nz.is_empty() {
                out_nz[i >> 6] |= 1u64 << (i & 63);
            }
            if !out_tags.is_empty() && p[0] == tag {
                if (tag_count as usize) >= out_tags.len() {
                    overflow = true;
                    break;
                }
                out_tags[tag_count as usize] = (base_idx + i) as u32;
                tag_count += 1;
            }
        }
    }
    (high, nz_count, tag_count, overflow)
}

fn rust_diff(cur: &[u8], prev: &[u8], base_idx: usize, count: usize, out: &mut Vec<u32>) -> usize {
    let mut high = 0usize;
    for i in 0..count {
        let c = unsafe { cur.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
        let p = unsafe { prev.as_ptr().add(i * 32).cast::<[u32; 3]>().read_unaligned() };
        if (c[0] | c[1] | c[2]) != 0 {
            high = base_idx + i + 1;
        }
        if c != p {
            out.push((base_idx + i) as u32);
        }
    }
    high
}

fn rust_filter_dirty_pages(cur: &[u8], snap: &[u8], page_size: usize, page_count: usize, out: &mut [u32]) -> usize {
    let mut dirty = 0usize;
    for p in 0..page_count {
        let off = p * page_size;
        if cur[off..off + page_size] != snap[off..off + page_size] {
            if dirty < out.len() {
                out[dirty] = p as u32;
            }
            dirty += 1;
        }
    }
    dirty
}

fn fill_heap_and_seen(count: usize, dirty_mod: usize, seed: u64) -> (Vec<u8>, Vec<SeenSlot>) {
    let mut rng = make_rng(seed);
    let mut heap = vec![0u8; count * 32];
    let mut seen = vec![SeenSlot::default(); count];
    for i in 0..count {
        let nz = (rng() & 3) != 0;
        let w = if nz { [rng() as u32 | 1, rng() as u32, rng() as u32] } else { [0; 3] };
        let off = i * 32;
        heap[off..off + 4].copy_from_slice(&w[0].to_le_bytes());
        heap[off + 4..off + 8].copy_from_slice(&w[1].to_le_bytes());
        heap[off + 8..off + 12].copy_from_slice(&w[2].to_le_bytes());
        // Garbage in bytes 12..32 proves mask ignores trailing slot bytes.
        heap[off + 12..off + 32].fill(0xcd);
        let state = match rng() % 12 {
            0 => 0u8, // Open
            1 => 2u8, // Deferred
            _ => 1u8, // Done
        };
        let mut sw = w;
        if dirty_mod != 0 && (i % dirty_mod == 0) {
            sw[i % 3] ^= 1u32 << ((i & 31) as u32);
        }
        // Non-zero _pad proves SeenSlot._pad is ignored.
        seen[i] = SeenSlot { words: sw, state, _pad: [0x55, 0xaa, 0xff] };
    }
    (heap, seen)
}

#[test]
fn anchor_and_unmasked_parity() {
    assert_ne!(heap_scan_v3::anchor(), 0);
    if !heap_scan_v3::supported() {
        return;
    }
    for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 513, 2048] {
        for &dirty_mod in &[0usize, 1, 2, 7, 31, 200] {
            let (heap, seen) = fill_heap_and_seen(count, dirty_mod, 0x1234_5678_9abc_def0 ^ (count as u64) ^ ((dirty_mod as u64) << 16));
            let base_idx = 4096;
            let mut ref_jobs = Vec::new();
            let ref_high = rust_scan_unmasked(&heap, &seen, base_idx, &mut ref_jobs);

            let mut got_jobs = Vec::new();
            let got_high = heap_scan_v3::scan_32_into(&heap, &seen, base_idx, &mut got_jobs, &|i, w| HeapJob {
                idx: i as u32,
                w0: w[0],
                w1: w[1],
                w2: w[2],
            })
            .unwrap();
            assert_eq!(got_high, ref_high, "unmasked high count={count} dirty_mod={dirty_mod}");
            assert_eq!(got_jobs, ref_jobs, "unmasked jobs count={count} dirty_mod={dirty_mod}");
        }
    }
    // Invalid lengths fail cleanly.
    assert!(heap_scan_v3::scan_32_chunk(&[0u8; 31], &[SeenSlot::default()], 0, &mut [HeapJob::default()]).is_none());
}

#[test]
fn masked_parity_including_overflow_and_misaligned_base() {
    if !heap_scan_v3::supported() {
        return;
    }
    for &base_idx in &[0usize, 3, 63, 64, 127] {
        for &count in &[0usize, 1, 7, 8, 16, 63, 64, 65, 191, 513, 2048] {
            let (heap, seen) = fill_heap_and_seen(count, 5, 0xdead_beef_cafe_babe ^ (base_idx as u64) ^ (count as u64));
            let n_words = (base_idx + count).div_ceil(64) + 1;
            for mode in 0..4u8 {
                let mut skip = vec![0u64; n_words];
                for (wi, w) in skip.iter_mut().enumerate() {
                    *w = match mode {
                        0 => 0,
                        1 => !0,
                        2 => if wi % 2 == 0 { !0 } else { 0 },
                        _ => (wi as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0f0f_f0f0_aaaa_5555,
                    };
                }
                let mut ref_jobs = Vec::new();
                let ref_high = rust_scan_masked(&heap, &seen, &skip, base_idx, &mut ref_jobs);
                let mut got_jobs = Vec::new();
                let got_high = unsafe {
                    heap_scan_v3::scan_32_masked_into_raw(
                        &heap,
                        &seen,
                        skip.as_ptr(),
                        skip.len(),
                        base_idx,
                        &mut got_jobs,
                        &|i, w| HeapJob { idx: i as u32, w0: w[0], w1: w[1], w2: w[2] },
                    )
                }
                .unwrap();
                assert_eq!(got_high, ref_high, "masked high base={base_idx} count={count} mode={mode}");
                assert_eq!(got_jobs, ref_jobs, "masked jobs base={base_idx} count={count} mode={mode}");
            }
        }
    }
    // Small output buffer forces multi-trip resume.
    let (heap, seen) = fill_heap_and_seen(300, 1, 0x7777);
    let skip = vec![0x00ff_00ff_00ff_00ffu64; 6];
    let mut ref_jobs = Vec::new();
    let ref_high = rust_scan_masked(&heap, &seen, &skip, 0, &mut ref_jobs);
    let mut out = Vec::new();
    let mut scratch = [HeapJob::default(); 7];
    let mut cur = 0usize;
    let mut high = 0usize;
    while cur < seen.len() {
        let (more, n, h, next) = heap_scan_v3::scan_32_masked_chunk(&heap[cur * 32..], &seen[cur..], &skip, cur, &mut scratch).unwrap();
        high = high.max(h);
        out.extend_from_slice(&scratch[..n]);
        if !more { break; }
        cur += next;
    }
    assert_eq!(high, ref_high);
    assert_eq!(out, ref_jobs);
}

#[test]
fn nonzero_tag_and_diff_and_dirty_pages_parity() {
    if !heap_scan_v3::supported() {
        return;
    }
    let tag = 0x4549_5676u32;
    for &count in &[0usize, 1, 7, 8, 9, 63, 64, 65, 257, 1024] {
        let mut rng = make_rng(0x5151 ^ count as u64);
        let mut heap = vec![0u8; count * 32];
        let mut prev = vec![0u8; count * 32];
        for i in 0..count {
            let off = i * 32;
            let w0 = if rng() % 5 == 0 { tag } else if rng() % 3 == 0 { 0 } else { rng() as u32 | 1 };
            let w1 = if rng() % 4 == 0 { 0 } else { rng() as u32 };
            let w2 = if rng() % 4 == 0 { 0 } else { rng() as u32 };
            heap[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            heap[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            heap[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            heap[off + 12..off + 32].fill(0xee);
            prev[off..off + 12].copy_from_slice(&heap[off..off + 12]);
            prev[off + 12..off + 32].fill(0x11);
            if i % 13 == 0 {
                prev[off + (i % 12)] ^= 1;
            }
        }
        let words = count.div_ceil(64);
        let mut ref_nz = vec![0u64; words];
        let mut ref_tags = vec![0u32; count.max(1)];
        let (rh, rnz, rtc, rovf) = rust_nonzero_tag(&heap, 100, count, tag, &mut ref_nz, &mut ref_tags);

        let mut got_nz = vec![0u64; words];
        let mut got_tags = vec![0u32; count.max(1)];
        let stats = heap_scan_v3::nonzero_tag_32(&heap, 100, count, tag, &mut got_nz, &mut got_tags).unwrap();
        assert_eq!((stats.high, stats.nz_count, stats.tag_count, stats.tag_overflow), (rh, rnz, rtc, rovf));
        assert_eq!(got_nz, ref_nz);
        assert_eq!(got_tags[..rtc as usize], ref_tags[..rtc as usize]);

        let mut ref_diff = Vec::new();
        let rdh = rust_diff(&heap, &prev, 100, count, &mut ref_diff);
        let mut got_diff = Vec::new();
        let mut scratch = [0u32; 11];
        let mut cur = 0usize;
        let mut gdh = 0usize;
        while cur < count {
            let (more, n, h, next) = heap_scan_v3::diff_32_chunk(&heap[cur * 32..], &prev[cur * 32..], 100 + cur, count - cur, &mut scratch).unwrap();
            gdh = gdh.max(h);
            got_diff.extend_from_slice(&scratch[..n]);
            if !more { break; }
            cur += next;
        }
        assert_eq!(gdh, rdh, "diff high count={count}");
        assert_eq!(got_diff, ref_diff, "diff idx count={count}");
    }

    // Dirty pages parity (4 KiB pages + unaligned tail page sizes).
    for &(ps, pc) in &[(4096usize, 64usize), (256, 16), (300, 11), (19, 7), (4096, 0)] {
        let mut cur = vec![0x42u8; ps * pc];
        let snap = cur.clone();
        for p in [0usize, 3, 6, 10, 31, 63] {
            if p < pc {
                cur[p * ps + (p * 17) % ps] ^= 0x80;
            }
        }
        let mut ref_out = vec![0u32; pc];
        let mut got_out = vec![0u32; pc];
        let rn = rust_filter_dirty_pages(&cur, &snap, ps, pc, &mut ref_out);
        let gn = heap_scan_v3::filter_dirty_pages(&cur, &snap, ps, pc, &mut got_out).unwrap();
        assert_eq!(gn, rn);
        assert_eq!(got_out[..gn], ref_out[..rn]);
        let _ = snap.len();
    }
}

fn bench_fn(iters: usize, mut f: impl FnMut() -> usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..12 {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc ^= f();
        }
        black_box(acc);
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        if ns < best { best = ns; }
    }
    best
}

#[test]
#[ignore = "timing"]
fn bench_heap_scan_v3_head_to_head() {
    assert!(heap_scan_v3::supported(), "AVX2+BMI1+BMI2 required");
    println!("\n=== W12-06 Pinned-core Benchmark: Rust vs v1(SSE2) vs pf(u64x4) vs v2(vpmovmskb) vs v3(vpblendvb+vmovmskps) ===");
    println!("{:<22} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7} | {:>7}", "unmasked case", "Rust live", "v1 SSE2", "v2 u8x32", "v3 u32x8", "v3/live", "v3/v1", "v3/v2");
    println!("{}", "-".repeat(102));

    for &(label, count, mode) in &[
        ("64 all-zero clean", 64usize, 0u8),
        ("512 all-zero clean", 512, 0),
        ("2048 all-zero clean", 2048, 0),
        ("2048 dense clean", 2048, 1),
        ("2048 dense 0.5% dirty", 2048, 2),
        ("2048 sparse 10% nz", 2048, 3),
        ("8192 dense clean", 8192, 1),
        ("8192 dense 0.5% dirty", 8192, 2),
    ] {
        let mut heap = vec![0u8; count * 32];
        let mut seen = vec![SeenSlot { words: [0; 3], state: 1, _pad: [0; 3] }; count];
        for i in 0..count {
            let nz = match mode { 0 => false, 1 | 2 => true, _ => (i % 10) == 0 };
            if nz {
                let w = [0x4549_5676u32, (i as u32).wrapping_mul(2654435761), 0x8000_0001];
                heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
                heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
                heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
                seen[i].words = w;
            }
            if mode == 2 && (i % 200 == 17) {
                seen[i].words[1] ^= 1;
            }
        }
        let iters = (400_000 / count).max(200);
        let mut jobs = Vec::with_capacity(64);
        let mut scratch = [HeapJob::default(); 256];
        let t_live = bench_fn(iters, || { jobs.clear(); rust_scan_unmasked(black_box(&heap), black_box(&seen), 0, &mut jobs) ^ jobs.len() });
        let t_v1 = bench_fn(iters, || { let (_, n, h, _) = heap_scan::scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap(); h ^ n });
        let t_v2 = bench_fn(iters, || { let (_, n, h, _) = heap_scan_v2::scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap(); h ^ n });
        let t_v3 = bench_fn(iters, || { let (_, n, h, _) = heap_scan_v3::scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap(); h ^ n });
        println!("{:<22} | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>6.2}x | {:>6.2}x | {:>6.2}x", label, t_live, t_v1, t_v2, t_v3, t_live / t_v3, t_v1 / t_v3, t_v2 / t_v3);
    }

    println!("\n{:<22} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7} | {:>7}", "masked case (2048)", "Rust ref", "pf mask", "v2 mask", "v3 mask", "v3/ref", "v3/pf", "v3/v2");
    println!("{}", "-".repeat(102));
    let count = 2048usize;
    let (heap, seen) = fill_heap_and_seen(count, 0, 0xaaaa_bbbb_cccc_dddd);
    let mut pf_scratch = [placed_fast::PfHeapJob::default(); 256];
    let mut scratch = [HeapJob::default(); 256];
    let mut jobs = Vec::with_capacity(64);
    for &(label, mode) in &[("all-zero mask", 0u8), ("half skipped", 1), ("sparse partial", 2)] {
        let mut skip = vec![0u64; 32];
        for (i, w) in skip.iter_mut().enumerate() {
            *w = match mode {
                0 => 0,
                1 => if i < 16 { !0 } else { 0 },
                _ => if i % 4 == 0 { 0x00ff_00ff_00ff_00ff } else { 0 },
            };
        }
        let t_ref = bench_fn(200, || { jobs.clear(); rust_scan_masked(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut jobs) ^ jobs.len() });
        let t_pf = bench_fn(200, || { let (_, n, h, _) = placed_fast::heap_scan_32_masked_chunk(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut pf_scratch).unwrap(); h ^ n });
        let t_v2 = bench_fn(200, || { let (_, n, h, _) = heap_scan_v2::scan_32_masked_chunk(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut scratch).unwrap(); h ^ n });
        let t_v3 = bench_fn(200, || { let (_, n, h, _) = heap_scan_v3::scan_32_masked_chunk(black_box(&heap), black_box(&seen), black_box(&skip), 0, &mut scratch).unwrap(); h ^ n });
        println!("{:<22} | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>6.2}x | {:>6.2}x | {:>6.2}x", label, t_ref, t_pf, t_v2, t_v3, t_ref / t_v3, t_pf / t_v3, t_v2 / t_v3);
    }

    // Companion kernels.
    let (h2, _) = fill_heap_and_seen(2048, 0, 0x1234);
    let mut prev = h2.clone();
    for i in (17..2048).step_by(200) { prev[i * 32 + 4] ^= 1; }
    let mut nz_bits = vec![0u64; 32];
    let mut tag_idx = vec![0u32; 2048];
    let mut diff_idx = vec![0u32; 256];
    let t_nz_r = bench_fn(200, || { let (h, n, t, _) = rust_nonzero_tag(black_box(&h2), 0, 2048, 0x4549_5676, &mut nz_bits, &mut tag_idx); h ^ n as usize ^ t as usize });
    let t_nz_v2 = bench_fn(200, || { let s = heap_scan_v2::nonzero_tag_32(black_box(&h2), 0, 2048, 0x4549_5676, &mut nz_bits, &mut tag_idx).unwrap(); s.high ^ s.nz_count as usize ^ s.tag_count as usize });
    let t_nz_v3 = bench_fn(200, || { let s = heap_scan_v3::nonzero_tag_32(black_box(&h2), 0, 2048, 0x4549_5676, &mut nz_bits, &mut tag_idx).unwrap(); s.high ^ s.nz_count as usize ^ s.tag_count as usize });
    println!("\nnonzero_tag_32 2048:       Rust={t_nz_r:.1}ns  v2={t_nz_v2:.1}ns  v3={t_nz_v3:.1}ns  v3/Rust={:.2}x  v3/v2={:.2}x", t_nz_r / t_nz_v3, t_nz_v2 / t_nz_v3);

    let mut dvec = Vec::with_capacity(64);
    let t_df_r = bench_fn(200, || { dvec.clear(); rust_diff(black_box(&h2), black_box(&prev), 0, 2048, &mut dvec) ^ dvec.len() });
    let t_df_v2 = bench_fn(200, || { let (_, n, h, _) = heap_scan_v2::diff_32_chunk(black_box(&h2), black_box(&prev), 0, 2048, &mut diff_idx).unwrap(); h ^ n });
    let t_df_v3 = bench_fn(200, || { let (_, n, h, _) = heap_scan_v3::diff_32_chunk(black_box(&h2), black_box(&prev), 0, 2048, &mut diff_idx).unwrap(); h ^ n });
    println!("diff_32 2048 (0.5% dirty): Rust={t_df_r:.1}ns  v2={t_df_v2:.1}ns  v3={t_df_v3:.1}ns  v3/Rust={:.2}x  v3/v2={:.2}x", t_df_r / t_df_v3, t_df_v2 / t_df_v3);

    let mut cur_p = vec![0x42u8; 64 * 4096];
    let snap_p = cur_p.clone();
    cur_p[10 * 4096 + 123] ^= 1;
    cur_p[50 * 4096 + 999] ^= 1;
    let mut dpages = vec![0u32; 64];
    let t_fp_r = bench_fn(200, || rust_filter_dirty_pages(black_box(&cur_p), black_box(&snap_p), 4096, 64, &mut dpages));
    let t_fp_v2 = bench_fn(200, || heap_scan_v2::filter_dirty_pages(black_box(&cur_p), black_box(&snap_p), 4096, 64, &mut dpages).unwrap());
    let t_fp_v3 = bench_fn(200, || heap_scan_v3::filter_dirty_pages(black_box(&cur_p), black_box(&snap_p), 4096, 64, &mut dpages).unwrap());
    println!("filter_dirty_pages 64x4K:  Rust={t_fp_r:.1}ns  v2={t_fp_v2:.1}ns  v3={t_fp_v3:.1}ns  v3/Rust={:.2}x  v3/v2={:.2}x", t_fp_r / t_fp_v3, t_fp_v2 / t_fp_v3);
}
