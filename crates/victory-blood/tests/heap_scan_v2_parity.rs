//! Exhaustive parity tests and pinned-core benchmarks for `blood/kernels/heap_scan_v2.blood`
//! (W10-07: AVX2 `u8x32` `vpmovmskb` descriptor-heap scanning & dirty-slot detection).

use std::hint::black_box;
use std::time::Instant;

use victory_blood::heap_scan::{self, HeapJob, SeenSlot};
use victory_blood::heap_scan_v2::{
    anchor, diff_32_chunk, enabled, filter_dirty_pages, index_batch, nonzero_tag_32, owners_match,
    scan_32_chunk, scan_32_into, scan_32_masked_chunk, scan_32_masked_into_raw, supported,
};
use victory_blood::placed_fast;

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
}

fn fill_slot(heap: &mut [u8], i: usize, w: [u32; 3], garbage: u8) {
    let off = i * 32;
    heap[off..off + 4].copy_from_slice(&w[0].to_le_bytes());
    heap[off + 4..off + 8].copy_from_slice(&w[1].to_le_bytes());
    heap[off + 8..off + 12].copy_from_slice(&w[2].to_le_bytes());
    heap[off + 12..off + 32].fill(garbage);
}

fn ref_scan_unmasked(heap: &[u8], seen: &[SeenSlot], base_idx: usize, jobs: &mut Vec<HeapJob>) -> usize {
    let mut high = 0usize;
    for (i, s) in seen.iter().enumerate() {
        let off = i * 32;
        let w = [0, 4, 8].map(|k| u32::from_le_bytes(heap[off + k..off + k + 4].try_into().unwrap()));
        let idx = base_idx + i;
        if (w[0] | w[1] | w[2]) != 0 { high = idx + 1; }
        if s.words != w || s.state == 0 { jobs.push(HeapJob { idx: idx as u32, w0: w[0], w1: w[1], w2: w[2] }); }
    }
    high
}

fn ref_scan_masked(heap: &[u8], seen: &[SeenSlot], skip_bits: &[u64], base_idx: usize, jobs: &mut Vec<HeapJob>) -> usize {
    let mut high = 0usize;
    for (i, s) in seen.iter().enumerate() {
        let idx = base_idx + i;
        if skip_bits.get(idx >> 6).is_some_and(|w| ((w >> (idx & 63)) & 1) != 0) { continue; }
        let off = i * 32;
        let w = [0, 4, 8].map(|k| u32::from_le_bytes(heap[off + k..off + k + 4].try_into().unwrap()));
        if (w[0] | w[1] | w[2]) != 0 { high = idx + 1; }
        if s.words != w || s.state == 0 { jobs.push(HeapJob { idx: idx as u32, w0: w[0], w1: w[1], w2: w[2] }); }
    }
    high
}

fn ref_nonzero_tag(heap: &[u8], base_idx: usize, count: usize, tag: u32) -> (usize, u64, Vec<u64>, Vec<u32>) {
    let (mut nz_bits, mut tags, mut nz_count, mut high) = (vec![0u64; count.div_ceil(64)], Vec::new(), 0u64, 0usize);
    for i in 0..count {
        let off = i * 32;
        let w = [0, 4, 8].map(|k| u32::from_le_bytes(heap[off + k..off + k + 4].try_into().unwrap()));
        if (w[0] | w[1] | w[2]) != 0 {
            nz_count += 1;
            high = base_idx + i + 1;
            nz_bits[i >> 6] |= 1u64 << (i & 63);
            if w[0] == tag { tags.push((base_idx + i) as u32); }
        }
    }
    (high, nz_count, nz_bits, tags)
}

fn ref_diff_32(cur: &[u8], prev: &[u8], base_idx: usize, count: usize) -> (usize, Vec<u32>) {
    let (mut high, mut out) = (0usize, Vec::new());
    for i in 0..count {
        let off = i * 32;
        let cw = [0, 4, 8].map(|k| u32::from_le_bytes(cur[off + k..off + k + 4].try_into().unwrap()));
        let pw = [0, 4, 8].map(|k| u32::from_le_bytes(prev[off + k..off + k + 4].try_into().unwrap()));
        if (cw[0] | cw[1] | cw[2]) != 0 { high = base_idx + i + 1; }
        if cw != pw { out.push((base_idx + i) as u32); }
    }
    (high, out)
}

fn ref_filter_dirty_pages(cur: &[u8], snap: &[u8], page_size: usize, page_count: usize) -> Vec<u32> {
    (0..page_count)
        .filter(|&p| cur[p * page_size..(p + 1) * page_size] != snap[p * page_size..(p + 1) * page_size])
        .map(|p| p as u32)
        .collect()
}

fn ref_index_batch(addrs: &[u64], is_addr: &[u8], spans: &[u32], start: u64, step: u64, count: u32, cap: u32) -> (Vec<u64>, bool) {
    let step_nz = step.max(1);
    let mut legacy = false;
    let out = addrs.iter().enumerate().map(|(s, &table)| {
        if is_addr[s] == 0 { return u64::MAX; }
        let span = spans.get(s).copied().unwrap_or(0);
        let word = table.checked_sub(start).and_then(|rel| {
            if step_nz.is_power_of_two() { (rel & (step_nz - 1) == 0).then_some(rel >> step_nz.trailing_zeros()) }
            else { (rel % step_nz == 0).then_some(rel / step_nz) }
        }).and_then(|q| u32::try_from(q).ok())
          .filter(|&idx| idx < count && u64::from(idx) + u64::from(span) <= u64::from(cap))
          .map_or(u64::MAX, u64::from);
        if word == u64::MAX && span != 0 { legacy = true; }
        word
    }).collect();
    (out, legacy)
}

#[test]
fn anchor_and_feature_detection() {
    assert_ne!(anchor(), 0);
    let _ = supported();
    let _ = enabled();
}

#[test]
fn parity_scan_32_unmasked_sizes_states_and_overflow() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 63, 64, 65, 513, 2048] {
        for &dirty_mod in &[0usize, 1, 3, 7, 31, 200] {
            let mut heap = vec![0u8; count * 32];
            let mut seen = vec![SeenSlot::default(); count];
            for i in 0..count {
                let nz = (rng.next() & 3) != 0;
                let w = if nz { [rng.next() as u32 | 1, rng.next() as u32, rng.next() as u32] } else { [0; 3] };
                fill_slot(&mut heap, i, w, (0x80 ^ i as u8) | 1);
                let state = match rng.next() % 12 {
                    0 => 0u8,
                    1 => 2u8,
                    2 => 255u8,
                    _ => 1u8,
                };
                let mut sw = w;
                if dirty_mod != 0 && (i % dirty_mod == 0) {
                    sw[i % 3] ^= 1u32 << (rng.next() % 32);
                }
                seen[i] = SeenSlot { words: sw, state, _pad: [0x55, 0xaa, 0xff] };
            }
            let base_idx = 1003;
            let mut ref_jobs = Vec::new();
            let ref_high = ref_scan_unmasked(&heap, &seen, base_idx, &mut ref_jobs);

            let mut got_jobs = Vec::new();
            let got_high = scan_32_into(&heap, &seen, base_idx, &mut got_jobs, &|i, w| HeapJob {
                idx: i as u32,
                w0: w[0],
                w1: w[1],
                w2: w[2],
            })
            .unwrap();
            assert_eq!(got_high, ref_high, "high count={count} dirty_mod={dirty_mod}");
            assert_eq!(got_jobs, ref_jobs, "jobs count={count} dirty_mod={dirty_mod}");

            // Force repeated scratch overflows with tiny capacity (3).
            if count <= 65 {
                let mut tiny_jobs = Vec::new();
                let mut scratch = [HeapJob::default(); 3];
                let mut cur = 0usize;
                let mut high = 0usize;
                while cur < count {
                    let (more, n, h, next) =
                        scan_32_chunk(&heap[cur * 32..], &seen[cur..], base_idx + cur, &mut scratch).unwrap();
                    high = high.max(h);
                    tiny_jobs.extend_from_slice(&scratch[..n]);
                    if !more {
                        break;
                    }
                    assert!(next > 0 || n == 0);
                    cur += next;
                }
                assert_eq!(high, ref_high, "tiny high count={count} dirty_mod={dirty_mod}");
                assert_eq!(tiny_jobs, ref_jobs, "tiny jobs count={count} dirty_mod={dirty_mod}");
            }
        }
    }
    // Invalid lengths must return None cleanly without trapping.
    assert!(scan_32_chunk(&[0u8; 16], &[SeenSlot::default(); 1], 0, &mut []).is_none());
}

#[test]
fn parity_scan_32_masked_all_patterns_and_overflow() {
    let mut rng = Rng(0xfeed_face_cafe_babe);
    for &base_idx in &[0usize, 1, 17, 63, 64, 127, 1000] {
        for &count in &[0usize, 1, 7, 16, 33, 64, 128, 193, 512, 1024] {
            let mut heap = vec![0u8; count * 32];
            let mut seen = vec![SeenSlot::default(); count];
            for i in 0..count {
                let nz = (rng.next() & 3) != 0;
                let w = if nz { [rng.next() as u32 | 1, rng.next() as u32, rng.next() as u32] } else { [0; 3] };
                fill_slot(&mut heap, i, w, 0xcd);
                let state = if (rng.next() % 9) == 0 { 0u8 } else { 1u8 };
                let mut sw = w;
                if (rng.next() % 5) == 0 {
                    sw[i % 3] ^= 1;
                }
                seen[i] = SeenSlot { words: sw, state, _pad: [0x11, 0x22, 0x33] };
            }
            let n_words = (base_idx + count).div_ceil(64) + 1;
            let patterns: Vec<Vec<u64>> = vec![
                vec![0u64; n_words],
                vec![!0u64; n_words],
                (0..n_words).map(|w| if w % 3 == 0 { 0 } else if w % 3 == 1 { !0 } else { rng.next() }).collect(),
                (0..n_words).map(|_| rng.next()).collect(),
            ];
            for (pat_i, skip_bits) in patterns.iter().enumerate() {
                let mut ref_jobs = Vec::new();
                let ref_high = ref_scan_masked(&heap, &seen, skip_bits, base_idx, &mut ref_jobs);
                let mut got_jobs = Vec::new();
                let got_high = unsafe {
                    scan_32_masked_into_raw(
                        &heap,
                        &seen,
                        skip_bits.as_ptr(),
                        skip_bits.len(),
                        base_idx,
                        &mut got_jobs,
                        &|i, w| HeapJob { idx: i as u32, w0: w[0], w1: w[1], w2: w[2] },
                    )
                    .unwrap()
                };
                assert_eq!(got_high, ref_high, "masked high base={base_idx} count={count} pat={pat_i}");
                assert_eq!(got_jobs, ref_jobs, "masked jobs base={base_idx} count={count} pat={pat_i}");

                if count <= 193 {
                    let mut tiny_jobs = Vec::new();
                    let mut scratch = [HeapJob::default(); 5];
                    let mut cur = 0usize;
                    let mut high = 0usize;
                    while cur < count {
                        let (more, n, h, next) = scan_32_masked_chunk(
                            &heap[cur * 32..],
                            &seen[cur..],
                            skip_bits,
                            base_idx + cur,
                            &mut scratch,
                        )
                        .unwrap();
                        high = high.max(h);
                        tiny_jobs.extend_from_slice(&scratch[..n]);
                        if !more {
                            break;
                        }
                        cur += next;
                    }
                    assert_eq!(high, ref_high, "masked tiny high base={base_idx} count={count} pat={pat_i}");
                    assert_eq!(tiny_jobs, ref_jobs, "masked tiny jobs base={base_idx} count={count} pat={pat_i}");
                }
            }
        }
    }
}

#[test]
fn parity_nonzero_tag_diff_pages_index_and_owners() {
    const TAG: u32 = 0x4549_5676;
    let mut rng = Rng(0xdead_beef_1337_0001);

    // 1. nonzero_tag_32
    for &count in &[0usize, 1, 7, 8, 9, 63, 64, 65, 255, 513, 1024] {
        let mut heap = vec![0u8; count * 32];
        for i in 0..count {
            let kind = rng.next() % 5;
            let w = match kind {
                0 => [0, 0, 0],
                1 => [TAG, rng.next() as u32, rng.next() as u32],
                _ => [rng.next() as u32 | 1, rng.next() as u32, rng.next() as u32],
            };
            fill_slot(&mut heap, i, w, 0xee);
        }
        let base_idx = 77;
        let (ref_high, ref_nz, ref_bits, ref_tags) = ref_nonzero_tag(&heap, base_idx, count, TAG);
        let mut got_bits = vec![0u64; count.div_ceil(64).max(1)];
        let mut got_tags = vec![0u32; count.max(1)];
        let stats = nonzero_tag_32(&heap, base_idx, count, TAG, &mut got_bits, &mut got_tags).unwrap();
        assert_eq!(stats.high, ref_high, "nz high count={count}");
        assert_eq!(stats.nz_count, ref_nz, "nz count={count}");
        assert!(!stats.tag_overflow);
        assert_eq!(&got_bits[..ref_bits.len()], &ref_bits[..], "nz bits count={count}");
        assert_eq!(&got_tags[..stats.tag_count as usize], &ref_tags[..], "tags count={count}");
    }

    // 2. diff_32
    for &count in &[0usize, 1, 7, 8, 9, 64, 257, 1024] {
        let mut cur = vec![0u8; count * 32];
        let mut prev = vec![0u8; count * 32];
        for i in 0..count {
            let nz = (rng.next() & 1) != 0;
            let w = if nz { [rng.next() as u32, rng.next() as u32, rng.next() as u32] } else { [0; 3] };
            fill_slot(&mut prev, i, w, 0x11);
            let mut cw = w;
            if (rng.next() % 7) == 0 {
                cw[i % 3] ^= 0x0080_0000;
            }
            fill_slot(&mut cur, i, cw, 0x99);
        }
        let base_idx = 500;
        let (ref_high, ref_idx) = ref_diff_32(&cur, &prev, base_idx, count);
        let mut got_idx = Vec::new();
        let mut scratch = [0u32; 7];
        let mut at = 0usize;
        let mut high = 0usize;
        while at < count {
            let (more, n, h, next) =
                diff_32_chunk(&cur[at * 32..], &prev[at * 32..], base_idx + at, count - at, &mut scratch).unwrap();
            high = high.max(h);
            got_idx.extend_from_slice(&scratch[..n]);
            if !more {
                break;
            }
            at += next;
        }
        assert_eq!(high, ref_high, "diff high count={count}");
        assert_eq!(got_idx, ref_idx, "diff idx count={count}");
    }

    // 3. filter_dirty_pages
    for &(page_size, page_count) in &[(1usize, 5), (31, 4), (32, 16), (128, 32), (160, 10), (4096, 64)] {
        let mut snap = vec![0x42u8; page_size * page_count];
        let mut cur = snap.clone();
        for p in 0..page_count {
            if (rng.next() % 3) == 0 {
                let off = p * page_size + (rng.next() as usize % page_size);
                cur[off] ^= 1;
            }
        }
        if page_count > 1 && page_size > 10 {
            snap[0] = 0x42;
        }
        let ref_dirty = ref_filter_dirty_pages(&cur, &snap, page_size, page_count);
        let mut got = vec![0u32; page_count];
        let n = filter_dirty_pages(&cur, &snap, page_size, page_count, &mut got).unwrap();
        assert_eq!(n, ref_dirty.len());
        assert_eq!(&got[..n], &ref_dirty[..]);
    }

    // 4. index_batch (pow2 and non-pow2 step)
    for &step in &[32u64, 48u64, 64u64] {
        let start = 0x10_0000u64;
        let count = 1_245_184u32;
        let cap = 1_000_000u32;
        let addrs: Vec<u64> = (0..21u64)
            .map(|i| match i % 5 {
                0 => start + i * step * 1000,
                1 => start + i * step + 7, // misaligned
                2 => start - step,         // before start
                3 => start + u64::from(cap - 2) * step,
                _ => start + u64::from(count + 10) * step,
            })
            .collect();
        let is_addr: Vec<u8> = (0..21).map(|i| if i % 4 == 0 { 0 } else { 1 }).collect();
        let spans: Vec<u32> = (0..21).map(|i| if i % 3 == 0 { 0 } else { 8 }).collect();
        let (ref_words, ref_legacy) = ref_index_batch(&addrs, &is_addr, &spans, start, step, count, cap);
        let mut got_words = vec![0u64; 21];
        let got_legacy = index_batch(&addrs, &is_addr, &spans, start, step, count, cap, &mut got_words).unwrap();
        assert_eq!(got_legacy, ref_legacy, "index_batch legacy step={step}");
        assert_eq!(got_words, ref_words, "index_batch words step={step}");
    }

    // 5. owners_match
    for &n in &[0usize, 1, 3, 4, 5, 15, 16, 63] {
        let addrs: Vec<u64> = (0..n).map(|i| 0x7000_0000 + i as u64 * 0x1000).collect();
        assert!(!owners_match(&addrs, 0x9999));
        for &t in &addrs {
            assert!(owners_match(&addrs, t));
        }
    }
}

fn bench_ns(iters: usize, mut f: impl FnMut() -> usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..8 {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc ^= f();
        }
        black_box(acc);
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        if ns < best {
            best = ns;
        }
    }
    best
}

#[test]
#[ignore = "timing"]
fn bench_heap_scan_v2_head_to_head() {
    println!("\n=== W10-07 Pinned-core Benchmark: Rust vs old heap_scan (SSE2) vs placed_fast (u64x4) vs heap_scan_v2 (AVX2 vpmovmskb) ===");
    println!(
        "{:<24} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7}",
        "unmasked case", "Rust live", "old SSE2", "pf u64x4", "v2 u8x32", "vs live", "vs old"
    );
    println!("{}", "-".repeat(96));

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
        for (i, slot) in seen.iter_mut().enumerate().take(count) {
            let nz = match mode {
                0 => false,
                1 | 2 => true,
                _ => (i % 10) == 0,
            };
            if nz {
                let w = [0x4549_5676u32, (i as u32).wrapping_mul(2654435761), 0x8000_0001];
                fill_slot(&mut heap, i, w, 0xaa);
                slot.words = w;
            }
            if mode == 2 && (i % 200 == 17) {
                slot.words[1] ^= 1;
            }
        }
        let iters = (400_000 / count).max(200);
        let mut jobs = Vec::with_capacity(64);
        let mut scratch = [HeapJob::default(); 256];
        let mut pf_scratch = [placed_fast::PfHeapJob::default(); 256];

        let t_live = bench_ns(iters, || {
            jobs.clear();
            let h = ref_scan_unmasked(black_box(&heap), black_box(&seen), 0, &mut jobs);
            h ^ jobs.len()
        });
        let t_old = bench_ns(iters, || {
            let (_, n, h, _) = heap_scan::scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap();
            h ^ n
        });
        let t_pf = bench_ns(iters, || {
            let (_, n, h, _) = placed_fast::heap_scan_32_avx2_chunk(black_box(&heap), black_box(&seen), 0, &mut pf_scratch).unwrap();
            h ^ n
        });
        let t_v2 = bench_ns(iters, || {
            let (_, n, h, _) = scan_32_chunk(black_box(&heap), black_box(&seen), 0, &mut scratch).unwrap();
            h ^ n
        });
        println!(
            "{:<24} | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>6.2}x | {:>6.2}x",
            label,
            t_live,
            t_old,
            t_pf,
            t_v2,
            t_live / t_v2,
            t_old / t_v2,
        );
    }

    println!("\n{:<24} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7}", "masked case (2048)", "Rust ref", "pf mask", "v2 mask", "vs ref", "vs pf");
    println!("{}", "-".repeat(80));
    let count = 2048usize;
    let mut heap = vec![0u8; count * 32];
    let mut seen = vec![SeenSlot { words: [0; 3], state: 1, _pad: [0; 3] }; count];
    for (i, slot) in seen.iter_mut().enumerate().take(count) {
        let w = [0x4549_5676u32, (i as u32).wrapping_mul(1664525), 0x8000_0001];
        fill_slot(&mut heap, i, w, 0x55);
        slot.words = w;
        if i % 200 == 17 {
            slot.words[1] ^= 1;
        }
    }
    let words = count / 64;
    for &(label, skip_bits_mode) in &[
        ("all-zero mask", 0u8),
        ("half skipped", 1),
        ("sparse partial", 2),
    ] {
        let skip_bits: Vec<u64> = (0..words)
            .map(|w| match skip_bits_mode {
                0 => 0u64,
                1 => if w % 2 == 0 { !0u64 } else { 0u64 },
                _ => if w % 4 == 0 { 0x00ff_00ff_0000_0001 } else { 0u64 },
            })
            .collect();
        let mut jobs = Vec::with_capacity(64);
        let mut scratch = [HeapJob::default(); 256];
        let mut pf_scratch = [placed_fast::PfHeapJob::default(); 256];
        let iters = 300;
        let t_ref = bench_ns(iters, || {
            jobs.clear();
            let h = ref_scan_masked(black_box(&heap), black_box(&seen), black_box(&skip_bits), 0, &mut jobs);
            h ^ jobs.len()
        });
        let t_pf = bench_ns(iters, || {
            let (_, n, h, _) = placed_fast::heap_scan_32_masked_chunk(black_box(&heap), black_box(&seen), black_box(&skip_bits), 0, &mut pf_scratch).unwrap();
            h ^ n
        });
        let t_v2 = bench_ns(iters, || {
            let (_, n, h, _) = scan_32_masked_chunk(black_box(&heap), black_box(&seen), black_box(&skip_bits), 0, &mut scratch).unwrap();
            h ^ n
        });
        println!(
            "{:<24} | {:>7.1}ns | {:>7.1}ns | {:>7.1}ns | {:>6.2}x | {:>6.2}x",
            label,
            t_ref,
            t_pf,
            t_v2,
            t_ref / t_v2,
            t_pf / t_v2,
        );
    }

    // filter_dirty_pages (64 x 4 KiB = 256 KiB)
    let page_size = 4096usize;
    let page_count = 64usize;
    let snap = vec![0x33u8; page_size * page_count];
    let mut cur = snap.clone();
    cur[10 * page_size + 100] ^= 1;
    cur[50 * page_size + 2000] ^= 1;
    let mut out_pages = vec![0u32; page_count];
    let t_ref_p = bench_ns(2000, || ref_filter_dirty_pages(black_box(&cur), black_box(&snap), page_size, page_count).len());
    let t_v2_p = bench_ns(2000, || filter_dirty_pages(black_box(&cur), black_box(&snap), page_size, page_count, &mut out_pages).unwrap());
    println!("\nfilter_dirty_pages 64x4K: Rust={t_ref_p:.1}ns  Blood_v2={t_v2_p:.1}ns  speedup={:.2}x", t_ref_p / t_v2_p);

    // nonzero_tag_32 (2048 slots)
    let mut out_bits = vec![0u64; count.div_ceil(64)];
    let mut out_tags = vec![0u32; count];
    let t_ref_nz = bench_ns(500, || ref_nonzero_tag(black_box(&heap), 0, count, 0x4549_5676).0);
    let t_v2_nz = bench_ns(500, || nonzero_tag_32(black_box(&heap), 0, count, 0x4549_5676, &mut out_bits, &mut out_tags).unwrap().high);
    println!("nonzero_tag_32 2048:      Rust={t_ref_nz:.1}ns  Blood_v2={t_v2_nz:.1}ns  speedup={:.2}x", t_ref_nz / t_v2_nz);

    // diff_32 (2048 slots, 0.5% dirty)
    let mut prev = heap.clone();
    for i in (17..count).step_by(200) {
        prev[i * 32 + 4] ^= 1;
    }
    let mut out_diff = vec![0u32; 256];
    let t_ref_df = bench_ns(500, || ref_diff_32(black_box(&heap), black_box(&prev), 0, count).1.len());
    let t_v2_df = bench_ns(500, || diff_32_chunk(black_box(&heap), black_box(&prev), 0, count, &mut out_diff).unwrap().1);
    println!("diff_32 2048 (0.5% dir):  Rust={t_ref_df:.1}ns  Blood_v2={t_v2_df:.1}ns  speedup={:.2}x", t_ref_df / t_v2_df);

    // index_batch (21 slots, pow2 step=32) — stack buffer (no heap alloc) vs Blood v2
    let start = 0x10_0000u64;
    let addrs: Vec<u64> = (0..21u64).map(|i| start + i * 3200).collect();
    let is_addr = [1u8; 21];
    let spans = [8u32; 21];
    let mut out_words = [0u64; 21];
    let mut ref_words = [0u64; 21];
    let t_ref_ix = bench_ns(5000, || {
        let mut legacy = false;
        for s in 0..21usize {
            let t = black_box(addrs[s]);
            let span = black_box(spans[s]);
            let w = t.checked_sub(start).filter(|r| r & 31 == 0).map(|r| r >> 5).filter(|&q| q < 1_245_184 && q + u64::from(span) <= 1_000_000).unwrap_or(u64::MAX);
            if w == u64::MAX && span != 0 { legacy = true; }
            ref_words[s] = w;
        }
        usize::from(legacy) ^ (ref_words[20] as usize)
    });
    let t_v2_ix = bench_ns(5000, || usize::from(index_batch(black_box(&addrs), black_box(&is_addr), black_box(&spans), start, 32, 1_245_184, 1_000_000, &mut out_words).unwrap()) ^ (out_words[20] as usize));
    println!("index_batch 21 (pow2/noa):Rust={t_ref_ix:.1}ns  Blood_v2={t_v2_ix:.1}ns  speedup={:.2}x", t_ref_ix / t_v2_ix);

    // owners_match (16 slots)
    let o_addrs: Vec<u64> = (0..16u64).map(|i| 0x7000 + i * 32).collect();
    let t_ref_om = bench_ns(10_000, || usize::from(black_box(&o_addrs).contains(&0x71e0)));
    let t_v2_om = bench_ns(10_000, || usize::from(owners_match(black_box(&o_addrs), 0x71e0)));
    println!("owners_match 16 (miss/e): Rust={t_ref_om:.1}ns  Blood_v2={t_v2_om:.1}ns  speedup={:.2}x", t_ref_om / t_v2_om);
}
