//! Exhaustive + randomized parity tests and pinned-core 3-way benchmarks for
//! `blood/kernels/table_scan_v3.blood` (W9-13).

use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_blood::root_args;
use victory_blood::table_scan_v3::{
    OverlapSeg, SlotScan, anchor, diff_bytes_u8x32, enabled, log_overlap_aos, scan_slot_tags,
    scan_slot_tags_raw, supported, write_gen_chunks_raw, write_gen_pages_pair_raw,
    write_gen_pages_raw,
};

const HASH_K: u64 = 0x9E37_79B9_7F4A_7C15;
const VIEW_TAG: u32 = 0x4549_5676;

#[repr(align(64))]
struct PaddedGen(AtomicU64);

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

fn ref_mix_pages(gens: &[PaddedGen], first: u64, last: u64, mut acc: u64) -> u64 {
    if first > last {
        return acc;
    }
    let mask = gens.len() - 1;
    let mut at = first;
    loop {
        let g = gens[(at as usize) & mask].0.load(Ordering::Acquire);
        acc = acc.wrapping_mul(HASH_K) ^ g;
        if at == last {
            break;
        }
        at += 1;
    }
    acc
}

fn ref_mix_chunks(gens: &[AtomicU64], first: u64, last: u64, mut acc: u64) -> u64 {
    if first > last {
        return acc;
    }
    let mask = gens.len() - 1;
    let mut at = first;
    loop {
        let g = gens[(at as usize) & mask].load(Ordering::Acquire);
        acc = acc.wrapping_mul(HASH_K) ^ g;
        if at == last {
            break;
        }
        at += 1;
    }
    acc
}

fn ref_scan_slot_tags(table: &[u8], max_slots: usize) -> (SlotScan, [u64; 4]) {
    let mut bits = [0u64; 4];
    let mut zeros = 0u64;
    let mut records = 0u64;
    let mut stopped_foreign = false;
    let mut scanned_len = max_slots;
    for i in 0..max_slots {
        let off = i * 32;
        let w0 = u32::from_le_bytes(table[off..off + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(table[off + 4..off + 8].try_into().unwrap());
        let w2 = u32::from_le_bytes(table[off + 8..off + 12].try_into().unwrap());
        if w0 == VIEW_TAG {
            bits[i >> 6] |= 1u64 << (i & 63);
            records += 1;
        } else if w0 == 0 && w1 == 0 && w2 == 0 {
            zeros += 1;
        } else {
            scanned_len = i + 1;
            stopped_foreign = true;
            break;
        }
    }
    (
        SlotScan {
            scanned_len,
            zeros,
            records,
            stopped_foreign,
            probe_has_tag: (bits[0] & 0x0f) != 0,
        },
        bits,
    )
}

fn ref_overlaps(log: &VecDeque<(u64, u64, u64)>, table: u64, end: u64, since: u64) -> bool {
    log.iter()
        .rev()
        .take_while(|e| e.0 > since)
        .any(|&(_, s, e)| s < end && e > table)
}

fn tsv3_overlaps(log: &VecDeque<(u64, u64, u64)>, table: u64, end: u64, since: u64) -> bool {
    let (a, b) = log.as_slices();
    match log_overlap_aos(b, since, table, end) {
        Some(OverlapSeg::Hit) => true,
        Some(OverlapSeg::Clean) => false,
        Some(OverlapSeg::Continue) => match log_overlap_aos(a, since, table, end) {
            Some(OverlapSeg::Hit) => true,
            Some(OverlapSeg::Clean | OverlapSeg::Continue) => false,
            None => ref_overlaps(log, table, end, since),
        },
        None => ref_overlaps(log, table, end, since),
    }
}

#[test]
fn anchor_links_and_cpu_check() {
    assert_ne!(anchor(), 0);
    let _ = supported();
    let _ = enabled();
}

#[test]
fn write_gen_pages_and_chunks_parity() {
    const N: usize = 4096;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let pages: Vec<PaddedGen> = (0..N).map(|_| PaddedGen(AtomicU64::new(rng.next()))).collect();
    let chunks: Vec<AtomicU64> = (0..N).map(|_| AtomicU64::new(rng.next())).collect();
    let mask = (N - 1) as u64;

    // Empty range (first > last).
    // SAFETY: valid aligned arrays.
    unsafe {
        assert_eq!(write_gen_pages_raw(pages.as_ptr() as u64, mask, 10, 9, 42), 42);
        assert_eq!(write_gen_chunks_raw(chunks.as_ptr() as u64, mask, 10, 9, 42), 42);
    }

    // All spans 1..=20 plus wraparound across bucket boundary and near u64::MAX.
    for span in 0u64..=20 {
        for &first in &[0u64, 1, 4094, 4095, 4096, 12_345, u64::MAX - span] {
            let last = first + span;
            let acc = rng.next();
            let exp_p = ref_mix_pages(&pages, first, last, acc);
            let exp_c = ref_mix_chunks(&chunks, first, last, acc);
            // SAFETY: valid aligned power-of-two arrays.
            unsafe {
                let got_p = write_gen_pages_raw(pages.as_ptr() as u64, mask, first, last, acc);
                let got_c = write_gen_chunks_raw(chunks.as_ptr() as u64, mask, first, last, acc);
                assert_eq!(got_p, exp_p, "pages first={first} span={span}");
                assert_eq!(got_c, exp_c, "chunks first={first} span={span}");
                // Also verify parity against existing root_args kernel (skip u64::MAX wrap).
                if last < u64::MAX {
                    assert_eq!(got_p, root_args::write_gen_pages_raw(pages.as_ptr() as u64, mask, first, last, acc));
                    assert_eq!(got_c, root_args::write_gen_chunks_raw(chunks.as_ptr() as u64, mask, first, last, acc));
                }
            }
        }
    }

    // Fused pair parity (both orderings + equal + empty).
    for first in [0u64, 4093, 2000] {
        for sa in 0u64..=10 {
            for sb in 0u64..=10 {
                let la = first + sa;
                let lb = first + sb;
                let acc = rng.next();
                let exp_a = ref_mix_pages(&pages, first, la, acc);
                let exp_b = ref_mix_pages(&pages, first, lb, acc);
                // SAFETY: valid aligned power-of-two array.
                let (ga, gb) = unsafe { write_gen_pages_pair_raw(pages.as_ptr() as u64, mask, first, la, lb, acc) };
                assert_eq!((ga, gb), (exp_a, exp_b), "pair first={first} sa={sa} sb={sb}");
            }
        }
    }
    // Empty pair case.
    // SAFETY: valid aligned array.
    let (ea, eb) = unsafe { write_gen_pages_pair_raw(pages.as_ptr() as u64, mask, 50, 49, 48, 99) };
    assert_eq!((ea, eb), (99, 99));
}

#[test]
fn scan_slot_tags_exhaustive_and_random() {
    let mut rng = Rng(0xcafe_babe_1234_5678);
    let mut bits = [0u64; 4];

    // All lengths 0..=256 with tags, zeros, and foreign slots at varied positions.
    for max_slots in [0usize, 1, 2, 3, 4, 5, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256] {
        let mut table = vec![0u8; max_slots * 32];
        for i in 0..max_slots {
            let off = i * 32;
            match rng.range(10) {
                0..=5 => {
                    table[off..off + 4].copy_from_slice(&VIEW_TAG.to_le_bytes());
                    for b in &mut table[off + 4..off + 32] {
                        *b = rng.next() as u8;
                    }
                }
                6..=8 => {
                    // Zero words[0..3]; garbage in bytes 12..32 must still count as zero slot!
                    for b in &mut table[off + 12..off + 32] {
                        *b = rng.next() as u8;
                    }
                }
                _ => {
                    // Foreign slot (possibly non-zero in w1 or w2 only).
                    let which = (rng.range(3) * 4) as usize;
                    table[off + which..off + which + 4].copy_from_slice(&0x3f80_0000u32.to_le_bytes());
                }
            }
        }
        let (exp, exp_bits) = ref_scan_slot_tags(&table, max_slots);
        let got = scan_slot_tags(&table, max_slots, &mut bits).expect("valid args");
        assert_eq!(got, exp, "max_slots={max_slots}");
        assert_eq!(bits, exp_bits, "bits max_slots={max_slots}");

        if max_slots > 0 {
            let mut bits_raw = [0u64; 4];
            // SAFETY: `table` covers `max_slots * 32` readable bytes.
            let got_raw = unsafe { scan_slot_tags_raw(table.as_ptr() as u64, max_slots, &mut bits_raw) }.unwrap();
            assert_eq!(got_raw, exp);
            assert_eq!(bits_raw, exp_bits);
        }
    }

    // Specific byte-boundary edge: single flipped byte in VIEW_TAG or w2.
    let mut edge = vec![0u8; 4 * 32];
    for pos in [0usize, 1, 2, 3, 4, 7, 8, 11] {
        edge.fill(0);
        edge[0..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
        edge[pos] ^= 0x01;
        let (exp, exp_bits) = ref_scan_slot_tags(&edge, 4);
        let got = scan_slot_tags(&edge, 4, &mut bits).unwrap();
        assert_eq!(got, exp, "edge pos={pos}");
        assert_eq!(bits, exp_bits, "edge bits pos={pos}");
    }

    // Invalid lengths return None (never trap).
    assert_eq!(scan_slot_tags(&[0u8; 31], 1, &mut bits), None);
    assert_eq!(scan_slot_tags(&vec![0u8; 257 * 32], 257, &mut bits), None);
}

#[test]
fn diff_bytes_u8x32_exhaustive() {
    for n in [0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 256, 513] {
        let a: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
        let mut b = a.clone();
        assert_eq!(diff_bytes_u8x32(&a, &b, n), None, "equal n={n}");
        for pos in [0usize, 1, 15, 31, 32, 63, 64, n.saturating_sub(1)] {
            if pos >= n {
                continue;
            }
            b[pos] ^= 0x80;
            assert_eq!(diff_bytes_u8x32(&a, &b, n), Some(pos), "n={n} pos={pos}");
            b[pos] ^= 0x80;
            b[pos] ^= 0x01;
            assert_eq!(diff_bytes_u8x32(&a, &b, n), Some(pos), "n={n} pos={pos} lsb");
            b[pos] ^= 0x01;
        }
    }
    // Truncated `n_bytes`.
    let a = [1u8; 100];
    let mut b = a;
    b[80] = 2;
    assert_eq!(diff_bytes_u8x32(&a, &b, 80), None);
    assert_eq!(diff_bytes_u8x32(&a, &b, 81), Some(80));
}

#[test]
fn log_overlap_aos_exhaustive_and_wrap() {
    let mut rng = Rng(0xfeed_cafe_0102_0304);
    let mut dq: VecDeque<(u64, u64, u64)> = VecDeque::with_capacity(64);
    for ep in 1u64..=200 {
        if dq.len() == 64 {
            dq.pop_front();
        }
        let s = rng.range(64) * 0x100;
        let e = s + (1 + rng.range(8)) * 0x100;
        dq.push_back((ep, s, e));
        for &since in &[0, ep.saturating_sub(64), ep.saturating_sub(32), ep.saturating_sub(5), ep.saturating_sub(1), ep] {
            for _ in 0..8 {
                let t = rng.range(72) * 0x100;
                let te = t + (1 + rng.range(6)) * 0x100;
                assert_eq!(
                    tsv3_overlaps(&dq, t, te, since),
                    ref_overlaps(&dq, t, te, since),
                    "ep={ep} since={since} [{t:#x}, {te:#x})"
                );
            }
        }
    }
}

fn bench_median(mut f: impl FnMut() -> u64) -> (std::time::Duration, u64) {
    let mut acc = f(); // warmup
    let mut samples = [std::time::Duration::ZERO; 5];
    for s in &mut samples {
        let t0 = Instant::now();
        acc = f();
        *s = t0.elapsed();
    }
    samples.sort_unstable();
    (samples[2], acc)
}

#[test]
#[ignore = "pinned-core 3-way benchmark: run with taskset -c 0"]
fn bench_table_scan_v3_3way() {
    let mut rng = Rng(0x1357_9bdf_2468_ace0);

    // 1. write_gen_pages: span 1, 2, 3 (8 KiB table) and 17 (worst-case >64 KiB).
    {
        const N: usize = 4096;
        let pages: Vec<PaddedGen> = (0..N).map(|_| PaddedGen(AtomicU64::new(rng.next()))).collect();
        let mask = (N - 1) as u64;
        let iters = 1_000_000u32;
        for &span in &[0u64, 1, 2, 16] {
            let (d_orig, a0) = bench_median(|| {
                let mut a = 0u64;
                for k in 0..iters {
                    let f = ((k as u64).wrapping_mul(17)) & mask;
                    // SAFETY: valid aligned array.
                    a ^= unsafe { root_args::write_gen_pages_raw(pages.as_ptr() as u64, mask, f, f + span, k as u64) };
                }
                black_box(a)
            });
            let (d_safe, a1) = bench_median(|| {
                let mut a = 0u64;
                for k in 0..iters {
                    let f = ((k as u64).wrapping_mul(17)) & mask;
                    a ^= ref_mix_pages(black_box(&pages), f, f + span, k as u64);
                }
                black_box(a)
            });
            let (d_v3, a2) = bench_median(|| {
                let mut a = 0u64;
                for k in 0..iters {
                    let f = ((k as u64).wrapping_mul(17)) & mask;
                    // SAFETY: valid aligned array.
                    a ^= unsafe { write_gen_pages_raw(pages.as_ptr() as u64, mask, f, f + span, k as u64) };
                }
                black_box(a)
            });
            assert_eq!((a0, a1), (a2, a2));
            println!(
                "write_gen_pages(n={:2}): root_args={:.2} ns | safe_rust={:.2} ns | tsv3_blood={:.2} ns | vs_orig={:.2}x | vs_safe={:.2}x",
                span + 1,
                d_orig.as_nanos() as f64 / iters as f64,
                d_safe.as_nanos() as f64 / iters as f64,
                d_v3.as_nanos() as f64 / iters as f64,
                d_orig.as_secs_f64() / d_v3.as_secs_f64(),
                d_safe.as_secs_f64() / d_v3.as_secs_f64(),
            );
        }
    }

    // 2. scan_slot_tags (Patch #13 u8x32.movemask / vpmovmskb): n=8, 32, 128, 256.
    for &n in &[8usize, 32, 128, 256] {
        let mut table = vec![0u8; n * 32];
        for i in 0..n {
            if i % 5 != 4 {
                table[i * 32..i * 32 + 4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            }
        }
        let iters = 200_000u32;
        let mut bits = [0u64; 4];

        let (d_orig, a0) = bench_median(|| {
            let mut a = 0u64;
            for _ in 0..iters {
                let (s, _) = ref_scan_slot_tags(black_box(&table), n);
                a += s.scanned_len as u64 + s.records + s.zeros;
            }
            black_box(a)
        });
        let (d_safe, a1) = bench_median(|| {
            let mut a = 0u64;
            for _ in 0..iters {
                let mut z = 0u64;
                let mut r = 0u64;
                let mut sl = n;
                let mut bm = [0u64; 4];
                for i in 0..n {
                    // SAFETY: table covers n * 32 bytes.
                    let w = unsafe { (black_box(table.as_ptr()).add(i * 32) as *const [u32; 3]).read_unaligned() };
                    if w[0] == VIEW_TAG { bm[i >> 6] |= 1u64 << (i & 63); r += 1; }
                    else if w == [0; 3] { z += 1; }
                    else { sl = i + 1; break; }
                }
                let _ = black_box(bm);
                a += sl as u64 + r + z;
            }
            black_box(a)
        });
        let (d_blood, a2) = bench_median(|| {
            let mut a = 0u64;
            for _ in 0..iters {
                let s = scan_slot_tags(black_box(&table), n, &mut bits).unwrap();
                a += s.scanned_len as u64 + s.records + s.zeros;
            }
            black_box(a)
        });
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "scan_slot_tags(n={n:3}):  orig_rust={:.1} ns | unaligned_rust={:.1} ns | blood_vpmovmskb={:.1} ns | vs_orig={:.2}x | vs_unaligned={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }

    // 3. diff_bytes_u8x32 (Patch #13 u8x32.movemask / vpmovmskb): 256, 1024, 4096, 8192 B.
    for &n in &[256usize, 1024, 4096, 8192] {
        let a: Vec<u8> = (0..n).map(|i| i as u8).collect();
        let b = a.clone();
        let iters = 200_000u32;

        let (d_eq, a0) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc += u64::from(black_box(&a) != black_box(&b));
            }
            black_box(acc)
        });
        let (d_safe, a1) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc += black_box(&a).iter().zip(black_box(&b)).position(|(x, y)| x != y).unwrap_or(0) as u64;
            }
            black_box(acc)
        });
        let (d_blood, a2) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc += diff_bytes_u8x32(black_box(&a), black_box(&b), n).unwrap_or(0) as u64;
            }
            black_box(acc)
        });
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "diff_bytes(n={n:4} B):    rust_eq={:.1} ns | rust_pos={:.1} ns | blood_vpmovmskb={:.1} ns | vs_pos={:.2}x | vs_eq={:.2}x",
            d_eq.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
            d_eq.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }

    // 4. log_overlap_aos (table_cache::overlaps): 16, 64, 256 active entries.
    for &active in &[16usize, 64, 256] {
        let mut dq = VecDeque::with_capacity(active + 64);
        for i in 0..(active + 64) {
            dq.push_back((1 + i as u64, (i as u64) * 0x1000, (i as u64) * 0x1000 + 0x400));
        }
        let since = 64u64;
        let (target, end) = (0x9999_0000u64, 0x9999_2000u64);
        let iters = 200_000u32;

        let (d_orig, a0) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc += u64::from(ref_overlaps(black_box(&dq), target, end, since));
            }
            black_box(acc)
        });
        let (d_safe, a1) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                let (s0, s1) = black_box(&dq).as_slices();
                let mut hit = false;
                'done: for seg in [s1, s0] {
                    for &(g, s, e) in seg.iter().rev() {
                        if g <= since { break 'done; }
                        if s < end && e > target { hit = true; break 'done; }
                    }
                }
                acc += u64::from(hit);
            }
            black_box(acc)
        });
        let (d_blood, a2) = bench_median(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc += u64::from(tsv3_overlaps(black_box(&dq), target, end, since));
            }
            black_box(acc)
        });
        assert_eq!((a0, a1), (a2, a2));
        println!(
            "log_overlap_aos({active:3}):    orig_dq={:.1} ns | safe_slices={:.1} ns | blood_aos={:.1} ns | vs_orig={:.2}x | vs_safe={:.2}x",
            d_orig.as_nanos() as f64 / iters as f64,
            d_safe.as_nanos() as f64 / iters as f64,
            d_blood.as_nanos() as f64 / iters as f64,
            d_orig.as_secs_f64() / d_blood.as_secs_f64(),
            d_safe.as_secs_f64() / d_blood.as_secs_f64(),
        );
    }
}
