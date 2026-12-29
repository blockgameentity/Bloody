//! Parity tests and pinned-core 3-way benchmark for `victory_blood::roots_flush_v2`.

use std::hint::black_box;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::{u32x8, u64x4};

use super::*;

const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestSample {
    at: u64,
    host: u64,
    len: u64,
    stamped: u64,
    record: [u32; 3],
    root: bool,
}

const _: () = {
    assert!(std::mem::size_of::<TestSample>() == RF2_SAMPLE_WORDS * 8);
    assert!(std::mem::offset_of!(TestSample, at) == 0);
    assert!(std::mem::offset_of!(TestSample, root) == 44);
};

fn ref_size_mask(words: &[u32], slots: usize, most: u32) -> ([u64; 4], u32) {
    let (mut mask, mut hits) = ([0u64; 4], 0u32);
    for s in 0..slots.min(RF2_MAX_SLOTS) {
        let sz = words[s * 8 + 3];
        if sz != 0 && sz <= most {
            mask[s / 64] |= 1u64 << (s % 64);
            hits += 1;
        }
    }
    (mask, hits)
}

fn ref_size_and_tag_mask(words: &[u32], slots: usize, most: u32, tag: u32) -> ([u64; 4], [u64; 4], u32, u32) {
    let (mut sm, mut zm, mut sh, mut zh) = ([0u64; 4], [0u64; 4], 0u32, 0u32);
    for s in 0..slots.min(RF2_MAX_SLOTS) {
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

fn ref_exact_mask(words: &[u32], slots: usize, exact: u32) -> ([u64; 4], u32) {
    let (mut mask, mut hits) = ([0u64; 4], 0u32);
    for s in 0..slots.min(RF2_MAX_SLOTS) {
        if words[s * 8 + 3] == exact {
            mask[s / 64] |= 1u64 << (s % 64);
            hits += 1;
        }
    }
    (mask, hits)
}

fn ref_pending_match(slots: &[TestSample], new: &[TestSample]) -> Vec<u32> {
    new.iter()
        .map(|q| slots.iter().position(|s| (s.at, s.root) == (q.at, q.root)).map_or(RF2_MISS, |i| i as u32))
        .collect()
}

fn matched_size_mask(words: &[u32], slots: usize, most: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    let n = slots.min(RF2_MAX_SLOTS);
    if n == 0 || most == 0 || words.len() < n * 8 {
        return (mask, 0);
    }
    let (mut hits, one, zero, vmost, all_max) = (0u32, u32x8::splat(1), u32x8::splat(0), u32x8::splat(most), most == u32::MAX);
    let mut i = 0usize;
    while i + 8 <= n {
        let b = i * 8 + 3;
        let sz = u32x8::from_array([
            words[b], words[b + 8], words[b + 16], words[b + 24],
            words[b + 32], words[b + 40], words[b + 48], words[b + 56],
        ]);
        let m = if all_max { sz.simd_ne(zero).to_bitmask() as u32 } else { (sz - one).simd_lt(vmost).to_bitmask() as u32 };
        if m != 0 {
            hits += m.count_ones();
            mask[i / 64] |= u64::from(m) << (i % 64);
        }
        i += 8;
    }
    while i < n {
        let s = words[i * 8 + 3];
        if s != 0 && s <= most {
            hits += 1;
            mask[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
    (mask, hits)
}

fn matched_size_and_tag_mask(words: &[u32], slots: usize, most: u32, tag: u32) -> ([u64; 4], [u64; 4], u32, u32) {
    let (mut sm, mut zm) = ([0u64; 4], [0u64; 4]);
    let n = slots.min(RF2_MAX_SLOTS);
    if n == 0 || words.len() < n * 8 {
        return (sm, zm, 0, 0);
    }
    let (mut sh, mut zh) = (0u32, 0u32);
    let (one, zero, vmost, vtag) = (u32x8::splat(1), u32x8::splat(0), u32x8::splat(most), u32x8::splat(tag));
    let (all_max, no_size) = (most == u32::MAX, most == 0);
    let mut i = 0usize;
    while i + 8 <= n {
        let b = i * 8;
        let sz = u32x8::from_array([
            words[b + 3], words[b + 11], words[b + 19], words[b + 27],
            words[b + 35], words[b + 43], words[b + 51], words[b + 59],
        ]);
        let ms = if no_size { 0u32 } else if all_max { sz.simd_ne(zero).to_bitmask() as u32 } else { (sz - one).simd_lt(vmost).to_bitmask() as u32 };
        if ms != 0 {
            sh += ms.count_ones();
            sm[i / 64] |= u64::from(ms) << (i % 64);
        }
        let mz = sz.simd_eq(zero).to_bitmask() as u32;
        if mz != 0 {
            let tg = u32x8::from_array([
                words[b], words[b + 8], words[b + 16], words[b + 24],
                words[b + 32], words[b + 40], words[b + 48], words[b + 56],
            ]);
            let mzt = mz & (tg.simd_eq(vtag).to_bitmask() as u32);
            if mzt != 0 {
                zh += mzt.count_ones();
                zm[i / 64] |= u64::from(mzt) << (i % 64);
            }
        }
        i += 8;
    }
    while i < n {
        let (b, sz) = (i * 8, words[i * 8 + 3]);
        if sz == 0 {
            if words[b] == tag {
                zh += 1;
                zm[i / 64] |= 1u64 << (i % 64);
            }
        } else if sz <= most {
            sh += 1;
            sm[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
    (sm, zm, sh, zh)
}

fn matched_exact_mask(words: &[u32], slots: usize, exact: u32) -> ([u64; 4], u32) {
    let mut mask = [0u64; 4];
    let n = slots.min(RF2_MAX_SLOTS);
    if n == 0 || words.len() < n * 8 {
        return (mask, 0);
    }
    let (mut hits, vexact, mut i) = (0u32, u32x8::splat(exact), 0usize);
    while i + 8 <= n {
        let b = i * 8 + 3;
        let sz = u32x8::from_array([
            words[b], words[b + 8], words[b + 16], words[b + 24],
            words[b + 32], words[b + 40], words[b + 48], words[b + 56],
        ]);
        let m = sz.simd_eq(vexact).to_bitmask() as u32;
        if m != 0 {
            hits += m.count_ones();
            mask[i / 64] |= u64::from(m) << (i % 64);
        }
        i += 8;
    }
    while i < n {
        if words[i * 8 + 3] == exact {
            hits += 1;
            mask[i / 64] |= 1u64 << (i % 64);
        }
        i += 1;
    }
    (mask, hits)
}

fn matched_pending_match(slots: &[TestSample], new: &[TestSample], out: &mut [u32]) {
    let (before, nc) = (slots.len(), new.len().min(out.len()));
    let mut q = 0usize;
    while q + 4 <= nc {
        let q_at = [new[q].at, new[q + 1].at, new[q + 2].at, new[q + 3].at];
        let q_rt = [new[q].root, new[q + 1].root, new[q + 2].root, new[q + 3].root];
        let vq = q_at.map(u64x4::splat);
        let (mut found, mut rem, mut s) = ([RF2_MISS; 4], 15u32, 0usize);
        while s + 4 <= before && rem != 0 {
            let vs = u64x4::from_array([slots[s].at, slots[s + 1].at, slots[s + 2].at, slots[s + 3].at]);
            let e = [vs.simd_eq(vq[0]), vs.simd_eq(vq[1]), vs.simd_eq(vq[2]), vs.simd_eq(vq[3])];
            if ((e[0] | e[1]) | (e[2] | e[3])).any() {
                for k in 0..4 {
                    if rem & (1 << k) != 0 {
                        let mut m = e[k].to_bitmask() as u32;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if slots[s + lane].root == q_rt[k] {
                                found[k] = (s + lane) as u32;
                                rem &= !(1 << k);
                                break;
                            }
                        }
                    }
                }
            }
            s += 4;
        }
        while s < before && rem != 0 {
            for k in 0..4 {
                if rem & (1 << k) != 0 && slots[s].at == q_at[k] && slots[s].root == q_rt[k] {
                    found[k] = s as u32;
                    rem &= !(1 << k);
                }
            }
            s += 1;
        }
        out[q..q + 4].copy_from_slice(&found);
        q += 4;
    }
    while q < nc {
        out[q] = slots.iter().position(|s| (s.at, s.root) == (new[q].at, new[q].root)).map_or(RF2_MISS, |i| i as u32);
        q += 1;
    }
}

#[test]
fn desc_masks_match_reference_on_all_sizes_and_boundaries() {
    assert_ne!(anchor(), 0);
    let mut seed = 0x1234_5678_9abc_def1u64;
    let vals = [0u32, 1, 2, 256, 4096, 65535, 65536, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1, u32::MAX];
    let mosts = [0u32, 1, 256, 65536, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1, u32::MAX];
    for slots in [0usize, 1, 2, 7, 8, 9, 15, 16, 31, 63, 64, 65, 127, 128, 129, 255, 256] {
        let mut words = vec![0u32; slots * 8];
        for s in 0..slots {
            words[s * 8] = if rng(&mut seed) % 3 == 0 { VIEW_TAG } else { rng(&mut seed) as u32 };
            words[s * 8 + 3] = vals[rng(&mut seed) as usize % vals.len()];
        }
        for &most in &mosts {
            assert_eq!(desc_size_mask(&words, slots, most), ref_size_mask(&words, slots, most), "slots={slots} most={most:#x}");
            assert_eq!(
                desc_size_and_tag_mask(&words, slots, most, VIEW_TAG),
                ref_size_and_tag_mask(&words, slots, most, VIEW_TAG),
                "size+tag slots={slots} most={most:#x}"
            );
            assert_eq!(desc_exact_mask(&words, slots, most), ref_exact_mask(&words, slots, most), "exact slots={slots} exact={most:#x}");
        }
    }
    assert_eq!(desc_size_mask(&[1, 2, 3], 4, 100), ([0; 4], 0));
    assert_eq!(desc_exact_mask(&[1, 2, 3], 4, 1), ([0; 4], 0));
    assert_eq!(desc_size_and_tag_mask(&[1, 2, 3], 4, 100, VIEW_TAG), ([0; 4], [0; 4], 0, 0));
}

#[test]
fn pending_match_samples_matches_reference_with_duplicates_and_tails() {
    let mut seed = 0xdead_beef_1234_5678u64;
    for before in [0usize, 1, 3, 4, 5, 15, 16, 17, 63, 64, 128, 255, 256] {
        for new_count in [0usize, 1, 2, 3, 4, 5, 7, 8, 12, 33] {
            let mut slots = Vec::with_capacity(before);
            for i in 0..before {
                let at = (rng(&mut seed) % (before.max(4) as u64 / 2 + 2)) * 32;
                let root = (rng(&mut seed) & 1) != 0;
                slots.push(TestSample { at, host: 0x1000_0000 + i as u64, len: 256, stamped: 0x2000, record: [1, 2, i as u32], root });
            }
            let mut new = Vec::with_capacity(new_count);
            for i in 0..new_count {
                let (at, root) = if before > 0 && rng(&mut seed) % 3 != 0 {
                    let s = slots[rng(&mut seed) as usize % before];
                    (s.at, if rng(&mut seed) % 5 == 0 { !s.root } else { s.root })
                } else {
                    (0x9999_0000 + i as u64 * 32, (i & 1) != 0)
                };
                new.push(TestSample { at, host: 0x3000_0000, len: 512, stamped: 0x4000, record: [9, 8, i as u32], root });
            }
            let want = ref_pending_match(&slots, &new);
            let mut got = vec![0u32; new_count];
            // SAFETY: `TestSample` layout verified at compile time to stride-6 `u64`.
            let n = unsafe { pending_match_samples_raw(slots.as_ptr().cast::<u64>(), before, new.as_ptr().cast::<u64>(), new_count, &mut got) };
            assert_eq!(n, new_count);
            assert_eq!(got, want, "before={before} new_count={new_count}");
        }
    }
}

#[test]
fn pairs_eq_ignores_padding_bytes_and_handles_all_lengths() {
    let slot_first = std::mem::offset_of!((u32, u64), 0) == 0;
    for count in [0usize, 1, 2, 3, 4, 5, 16, 33] {
        let mut a = vec![(0u32, 0u64); count];
        let mut b = vec![(0u32, 0u64); count];
        for i in 0..count {
            a[i] = (i as u32, 0x7000_0000_0000 + i as u64 * 0x100);
            b[i] = a[i];
        }
        let b_u64 = unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<u64>(), count * 2) };
        for i in 0..count {
            let pad_idx = if slot_first { i * 2 } else { i * 2 + 1 };
            b_u64[pad_idx] |= 0xdead_beef_0000_0000;
        }
        assert!(unsafe { pairs_eq_raw(a.as_ptr().cast(), b.as_ptr().cast(), count, slot_first) });
        if count > 0 {
            b[count - 1].1 ^= 1;
            assert!(!unsafe { pairs_eq_raw(a.as_ptr().cast(), b.as_ptr().cast(), count, slot_first) });
            b[count - 1].1 ^= 1;
            b[count - 1].0 ^= 1;
            assert!(!unsafe { pairs_eq_raw(a.as_ptr().cast(), b.as_ptr().cast(), count, slot_first) });
        }
    }
}

fn pin_core0() {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[inline]
fn now_ns() -> u64 {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t);
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }
    #[cfg(not(target_os = "linux"))]
    {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

fn bench_3way(
    name: &str,
    iters: usize,
    mut live: impl FnMut() -> u64,
    mut matched: impl FnMut() -> u64,
    mut blood: impl FnMut() -> u64,
) {
    const ROUNDS: usize = 15;
    let mut t = [[0u64; ROUNDS]; 3];
    for _ in 0..iters / 4 {
        black_box(live());
        black_box(matched());
        black_box(blood());
    }
    #[allow(clippy::needless_range_loop)]
    for r in 0..ROUNDS {
        let order = match r % 3 { 0 => [0, 1, 2], 1 => [1, 2, 0], _ => [2, 0, 1] };
        for &w in &order {
            let t0 = now_ns();
            let mut acc = 0u64;
            match w {
                0 => { for _ in 0..iters { acc ^= live(); } }
                1 => { for _ in 0..iters { acc ^= matched(); } }
                _ => { for _ in 0..iters { acc ^= blood(); } }
            }
            black_box(acc);
            t[w][r] = now_ns() - t0;
        }
    }
    for row in &mut t {
        row.sort_unstable();
    }
    let med = |i: usize| t[i][ROUNDS / 2] as f64 / iters as f64;
    let (l, m, b) = (med(0), med(1), med(2));
    println!("{name:38} | live: {l:7.2} ns | matched: {m:7.2} ns | blood: {b:7.2} ns | vs live: {:5.2}x | vs matched: {:5.2}x", l / b, m / b);
}

#[test]
#[ignore = "3-way pinned-core benchmark"]
fn bench_roots_flush_v2() {
    pin_core0();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let slot_first = std::mem::offset_of!((u32, u64), 0) == 0;

    for slots in [32usize, 64, 128, 256] {
        let mut words = vec![0u32; slots * 8];
        for s in 0..slots {
            let r = rng(&mut seed) % 100;
            words[s * 8] = if r < 20 { VIEW_TAG } else { 0 };
            words[s * 8 + 3] = if r < 3 { 256 } else if r < 30 { 0 } else { 1 << 20 };
        }
        let most = 65536u32;
        bench_3way(
            &format!("desc_size_mask ({slots} slots)"),
            40_000,
            || { let (m, h) = ref_size_mask(&words, slots, most); m[0] ^ u64::from(h) },
            || { let (m, h) = matched_size_mask(&words, slots, most); m[0] ^ u64::from(h) },
            || { let (m, h) = desc_size_mask(&words, slots, most); m[0] ^ u64::from(h) },
        );
        bench_3way(
            &format!("desc_size_and_tag ({slots} slots)"),
            40_000,
            || { let (s, z, sh, zh) = ref_size_and_tag_mask(&words, slots, most, VIEW_TAG); s[0] ^ z[0] ^ u64::from(sh + zh) },
            || { let (s, z, sh, zh) = matched_size_and_tag_mask(&words, slots, most, VIEW_TAG); s[0] ^ z[0] ^ u64::from(sh + zh) },
            || { let (s, z, sh, zh) = desc_size_and_tag_mask(&words, slots, most, VIEW_TAG); s[0] ^ z[0] ^ u64::from(sh + zh) },
        );
        bench_3way(
            &format!("desc_exact_mask ({slots} slots)"),
            40_000,
            || { let (m, h) = ref_exact_mask(&words, slots, 256); m[0] ^ u64::from(h) },
            || { let (m, h) = matched_exact_mask(&words, slots, 256); m[0] ^ u64::from(h) },
            || { let (m, h) = desc_exact_mask(&words, slots, 256); m[0] ^ u64::from(h) },
        );
    }

    for (before, new_count) in [(32usize, 8usize), (64, 12), (128, 12), (256, 16)] {
        let slots: Vec<TestSample> = (0..before)
            .map(|i| TestSample { at: 0x1000 + i as u64 * 32, host: 0x2000, len: 256, stamped: 0x3000, record: [0; 3], root: false })
            .collect();
        let new: Vec<TestSample> = (0..new_count)
            .map(|i| TestSample {
                at: if i % 2 == 0 { 0x1000 + ((i * 7 + before / 2) % before) as u64 * 32 } else { 0x9000 + i as u64 * 32 },
                host: 0x2000, len: 256, stamped: 0x3000, record: [0; 3], root: false,
            })
            .collect();
        let (mut out0, mut out1, mut out2) = (vec![0u32; new_count], vec![0u32; new_count], vec![0u32; new_count]);
        bench_3way(
            &format!("pending_match ({before}x{new_count})"),
            40_000,
            || {
                let (mut ats, mut roots) = ([0u64; RF2_MAX_SLOTS], [0u8; RF2_MAX_SLOTS]);
                for (k, s) in slots.iter().enumerate() { ats[k] = s.at; roots[k] = u8::from(s.root); }
                let mut acc = 0u64;
                for (i, q) in new.iter().enumerate() {
                    let v = crate::record_fast::trace_pending_find(&ats[..before], &roots[..before], before, q.at, u8::from(q.root)).map_or(RF2_MISS, |p| p as u32);
                    out0[i] = v;
                    acc ^= u64::from(v);
                }
                acc
            },
            || { matched_pending_match(&slots, &new, &mut out1); u64::from(out1[0]) ^ u64::from(out1[new_count - 1]) },
            || {
                let n = unsafe { pending_match_samples_raw(slots.as_ptr().cast(), before, new.as_ptr().cast(), new_count, &mut out2) };
                u64::from(out2[0]) ^ u64::from(out2[new_count - 1]) ^ n as u64
            },
        );
    }

    for count in [16usize, 32, 64] {
        let a: Vec<(u32, u64)> = (0..count).map(|i| (i as u32, 0x7000_0000_0000 + i as u64 * 64)).collect();
        let b = a.clone();
        bench_3way(
            &format!("pairs_eq ({count} entries)"),
            200_000,
            || u64::from(a[..] == b[..]),
            || {
                let (lo, hi) = (0x0000_0000_ffff_ffffu64, u64::MAX);
                let mask = if slot_first { u64x4::from_array([lo, hi, lo, hi]) } else { u64x4::from_array([hi, lo, hi, lo]) };
                let zero = u64x4::splat(0);
                let words = count * 2;
                let ap = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<u64>(), words) };
                let bp = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u64>(), words) };
                let mut i = 0;
                while i + 4 <= words {
                    if ((u64x4::from_slice(&ap[i..i + 4]) ^ u64x4::from_slice(&bp[i..i + 4])) & mask).simd_ne(zero).any() {
                        return 0;
                    }
                    i += 4;
                }
                1
            },
            || u64::from(unsafe { pairs_eq_raw(a.as_ptr().cast(), b.as_ptr().cast(), count, slot_first) }),
        );
    }
}
