//! A texture whose memory was written but holds the same bytes is not made again.
//!
//! b15 (2026-12-13): ~100k images in 150 s, 54k of them at an address that already had one
//! (`dirty.made_again`), 59.6k keys retired by `residency::reclaim_dead_targets` as "abandoned
//! dirty" and reopened (`reopen_dead.keys`), against 16.7k marks taken by a bind (`dirty.taken`).
//! A mark only says "a write overlapped the span"; a streaming title zeroes, re-reads or recycles
//! the same asset into the same pages, so the bytes may be what the image was made from.
//! Here each image made from placed or committed memory records an xxh3 of the span it was made
//! from ([`of`], kept in [`super::made`]'s record); a mark about to cost a remake (`made::stale`,
//! the abandoned sweep) first hashes the span again ([`unchanged`]): equal = the mark is dropped and
//! the image stays (`dirty.same_content`, `dirty.abandoned_same`).
//!
//! The hash is taken and recorded before the upload reads the span (`made_fill.rs`), so a write during
//! the upload keeps its mark. Spans over [`MAX_SPAN`] and
//! memory that is not readable are not hashed (the mark then costs a remake as before).
//! `VICTORY_CONTENT_GATE=0` = old (no hash, no gate).
//!
//! Counters (`counters-*.json`, `dirty.*`): `hashed`/`hash_us`/`hash_bytes` (make side),
//! `same_content`/`diff_content`/`unhashed` (bind side), `abandoned_same`/`abandoned_diff`/
//! `abandoned_retired`/`abandoned_waiting`, and the cause of each mark: `cause.remap` (VA remap,
//! content not written), `cause.write_small` (<= 64 KiB), `cause.write_mid` (<= 2 MiB),
//! `cause.write_big` (> 2 MiB: a pack chunk), `cause.partial` (the write overlaps < 1/4 of a span of
//! >= 1 MiB: a neighbour or one mip of a big texture).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Spans larger than this are not hashed.
const MAX_SPAN: u64 = 32 << 20;
/// What the abandoned sweep may spend hashing per run, microseconds.
pub(super) const SWEEP_BUDGET_US: u64 = 6000;
/// An abandoned mark the sweep could not check in time is retired the old way after this many frames.
pub(super) const FORCE_AGE_FRAMES: u64 = 96;

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_CONTENT_GATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

macro_rules! counters {
    ($($name:ident => $key:literal),* $(,)?) => {
        $(pub(super) static $name: AtomicU64 = AtomicU64::new(0);)*
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("dirty.", $key).to_owned(), $name.load(Relaxed)));)*
        }
    };
}

counters! {
    HASHED => "hashed", HASH_US => "hash_us", HASH_BYTES => "hash_bytes",
    SAME => "same_content", DIFF => "diff_content", UNHASHED => "unhashed",
    ABANDONED_SAME => "abandoned_same", ABANDONED_DIFF => "abandoned_diff",
    ABANDONED_RETIRED => "abandoned_retired", ABANDONED_WAITING => "abandoned_waiting",
    CAUSE_REMAP => "cause.remap", CAUSE_SMALL => "cause.write_small", CAUSE_MID => "cause.write_mid",
    CAUSE_BIG => "cause.write_big", CAUSE_PARTIAL => "cause.partial",
}

pub(super) fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn init_avx2(slot: &std::sync::atomic::AtomicU8) -> bool {
    let ok = std::arch::is_x86_feature_detected!("avx2");
    slot.store(if ok { 2 } else { 1 }, Relaxed);
    ok
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static AVX2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match AVX2.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_avx2(&AVX2),
    }
}

/// 4-accumulator AVX2 XXH3-style streaming hash (128 bytes/iter).
/// Uses `vpmuludq` (full 32x32->64 multiply of low*high halves per 64-bit lane),
/// cross-accumulator addition (prevents zero-product blind spots), and a per-stripe
/// key increment for full block-order sensitivity while keeping `a0..a3` free of
/// loop-carried multiply dependencies. Covers every byte including the tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_avx2_full(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let mut ptr = bytes.as_ptr();
    let mut rem = len;

    let (mut a0, mut a1, mut a2, mut a3, mut k0, mut k1, mut k2, mut k3, k_step) = (
        _mm256_set_epi64x(
            0x9e37_79b9_7f4a_7c15u64 as i64,
            0xbf58_476d_1ce4_e5b9u64 as i64,
            0x94d0_49bb_1331_11ebu64 as i64,
            0xd6e8_feb8_6659_fd93u64 as i64,
        ),
        _mm256_set_epi64x(
            0xa076_1d64_78bd_642fu64 as i64,
            0xe703_7ed1_a0b4_28dbu64 as i64,
            0x8ebc_6af0_9c88_c6e3u64 as i64,
            0x5899_65cc_7537_4cc3u64 as i64,
        ),
        _mm256_set_epi64x(
            0x1d8e_4e27_c47d_124fu64 as i64,
            0x517c_c1b7_2722_0a95u64 as i64,
            0x2545_f491_4f6c_dd1du64 as i64,
            0x6c8e_9cf5_7093_2bd5u64 as i64,
        ),
        _mm256_set_epi64x(
            0x369d_ea0f_31a5_3f85u64 as i64,
            0xdb4f_0b91_75ae_2165u64 as i64,
            0xb79f_7b95_8342_3101u64 as i64,
            0x9fb2_1c65_1e98_df25u64 as i64,
        ),
        _mm256_set_epi64x(
            0x243f_6a88_85a3_08d3u64 as i64,
            0x1319_8a2e_0370_7344u64 as i64,
            0xa409_3822_299f_31d0u64 as i64,
            0x082e_fa98_ec4e_6c89u64 as i64,
        ),
        _mm256_set_epi64x(
            0x4528_21e6_38d0_1377u64 as i64,
            0xbe54_66cf_34e9_0c6cu64 as i64,
            0xc0ac_29b7_c97c_50ddu64 as i64,
            0x3f84_d5b5_b547_0917u64 as i64,
        ),
        _mm256_set_epi64x(
            0x9216_d5d9_8979_fb1bu64 as i64,
            0xd131_0ba6_98df_b5acu64 as i64,
            0x2ffd_72db_d01a_dfb7u64 as i64,
            0xb8e1_afed_6a26_7e96u64 as i64,
        ),
        _mm256_set_epi64x(
            0xba7c_9045_f12c_7f99u64 as i64,
            0x24a1_9947_b391_6cf7u64 as i64,
            0x0801_f2e2_858e_fc16u64 as i64,
            0x6369_20d8_7157_4e69u64 as i64,
        ),
        _mm256_set_epi64x(
            0x9e37_79b9_7f4a_7c15u64 as i64,
            0xbf58_476d_1ce4_e5b9u64 as i64,
            0x94d0_49bb_1331_11ebu64 as i64,
            0xd6e8_feb8_6659_fd93u64 as i64,
        ),
    );

    while rem >= 128 {
        // SAFETY: `rem >= 128` guarantees all four 32-byte unaligned loads are in bounds.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);

            let s0 = _mm256_xor_si256(v0, k0);
            let s1 = _mm256_xor_si256(v1, k1);
            let s2 = _mm256_xor_si256(v2, k2);
            let s3 = _mm256_xor_si256(v3, k3);

            let p0 = _mm256_mul_epu32(s0, _mm256_srli_epi64(s0, 32));
            let p1 = _mm256_mul_epu32(s1, _mm256_srli_epi64(s1, 32));
            let p2 = _mm256_mul_epu32(s2, _mm256_srli_epi64(s2, 32));
            let p3 = _mm256_mul_epu32(s3, _mm256_srli_epi64(s3, 32));

            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, v1), p0);
            a1 = _mm256_add_epi64(_mm256_add_epi64(a1, v0), p1);
            a2 = _mm256_add_epi64(_mm256_add_epi64(a2, v3), p2);
            a3 = _mm256_add_epi64(_mm256_add_epi64(a3, v2), p3);

            k0 = _mm256_add_epi64(k0, k_step);
            k1 = _mm256_add_epi64(k1, k_step);
            k2 = _mm256_add_epi64(k2, k_step);
            k3 = _mm256_add_epi64(k3, k_step);

            ptr = ptr.add(128);
        }
        rem -= 128;
    }

    while rem >= 32 {
        // SAFETY: `rem >= 32` guarantees this 32-byte load is in bounds.
        unsafe {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            let s = _mm256_xor_si256(v, k0);
            let p = _mm256_mul_epu32(s, _mm256_srli_epi64(s, 32));
            a0 = _mm256_add_epi64(_mm256_add_epi64(a0, p), v);
            k0 = _mm256_add_epi64(k0, k_step);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }

    let mut lanes0 = [0u64; 4];
    let mut lanes1 = [0u64; 4];
    let mut lanes2 = [0u64; 4];
    let mut lanes3 = [0u64; 4];
    // SAFETY: local 32-byte arrays; unaligned stores are always valid.
    unsafe {
        _mm256_storeu_si256(lanes0.as_mut_ptr() as *mut __m256i, a0);
        _mm256_storeu_si256(lanes1.as_mut_ptr() as *mut __m256i, a1);
        _mm256_storeu_si256(lanes2.as_mut_ptr() as *mut __m256i, a2);
        _mm256_storeu_si256(lanes3.as_mut_ptr() as *mut __m256i, a3);
    }

    let mut h = mix64(
        (len as u64)
            .wrapping_add(lanes0[0].wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ lanes0[1].rotate_left(17)
            ^ lanes0[2].rotate_left(31)
            ^ lanes0[3].rotate_left(47),
    );
    h = mix64(h.wrapping_add(lanes1[0]) ^ lanes1[1].rotate_left(13) ^ lanes1[2].rotate_left(29) ^ lanes1[3].rotate_left(43));
    h = mix64(h.wrapping_add(lanes2[0]) ^ lanes2[1].rotate_left(11) ^ lanes2[2].rotate_left(23) ^ lanes2[3].rotate_left(37));
    h = mix64(h.wrapping_add(lanes3[0]) ^ lanes3[1].rotate_left(7) ^ lanes3[2].rotate_left(19) ^ lanes3[3].rotate_left(41));

    // Mix every remaining byte (0..31).
    let mut tail_idx = 0usize;
    while rem >= 8 {
        // SAFETY: `rem >= 8` guarantees 8 readable bytes.
        let word = unsafe { (ptr as *const u64).read_unaligned() }.to_le();
        h = mix64(h ^ word.wrapping_add((tail_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        // SAFETY: advancing within bounds.
        ptr = unsafe { ptr.add(8) };
        rem -= 8;
        tail_idx += 1;
    }
    if rem > 0 {
        let mut last = 0u64;
        for i in 0..rem {
            // SAFETY: `i < rem`.
            last |= u64::from(unsafe { *ptr.add(i) }) << (i * 8);
        }
        h = mix64(h ^ last ^ ((rem as u64) << 56));
    }
    h
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn init_blood(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_CONTENT_HASH").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn blood_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_blood(&ON),
    }
}

#[inline]
pub(crate) fn hash_slice(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 1024 && has_avx2() {
        if blood_enabled() {
            return victory_blood::content_hash::hash(bytes);
        }
        // SAFETY: `has_avx2()` verified AVX2 support.
        return unsafe { hash_avx2_full(bytes) };
    }
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 128 && has_avx2() && !blood_enabled() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        return unsafe { hash_avx2_full(bytes) };
    }
    xxhash_rust::xxh3::xxh3_64(bytes)
}

thread_local! {
    /// This thread looks at memory no program is about to read (`heap_fresh`): the title may take it away between the question whether
    /// it is readable and the read, so it is read through the kernel, which refuses where a load would fault.
    pub(crate) static BESIDE_TITLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Title memory just found readable: itself, or on a [`BESIDE_TITLE`] thread a copy, `None` when it is gone by now.
///
/// # Safety
/// `start..start + len` was found readable, and stays so while the result is used if this thread is not [`BESIDE_TITLE`].
pub(crate) unsafe fn title_bytes(start: u64, len: usize) -> Option<std::borrow::Cow<'static, [u8]>> {
    if BESIDE_TITLE.get() {
        return kernel_copy(start, len).map(Into::into);
    }
    // SAFETY: the caller's contract.
    Some(unsafe { std::slice::from_raw_parts(start as *const u8, len) }.into())
}

fn kernel_copy(start: u64, len: usize) -> Option<Vec<u8>> {
    let mut copy = vec![0u8; len];
    crate::host_os::read_own_memory(start, &mut copy).then_some(copy)
}

/// What a CPU detile of `start..start + len` reads on a [`BESIDE_TITLE`] thread: `Some(None)` = the memory is gone. `None` on any other
/// thread, which reads the memory itself.
pub(super) fn copy_beside_title(start: u64, len: u64) -> Option<Option<Vec<u8>>> {
    BESIDE_TITLE.get().then(|| kernel_copy(start, len as usize))
}

fn hash_bytes(start: u64, end: u64) -> Option<u64> {
    let len = end.checked_sub(start)?;
    if len == 0 || len > MAX_SPAN || start < 0x10000 || crate::maps::readable_end(start)? < end {
        return None;
    }
    // SAFETY: `start..end` lies in one readable mapping (`readable_end`).
    let bytes = unsafe { title_bytes(start, len as usize) }?;
    Some(hash_slice(&bytes))
}

/// The hash of the span an image is about to be made from (`None`: gate off, too big, not readable).
pub(super) fn of(start: u64, end: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    register();
    let t = Instant::now();
    let h = hash_bytes(start, end)?;
    HASHED.fetch_add(1, Relaxed);
    HASH_BYTES.fetch_add(end - start, Relaxed);
    HASH_US.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
    Some(h)
}

/// Whether `start..end` still hashes to `then`. `None`: cannot tell (no hash, unreadable).
pub(super) fn unchanged(start: u64, end: u64, then: Option<u64>) -> Option<bool> {
    let then = then?;
    let now = hash_bytes(start, end)?;
    Some(now == then)
}

/// A mark caused by a write (or remap) of `w0..w1` over a span `s0..s1`.
pub(super) fn cause(content_changed: bool, w0: u64, w1: u64, s0: u64, s1: u64) {
    register();
    if !content_changed {
        CAUSE_REMAP.fetch_add(1, Relaxed);
        return;
    }
    match w1.saturating_sub(w0) {
        0..=0x1_0000 => CAUSE_SMALL.fetch_add(1, Relaxed),
        0x1_0001..=0x20_0000 => CAUSE_MID.fetch_add(1, Relaxed),
        _ => CAUSE_BIG.fetch_add(1, Relaxed),
    };
    let span = s1.saturating_sub(s0);
    let overlap = w1.min(s1).saturating_sub(w0.max(s0));
    if span >= 1 << 20 && overlap < span / 4 {
        CAUSE_PARTIAL.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_bytes_are_unchanged_and_a_flipped_byte_is_not() {
        let mut buf = vec![7u8; 0x20000];
        let start = buf.as_ptr() as u64;
        let end = start + buf.len() as u64;
        // A heap buffer is readable through the maps on Linux; elsewhere the probe may say no.
        let Some(then) = hash_bytes(start, end) else { return };
        assert_eq!(unchanged(start, end, Some(then)), Some(true));
        buf[0x1234] ^= 1;
        assert_eq!(unchanged(start, end, Some(then)), Some(false));
        buf[0x1234] ^= 1;
        let last = buf.len() - 1;
        buf[last] ^= 0x80;
        assert_eq!(unchanged(start, end, Some(then)), Some(false));
        assert_eq!(unchanged(start, end, None), None);
    }

    #[test]
    fn hash_slice_catches_single_bit_flips_tails_and_block_swaps() {
        for len in [13usize, 127, 128, 129, 163, 255, 256, 300, 4097] {
            let mut buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
            let base = hash_slice(&buf);
            assert_eq!(base, hash_slice(&buf));
            for pos in [0, len / 2, len - 1] {
                buf[pos] ^= 1;
                assert_ne!(hash_slice(&buf), base, "len={len} pos={pos}");
                buf[pos] ^= 1;
            }
        }
        // Swapping 32-byte and 128-byte blocks must change the hash.
        let mut a = vec![0u8; 512];
        for (i, b) in a.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
        let ha = hash_slice(&a);
        let mut swap32 = a.clone();
        for i in 0..32 {
            swap32.swap(i, 32 + i);
        }
        assert_ne!(hash_slice(&swap32), ha, "32B swap");
        let mut swap128 = a.clone();
        for i in 0..128 {
            swap128.swap(i, 128 + i);
        }
        assert_ne!(hash_slice(&swap128), ha, "128B swap");

        // Zero buffers of different lengths must hash distinctly.
        let mut seen = std::collections::HashSet::new();
        for len in 128..=200 {
            assert!(seen.insert(hash_slice(&vec![0u8; len])), "zero len {len}");
        }
    }

    #[test]
    fn oversized_and_empty_spans_are_not_hashed() {
        assert_eq!(hash_bytes(0x20000, 0x20000), None);
        assert_eq!(hash_bytes(0x20000, 0x20000 + MAX_SPAN + 1), None);
        assert_eq!(hash_bytes(0x100, 0x2000), None, "low addresses are never title memory");
    }

    #[test]
    fn causes_are_classified_by_write_size_and_overlap() {
        let _serial = crate::test_serial::lock();
        let before = [&CAUSE_REMAP, &CAUSE_SMALL, &CAUSE_MID, &CAUSE_BIG, &CAUSE_PARTIAL].map(|c| c.load(Relaxed));
        cause(false, 0, 1 << 30, 0, 1 << 20);
        cause(true, 0, 0x1000, 0, 0x1000);
        cause(true, 0, 0x10_0000, 0, 0x10_0000);
        cause(true, 0, 8 << 20, 0, 1 << 20);
        cause(true, 0x1000, 0x2000, 0, 4 << 20);
        let d = |i: usize, c: &AtomicU64| c.load(Relaxed) - before[i];
        assert_eq!(d(0, &CAUSE_REMAP), 1);
        assert_eq!(d(1, &CAUSE_SMALL), 2);
        assert_eq!(d(2, &CAUSE_MID), 1);
        assert_eq!(d(3, &CAUSE_BIG), 1);
        assert_eq!(d(4, &CAUSE_PARTIAL), 1, "4 KiB of a 4 MiB span");
    }

    #[test]
    #[ignore = "timing"]
    fn bench_content_hash() {
        for &size in &[16 << 10, 256 << 10, 4 << 20, 16 << 20] {
            let buf: Vec<u8> = (0..size).map(|i| (i as u8).wrapping_mul(31)).collect();
            let iters = (64 << 20) / size;
            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(xxhash_rust::xxh3::xxh3_64(&buf));
            }
            let xxh_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(hash_slice(&buf));
            }
            let fast_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
            let xxh_gbs = (size as f64) / xxh_ns;
            let fast_gbs = (size as f64) / fast_ns;
            eprintln!(
                "content_hash {:6} KiB: xxh3 {:7.2} GB/s ({:8.1} us) vs fast {:7.2} GB/s ({:8.1} us) [{:.2}x]",
                size >> 10,
                xxh_gbs,
                xxh_ns / 1000.0,
                fast_gbs,
                fast_ns / 1000.0,
                fast_gbs / xxh_gbs
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn memory_taken_away_after_it_was_found_readable_is_refused_not_a_fault() {
        let _serial = crate::test_serial::lock();
        let len = 0x4000usize;
        // SAFETY: a new mapping of our own.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        let (start, end) = (p as u64, p as u64 + len as u64);
        let plain = hash_bytes(start, end);
        BESIDE_TITLE.set(true);
        assert_eq!(hash_bytes(start, end), plain, "the same hash either way");
        assert!(plain.is_some());
        // SAFETY: our own mapping. `readable_end` still answers from its snapshot, as in the race.
        assert_eq!(unsafe { libc::mprotect(p, len, libc::PROT_NONE) }, 0);
        assert_eq!(hash_bytes(start, end), None);
        BESIDE_TITLE.set(false);
        // SAFETY: as above.
        unsafe { libc::munmap(p, len) };
    }
}
