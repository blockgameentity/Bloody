//! Zero-`setjmp`, 100%-safe AVX2 streaming content hasher for `victory-gpu::target::content_hash`,
//! backed by `blood/kernels/content_hash.blood`.

unsafe extern "C" {
    fn victory_blood_content_hash(data: *const u8, len: usize) -> u64;
}

/// 8-accumulator 256 B/iter `u64x4` (`vpmuludq`) streaming content hash with single rolling key
/// and software prefetch (`prefetcht0`, +2048 B) gated on `data.len() >= 2 MiB`.
///
/// Requires AVX2 (`x86-64-v3`). Callers should guard with runtime AVX2 detection and fall back
/// to `xxh3_64` on smaller spans (below ~1 KiB) or CPUs without AVX2.
#[inline]
pub fn hash(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood uses `@c_fn(..., signal_safe: true, trusted_abi: true)`
    // with zero `std.Unsafe`, zero `setjmp`, and zero inner-loop bounds traps.
    unsafe { victory_blood_content_hash(data.as_ptr(), data.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn content_hash_quality() {
        // 1. Single-bit flips across short, boundary, tail, and large sizes.
        for len in [0usize, 1, 7, 8, 13, 31, 32, 63, 127, 128, 129, 163, 255, 256, 257, 300, 512, 4097] {
            let mut buf: Vec<u8> = (0usize..len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
            let base = hash(&buf);
            assert_eq!(base, hash(&buf), "non-deterministic len={len}");
            if len == 0 {
                continue;
            }
            for pos in [0, len / 2, len - 1] {
                buf[pos] ^= 1;
                assert_ne!(hash(&buf), base, "missed bit flip len={len} pos={pos}");
                buf[pos] ^= 1;
            }
        }

        // 2. Every single byte position in a 300-byte buffer (covers 256B + 32B + 8B + 4B tail).
        let mut tbuf: Vec<u8> = (0usize..300).map(|i| (i.wrapping_mul(53) ^ 0xa5) as u8).collect();
        let tbase = hash(&tbuf);
        for pos in 0..tbuf.len() {
            for bit in [0u8, 3, 7] {
                tbuf[pos] ^= 1 << bit;
                assert_ne!(hash(&tbuf), tbase, "missed byte={pos} bit={bit}");
                tbuf[pos] ^= 1 << bit;
            }
        }

        // 3. Zero-product blind-spot check on all-zero buffers of varying lengths and bit flips.
        let mut seen = HashSet::new();
        for len in 0..=300 {
            assert!(seen.insert(hash(&vec![0u8; len])), "zero len collision {len}");
        }
        let zbuf = vec![0u8; 1024];
        let zbase = hash(&zbuf);
        for pos in [0usize, 4, 31, 32, 36, 64, 128, 256, 512, 1023] {
            let mut m = zbuf.clone();
            m[pos] = 1;
            assert_ne!(hash(&m), zbase, "zero-buffer flip collision pos={pos}");
            m[pos] = 0x80;
            assert_ne!(hash(&m), zbase, "zero-buffer msb collision pos={pos}");
        }

        // 4. Block swaps (32B, 64B, 128B, 256B).
        let mut a = vec![0u8; 1024];
        for (i, b) in a.iter_mut().enumerate() {
            *b = (i.wrapping_mul(13) ^ (i >> 8).wrapping_mul(37)).wrapping_add(7) as u8;
        }
        let ha = hash(&a);
        for bs in [32usize, 64, 128, 256] {
            let mut sw = a.clone();
            for i in 0..bs {
                sw.swap(i, bs + i);
            }
            assert_ne!(hash(&sw), ha, "{bs}B swap collision");
        }

        // 5. Identical deltas 128B / 256B / 512B / 768B / 1024B apart must not cancel
        //    (including MSB bit 63 and bit 32 on both patterned and all-zero buffers).
        let mut diff_seen = HashSet::new();
        diff_seen.insert(ha);
        for stride in [128usize, 256, 512] {
            for d in [1u8, 7, 0x80] {
                let mut m = a.clone();
                m[0] ^= d;
                m[stride] ^= d;
                assert!(diff_seen.insert(hash(&m)), "cancellation stride={stride} d={d}");
            }
        }
        let z2k = vec![0u8; 2048];
        let hz2k = hash(&z2k);
        let mut zdiff_seen = HashSet::new();
        zdiff_seen.insert(hz2k);
        for stride in [256usize, 512, 768, 1024] {
            for byte_off in [0usize, 3, 4, 7, 32, 39] {
                for bit in [0u8, 7] {
                    let mut m = z2k.clone();
                    m[byte_off] ^= 1 << bit;
                    m[byte_off + stride] ^= 1 << bit;
                    assert!(
                        zdiff_seen.insert(hash(&m)),
                        "zero-buf cancel stride={stride} off={byte_off} bit={bit}"
                    );
                }
            }
        }

        // 6. Avalanche check on 1024B and 4096B buffers.
        for size in [1024usize, 4096] {
            let base: Vec<u8> = (0usize..size).map(|i| (i.wrapping_mul(73) ^ (i >> 5) ^ 0x5a) as u8).collect();
            let h0 = hash(&base);
            let mut flips = 0u64;
            let mut trials = 0u64;
            let mut min_f = 64u32;
            let mut max_f = 0u32;
            let step = if size == 4096 { 32 } else { 8 };
            for pos in (0..size).step_by(step) {
                for bit in [0u8, 4, 7] {
                    let mut m = base.clone();
                    m[pos] ^= 1 << bit;
                    let d = (hash(&m) ^ h0).count_ones();
                    flips += u64::from(d);
                    min_f = min_f.min(d);
                    max_f = max_f.max(d);
                    trials += 1;
                }
            }
            let avg = flips as f64 / trials as f64;
            assert!(
                (28.0..=36.0).contains(&avg) && min_f >= 12 && max_f <= 52,
                "({size}B): poor avalanche avg={avg:.2} min={min_f} max={max_f}"
            );
        }

        // 7. Large prefetch path (>= 2 MiB) bit-flip check near start, middle, prefetch edge, and tail.
        let mut big = vec![0x5au8; (2 << 20) + 2317];
        let b0 = hash(&big);
        for pos in [0usize, 1024, 1 << 20, (2 << 20) - 2305, (2 << 20) + 2300, big.len() - 1] {
            big[pos] ^= 1;
            assert_ne!(hash(&big), b0, "large buffer missed flip at {pos}");
            big[pos] ^= 1;
        }
    }
}
