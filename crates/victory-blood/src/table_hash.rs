//! Zero-`setjmp` AVX2 / 64-bit content hashers for 32-byte-slot D3D12 root tables,
//! backed by `blood/kernels/table_hash.blood`.

unsafe extern "C" {
    fn victory_blood_table_hash_avx2(data: *const u8, len: usize) -> u64;
    fn victory_blood_table_hash_avx2_4x(data: *const u8, len: usize) -> u64;
    fn victory_blood_table_hash_avx2_lite(data: *const u8, len: usize) -> u64;
    fn victory_blood_table_hash_u64x4(data: *const u8, len: usize) -> u64;
}

/// 256-bit AVX2 multiply-xor-rotate fold (2 accumulators, 128B/iter).
#[inline]
pub fn hash_avx2(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood checks loop bounds and uses no `setjmp`/`std.Unsafe`.
    unsafe { victory_blood_table_hash_avx2(data.as_ptr(), data.len()) }
}

/// 256-bit AVX2 multiply-add-xor fold (4 accumulators, 128B/iter).
#[inline]
pub fn hash_avx2_4x(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood checks loop bounds and uses no `setjmp`/`std.Unsafe`.
    unsafe { victory_blood_table_hash_avx2_4x(data.as_ptr(), data.len()) }
}

/// Ultra-light 256-bit AVX2 ARX fold (4 accumulators, multiply once at end, specialized 128B path).
#[inline]
pub fn hash_avx2_lite(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood checks loop bounds and uses no `setjmp`/`std.Unsafe`.
    unsafe { victory_blood_table_hash_avx2_lite(data.as_ptr(), data.len()) }
}

/// 4-lane 64-bit multiply-add-rotate fold over 32-byte slots.
#[inline]
pub fn hash_u64x4(data: &[u8]) -> u64 {
    // SAFETY: `data` is a live slice; Blood checks loop bounds and uses no `setjmp`/`std.Unsafe`.
    unsafe { victory_blood_table_hash_u64x4(data.as_ptr(), data.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn make_table(slots: usize, seed: u64) -> Vec<u8> {
        let mut buf = vec![0u8; slots * 32];
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for chunk in buf.chunks_exact_mut(8) {
            s = s.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(0x94d0_49bb_1331_11eb);
            let v = s ^ (s >> 29);
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn check_quality(name: &str, f: fn(&[u8]) -> u64) {
        // 1. Determinism & non-trivial output
        for slots in [1, 2, 3, 4, 8, 12, 16, 32, 64] {
            let t = make_table(slots, 0x1234 + slots as u64);
            let h1 = f(&t);
            let h2 = f(&t);
            assert_eq!(h1, h2, "{name}: non-deterministic for {slots} slots");
            assert_ne!(h1, 0, "{name}: zero hash for {slots} slots");
        }

        // 2. Single-bit avalanche across 4-slot (specialized path), 16-slot, and 64-slot tables
        for slots in [4usize, 16, 64] {
            let base = make_table(slots, 0xdead_beef ^ slots as u64);
            let h0 = f(&base);
            let mut flipped_bits = 0u64;
            let mut trials = 0u64;
            let mut min_flip = 64u32;
            let mut max_flip = 0u32;
            let step = if slots == 64 { 16 } else { 4 };
            for byte_idx in (0..base.len()).step_by(step) {
                for bit in [0u8, 3, 7] {
                    let mut mutated = base.clone();
                    mutated[byte_idx] ^= 1 << bit;
                    let h = f(&mutated);
                    let d = (h ^ h0).count_ones();
                    flipped_bits += u64::from(d);
                    min_flip = min_flip.min(d);
                    max_flip = max_flip.max(d);
                    trials += 1;
                }
            }
            let avg = flipped_bits as f64 / trials as f64;
            assert!(
                (28.0..=36.0).contains(&avg),
                "{name} ({slots} slots): poor avalanche avg={avg:.2} (min={min_flip}, max={max_flip})"
            );
            assert!(
                min_flip >= 12 && max_flip <= 52,
                "{name} ({slots} slots): extreme avalanche flip count min={min_flip} max={max_flip} (avg={avg:.2})"
            );
            if slots == 16 {
                println!("{name}: 16-slot avalanche avg={avg:.2}/32 min={min_flip} max={max_flip} (trials={trials}) OK");
            }
        }

        // 3. Adjacent slot swaps & 4-slot-stride swaps must change the hash
        let base = make_table(16, 0xdead_beef);
        let h0 = f(&base);
        let mut swapped_seen = HashSet::new();
        swapped_seen.insert(h0);
        for s in 0..15 {
            let mut m = base.clone();
            for k in 0..32 {
                m.swap(s * 32 + k, (s + 1) * 32 + k);
            }
            assert!(swapped_seen.insert(f(&m)), "{name}: collision on adjacent swap {s}");
        }
        for s in 0..12 {
            let mut m = base.clone();
            for k in 0..32 {
                m.swap(s * 32 + k, (s + 4) * 32 + k);
            }
            assert!(swapped_seen.insert(f(&m)), "{name}: collision on 4-slot-stride swap {s}");
        }

        // 4. Duplicate slots and zero-padded tails must distinguish lengths and positions
        let mut seen = HashSet::new();
        let zero_block = [0u8; 32];
        for n in 0..=16usize {
            assert!(seen.insert(f(&zero_block.repeat(n))), "{name}: collision on zero table len {n}");
        }
        let mut slot_a = [0x11u8; 32];
        slot_a[0] = 0x76;
        let mut slot_b = [0x22u8; 32];
        slot_b[0] = 0x76;
        let mut pos_seen = HashSet::new();
        for pos in 0..16usize {
            let mut t = vec![0u8; 16 * 32];
            t[pos * 32..(pos + 1) * 32].copy_from_slice(&slot_a);
            assert!(pos_seen.insert(f(&t)), "{name}: position collision at {pos}");
        }
        let mut pair1 = vec![0u8; 16 * 32];
        pair1[0..32].copy_from_slice(&slot_a);
        pair1[32..64].copy_from_slice(&slot_b);
        let mut pair2 = vec![0u8; 16 * 32];
        pair2[0..32].copy_from_slice(&slot_b);
        pair2[32..64].copy_from_slice(&slot_a);
        assert_ne!(f(&pair1), f(&pair2), "{name}: order-insensitive collision");

        // 5. Differential / cancellation check (identical deltas 128B apart must not cancel)
        let mut diff_seen = HashSet::new();
        diff_seen.insert(h0);
        for d in 1u8..=64 {
            let mut m = base.clone();
            m[0] ^= d;
            m[128] ^= d;
            assert!(diff_seen.insert(f(&m)), "{name}: 128B cancellation collision at delta {d}");
        }

        // 6. Realistic root-table birthday check (50k sparse descriptor tables)
        let mut hashes = HashSet::with_capacity(50_000);
        for i in 0..50_000u64 {
            let mut t = vec![0u8; 16 * 32];
            for s in 0..16usize {
                if (i >> (s % 8)) & 1 == 1 || s < 4 {
                    let o = s * 32;
                    t[o..o + 4].copy_from_slice(&0x4549_5676u32.to_le_bytes());
                    t[o + 4..o + 8].copy_from_slice(&((i as u32).wrapping_add(s as u32)).to_le_bytes());
                    t[o + 8..o + 12].copy_from_slice(&((s as u32) * 3 + 1).to_le_bytes());
                }
            }
            assert!(hashes.insert(f(&t)), "{name}: birthday collision at {i}");
        }

        // 7. Two-bit differential on 32B/128B zero table (catches ARX weak keys / linear cancels)
        let mut sparse_seen = std::collections::HashMap::with_capacity(1024);
        for slot in 0..16usize {
            for bit in [0u8, 1, 7, 31] {
                let mut t = vec![0u8; 16 * 32];
                t[slot * 32 + (bit as usize / 8)] = 1 << (bit % 8);
                if let Some(prev) = sparse_seen.insert(f(&t), format!("1b s={slot} b={bit}")) { panic!("{name}: 1b s={slot} b={bit} == {prev}"); }
            }
        }
        // Pairs of identical single-bit flips in two lanes
        for s1 in 0..4usize {
            for s2 in (s1 + 4)..16usize {
                let mut t = vec![0u8; 16 * 32];
                t[s1 * 32] = 1;
                t[s2 * 32] = 1;
                if let Some(prev) = sparse_seen.insert(f(&t), format!("2b s1={s1} s2={s2}")) { panic!("{name}: 2b s1={s1} s2={s2} == {prev}"); }
            }
        }

        // 8. All-distinct sequential 1-slot and 4-slot tables
        let mut single_seen = HashSet::with_capacity(4096);
        for i in 0..4096u32 {
            let mut t = [0u8; 32];
            t[0..4].copy_from_slice(&i.to_le_bytes());
            assert!(single_seen.insert(f(&t)), "{name}: 1-slot collision at {i}");
        }
        let mut quad_seen = HashSet::with_capacity(4096);
        for i in 0..4096u32 {
            let mut t = [0u8; 128];
            t[0..4].copy_from_slice(&i.to_le_bytes());
            t[64..68].copy_from_slice(&(i.wrapping_mul(3) ^ 0x55aa_1234).to_le_bytes());
            assert!(quad_seen.insert(f(&t)), "{name}: 4-slot collision at {i}");
        }

        // 9. 256-slot (8192B) zero-tail table sensitivity across early and late slots
        let big = make_table(256, 0x1319_8a2e_0370_7344);
        let bh0 = f(&big);
        let mut big2 = big.clone();
        big2[320 + 4] ^= 3;
        big2[320 + 8] ^= 1;
        assert_ne!(bh0, f(&big2), "{name}: 256-slot slot-10 mutation collided!");
        let all_zero = vec![0u8; 256 * 32];
        let zero_h = f(&all_zero);
        let mut zero_tail_seen = HashSet::new();
        zero_tail_seen.insert(zero_h);
        for slot in [0usize, 1, 2, 3, 10, 63, 128, 255] {
            let mut t = all_zero.clone();
            let o = slot * 32;
            t[o..o + 32].copy_from_slice(&[
                118, 86, 73, 69, 0, 112, 2, 0, 0, 100, 128, 64, 0, 1, 0, 0,
                0, 112, 2, 0, 0, 200, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0,
            ]);
            assert!(zero_tail_seen.insert(f(&t)), "{name}: 256-slot zero-tail collision at slot {slot} (cbv)");
            let mut t2 = all_zero.clone();
            t2[o..o + 32].copy_from_slice(&[
                118, 86, 73, 69, 3, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
                0, 112, 2, 0, 0, 200, 0, 0, 16, 0, 0, 0, 101, 94, 191, 238,
            ]);
            assert!(zero_tail_seen.insert(f(&t2)), "{name}: 256-slot zero-tail collision at slot {slot} (placed)");
        }
        println!("{name}: 256-slot zero-tail check OK ({} distinct)", zero_tail_seen.len());
    }

    #[test]
    fn table_hash_avx2_quality() {
        check_quality("avx2", hash_avx2);
    }

    #[test]
    fn table_hash_avx2_4x_quality() {
        check_quality("avx2_4x", hash_avx2_4x);
    }

    #[test]
    fn table_hash_avx2_lite_quality() {
        check_quality("avx2_lite", hash_avx2_lite);
    }

    #[test]
    fn table_hash_u64x4_quality() {
        check_quality("u64x4", hash_u64x4);
    }
}
