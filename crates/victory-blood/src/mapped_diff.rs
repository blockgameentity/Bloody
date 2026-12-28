//! Safe wrapper of `blood/kernels/mapped_diff.blood`: the first and last byte at which two buffers differ.

unsafe extern "C" {
    fn victory_blood_changed_span(
        now: *const u8,
        now_len: usize,
        then: *const u8,
        then_len: usize,
        last: *mut u64,
        last_len: usize,
    ) -> u64;
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

/// The first and last differing byte (inclusive) over the shorter length, or `None` when equal there.
#[inline]
pub fn changed_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    let len = now.len().min(then.len());
    let mut last = 0u64;
    // SAFETY: both pointers are live for `len` bytes, `last` is one exclusive word.
    let first = unsafe {
        victory_blood_changed_span(now.as_ptr(), len, then.as_ptr(), len, &raw mut last, 1)
    };
    (first != u64::MAX).then_some((first as usize, last as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
        let mut at = now.iter().zip(then).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i);
        let first = at.next()?;
        Some((first, at.next_back().unwrap_or(first)))
    }

    #[test]
    fn every_length_offset_and_flipped_byte() {
        let base: Vec<u8> = (0..700u32).map(|i| (i * 31 + i / 7) as u8).collect();
        for len in 0..=257usize {
            for (oa, ob) in [(0, 0), (1, 0), (0, 31), (17, 5)] {
                let then = &base[..len];
                // Bytes around the buffers differ, so a read outside them shows.
                let mut a = vec![0xaau8; len + 64];
                let mut b = vec![0x55u8; len + 64];
                a[oa..oa + len].copy_from_slice(then);
                b[ob..ob + len].copy_from_slice(then);
                assert_eq!(changed_span(&a[oa..oa + len], &b[ob..ob + len]), None, "len {len}");
                for i in 0..len {
                    a[oa + i] ^= 0x80;
                    assert_eq!(changed_span(&a[oa..oa + len], &b[ob..ob + len]), Some((i, i)), "len {len}");
                    a[oa + i] ^= 0x80;
                }
            }
        }
    }

    #[test]
    fn every_pair_of_flipped_bytes() {
        for len in [1usize, 2, 31, 32, 33, 63, 65, 127, 128, 129, 160, 191, 257, 300] {
            let b = vec![7u8; len];
            let mut a = b.clone();
            for i in 0..len {
                for j in i..len {
                    a[i] = 1;
                    a[j] = 2;
                    assert_eq!(changed_span(&a, &b), Some((i, j)), "len {len}");
                    a[i] = 7;
                    a[j] = 7;
                }
            }
        }
    }

    #[test]
    fn different_lengths_compare_the_shorter() {
        let a = vec![3u8; 5000];
        let mut b = vec![3u8; 4099];
        assert_eq!(changed_span(&a, &b), None);
        assert_eq!(changed_span(&b, &a), None);
        assert_eq!(changed_span(&a, &[]), None);
        b[4098] = 4;
        assert_eq!(changed_span(&a, &b), Some((4098, 4098)));
        assert_eq!(changed_span(&b, &a), Some((4098, 4098)));
    }

    #[test]
    fn random_buffers_match_byte_by_byte() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rng = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize % n
        };
        for _ in 0..4000 {
            let len = 1 + rng(20_000);
            let (oa, ob) = (rng(64), rng(64));
            let mut a = vec![9u8; oa + len];
            let b = vec![9u8; ob + len];
            for _ in 0..rng(5) {
                a[oa + rng(len)] = rng(256) as u8;
            }
            assert_eq!(changed_span(&a[oa..], &b[ob..]), plain(&a[oa..], &b[ob..]));
        }
    }
}
