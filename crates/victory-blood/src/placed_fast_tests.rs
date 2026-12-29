use super::*;

fn next_rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn parse_enabled_defaults_on() {
    assert!(parse_enabled(None));
    assert!(parse_enabled(Some("")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some("true")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("FALSE")));
    assert!(!parse_enabled(Some(" Off ")));
}

#[test]
fn anchor_is_nonzero() {
    assert_ne!(anchor(), 0);
}

fn ref_scan_masked(
    heap: &[u8],
    seen: &[SeenSlot],
    skip_bits: &[u64],
    base_idx: usize,
) -> (Vec<PfHeapJob>, usize) {
    let mut jobs = Vec::new();
    let mut high = 0usize;
    for (rel, s) in seen.iter().enumerate() {
        let idx = base_idx + rel;
        let wi = idx >> 6;
        let bi = idx & 63;
        if wi < skip_bits.len() && ((skip_bits[wi] >> bi) & 1) != 0 {
            continue;
        }
        let p = [
            u32::from_le_bytes(heap[rel * 32..rel * 32 + 4].try_into().unwrap()),
            u32::from_le_bytes(heap[rel * 32 + 4..rel * 32 + 8].try_into().unwrap()),
            u32::from_le_bytes(heap[rel * 32 + 8..rel * 32 + 12].try_into().unwrap()),
        ];
        if (p[0] | p[1] | p[2]) != 0 {
            high = high.max(idx + 1);
        }
        if s.words != p || s.state == 0 {
            jobs.push(PfHeapJob { idx: idx as u32, w0: p[0], w1: p[1], w2: p[2] });
        }
    }
    (jobs, high)
}

#[test]
fn heap_scan_avx2_and_masked_parity() {
    if !supported() {
        return;
    }
    let mut rng = 0x1234_5678_9abc_def0u64;
    for &base_idx in &[0usize, 1, 5, 63, 64, 97] {
        for &count in &[0usize, 1, 3, 4, 5, 16, 63, 64, 65, 130, 513] {
            let mut heap = vec![0u8; count * 32];
            let mut seen = vec![SeenSlot::default(); count];
            for i in 0..count {
                let nz = (next_rng(&mut rng) & 3) != 0;
                let w = if nz {
                    [next_rng(&mut rng) as u32 | 1, next_rng(&mut rng) as u32, next_rng(&mut rng) as u32]
                } else {
                    [0; 3]
                };
                heap[i * 32..i * 32 + 4].copy_from_slice(&w[0].to_le_bytes());
                heap[i * 32 + 4..i * 32 + 8].copy_from_slice(&w[1].to_le_bytes());
                heap[i * 32 + 8..i * 32 + 12].copy_from_slice(&w[2].to_le_bytes());
                heap[i * 32 + 12..i * 32 + 32].fill(0xcd);
                let state = match next_rng(&mut rng) % 8 {
                    0 => 0u8,
                    1 => 2u8,
                    _ => 1u8,
                };
                let mut sw = w;
                if (next_rng(&mut rng) % 11) == 0 {
                    sw[i % 3] ^= 1;
                }
                seen[i] = SeenSlot { words: sw, state, _pad: [0x11, 0x22, 0x33] };
            }

            let (want_unm_jobs, want_unm_high) = ref_scan_masked(&heap, &seen, &[], base_idx);
            let mut got_unm = Vec::new();
            let mut scratch = [PfHeapJob::default(); 37];
            let mut cur = 0usize;
            let mut got_high = 0usize;
            while cur < count {
                let (more, n, h, next) =
                    heap_scan_32_avx2_chunk(&heap[cur * 32..], &seen[cur..], base_idx + cur, &mut scratch)
                        .unwrap();
                got_unm.extend_from_slice(&scratch[..n]);
                got_high = got_high.max(h);
                if !more {
                    break;
                }
                assert!(next > 0);
                cur += next;
            }
            assert_eq!(got_high, want_unm_high, "unmasked high base={base_idx} count={count}");
            assert_eq!(got_unm, want_unm_jobs, "unmasked jobs base={base_idx} count={count}");

            let words = (base_idx + count).div_ceil(64).max(1);
            let skip: Vec<u64> = (0..words)
                .map(|wi| match wi % 4 {
                    0 => 0,
                    1 => u64::MAX,
                    2 => 0x0f0f_00ff_f0f0_55aa,
                    _ => next_rng(&mut rng),
                })
                .collect();
            let (want_m_jobs, want_m_high) = ref_scan_masked(&heap, &seen, &skip, base_idx);
            let mut got_m = Vec::new();
            let mut cur = 0usize;
            let mut got_m_high = 0usize;
            while cur < count {
                let (more, n, h, next) = heap_scan_32_masked_chunk(
                    &heap[cur * 32..],
                    &seen[cur..],
                    &skip,
                    base_idx + cur,
                    &mut scratch,
                )
                .unwrap();
                got_m.extend_from_slice(&scratch[..n]);
                got_m_high = got_m_high.max(h);
                if !more {
                    break;
                }
                assert!(next > 0);
                cur += next;
            }
            assert_eq!(got_m_high, want_m_high, "masked high base={base_idx} count={count}");
            assert_eq!(got_m, want_m_jobs, "masked jobs base={base_idx} count={count}");
        }
    }
}

#[test]
fn merge_and_subtract_ranges_parity() {
    if !supported() {
        return;
    }
    let mut rng = 0xfeed_face_cafe_babeu64;
    let mut scratch = vec![0u64; 10_000];
    let mut counts = vec![0u32; PF_RADIX_BUCKETS];
    let mut out = vec![0u64; 10_000];

    for &n in &[0usize, 1, 2, 7, 64, 512, 4096] {
        for &max_lo in &[512u64, 100_000u64] {
            let mut pairs = Vec::with_capacity(n * 2);
            let mut rust_v = Vec::with_capacity(n);
            for _ in 0..n {
                let lo = next_rng(&mut rng) % max_lo;
                let span = next_rng(&mut rng) % 32;
                let hi = if (next_rng(&mut rng) & 7) == 0 { lo } else { lo + span };
                pairs.push(lo);
                pairs.push(hi);
                rust_v.push((lo, hi));
            }
            let mut usize_v: Vec<(usize, usize)> =
                rust_v.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
            rust_v.retain(|&(a, b)| a < b);
            rust_v.sort_unstable();
            let mut want: Vec<(u64, u64)> = Vec::new();
            for (a, b) in rust_v {
                if let Some(last) = want.last_mut()
                    && a <= last.1
                {
                    last.1 = last.1.max(b);
                } else {
                    want.push((a, b));
                }
            }
            let got_n = merge_ranges(&pairs, n, &mut scratch, &mut counts, &mut out).unwrap();
            let got: Vec<(u64, u64)> = (0..got_n).map(|i| (out[i * 2], out[i * 2 + 1])).collect();
            assert_eq!(got, want, "merge n={n} max_lo={max_lo}");

            assert!(merge_ranges_usize(&mut usize_v));
            let got_u: Vec<(u64, u64)> = usize_v.iter().map(|&(a, b)| (a as u64, b as u64)).collect();
            assert_eq!(got_u, want, "merge_usize n={n} max_lo={max_lo}");
        }
    }

    let high = [1u64 << 23, (1u64 << 23) + 10, 5, 10];
    assert_eq!(merge_ranges(&high, 2, &mut scratch, &mut counts, &mut out), None);

    let from = [10u64, 20, 30, 40, 50, 60];
    let cut = [0u64, 5, 12, 15, 22, 25, 30, 55, 58, 70];
    let sub_n = subtract_ranges(&from, 3, &cut, 5, &mut out).unwrap();
    let sub: Vec<(u64, u64)> = (0..sub_n).map(|i| (out[i * 2], out[i * 2 + 1])).collect();
    assert_eq!(sub, vec![(10, 12), (15, 20), (55, 58)]);
}

#[test]
fn find_nz_u64_fill_bdas_and_overlap_parity() {
    if !supported() {
        return;
    }
    let mut rng = 0xa5a5_5a5a_0123_4567u64;
    for &n in &[0usize, 1, 3, 4, 7, 8, 15, 19_456] {
        let mut words = vec![0u64; n];
        let mut want = Vec::new();
        for (i, w) in words.iter_mut().enumerate() {
            if (next_rng(&mut rng) % 37) == 0 {
                *w = next_rng(&mut rng) | 1;
                want.push(i as u32);
            }
        }
        let mut out = vec![0u32; n.max(1)];
        let got_n = find_nz_u64(&words, &mut out).unwrap();
        assert_eq!(&out[..got_n], &want[..], "find_nz n={n}");

        let mut collected = Vec::new();
        assert!(unsafe { find_nz_u64_collect_raw(words.as_ptr(), n, |idx| collected.push(idx as u32)) });
        assert_eq!(collected, want, "find_nz_collect n={n}");
    }
    for &n in &[0usize, 1, 3, 4, 7, 8, 13, 1024] {
        let base = 0x10_0000_0000u64;
        let mut out = vec![0u64; n];
        assert!(fill_page_bdas(base, n, &mut out));
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, base + (i as u64) * 65536, "fill_bdas n={n} i={i}");
        }
    }
    assert!(!fill_page_bdas(0, 4, &mut [0u64; 3]));

    for &n in &[0usize, 1, 3, 4, 5, 17, 257] {
        let mut entries = Vec::with_capacity(n * 3);
        let q_start = 1000u64;
        let q_end = 2500u64;
        let mut want = Vec::new();
        for i in 0..n {
            let s = next_rng(&mut rng) % 4000;
            let e = s + 1 + (next_rng(&mut rng) % 800);
            let k = 0x7000_0000 + i as u64 * 16;
            entries.extend_from_slice(&[k, s, e]);
            if s < q_end && q_start < e {
                want.push(k);
            }
        }
        let mut out = vec![0u64; n.max(1)];
        let got_n = overlap_scan(&entries, n, q_start, q_end, &mut out).unwrap();
        assert_eq!(&out[..got_n], &want[..], "overlap n={n}");
    }
}
