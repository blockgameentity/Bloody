//! Parity tests and 3-way pinned-core benchmark for `victory_blood::dxr_fast` (W8-14).
use std::time::Instant;
use victory_blood::dxr_fast;

// ---- Exact reference implementations matching victory-vulkan / victory-gpu ----

fn ref_transform_usable(m: &[f32; 12]) -> bool {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    m.iter().all(|v| v.is_finite()) && det.is_normal()
}

/// 0 = Empty, 1 = Resolved, 2 = Missed, 3 = Degenerate.
fn ref_patch_instance(record: &mut [u8; 64], host: impl Fn(u64) -> Option<u64>) -> u8 {
    let word = |r: &[u8; 64], i: usize| u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
    let flags = word(record, 13) & 0x0fff_ffff;
    record[52..56].copy_from_slice(&flags.to_le_bytes());
    let title = u64::from_le_bytes(record[56..64].try_into().unwrap());
    let matrix: [f32; 12] = std::array::from_fn(|i| f32::from_bits(word(record, i)));
    let usable = ref_transform_usable(&matrix);
    let address = (usable && title != 0).then(|| host(title)).flatten().filter(|&a| a != 0);
    let outcome = match address { _ if !usable => 3, Some(_) => 1, None if title == 0 => 0, None => 2 };
    if !usable {
        for (i, v) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            record[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    if outcome == 2 || outcome == 3 { record[51] = 0; }
    record[56..64].copy_from_slice(&address.unwrap_or(0).to_le_bytes());
    outcome
}

fn ref_lookup(table: &[u64], entries: usize, title: u64) -> Option<u64> {
    let (mut lo, mut hi) = (0usize, entries);
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let k = table[mid * 2];
        if k == title { return Some(table[mid * 2 + 1]); }
        if k < title { lo = mid + 1; } else { hi = mid; }
    }
    None
}

fn ref_resolve_all(
    src: &[u8],
    dst: &mut [u8],
    table: &[u64],
    count: usize,
    entries: usize,
    missed_out: &mut [u64],
) -> dxr_fast::ResolveStats {
    let (mut missed, mut degenerate, mut empty, mut kept) = (0u32, 0u32, 0u32, 0usize);
    let cap = missed_out.len().min(dxr_fast::MISSED_KEPT);
    for i in 0..count {
        let b = i * 64;
        let mut rec: [u8; 64] = src[b..b + 64].try_into().unwrap();
        let title = u64::from_le_bytes(rec[56..64].try_into().unwrap());
        match ref_patch_instance(&mut rec, |t| ref_lookup(table, entries, t)) {
            0 => empty += 1,
            2 => {
                missed += 1;
                if !missed_out[..kept].contains(&title) && kept < cap {
                    missed_out[kept] = title;
                    kept += 1;
                }
            }
            3 => degenerate += 1,
            _ => {}
        }
        dst[b..b + 64].copy_from_slice(&rec);
    }
    dxr_fast::ResolveStats { seen: count as u32, missed, degenerate, empty, missed_kept: kept as u32 }
}

fn matched_resolve_all(
    src: &[u8],
    dst: &mut [u8],
    table: &[u64],
    count: usize,
    entries: usize,
    missed_out: &mut [u64],
) -> dxr_fast::ResolveStats {
    let (mut missed, mut degenerate, mut empty, mut kept) = (0u32, 0u32, 0u32, 0usize);
    let cap = missed_out.len().min(dxr_fast::MISSED_KEPT);
    let (mut last_t, mut last_h) = (0u64, 0u64);
    for i in 0..count {
        let b = i * 64;
        let mut rec: [u8; 64] = src[b..b + 64].try_into().unwrap();
        let rw = |s: &[u8; 64], idx: usize| u32::from_le_bytes(s[4 * idx..4 * idx + 4].try_into().unwrap());
        let bits: [u32; 12] = std::array::from_fn(|j| rw(&rec, j));
        let flags = rw(&rec, 13) & 0x0fff_ffff;
        let title = u64::from_le_bytes(rec[56..64].try_into().unwrap());
        rec[52..56].copy_from_slice(&flags.to_le_bytes());
        let m: [f32; 12] = bits.map(f32::from_bits);
        let finite = bits.iter().all(|&w| (w & 0x7f80_0000) != 0x7f80_0000);
        let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
            + m[2] * (m[4] * m[9] - m[5] * m[8]);
        let det_e = det.to_bits() & 0x7f80_0000;
        let usable = finite && det_e != 0 && det_e != 0x7f80_0000;
        if !usable {
            const ID: [u8; 48] = [
                0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0, 0,
            ];
            rec[0..48].copy_from_slice(&ID);
            rec[51] = 0;
            rec[56..64].copy_from_slice(&0u64.to_le_bytes());
            degenerate += 1;
        } else if title == 0 {
            rec[56..64].copy_from_slice(&0u64.to_le_bytes());
            empty += 1;
        } else {
        let host = if title == last_t { last_h } else {
            let h = ref_lookup(table, entries, title).unwrap_or(0);
            last_t = title; last_h = h; h
        };
            if host != 0 {
                rec[56..64].copy_from_slice(&host.to_le_bytes());
            } else {
                rec[51] = 0;
                rec[56..64].copy_from_slice(&0u64.to_le_bytes());
                missed += 1;
                if !missed_out[..kept].contains(&title) && kept < cap {
                    missed_out[kept] = title;
                    kept += 1;
                }
            }
        }
        dst[b..b + 64].copy_from_slice(&rec);
    }
    dxr_fast::ResolveStats { seen: count as u32, missed, degenerate, empty, missed_kept: kept as u32 }
}

fn ref_refused(spans: &[(u64, Option<u64>)]) -> Vec<u32> {
    let mut kept: Vec<(u64, u64)> = Vec::new();
    let mut out = Vec::new();
    for (k, &(dest, size)) in spans.iter().enumerate() {
        let Some(size) = size else { continue };
        let end = dest.saturating_add(size);
        if kept.iter().any(|&(d, e)| d != dest && dest < e && d < end) {
            out.push(k as u32);
        } else {
            kept.push((dest, end));
        }
    }
    out
}

fn rng(seed: &mut u64) -> u64 {
    let mut x = *seed;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *seed = x;
    x
}

fn make_table(entries: usize) -> Vec<u64> {
    let mut t = Vec::with_capacity(entries * 2);
    for i in 0..entries {
        t.push(0x2_0000_0000u64 + (i as u64 + 1) * 0x100);
        t.push(0xdead_0000_0000u64 + (i as u64 + 1) * 0x200);
    }
    t
}

fn write_mat(rec: &mut [u8], m: [f32; 12]) {
    for (j, f) in m.iter().enumerate() { rec[4 * j..4 * j + 4].copy_from_slice(&f.to_le_bytes()); }
}

fn make_instances(count: usize, table: &[u64], seed: &mut u64, run_len: usize, edge_mix: bool) -> Vec<u8> {
    let entries = table.len() / 2;
    let mut buf = vec![0u8; count * 64];
    let mut cur_title = if entries > 0 { table[0] } else { 0x999_0000_0100 };
    for i in 0..count {
        let rec = &mut buf[i * 64..i * 64 + 64];
        let r = rng(seed);
        let m = if edge_mix && i < 16 {
            match i {
                0 => [0.0; 12],
                1 => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // singular
                2 => [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 5.0, 0.0, 0.0, 1.0, 6.0], // dependent rows
                3 => [f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                4 => [1.0, 0.0, 0.0, f32::INFINITY, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                5 => [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, f32::NEG_INFINITY],
                6 => [1e-20, 0.0, 0.0, 0.0, 0.0, 1e-20, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // subnormal det
                7 => [1e20, 0.0, 0.0, 0.0, 0.0, 1e20, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // inf det
                8 => [-1.0, 0.0, 0.0, -0.0, 0.0, 1.0, 0.0, 2.5, 0.0, 0.0, 1.0, -3.5], // reflection + -0.0
                9 => [f32::from_bits(0x0080_0000), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // min normal
                10 => [f32::from_bits(0x007f_ffff), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // max subnormal
                11 => [0.5, -0.3, 0.1, 12.0, 0.2, 0.9, -0.4, -7.0, 0.05, 0.2, 1.1, 3.0],
                _ => [1.0, 0.0, 0.0, i as f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            }
        } else {
            let s = 0.5 + ((r & 0xff) as f32) * 0.01;
            [s, 0.0, 0.0, (i as f32) * 0.25, 0.0, s, 0.0, ((r >> 8) as u8 as f32), 0.0, 0.0, s, -1.5]
        };
        write_mat(rec, m);
        let id = (i as u32 & 0x00ff_ffff) | ((0xa0u32 | (i as u32 & 0x1f)) << 24);
        let sbt = ((i as u32 * 3) & 0x00ff_ffff) | ((0xc0u32 | (i as u32 & 0x0f)) << 24);
        rec[48..52].copy_from_slice(&id.to_le_bytes());
        rec[52..56].copy_from_slice(&sbt.to_le_bytes());
        if edge_mix && i % 37 == 0 {
            cur_title = 0;
        } else if edge_mix && i % 29 == 0 {
            cur_title = 0x7_0000_0000 + ((i as u64 % 13) + 1) * 0x100; // missed (with dups > 8)
        } else if run_len == 0 || i % run_len == 0 {
            cur_title = if entries > 0 { table[(r as usize % entries) * 2] } else { 0x7_0000_0100 };
        }
        rec[56..64].copy_from_slice(&cur_title.to_le_bytes());
    }
    buf
}

#[test]
fn dxr_fast_anchor_and_escape_hatch() {
    assert_ne!(dxr_fast::anchor(), 0);
    for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("YES")] {
        assert!(dxr_fast::parse_enabled(on), "{on:?}");
    }
    for off in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some("False")] {
        assert!(!dxr_fast::parse_enabled(off), "{off:?}");
    }
}

#[test]
fn resolve_instances_bit_exact_all_edges() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for &(entries, count) in &[
        (0usize, 0usize), (0, 5), (1, 1), (1, 17), (2, 3), (3, 19),
        (7, 64), (16, 65), (256, 255), (1024, 4841), (4096, 8192),
    ] {
        let mut table = make_table(entries);
        if entries >= 4 {
            table[3] = 0; // host == 0 edge case (must behave as Missed)
        }
        let src = make_instances(count, &table, &mut seed, 4, true);
        let (mut dst_ref, mut dst_blood) = (vec![0xaau8; count * 64], vec![0x55u8; count * 64]);
        let (mut m_ref, mut m_blood) = ([0u64; 8], [0u64; 8]);
        let s_ref = ref_resolve_all(&src, &mut dst_ref, &table, count, entries, &mut m_ref);
        let s_blood = dxr_fast::resolve_instances(&src, &mut dst_blood, &table, count, entries, &mut m_blood)
            .expect("valid buffers");
        assert_eq!(s_blood, s_ref, "stats entries={entries} count={count}");
        assert_eq!(dst_blood, dst_ref, "bytes entries={entries} count={count}");
        assert_eq!(
            &m_blood[..s_blood.missed_kept as usize],
            &m_ref[..s_ref.missed_kept as usize],
            "missed entries={entries} count={count}"
        );
    }
    // Check NaN/Inf in every single matrix slot 0..12
    let table = make_table(4);
    for slot in 0..12 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut src = vec![0u8; 64];
            let mut m = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            m[slot] = bad;
            write_mat(&mut src, m);
            src[51] = 0xff;
            src[55] = 0xf5;
            src[56..64].copy_from_slice(&table[0].to_le_bytes());
            let (mut d_r, mut d_b) = (vec![0u8; 64], vec![0u8; 64]);
            let (mut mr, mut mb) = ([0u64; 0], [0u64; 0]);
            let sr = ref_resolve_all(&src, &mut d_r, &table, 1, 4, &mut mr);
            let sb = dxr_fast::resolve_instances(&src, &mut d_b, &table, 1, 4, &mut mb).unwrap();
            assert_eq!((sb, d_b), (sr, d_r), "slot={slot} bad={bad}");
            assert_eq!(sb.degenerate, 1);
        }
    }
    // Short buffers refused cleanly
    let mut dummy_m = [0u64; 8];
    assert!(dxr_fast::resolve_instances(&[0; 63], &mut [0; 64], &[], 1, 0, &mut dummy_m).is_none());
    assert!(dxr_fast::resolve_instances(&[0; 64], &mut [0; 63], &[], 1, 0, &mut dummy_m).is_none());
    assert!(dxr_fast::resolve_instances(&[0; 64], &mut [0; 64], &[0; 1], 1, 1, &mut dummy_m).is_none());
}

#[test]
fn diff_instances_bit_exact_all_edges() {
    let mut seed = 0xcafe_babe_0001_0002u64;
    for &count in &[0usize, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 4841, 8192] {
        let prev = make_instances(count, &make_table(8), &mut seed, 1, false);
        let mut curr = prev.clone();
        let mut expected_idx = Vec::new();
        let mut expected_bits = vec![0u64; count.div_ceil(64)];
        for i in 0..count {
            if rng(&mut seed) % 5 == 0 {
                let off = (rng(&mut seed) as usize) % 64; // tests byte 0, 31, 32, 63
                curr[i * 64 + off] ^= 1;
                expected_idx.push(i as u32);
                expected_bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        let mut idx = vec![0u32; count];
        let mut bits = vec![0u64; count.div_ceil(64)];
        let d = dxr_fast::diff_instances(&prev, &curr, count, &mut idx, &mut bits).unwrap();
        assert_eq!(d, expected_idx.len(), "count={count}");
        assert_eq!(&idx[..d], expected_idx.as_slice(), "idx count={count}");
        assert_eq!(bits, expected_bits, "bits count={count}");
        // Bits-only and index-only modes
        let mut bits2 = vec![0u64; count.div_ceil(64)];
        assert_eq!(dxr_fast::diff_instances(&prev, &curr, count, &mut [], &mut bits2), Some(d));
        assert_eq!(bits2, expected_bits);
        let mut idx2 = vec![0u32; count];
        assert_eq!(dxr_fast::diff_instances(&prev, &curr, count, &mut idx2, &mut []), Some(d));
        assert_eq!(&idx2[..d], expected_idx.as_slice());
        assert_eq!(dxr_fast::diff_instances(&prev, &curr, count, &mut [], &mut []), Some(d));
    }
    // Single-byte boundary flips at 0, 31, 32, 63
    for byte in [0usize, 31, 32, 63] {
        let prev = vec![0u8; 64 * 64];
        let mut curr = prev.clone();
        curr[17 * 64 + byte] = 0x80;
        let mut idx = vec![0u32; 64];
        let mut bits = vec![0u64; 1];
        assert_eq!(dxr_fast::diff_instances(&prev, &curr, 64, &mut idx, &mut bits), Some(1));
        assert_eq!((idx[0], bits[0]), (17, 1u64 << 17));
    }
    assert!(dxr_fast::diff_instances(&[0; 63], &[0; 64], 1, &mut [], &mut []).is_none());
    assert!(dxr_fast::diff_instances(&[0; 64], &[0; 64], 65, &mut [], &mut [0; 1]).is_none());
}

#[test]
fn refused_overlaps_and_aux_kernels_bit_exact() {
    let mut seed = 0x0bad_f00d_dead_beefu64;
    for &n in &[0usize, 1, 2, 3, 4, 5, 17, 64, 255, 512] {
        let spans: Vec<(u64, Option<u64>)> = (0..n)
            .map(|i| {
                let r = rng(&mut seed);
                let dest = if i == 10 { u64::MAX - 8 } else { ((r % 200) + 1) * 0x100 };
                let size = match r & 7 {
                    0 => None,
                    1 if i == 10 => Some(100), // saturating end
                    _ => Some((r % 8) * 0x80),
                };
                (dest, size)
            })
            .collect();
        let exp = ref_refused(&spans);
        let dests: Vec<u64> = spans.iter().map(|s| s.0).collect();
        let ends: Vec<u64> = spans.iter().map(|s| s.1.map_or(0, |sz| s.0.saturating_add(sz))).collect();
        let has: Vec<u8> = spans.iter().map(|s| u8::from(s.1.is_some())).collect();
        let (mut kd, mut ke, mut out) = (vec![0u64; n], vec![0u64; n], vec![0u32; n]);
        let got = dxr_fast::refused_overlaps(&dests, &ends, &has, n, &mut kd, &mut ke, &mut out).unwrap();
        assert_eq!(&out[..got], exp.as_slice(), "n={n}");
    }

    // extract_build_dests + scratch_stats (including saturation)
    let count = 131usize;
    let mut elems = vec![0u8; count * 80];
    let mut exp_dests = Vec::new();
    let (mut exp_sum, mut exp_peak) = (0u64, 0u64);
    for i in 0..count {
        let b = i * 80;
        let dest = match i % 5 {
            0 => 0,
            1 => 0x1000 + (i as u64) * 256 + 1, // unaligned
            2 => 1u64 << 40, // past limit
            _ => 0x2000 + (i as u64) * 256,
        };
        let kind = if i % 11 == 0 { 2u32 } else { (i % 2) as u32 };
        let layout = if i % 13 == 0 { 2u32 } else { (i % 2) as u32 };
        let scratch = if i == 3 { u64::MAX - 10 } else { (i as u64 + 1) * 4096 };
        elems[b..b + 8].copy_from_slice(&dest.to_le_bytes());
        elems[b + 8..b + 12].copy_from_slice(&kind.to_le_bytes());
        elems[b + 20..b + 24].copy_from_slice(&layout.to_le_bytes());
        elems[b + 40..b + 48].copy_from_slice(&scratch.to_le_bytes());
        if kind <= 1 && layout <= 1 && dest != 0 && dest < (1u64 << 40) && dest % 256 == 0 {
            exp_dests.push(dest);
        }
        exp_sum = exp_sum.saturating_add(scratch);
        exp_peak = exp_peak.max(scratch);
    }
    let mut out_dests = vec![0u64; count];
    let got_n = dxr_fast::extract_build_dests(&elems, count, &mut out_dests).unwrap();
    assert_eq!(&out_dests[..got_n], exp_dests.as_slice());
    assert_eq!(dxr_fast::scratch_stats(&elems, count), Some((exp_sum, exp_peak)));

    // extract_rehydrate_dests
    let mut rehyd = vec![0u8; count * 48];
    let mut exp_r = Vec::new();
    for i in 0..count {
        let b = i * 48;
        let dest = if i % 4 == 0 { 0x101 } else { 0x4000 + (i as u64) * 256 };
        let kind = if i % 9 == 0 { 3u32 } else { 1u32 };
        let layout = if i % 7 == 0 { 2u32 } else { 0u32 };
        rehyd[b..b + 8].copy_from_slice(&dest.to_le_bytes());
        rehyd[b + 8..b + 12].copy_from_slice(&kind.to_le_bytes());
        rehyd[b + 20..b + 24].copy_from_slice(&layout.to_le_bytes());
        if kind <= 1 && layout <= 1 && dest != 0 && dest < (1u64 << 40) && dest % 256 == 0 {
            exp_r.push(dest);
        }
    }
    let mut out_r = vec![0u64; count];
    let got_r = dxr_fast::extract_rehydrate_dests(&rehyd, count, &mut out_r).unwrap();
    assert_eq!(&out_r[..got_r], exp_r.as_slice());

    // packed_index_max_base
    for &blocks in &[0usize, 1, 2, 3, 4, 5, 19, 1024] {
        let mut blk = vec![0u8; blocks * 16];
        let mut exp_max = 0u64;
        for b in 0..blocks {
            let x = if b == blocks / 2 { 1u32 << 14 } else { (b as u32) << 1 };
            let y = (b as u32 * 97) & 0xffff;
            blk[b * 16..b * 16 + 4].copy_from_slice(&x.to_le_bytes());
            blk[b * 16 + 4..b * 16 + 8].copy_from_slice(&y.to_le_bytes());
            exp_max = exp_max.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xffff)));
        }
        assert_eq!(dxr_fast::packed_index_max_base(&blk, blocks), Some(exp_max), "blocks={blocks}");
    }

    // pack_blas_table
    for &n in &[0usize, 1, 2, 3, 4, 5, 19, 128] {
        let titles: Vec<u64> = (0..n).map(|i| 0x1000 + i as u64 * 0x100).collect();
        let hosts: Vec<u64> = (0..n).map(|i| 0x9000 + i as u64 * 0x200).collect();
        let mut out = vec![0u64; n * 2];
        assert!(dxr_fast::pack_blas_table(&titles, &hosts, n, &mut out));
        for i in 0..n {
            assert_eq!((out[i * 2], out[i * 2 + 1]), (titles[i], hosts[i]));
        }
    }
}

#[test]
#[ignore = "run explicitly with taskset -c 0 cargo test --release --test dxr_fast_parity bench -- --ignored --nocapture"]
fn bench_dxr_fast_3way() {
    fn median_ns(mut f: impl FnMut(), iters: usize) -> u128 {
        for _ in 0..(iters / 10).max(5) { f(); }
        let mut samples = [0u128; 7];
        for s in &mut samples {
            let t = Instant::now();
            for _ in 0..iters { f(); }
            *s = t.elapsed().as_nanos() / iters as u128;
        }
        samples.sort_unstable();
        samples[3]
    }
    let mut seed = 0x4f8d_2026_1229_u64;
    let count = 4841usize;
    let entries = 1024usize;
    let table = make_table(entries);
    let src_run = make_instances(count, &table, &mut seed, 8, false);
    let src_rand = make_instances(count, &table, &mut seed, 0, false);
    let (mut dst0, mut dst1, mut dst2) = (vec![0u8; count * 64], vec![0u8; count * 64], vec![0u8; count * 64]);
    let (mut m0, mut m1, mut m2) = ([0u64; 8], [0u64; 8], [0u64; 8]);
    let iters = 200usize;

    for (label, src) in [("run8", &src_run), ("rand", &src_rand)] {
        let orig_ns = median_ns(|| { std::hint::black_box(ref_resolve_all(src, &mut dst0, &table, count, entries, &mut m0)); }, iters);
        let match_ns = median_ns(|| { std::hint::black_box(matched_resolve_all(src, &mut dst1, &table, count, entries, &mut m1)); }, iters);
        let blood_ns = median_ns(|| { std::hint::black_box(dxr_fast::resolve_instances(src, &mut dst2, &table, count, entries, &mut m2)); }, iters);
        assert_eq!(dst0, dst1);
        assert_eq!(dst0, dst2);
        println!("resolve_instances({count}, tbl={entries}, {label}): orig={orig_ns}ns matched={match_ns}ns blood={blood_ns}ns ({:.2}x vs orig, {:.2}x vs matched)",
            orig_ns as f64 / blood_ns as f64, match_ns as f64 / blood_ns as f64);
    }

    for &pct in &[0usize, 5, 25, 100] {
        let mut curr = src_run.clone();
        for i in 0..count {
            if (i * 97) % 100 < pct { curr[i * 64 + 12] ^= 1; }
        }
        let (mut i0, mut i1, mut i2) = (vec![0u32; count], vec![0u32; count], vec![0u32; count]);
        let (mut b0, mut b1, mut b2) = (vec![0u64; count.div_ceil(64)], vec![0u64; count.div_ceil(64)], vec![0u64; count.div_ceil(64)]);
        let orig_ns = median_ns(|| {
            b0.fill(0);
            let mut d = 0usize;
            for j in 0..count {
                if src_run[j * 64..(j + 1) * 64] != curr[j * 64..(j + 1) * 64] {
                    i0[d] = j as u32; b0[j / 64] |= 1u64 << (j % 64); d += 1;
                }
            }
            std::hint::black_box(d);
        }, iters);
        let match_ns = median_ns(|| {
            b1.fill(0);
            let mut d = 0usize;
            for j in 0..count {
                let s = j * 64;
                let mut diff = 0u64;
                for w in 0..8 {
                    let a = u64::from_ne_bytes(src_run[s + w * 8..s + w * 8 + 8].try_into().unwrap());
                    let b = u64::from_ne_bytes(curr[s + w * 8..s + w * 8 + 8].try_into().unwrap());
                    diff |= a ^ b;
                }
                if diff != 0 { i1[d] = j as u32; b1[j / 64] |= 1u64 << (j % 64); d += 1; }
            }
            std::hint::black_box(d);
        }, iters);
        let blood_ns = median_ns(|| {
            std::hint::black_box(dxr_fast::diff_instances(&src_run, &curr, count, &mut i2, &mut b2));
        }, iters);
        assert_eq!(b0, b1);
        assert_eq!(b0, b2);
        println!("diff_instances({count}, dirty={pct}%): orig={orig_ns}ns matched={match_ns}ns blood={blood_ns}ns ({:.2}x vs orig, {:.2}x vs matched)",
            orig_ns as f64 / blood_ns as f64, match_ns as f64 / blood_ns as f64);
    }

    for &n in &[256usize, 1024] {
        let spans: Vec<(u64, Option<u64>)> = (0..n).map(|i| ((i as u64 + 1) * 0x1000, Some(0x800))).collect();
        let dests: Vec<u64> = spans.iter().map(|s| s.0).collect();
        let ends: Vec<u64> = spans.iter().map(|s| s.0 + s.1.unwrap()).collect();
        let has = vec![1u8; n];
        let (mut kd, mut ke, mut out) = (vec![0u64; n], vec![0u64; n], vec![0u32; n]);
        let ri = if n == 256 { 150 } else { 20 };
        let orig_ns = median_ns(|| { std::hint::black_box(ref_refused(&spans)); }, ri);
        let match_ns = median_ns(|| {
            let (mut kn, mut rn) = (0usize, 0usize);
            for k in 0..n {
                if has[k] != 0 {
                    let (d, e) = (dests[k], ends[k]);
                    let ov = (0..kn).any(|j| kd[j] != d && d < ke[j] && kd[j] < e);
                    if ov { out[rn] = k as u32; rn += 1; } else { kd[kn] = d; ke[kn] = e; kn += 1; }
                }
            }
            std::hint::black_box(rn);
        }, ri);
        let blood_ns = median_ns(|| { std::hint::black_box(dxr_fast::refused_overlaps(&dests, &ends, &has, n, &mut kd, &mut ke, &mut out)); }, ri);
        println!("refused_overlaps({n}): orig={orig_ns}ns matched={match_ns}ns blood={blood_ns}ns ({:.2}x vs orig, {:.2}x vs matched)",
            orig_ns as f64 / blood_ns as f64, match_ns as f64 / blood_ns as f64);
    }

    let n_el = 4096usize;
    let mut elems = vec![0u8; n_el * 80];
    for i in 0..n_el {
        elems[i * 80..i * 80 + 8].copy_from_slice(&(0x2000 + i as u64 * 256).to_le_bytes());
        elems[i * 80 + 40..i * 80 + 48].copy_from_slice(&((i as u64 + 1) * 4096).to_le_bytes());
    }
    let mut out_d = vec![0u64; n_el];
    let orig_ns = median_ns(|| {
        let mut v: Vec<u64> = elems.as_chunks::<80>().0.iter().filter_map(|b| {
            let k = u32::from_le_bytes(b[8..12].try_into().unwrap());
            let l = u32::from_le_bytes(b[20..24].try_into().unwrap());
            let d = u64::from_le_bytes(b[0..8].try_into().unwrap());
            (k <= 1 && l <= 1 && d != 0 && d < (1 << 40) && d % 256 == 0).then_some(d)
        }).collect();
        std::hint::black_box(&mut v);
    }, iters);
    let match_ns = median_ns(|| {
        let mut o = 0usize;
        for b in elems.as_chunks::<80>().0 {
            let k = u32::from_le_bytes(b[8..12].try_into().unwrap());
            let l = u32::from_le_bytes(b[20..24].try_into().unwrap());
            let d = u64::from_le_bytes(b[0..8].try_into().unwrap());
            if k <= 1 && l <= 1 && d != 0 && d < (1 << 40) && d % 256 == 0 { out_d[o] = d; o += 1; }
        }
        std::hint::black_box(o);
    }, iters);
    let blood_ns = median_ns(|| { std::hint::black_box(dxr_fast::extract_build_dests(&elems, n_el, &mut out_d)); }, iters);
    println!("extract_build_dests({n_el}): orig={orig_ns}ns matched={match_ns}ns blood={blood_ns}ns ({:.2}x vs orig, {:.2}x vs matched)",
        orig_ns as f64 / blood_ns as f64, match_ns as f64 / blood_ns as f64);

    let s_orig = median_ns(|| {
        let (mut s, mut p) = (0u64, 0u64);
        for b in elems.as_chunks::<80>().0 {
            let x = u64::from_le_bytes(b[40..48].try_into().unwrap());
            s = s.saturating_add(x); p = p.max(x);
        }
        std::hint::black_box((s, p));
    }, iters);
    let s_blood = median_ns(|| { std::hint::black_box(dxr_fast::scratch_stats(&elems, n_el)); }, iters);
    println!("scratch_stats({n_el}): orig={s_orig}ns blood={s_blood}ns ({:.2}x vs orig)", s_orig as f64 / s_blood as f64);

    let blks = 32768usize;
    let blk_buf: Vec<u8> = (0..blks * 16).map(|i| (i & 0xff) as u8).collect();
    let p_orig = median_ns(|| {
        let mut f = 0u64;
        for b in 0..blks {
            let x = u32::from_le_bytes(blk_buf[b * 16..b * 16 + 4].try_into().unwrap());
            let y = u32::from_le_bytes(blk_buf[b * 16 + 4..b * 16 + 8].try_into().unwrap());
            f = f.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xffff)));
        }
        std::hint::black_box(f);
    }, iters);
    let p_blood = median_ns(|| { std::hint::black_box(dxr_fast::packed_index_max_base(&blk_buf, blks)); }, iters);
    println!("packed_index_max_base({blks}): orig={p_orig}ns blood={p_blood}ns ({:.2}x vs orig)", p_orig as f64 / p_blood as f64);

    let tn = 4841usize;
    let titles: Vec<u64> = (0..tn).map(|i| i as u64 * 256).collect();
    let hosts: Vec<u64> = (0..tn).map(|i| i as u64 * 512).collect();
    let mut tout = vec![0u64; tn * 2];
    let pk_orig = median_ns(|| {
        let mut w = Vec::with_capacity(tn * 16);
        for i in 0..tn { w.extend_from_slice(&titles[i].to_le_bytes()); w.extend_from_slice(&hosts[i].to_le_bytes()); }
        std::hint::black_box(w);
    }, iters);
    let pk_match = median_ns(|| {
        for i in 0..tn { tout[i * 2] = titles[i]; tout[i * 2 + 1] = hosts[i]; }
        std::hint::black_box(&mut tout);
    }, iters);
    let pk_blood = median_ns(|| { std::hint::black_box(dxr_fast::pack_blas_table(&titles, &hosts, tn, &mut tout)); }, iters);
    println!("pack_blas_table({tn}): orig={pk_orig}ns matched={pk_match}ns blood={pk_blood}ns ({:.2}x vs orig, {:.2}x vs matched)",
        pk_orig as f64 / pk_blood as f64, pk_match as f64 / pk_blood as f64);
}
