//! Exhaustive parity tests and 3-way pinned-core benchmark for `victory_blood::dxr_fast_v2` (W12-04).
use std::time::Instant;
use victory_blood::{dxr_fast, dxr_fast_v2};

// ---- Reference implementations matching victory-vulkan / victory-gpu ----

fn ref_transform_usable(m: &[f32; 12]) -> bool {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    m.iter().all(|v| v.is_finite()) && det.is_normal()
}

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
    src: &[u8], dst: &mut [u8], table: &[u64], count: usize, entries: usize, missed_out: &mut [u64],
) -> dxr_fast_v2::ResolveStats {
    let (mut missed, mut degenerate, mut empty, mut kept) = (0u32, 0u32, 0u32, 0usize);
    let cap = missed_out.len().min(dxr_fast_v2::MISSED_KEPT);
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
    dxr_fast_v2::ResolveStats { seen: count as u32, missed, degenerate, empty, missed_kept: kept as u32 }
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

fn ref_plan_build_batches(top: &[u8], dst: &[u64], src: &[u64], scratch: &[u64]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < top.len() {
        let mut end = start + 1;
        while top[start] == 0
            && end < top.len()
            && top[end] == 0
            && !(start..end).any(|j| {
                (dst[j] != 0 && (dst[j] == dst[end] || dst[j] == src[end]))
                    || (src[j] != 0 && src[j] == dst[end])
                    || (scratch[j] != 0 && scratch[j] == scratch[end])
            })
        {
            end += 1;
        }
        out.push((start as u32, end as u32));
        start = end;
    }
    out
}

fn ref_ov(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

fn ref_plan_op_batches(
    kind: &[u8], ds: &[u64], de: &[u64], ss: &[u64], se: &[u64], scs: &[u64], sce: &[u64],
) -> Vec<u32> {
    let mut starts = Vec::new();
    let mut cur_start = None;
    for i in 0..kind.len() {
        if kind[i] != 0 {
            cur_start = None;
            starts.push(i as u32);
            continue;
        }
        let conflict = cur_start.is_some_and(|st: usize| {
            (st..i).any(|j| {
                ref_ov((ds[j], de[j]), (ds[i], de[i]))
                    || ref_ov((ds[j], de[j]), (ss[i], se[i]))
                    || ref_ov((ss[j], se[j]), (ds[i], de[i]))
                    || ref_ov((scs[j], sce[j]), (scs[i], sce[i]))
            })
        });
        if cur_start.is_none() || conflict {
            cur_start = Some(i);
            starts.push(i as u32);
        }
    }
    starts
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

fn make_instances(count: usize, table: &[u64], seed: &mut u64, run_len: usize, edge_mix: bool, degen_mod: usize) -> Vec<u8> {
    let entries = table.len() / 2;
    let mut buf = vec![0u8; count * 64];
    let mut cur_title = if entries > 0 { table[0] } else { 0x999_0000_0100 };
    for i in 0..count {
        let rec = &mut buf[i * 64..i * 64 + 64];
        let r = rng(seed);
        let m = if degen_mod > 0 && i % degen_mod == 0 {
            [0.0; 12]
        } else if edge_mix && i < 16 {
            match i {
                0 => [0.0; 12],
                1 => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                2 => [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 5.0, 0.0, 0.0, 1.0, 6.0],
                3 => [f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                4 => [1.0, 0.0, 0.0, f32::INFINITY, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                5 => [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, f32::NEG_INFINITY],
                6 => [1e-20, 0.0, 0.0, 0.0, 0.0, 1e-20, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                7 => [1e20, 0.0, 0.0, 0.0, 0.0, 1e20, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                8 => [-1.0, 0.0, 0.0, -0.0, 0.0, 1.0, 0.0, 2.5, 0.0, 0.0, 1.0, -3.5],
                9 => [f32::from_bits(0x0080_0000), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                10 => [f32::from_bits(0x007f_ffff), 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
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
            cur_title = 0x7_0000_0000 + ((i as u64 % 13) + 1) * 0x100;
        } else if run_len == 0 || i % run_len == 0 {
            cur_title = if entries > 0 { table[(r as usize % entries) * 2] } else { 0x7_0000_0100 };
        }
        rec[56..64].copy_from_slice(&cur_title.to_le_bytes());
    }
    buf
}

#[test]
fn dxr_fast_v2_anchor_and_escape_hatch() {
    assert_ne!(dxr_fast_v2::anchor(), 0);
    for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("YES")] {
        assert!(dxr_fast_v2::parse_enabled(on), "{on:?}");
    }
    for off in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some("False")] {
        assert!(!dxr_fast_v2::parse_enabled(off), "{off:?}");
    }
}

#[test]
fn resolve_instances_v2_and_swisstable_bit_exact() {
    let mut seed = 0x51a2_94b3_1234_5678u64;
    let mut st = dxr_fast_v2::BlasSwissTable::default();
    for &(entries, count) in &[
        (0usize, 0usize), (0, 5), (0, 17), (1, 1), (1, 8), (1, 9),
        (2, 3), (7, 64), (16, 65), (31, 33), (256, 255), (2180, 5967),
    ] {
        let mut table = make_table(entries);
        if entries >= 4 { table[3] = 0; } // host == 0 behaves as Missed
        assert!(st.rebuild(&table, entries));
        let src = make_instances(count, &table, &mut seed, 4, true, 0);
        let (mut dst_ref, mut dst_v2, mut dst_sw) = (vec![0xaau8; count * 64], vec![0x55u8; count * 64], vec![0x77u8; count * 64]);
        let (mut m_ref, mut m_v2, mut m_sw) = ([0u64; 8], [0u64; 8], [0u64; 8]);
        let s_ref = ref_resolve_all(&src, &mut dst_ref, &table, count, entries, &mut m_ref);
        let s_v2 = dxr_fast_v2::resolve_instances(&src, &mut dst_v2, &table, count, entries, &mut m_v2).unwrap();
        let s_sw = dxr_fast_v2::resolve_instances_swisstable(&src, &mut dst_sw, &st, count, &mut m_sw).unwrap();
        assert_eq!(s_v2, s_ref, "v2 stats e={entries} c={count}");
        assert_eq!(s_sw, s_ref, "sw stats e={entries} c={count}");
        assert_eq!(dst_v2, dst_ref, "v2 bytes e={entries} c={count}");
        assert_eq!(dst_sw, dst_ref, "sw bytes e={entries} c={count}");
        assert_eq!(&m_v2[..s_v2.missed_kept as usize], &m_ref[..s_ref.missed_kept as usize]);
        assert_eq!(&m_sw[..s_sw.missed_kept as usize], &m_ref[..s_ref.missed_kept as usize]);
    }
    // Check NaN/Inf in every matrix slot 0..12 across both 8-wide lane and scalar tail
    let table = make_table(8);
    assert!(st.rebuild(&table, 8));
    for slot in 0..12 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut src = vec![0u8; 9 * 64];
            for idx in [0usize, 7, 8] {
                let rec = &mut src[idx * 64..(idx + 1) * 64];
                let mut m = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                m[slot] = bad;
                write_mat(rec, m);
                rec[51] = 0xff;
                rec[55] = 0xf5;
                rec[56..64].copy_from_slice(&table[0].to_le_bytes());
            }
            let (mut dr, mut dv, mut ds) = (vec![0u8; 9 * 64], vec![0u8; 9 * 64], vec![0u8; 9 * 64]);
            let (mut mr, mut mv, mut ms) = ([0u64; 8], [0u64; 8], [0u64; 8]);
            let sr = ref_resolve_all(&src, &mut dr, &table, 9, 8, &mut mr);
            let sv = dxr_fast_v2::resolve_instances(&src, &mut dv, &table, 9, 8, &mut mv).unwrap();
            let ss = dxr_fast_v2::resolve_instances_swisstable(&src, &mut ds, &st, 9, &mut ms).unwrap();
            assert_eq!((sv, dv.as_slice()), (sr, dr.as_slice()), "slot={slot} bad={bad}");
            assert_eq!((ss, ds.as_slice()), (sr, dr.as_slice()), "sw slot={slot} bad={bad}");
        }
    }
    assert!(dxr_fast_v2::resolve_instances(&[0; 63], &mut [0; 64], &[], 1, 0, &mut []).is_none());
    assert!(dxr_fast_v2::resolve_instances(&[0; 64], &mut [0; 64], &[0; 1], 1, 1, &mut []).is_none());
}

#[test]
fn diff_refused_batches_and_aux_bit_exact() {
    let mut seed = 0xfeed_face_c0de_1234u64;
    let tbl8 = make_table(8);
    // diff_instances
    for &count in &[0usize, 1, 3, 4, 5, 63, 64, 65, 129, 5967] {
        let prev = make_instances(count, &tbl8, &mut seed, 1, false, 0);
        let mut curr = prev.clone();
        let (mut exp_idx, mut exp_bits) = (Vec::new(), vec![0u64; count.div_ceil(64)]);
        for i in 0..count {
            if rng(&mut seed) % 7 == 0 {
                curr[i * 64 + (rng(&mut seed) as usize % 64)] ^= 0x80;
                exp_idx.push(i as u32);
                exp_bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        let (mut idx, mut bits) = (vec![0u32; count], vec![0u64; count.div_ceil(64)]);
        let d = dxr_fast_v2::diff_instances(&prev, &curr, count, &mut idx, &mut bits).unwrap();
        assert_eq!((d, &idx[..d], bits), (exp_idx.len(), exp_idx.as_slice(), exp_bits));
    }

    // refused_overlaps (including zero-size inside kept span, u64::MAX saturation, unsorted)
    for &n in &[0usize, 1, 4, 5, 8, 9, 17, 64, 255, 512] {
        let mut spans: Vec<(u64, Option<u64>)> = (0..n).map(|i| {
            let r = rng(&mut seed);
            let dest = if i == 10 { u64::MAX - 8 } else { ((r % 150) + 1) * 0x100 };
            let size = match r & 7 {
                0 => None,
                1 if i == 10 => Some(100),
                2 => Some(0),
                _ => Some((r % 8) * 0x80),
            };
            (dest, size)
        }).collect();
        if n > 5 { spans[0] = (0x1000, Some(0x1000)); spans[1] = (0x1400, Some(0)); } // zero-size inside
        let exp = ref_refused(&spans);
        let dests: Vec<u64> = spans.iter().map(|s| s.0).collect();
        let ends: Vec<u64> = spans.iter().map(|s| s.1.map_or(0, |sz| s.0.saturating_add(sz))).collect();
        let has: Vec<u8> = spans.iter().map(|s| u8::from(s.1.is_some())).collect();
        let (mut kd, mut ke, mut out) = (vec![0u64; n], vec![0u64; n], vec![0u32; n]);
        let got = dxr_fast_v2::refused_overlaps(&dests, &ends, &has, n, &mut kd, &mut ke, &mut out).unwrap();
        assert_eq!(&out[..got], exp.as_slice(), "refused n={n}");
    }

    // plan_build_batches
    for &n in &[0usize, 1, 4, 5, 19, 64, 256] {
        let top: Vec<u8> = (0..n).map(|_| u8::from(rng(&mut seed) % 11 == 0)).collect();
        let dst: Vec<u64> = (0..n).map(|_| (rng(&mut seed) % 16) * 0x100).collect();
        let src: Vec<u64> = (0..n).map(|_| (rng(&mut seed) % 16) * 0x100).collect();
        let scr: Vec<u64> = (0..n).map(|_| (rng(&mut seed) % 24) * 0x100).collect();
        let exp = ref_plan_build_batches(&top, &dst, &src, &scr);
        let (mut os, mut oe) = (vec![0u32; n], vec![0u32; n]);
        let nb = dxr_fast_v2::plan_build_batches(&top, &dst, &src, &scr, n, &mut os, &mut oe).unwrap();
        let got: Vec<(u32, u32)> = (0..nb).map(|k| (os[k], oe[k])).collect();
        assert_eq!(got, exp, "plan_build n={n}");
    }

    // plan_op_batches
    for &n in &[0usize, 1, 4, 5, 19, 64, 256] {
        let kind: Vec<u8> = (0..n).map(|_| if rng(&mut seed) % 9 == 0 { 1 + (rng(&mut seed) % 4) as u8 } else { 0 }).collect();
        let mut mk = || {
            let s: Vec<u64> = (0..n).map(|_| (rng(&mut seed) % 40) * 0x200).collect();
            let e: Vec<u64> = s.iter().map(|&x| x.saturating_add((rng(&mut seed) % 3) * 0x200)).collect();
            (s, e)
        };
        let (ds, de) = mk();
        let (ss, se) = mk();
        let (scs, sce) = mk();
        let exp = ref_plan_op_batches(&kind, &ds, &de, &ss, &se, &scs, &sce);
        let mut out = vec![0u32; n];
        let nb = dxr_fast_v2::plan_op_batches(&kind, &ds, &de, &ss, &se, &scs, &sce, n, &mut out).unwrap();
        assert_eq!(&out[..nb], exp.as_slice(), "plan_op n={n}");
    }

    // ranges_overlap_any
    let starts: Vec<u64> = (0..37).map(|i| (i as u64) * 0x1000).collect();
    let ends: Vec<u64> = starts.iter().map(|&s| s + 0x400).collect();
    assert_eq!(dxr_fast_v2::ranges_overlap_any(&starts, &ends, 37, 0x0400, 0x1000), None);
    assert_eq!(dxr_fast_v2::ranges_overlap_any(&starts, &ends, 37, 0x53ff, 0x5410), Some(5));
    assert_eq!(dxr_fast_v2::ranges_overlap_any(&starts, &ends, 37, 36 * 0x1000 + 0x3ff, 37 * 0x1000), Some(36));
    assert_eq!(dxr_fast_v2::ranges_overlap_any(&starts, &ends, 37, 0x100, 0x100), None);

    // pack_blas_table_bytes
    for &n in &[0usize, 1, 2, 3, 4, 5, 19, 128] {
        let titles: Vec<u64> = (0..n).map(|i| 0x1000 + i as u64 * 0x100).collect();
        let hosts: Vec<u64> = (0..n).map(|i| 0x9000 + i as u64 * 0x200).collect();
        let mut out = vec![0u8; n * 16];
        assert!(dxr_fast_v2::pack_blas_table_bytes(&titles, &hosts, n, &mut out));
        let mut exp = Vec::with_capacity(n * 16);
        for i in 0..n { exp.extend_from_slice(&titles[i].to_le_bytes()); exp.extend_from_slice(&hosts[i].to_le_bytes()); }
        assert_eq!(out, exp, "pack_bytes n={n}");
    }

    // filter_plausible_dests
    for &count in &[0usize, 1, 7, 8, 9, 131] {
        let mut elems = vec![0u8; count * 80];
        let mut exp = Vec::new();
        for i in 0..count {
            let b = i * 80;
            let dest = match i % 5 { 0 => 0, 1 => 0x1001, 2 => 1u64 << 40, _ => 0x2000 + (i as u64) * 256 };
            let kind = if i % 11 == 0 { 2u32 } else { (i % 2) as u32 };
            let layout = if i % 13 == 0 { 2u32 } else { (i % 2) as u32 };
            elems[b..b + 8].copy_from_slice(&dest.to_le_bytes());
            elems[b + 8..b + 12].copy_from_slice(&kind.to_le_bytes());
            elems[b + 20..b + 24].copy_from_slice(&layout.to_le_bytes());
            if kind <= 1 && layout <= 1 && dest != 0 && dest < (1u64 << 40) && dest % 256 == 0 { exp.push(dest); }
        }
        let mut out = vec![0u64; count];
        let got = dxr_fast_v2::filter_plausible_dests(&elems, count, &mut out).unwrap();
        assert_eq!(&out[..got], exp.as_slice(), "filter count={count}");
    }
}

#[test]
#[ignore = "run with taskset -c 0 cargo test --release -p victory-blood --test dxr_fast_v2_parity bench -- --ignored --nocapture"]
fn bench_dxr_fast_v2_3way() {
    fn median_ns(mut f: impl FnMut(), iters: usize) -> u128 {
        for _ in 0..(iters / 10).max(5) { f(); }
        let mut s = [0u128; 7];
        for x in &mut s {
            let t = Instant::now();
            for _ in 0..iters { f(); }
            *x = t.elapsed().as_nanos() / iters as u128;
        }
        s.sort_unstable();
        s[3]
    }
    let mut seed = 0x4f8d_2026_1230u64;
    let count = 5967usize;
    let entries = 2180usize;
    let table = make_table(entries);
    let mut st = dxr_fast_v2::BlasSwissTable::default();
    assert!(st.rebuild(&table, entries));
    // Realistic ~40 degenerate instances per 5967 (5967 / 147 == 40)
    let src_run = make_instances(count, &table, &mut seed, 8, false, 147);
    let src_rand = make_instances(count, &table, &mut seed, 0, false, 147);
    let (mut d0, mut d1, mut d2, mut d3) = (vec![0u8; count * 64], vec![0u8; count * 64], vec![0u8; count * 64], vec![0u8; count * 64]);
    let (mut m0, mut m1, mut m2, mut m3) = ([0u64; 8], [0u64; 8], [0u64; 8], [0u64; 8]);
    let iters = 150usize;

    for (label, src) in [("run8", &src_run), ("rand", &src_rand)] {
        let rust_ns = median_ns(|| { std::hint::black_box(ref_resolve_all(src, &mut d0, &table, count, entries, &mut m0)); }, iters);
        let v1_ns = median_ns(|| { std::hint::black_box(dxr_fast::resolve_instances(src, &mut d1, &table, count, entries, &mut m1)); }, iters);
        let v2_ns = median_ns(|| { std::hint::black_box(dxr_fast_v2::resolve_instances(src, &mut d2, &table, count, entries, &mut m2)); }, iters);
        let sw_ns = median_ns(|| { std::hint::black_box(dxr_fast_v2::resolve_instances_swisstable(src, &mut d3, &st, count, &mut m3)); }, iters);
        assert_eq!(d0, d1);
        assert_eq!(d0, d2);
        assert_eq!(d0, d3);
        println!("resolve_instances({count}, tbl={entries}, {label}): rust={rust_ns}ns v1={v1_ns}ns v2_bsearch={v2_ns}ns ({:.2}x vs rust, {:.2}x vs v1) v2_swiss={sw_ns}ns ({:.2}x vs rust, {:.2}x vs v1)",
            rust_ns as f64 / v2_ns as f64, v1_ns as f64 / v2_ns as f64,
            rust_ns as f64 / sw_ns as f64, v1_ns as f64 / sw_ns as f64);
    }

    for &n in &[64usize, 256, 1024] {
        let spans: Vec<(u64, Option<u64>)> = (0..n).map(|i| ((i as u64 + 1) * 0x1000, Some(0x800))).collect();
        let dests: Vec<u64> = spans.iter().map(|s| s.0).collect();
        let ends: Vec<u64> = spans.iter().map(|s| s.0 + s.1.unwrap()).collect();
        let has = vec![1u8; n];
        let (mut kd, mut ke, mut out) = (vec![0u64; n], vec![0u64; n], vec![0u32; n]);
        let ri = if n == 64 { 2000 } else if n == 256 { 400 } else { 50 };
        let rust_ns = median_ns(|| { std::hint::black_box(ref_refused(&spans)); }, ri);
        let v1_ns = median_ns(|| { std::hint::black_box(dxr_fast::refused_overlaps(&dests, &ends, &has, n, &mut kd, &mut ke, &mut out)); }, ri);
        let v2_ns = median_ns(|| { std::hint::black_box(dxr_fast_v2::refused_overlaps(&dests, &ends, &has, n, &mut kd, &mut ke, &mut out)); }, ri);
        println!("refused_overlaps({n}): rust={rust_ns}ns v1={v1_ns}ns v2={v2_ns}ns ({:.2}x vs rust, {:.2}x vs v1)",
            rust_ns as f64 / v2_ns as f64, v1_ns as f64 / v2_ns as f64);
    }

    for &n in &[64usize, 256] {
        let top: Vec<u8> = (0..n).map(|i| u8::from(i % 20 == 19)).collect();
        let dst: Vec<u64> = (0..n).map(|i| 0x1000 + i as u64 * 0x100).collect();
        let src: Vec<u64> = vec![0u64; n];
        let scr: Vec<u64> = (0..n).map(|i| 0x10_0000 + i as u64 * 0x100).collect();
        let (mut os, mut oe) = (vec![0u32; n], vec![0u32; n]);
        let rust_ns = median_ns(|| { std::hint::black_box(ref_plan_build_batches(&top, &dst, &src, &scr)); }, 2000);
        let v2_ns = median_ns(|| { std::hint::black_box(dxr_fast_v2::plan_build_batches(&top, &dst, &src, &scr, n, &mut os, &mut oe)); }, 2000);
        println!("plan_build_batches({n}): rust={rust_ns}ns v2={v2_ns}ns ({:.2}x vs rust)", rust_ns as f64 / v2_ns as f64);

        let de: Vec<u64> = dst.iter().map(|&x| x + 0x80).collect();
        let se: Vec<u64> = src.clone();
        let sce: Vec<u64> = scr.iter().map(|&x| x + 0x80).collect();
        let rust_op = median_ns(|| { std::hint::black_box(ref_plan_op_batches(&top, &dst, &de, &src, &se, &scr, &sce)); }, 2000);
        let v2_op = median_ns(|| { std::hint::black_box(dxr_fast_v2::plan_op_batches(&top, &dst, &de, &src, &se, &scr, &sce, n, &mut os)); }, 2000);
        println!("plan_op_batches({n}): rust={rust_op}ns v2={v2_op}ns ({:.2}x vs rust)", rust_op as f64 / v2_op as f64);
    }

    let titles: Vec<u64> = (0..entries).map(|i| 0x1000 + i as u64 * 0x100).collect();
    let hosts: Vec<u64> = (0..entries).map(|i| 0x9000 + i as u64 * 0x200).collect();
    let mut out_b = vec![0u8; entries * 16];
    let pk_rust = median_ns(|| {
        let mut w = Vec::with_capacity(entries * 16);
        for i in 0..entries { w.extend_from_slice(&titles[i].to_le_bytes()); w.extend_from_slice(&hosts[i].to_le_bytes()); }
        std::hint::black_box(w);
    }, 500);
    let pk_v2 = median_ns(|| { std::hint::black_box(dxr_fast_v2::pack_blas_table_bytes(&titles, &hosts, entries, &mut out_b)); }, 500);
    println!("pack_blas_table_bytes({entries}): rust_alloc={pk_rust}ns v2={pk_v2}ns ({:.2}x vs rust)", pk_rust as f64 / pk_v2 as f64);

    let mut curr = src_run.clone();
    for i in 0..count { if (i * 97) % 100 < 5 { curr[i * 64 + 12] ^= 1; } }
    let (mut i0, mut i1, mut i2) = (vec![0u32; count], vec![0u32; count], vec![0u32; count]);
    let (mut b0, mut b1, mut b2) = (vec![0u64; count.div_ceil(64)], vec![0u64; count.div_ceil(64)], vec![0u64; count.div_ceil(64)]);
    let df_rust = median_ns(|| {
        b0.fill(0);
        let mut d = 0usize;
        for j in 0..count {
            if src_run[j * 64..(j + 1) * 64] != curr[j * 64..(j + 1) * 64] {
                i0[d] = j as u32; b0[j / 64] |= 1u64 << (j % 64); d += 1;
            }
        }
        std::hint::black_box(d);
    }, iters);
    let df_v1 = median_ns(|| { std::hint::black_box(dxr_fast::diff_instances(&src_run, &curr, count, &mut i1, &mut b1)); }, iters);
    let df_v2 = median_ns(|| { std::hint::black_box(dxr_fast_v2::diff_instances(&src_run, &curr, count, &mut i2, &mut b2)); }, iters);
    println!("diff_instances({count}, 5%): rust={df_rust}ns v1={df_v1}ns v2={df_v2}ns ({:.2}x vs rust, {:.2}x vs v1)",
        df_rust as f64 / df_v2 as f64, df_v1 as f64 / df_v2 as f64);

    let n_el = 4096usize;
    let mut elems = vec![0u8; n_el * 80];
    for i in 0..n_el { elems[i * 80..i * 80 + 8].copy_from_slice(&(0x2000 + i as u64 * 256).to_le_bytes()); }
    let mut od = vec![0u64; n_el];
    let fl_v1 = median_ns(|| { std::hint::black_box(dxr_fast::extract_build_dests(&elems, n_el, &mut od)); }, iters);
    let fl_v2 = median_ns(|| { std::hint::black_box(dxr_fast_v2::filter_plausible_dests(&elems, n_el, &mut od)); }, iters);
    println!("filter_plausible_dests({n_el}): v1={fl_v1}ns v2={fl_v2}ns ({:.2}x vs v1)", fl_v1 as f64 / fl_v2 as f64);
}
