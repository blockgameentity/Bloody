//! Pinned-core alternating benchmark: live Rust vs matched safe Rust vs Blood (`record_fast.blood`).
//! Run: `taskset -c 2 cargo bench -p victory-blood --bench record_fast`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::record_fast as rf;

const PS_COMPUTE: u64 = 0x800;
const PS_FRAGMENT: u64 = 0x80;
const PS_COLOR_OUT: u64 = 0x400;
const PS_ALL_GFX: u64 = 0x8000;
const PS_ALL_CMD: u64 = 0x1_0000;
const AC_SR: u64 = 0x20;
const AC_SW: u64 = 0x40;
const AC_CW: u64 = 0x100;
const AC_MW: u64 = 0x1_0000;

fn bench_alt<F1, F2, F3>(name: &str, iters: usize, rounds: usize, mut live: F1, mut matched: F2, mut blood: F3)
where
    F1: FnMut() -> u64,
    F2: FnMut() -> u64,
    F3: FnMut() -> u64,
{
    let mut t_live = f64::MAX;
    let mut t_match = f64::MAX;
    let mut t_blood = f64::MAX;
    let mut acc = 0u64;
    for r in 0..rounds {
        let order = match r % 3 {
            0 => [0, 1, 2],
            1 => [1, 2, 0],
            _ => [2, 0, 1],
        };
        for which in order {
            let t0 = Instant::now();
            match which {
                0 => {
                    for _ in 0..iters {
                        acc ^= black_box(live());
                    }
                    t_live = t_live.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
                1 => {
                    for _ in 0..iters {
                        acc ^= black_box(matched());
                    }
                    t_match = t_match.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
                _ => {
                    for _ in 0..iters {
                        acc ^= black_box(blood());
                    }
                    t_blood = t_blood.min(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
            }
        }
    }
    black_box(acc);
    println!(
        "{name:<32} live={t_live:6.2} ns | matched={t_match:6.2} ns | blood={t_blood:6.2} ns | vs_live={:.2}x | vs_match={:.2}x",
        t_live / t_blood,
        t_match / t_blood,
    );
}

#[inline(never)]
fn live_intersect_aos(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ae = a[i].0.saturating_add(a[i].1);
        let be = b[j].0.saturating_add(b[j].1);
        if a[i].0 < be && b[j].0 < ae {
            return true;
        }
        if ae <= be {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

#[inline(never)]
fn matched_intersect_soa(a_s: &[u64], a_e: &[u64], b_s: &[u64], b_e: &[u64]) -> bool {
    let (na, nb) = (a_s.len().min(a_e.len()), b_s.len().min(b_e.len()));
    if na == 0 || nb == 0 {
        return false;
    }
    if nb == 1 && na >= 4 {
        let (qs, qe) = (b_s[0], b_e[0]);
        for (&s, &e) in a_s[..na].iter().zip(&a_e[..na]) {
            if s < qe && qs < e {
                return true;
            }
        }
        return false;
    }
    if a_s[0] >= b_e[nb - 1] || b_s[0] >= a_e[na - 1] {
        return false;
    }
    let (mut i, mut j) = (0, 0);
    while i < na && j < nb {
        if a_s[i] < b_e[j] && b_s[j] < a_e[i] {
            return true;
        }
        if a_e[i] <= b_e[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

#[inline(never)]
fn live_merge_aos(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut Vec<(u64, u64)>) -> usize {
    out.clear();
    out.extend_from_slice(a);
    for &(start, len) in b {
        let end = start.saturating_add(len);
        let i = out.partition_point(|r| r.0.saturating_add(r.1) < start);
        let (mut s, mut e, mut j) = (start, end, i);
        while j < out.len() && out[j].0 <= e {
            s = s.min(out[j].0);
            e = e.max(out[j].0.saturating_add(out[j].1));
            j += 1;
        }
        out.splice(i..j, [(s, e - s)]);
    }
    out.len()
}

#[inline(never)]
fn matched_merge_soa(
    a_s: &[u64], a_e: &[u64], b_s: &[u64], b_e: &[u64], out_s: &mut [u64], out_e: &mut [u64],
) -> usize {
    let (na, nb) = (a_s.len().min(a_e.len()), b_s.len().min(b_e.len()));
    let (mut ia, mut ib, mut n, mut have, mut cs, mut ce) = (0, 0, 0, false, 0u64, 0u64);
    while ia < na || ib < nb {
        let take_a = ia < na && (ib >= nb || a_s[ia] <= b_s[ib]);
        let (ns, ne) = if take_a {
            let v = (a_s[ia], a_e[ia]);
            ia += 1;
            v
        } else {
            let v = (b_s[ib], b_e[ib]);
            ib += 1;
            v
        };
        if ns >= ne {
            continue;
        }
        if !have {
            cs = ns;
            ce = ne;
            have = true;
        } else if ns <= ce {
            ce = ce.max(ne);
        } else {
            out_s[n] = cs;
            out_e[n] = ce;
            n += 1;
            cs = ns;
            ce = ne;
        }
    }
    if have {
        out_s[n] = cs;
        out_e[n] = ce;
        n += 1;
    }
    n
}

#[inline(never)]
fn matched_reduce_globals(ss: &[u64], ds: &[u64], sa: &[u64], da: &[u64], plain: &[u8]) -> u64 {
    let n = ss.len();
    let mut alive = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    for i in 0..n {
        if plain[i] == 0 {
            continue;
        }
        let mut cov = false;
        for j in 0..n {
            if i != j && (alive & (1u64 << j)) != 0 && plain[j] != 0
                && (ss[j] & ss[i]) == ss[i] && (ds[j] & ds[i]) == ds[i]
                && (sa[j] & sa[i]) == sa[i] && (da[j] & da[i]) == da[i]
            {
                cov = true;
                break;
            }
        }
        if cov {
            alive &= !(1u64 << i);
        }
    }
    alive
}

#[inline(never)]
fn matched_view_tag_mask(w0: &[u32], count: usize, tag: u32) -> u64 {
    let n = count.min(64).min(w0.len());
    let mut m = 0u64;
    for i in 0..n {
        if w0[i] == tag {
            m |= 1u64 << i;
        }
    }
    m
}

#[inline(never)]
fn matched_trace_find(ats: &[u64], roots: &[u8], count: usize, target_at: u64, target_root: u8) -> Option<usize> {
    for i in 0..count {
        if ats[i] == target_at && roots[i] == target_root {
            return Some(i);
        }
    }
    None
}

fn main() {
    assert!(rf::supported(), "AVX2+BMI1+BMI2 required");
    let _ = rf::anchor();

    // 1. Ranges intersect (32 vs 1, and 32 vs 32 disjoint).
    let a_s: Vec<u64> = (0..32u64).map(|i| i * 0x1000).collect();
    let a_e: Vec<u64> = a_s.iter().map(|&s| s + 0x400).collect();
    let a_aos: Vec<(u64, u64)> = a_s.iter().map(|&s| (s, 0x400)).collect();
    let b_s: Vec<u64> = (0..32u64).map(|i| i * 0x1000 + 0x800).collect();
    let b_e: Vec<u64> = b_s.iter().map(|&s| s + 0x400).collect();
    let b_aos: Vec<(u64, u64)> = b_s.iter().map(|&s| (s, 0x400)).collect();
    let q_s = [a_s[30] + 0x200];
    let q_e = [a_s[30] + 0x300];
    let q_aos = [(q_s[0], 0x100)];

    bench_alt(
        "ranges_intersect (32 vs 1)",
        200_000, 9,
        || u64::from(live_intersect_aos(&a_aos, &q_aos)),
        || u64::from(matched_intersect_soa(&a_s, &a_e, &q_s, &q_e)),
        || u64::from(rf::ranges_intersect(&a_s, &a_e, &q_s, &q_e)),
    );
    bench_alt(
        "ranges_intersect (32 vs 32)",
        200_000, 9,
        || u64::from(live_intersect_aos(&a_aos, &b_aos)),
        || u64::from(matched_intersect_soa(&a_s, &a_e, &b_s, &b_e)),
        || u64::from(rf::ranges_intersect(&a_s, &a_e, &b_s, &b_e)),
    );

    // 2. Ranges merge (32 + 32 disjoint).
    let mut live_out = Vec::with_capacity(64);
    let mut ms = vec![0u64; 64];
    let mut me = vec![0u64; 64];
    let mut bs = vec![0u64; 64];
    let mut be = vec![0u64; 64];
    bench_alt(
        "ranges_merge (32 + 32)",
        50_000, 9,
        || live_merge_aos(&a_aos, &b_aos, &mut live_out) as u64,
        || matched_merge_soa(&a_s, &a_e, &b_s, &b_e, &mut ms, &mut me) as u64,
        || rf::ranges_merge(&a_s, &a_e, &b_s, &b_e, &mut bs, &mut be).unwrap_or(0) as u64,
    );

    // 3. reduce_globals (16 entries).
    let g_ss = [PS_COMPUTE, PS_FRAGMENT, PS_ALL_GFX, PS_COMPUTE, PS_COLOR_OUT, PS_ALL_CMD, PS_COMPUTE, PS_FRAGMENT, PS_COMPUTE, PS_COLOR_OUT, PS_ALL_GFX, PS_COMPUTE, PS_FRAGMENT, PS_COMPUTE, PS_COLOR_OUT, PS_COMPUTE];
    let g_ds = [PS_COMPUTE, PS_COLOR_OUT, PS_ALL_GFX, PS_FRAGMENT, PS_COLOR_OUT, PS_COMPUTE, PS_COMPUTE, PS_FRAGMENT, PS_COLOR_OUT, PS_FRAGMENT, PS_ALL_GFX, PS_COMPUTE, PS_FRAGMENT, PS_COMPUTE, PS_COLOR_OUT, PS_ALL_GFX];
    let g_sa = [AC_SW, AC_CW, AC_SW, AC_SR, AC_CW, AC_MW, AC_SW, AC_SR, AC_SW, AC_CW, AC_SW, AC_SR, AC_SW, AC_SR, AC_CW, AC_SW];
    let g_da = [AC_SR, AC_SR, AC_SW, AC_SR, AC_CW, AC_SR | AC_SW, AC_SR, AC_SR, AC_SW, AC_SR, AC_SW, AC_SR, AC_SW, AC_SR, AC_CW, AC_SR];
    let g_pl = [1u8; 16];
    bench_alt(
        "reduce_globals (16)",
        100_000, 9,
        || matched_reduce_globals(&g_ss, &g_ds, &g_sa, &g_da, &g_pl),
        || matched_reduce_globals(&g_ss, &g_ds, &g_sa, &g_da, &g_pl),
        || rf::reduce_globals(&g_ss, &g_ds, &g_sa, &g_da, &g_pl, 16),
    );

    // 4. trace_pending_find (128 samples, miss/late hit).
    let tp_ats: Vec<u64> = (0..128u64).map(|i| 0x7000_0000 + i * 32).collect();
    let tp_roots: Vec<u8> = vec![0u8; 128];
    bench_alt(
        "trace_pending_find (128, hit@120)",
        200_000, 9,
        || matched_trace_find(&tp_ats, &tp_roots, 128, tp_ats[120], 0).unwrap_or(999) as u64,
        || matched_trace_find(&tp_ats, &tp_roots, 128, tp_ats[120], 0).unwrap_or(999) as u64,
        || rf::trace_pending_find(&tp_ats, &tp_roots, 128, tp_ats[120], 0).unwrap_or(999) as u64,
    );

    // 5. view_tag_mask (16 slots).
    const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
    let w0: [u32; 16] = [VIEW_TAG, 1, VIEW_TAG, VIEW_TAG, 2, 3, VIEW_TAG, 0, VIEW_TAG, 4, 5, VIEW_TAG, 6, VIEW_TAG, VIEW_TAG, 7];
    bench_alt(
        "view_tag_mask (16 slots)",
        500_000, 9,
        || matched_view_tag_mask(&w0, 16, VIEW_TAG),
        || matched_view_tag_mask(&w0, 16, VIEW_TAG),
        || rf::view_tag_mask(&w0, 16, VIEW_TAG),
    );
}
