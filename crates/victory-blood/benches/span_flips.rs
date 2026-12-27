//! Head-to-head benchmark: Blood `span_flips` (streaming merge + gallop / AVX2 `u64x4` copy)
//! vs live Rust `victory-devmem/src/vram_tiles_light.rs::apply_flips_tracked`
//! vs matched safe Rust streaming merge (gallop & linear).
//!
//! Run: `CARGO_BUILD_JOBS=2 scripts/shell cargo bench -j 2 -p victory-blood --bench span_flips`

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;
use victory_blood::span_flips;

const GRANULE: u64 = 64 << 10;
const FEW_FLIPS: usize = 32;

// --- Exact replica of live Rust `vram_tiles_light.rs` ---

#[inline(never)]
fn live_apply_few_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    let mut out = spans.to_vec();
    let mut changed = false;
    for &(va, on) in flips {
        let i = out.partition_point(|s| s.1 <= va);
        let inside = out.get(i).is_some_and(|s| s.0 <= va);
        if on && !inside {
            changed = true;
            let joins_prev = i > 0 && out[i - 1].1 == va;
            let joins_next = out.get(i).is_some_and(|s| s.0 == va + GRANULE);
            match (joins_prev, joins_next) {
                (true, true) => {
                    out[i - 1].1 = out[i].1;
                    out.remove(i);
                }
                (true, false) => out[i - 1].1 = va + GRANULE,
                (false, true) => out[i].0 = va,
                (false, false) => out.insert(i, (va, va + GRANULE)),
            }
        } else if !on && inside {
            changed = true;
            let (lo, hi) = out[i];
            match (lo == va, hi == va + GRANULE) {
                (true, true) => {
                    out.remove(i);
                }
                (true, false) => out[i].0 = va + GRANULE,
                (false, true) => out[i].1 = va,
                (false, false) => {
                    out[i].1 = va;
                    out.insert(i + 1, (va + GRANULE, hi));
                }
            }
        }
    }
    (out, changed)
}

#[inline(never)]
fn live_apply_flips(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> Vec<(u64, u64)> {
    if flips.is_empty() {
        return spans.to_vec();
    }
    if flips.len() <= FEW_FLIPS {
        return live_apply_few_tracked(spans, flips).0;
    }
    let cleared: Vec<u64> = flips.iter().filter(|&&(_, on)| !on).map(|&(va, _)| va).collect();
    let mut kept: Vec<(u64, u64)> = Vec::with_capacity(spans.len() + cleared.len());
    let mut at = 0;
    for &(lo, hi) in spans {
        at += cleared[at..].partition_point(|&va| va < lo);
        let mut start = lo;
        while let Some(&va) = cleared.get(at).filter(|&&va| va < hi) {
            if va > start {
                kept.push((start, va));
            }
            start = va + GRANULE;
            at += 1;
        }
        if start < hi {
            kept.push((start, hi));
        }
    }
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(kept.len() + flips.len() - cleared.len());
    let mut sets = flips
        .iter()
        .filter(|&&(_, on)| on)
        .map(|&(va, _)| (va, va + GRANULE))
        .peekable();
    let mut kept = kept.into_iter().peekable();
    loop {
        let next = match (kept.peek(), sets.peek()) {
            (Some(&k), Some(&s)) => {
                if k.0 <= s.0 {
                    kept.next()
                } else {
                    sets.next()
                }
            }
            (Some(_), None) => kept.next(),
            (None, Some(_)) => sets.next(),
            (None, None) => break,
        };
        let (lo, hi) = next.expect("peeked");
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

#[inline(never)]
fn live_apply_flips_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    if flips.is_empty() {
        return (spans.to_vec(), false);
    }
    if flips.len() <= FEW_FLIPS {
        return live_apply_few_tracked(spans, flips);
    }
    let out = live_apply_flips(spans, flips);
    let changed = out.as_slice() != spans;
    (out, changed)
}

// --- Matched safe Rust single-pass streaming merge ---

#[inline(always)]
fn rust_gallop_hi_ge(spans: &[(u64, u64)], lo: usize, va: u64) -> usize {
    let ns = spans.len();
    let mut step = 4usize;
    let mut cur = lo;
    while cur < ns && spans[cur].1 < va {
        cur = cur.saturating_add(step);
        step <<= 1;
    }
    let hi = cur.min(ns);
    lo + spans[lo..hi].partition_point(|s| s.1 < va)
}

#[inline(never)]
fn rust_merge_gallop(
    spans: &[(u64, u64)],
    fva: &[u64],
    fon: &[u8],
    out: &mut [(u64, u64)],
) -> (usize, bool) {
    let ns = spans.len();
    let nf = fva.len();
    let mut si = 0usize;
    let mut fi = 0usize;
    let mut oi = 0usize;
    let mut cur: Option<(u64, u64)> = None;
    let mut changed = false;

    loop {
        if let Some((mut cur_lo, mut cur_hi)) = cur {
            if si < ns && spans[si].0 <= cur_hi {
                cur_hi = cur_hi.max(spans[si].1);
                si += 1;
                cur = Some((cur_lo, cur_hi));
                continue;
            }
            if fi >= nf {
                out[oi] = (cur_lo, cur_hi);
                oi += 1;
                cur = None;
                continue;
            }
            let va = fva[fi];
            if va > cur_hi {
                out[oi] = (cur_lo, cur_hi);
                oi += 1;
                cur = None;
            } else if va == cur_hi {
                if fon[fi] != 0 {
                    changed = true;
                    cur = Some((cur_lo, cur_hi.max(va.saturating_add(GRANULE))));
                    fi += 1;
                } else {
                    out[oi] = (cur_lo, cur_hi);
                    oi += 1;
                    cur = None;
                }
            } else {
                let on = fon[fi];
                fi += 1;
                let va_end = va.saturating_add(GRANULE);
                if on != 0 {
                    if va_end > cur_hi {
                        changed = true;
                        cur_hi = va_end;
                    }
                    cur = Some((cur_lo, cur_hi));
                } else {
                    changed = true;
                    if va > cur_lo {
                        out[oi] = (cur_lo, va);
                        oi += 1;
                    }
                    if va_end < cur_hi {
                        cur_lo = va_end;
                        cur = Some((cur_lo, cur_hi));
                    } else {
                        cur = None;
                    }
                }
            }
        } else {
            if si >= ns {
                let mut tail: Option<(u64, u64)> = None;
                while fi < nf {
                    let va = fva[fi];
                    let on = fon[fi];
                    fi += 1;
                    if on != 0 {
                        changed = true;
                        let va_end = va.saturating_add(GRANULE);
                        match tail {
                            None => tail = Some((va, va_end)),
                            Some((lo, hi)) if va <= hi => tail = Some((lo, hi.max(va_end))),
                            Some(t) => {
                                out[oi] = t;
                                oi += 1;
                                tail = Some((va, va_end));
                            }
                        }
                    }
                }
                if let Some(t) = tail {
                    out[oi] = t;
                    oi += 1;
                }
                return (oi, changed);
            }
            if fi >= nf {
                let rem = ns - si;
                out[oi..oi + rem].copy_from_slice(&spans[si..ns]);
                oi += rem;
                return (oi, changed);
            }
            let (s_lo, s_hi) = spans[si];
            let va = fva[fi];
            if s_hi < va {
                if si + 1 < ns && spans[si + 1].1 < va {
                    let end_si = rust_gallop_hi_ge(spans, si + 2, va);
                    let run = end_si - si;
                    out[oi..oi + run].copy_from_slice(&spans[si..end_si]);
                    si = end_si;
                    oi += run;
                } else {
                    out[oi] = (s_lo, s_hi);
                    si += 1;
                    oi += 1;
                }
            } else if va < s_lo {
                let on = fon[fi];
                fi += 1;
                if on != 0 {
                    changed = true;
                    cur = Some((va, va.saturating_add(GRANULE)));
                }
            } else if va == s_hi {
                if fon[fi] != 0 {
                    changed = true;
                    cur = Some((s_lo, va.saturating_add(GRANULE)));
                    si += 1;
                    fi += 1;
                } else {
                    out[oi] = (s_lo, s_hi);
                    si += 1;
                    oi += 1;
                }
            } else {
                cur = Some((s_lo, s_hi));
                si += 1;
            }
        }
    }
}

#[inline(never)]
fn rust_merge_gallop_push_vec(spans: &[(u64, u64)], fva: &[u64], fon: &[u8]) -> (Vec<(u64, u64)>, bool) {
    let ns = spans.len();
    let nf = fva.len();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ns + nf);
    let mut si = 0usize;
    let mut fi = 0usize;
    let mut cur: Option<(u64, u64)> = None;
    let mut changed = false;

    loop {
        if let Some((mut cur_lo, mut cur_hi)) = cur {
            if si < ns && spans[si].0 <= cur_hi {
                cur_hi = cur_hi.max(spans[si].1);
                si += 1;
                cur = Some((cur_lo, cur_hi));
                continue;
            }
            if fi >= nf {
                out.push((cur_lo, cur_hi));
                cur = None;
                continue;
            }
            let va = fva[fi];
            if va > cur_hi {
                out.push((cur_lo, cur_hi));
                cur = None;
            } else if va == cur_hi {
                if fon[fi] != 0 {
                    changed = true;
                    cur = Some((cur_lo, cur_hi.max(va.saturating_add(GRANULE))));
                    fi += 1;
                } else {
                    out.push((cur_lo, cur_hi));
                    cur = None;
                }
            } else {
                let on = fon[fi];
                fi += 1;
                let va_end = va.saturating_add(GRANULE);
                if on != 0 {
                    if va_end > cur_hi {
                        changed = true;
                        cur_hi = va_end;
                    }
                    cur = Some((cur_lo, cur_hi));
                } else {
                    changed = true;
                    if va > cur_lo {
                        out.push((cur_lo, va));
                    }
                    if va_end < cur_hi {
                        cur_lo = va_end;
                        cur = Some((cur_lo, cur_hi));
                    } else {
                        cur = None;
                    }
                }
            }
        } else {
            if si >= ns {
                let mut tail: Option<(u64, u64)> = None;
                while fi < nf {
                    let va = fva[fi];
                    let on = fon[fi];
                    fi += 1;
                    if on != 0 {
                        changed = true;
                        let va_end = va.saturating_add(GRANULE);
                        match tail {
                            None => tail = Some((va, va_end)),
                            Some((lo, hi)) if va <= hi => tail = Some((lo, hi.max(va_end))),
                            Some(t) => {
                                out.push(t);
                                tail = Some((va, va_end));
                            }
                        }
                    }
                }
                if let Some(t) = tail {
                    out.push(t);
                }
                return (out, changed);
            }
            if fi >= nf {
                out.extend_from_slice(&spans[si..ns]);
                return (out, changed);
            }
            let (s_lo, s_hi) = spans[si];
            let va = fva[fi];
            if s_hi < va {
                if si + 1 < ns && spans[si + 1].1 < va {
                    let end_si = rust_gallop_hi_ge(spans, si + 2, va);
                    out.extend_from_slice(&spans[si..end_si]);
                    si = end_si;
                } else {
                    out.push((s_lo, s_hi));
                    si += 1;
                }
            } else if va < s_lo {
                let on = fon[fi];
                fi += 1;
                if on != 0 {
                    changed = true;
                    cur = Some((va, va.saturating_add(GRANULE)));
                }
            } else if va == s_hi {
                if fon[fi] != 0 {
                    changed = true;
                    cur = Some((s_lo, va.saturating_add(GRANULE)));
                    si += 1;
                    fi += 1;
                } else {
                    out.push((s_lo, s_hi));
                    si += 1;
                }
            } else {
                cur = Some((s_lo, s_hi));
                si += 1;
            }
        }
    }
}

#[inline(never)]
fn rust_merge_gallop_alloc(spans: &[(u64, u64)], fva: &[u64], fon: &[u8]) -> (Vec<(u64, u64)>, bool) {
    rust_merge_gallop_push_vec(spans, fva, fon)
}

#[inline(never)]
fn blood_gallop_alloc(spans: &[(u64, u64)], fva: &[u64], fon: &[u8]) -> (Vec<(u64, u64)>, bool) {
    span_flips::apply_tracked_vec(spans, fva, fon, GRANULE).unwrap()
}

#[inline(never)]
fn rust_probe_changed(spans: &[(u64, u64)], fva: &[u64], fon: &[u8]) -> bool {
    let mut lo = 0usize;
    let ns = spans.len();
    for (&va, &on) in fva.iter().zip(fon.iter()) {
        let mut a = lo;
        let mut rem = ns - lo;
        while rem > 0 {
            let half = rem >> 1;
            let mid = a + half;
            let le = spans[mid].1 <= va;
            a = if le { mid + 1 } else { a };
            rem = if le { rem - half - 1 } else { half };
        }
        let inside = spans.get(a).is_some_and(|s| s.0 <= va);
        if inside != (on != 0) {
            return true;
        }
        lo = a;
    }
    false
}

#[inline(never)]
fn rust_probe_or_vec(spans: &[(u64, u64)], fva: &[u64], fon: &[u8]) -> (Option<Vec<(u64, u64)>>, bool) {
    if !rust_probe_changed(spans, fva, fon) {
        return (None, false);
    }
    let (v, chg) = rust_merge_gallop_push_vec(spans, fva, fon);
    (Some(v), chg)
}

#[inline(never)]
fn blood_probe_or_vec(spans: &[(u64, u64)], flat: &[u64], fva: &[u64], fon: &[u8]) -> (Option<Vec<(u64, u64)>>, bool) {
    if !span_flips::probe_changed(flat, fva, fon).unwrap() {
        return (None, false);
    }
    let (v, chg) = span_flips::apply_tracked_vec(spans, fva, fon, GRANULE).unwrap();
    (Some(v), chg)
}

// --- Workload generator matching w215 fragmented view/alias spans ---

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn make_workload(
    ns: usize,
    nf: usize,
    noop: bool,
    seed: u64,
) -> (Vec<(u64, u64)>, Vec<u64>, Vec<(u64, bool)>, Vec<u64>, Vec<u8>) {
    let mut rng = Rng(seed);
    let mut spans = Vec::with_capacity(ns);
    let mut flat = Vec::with_capacity(ns * 2);
    let mut va = 0x10_0000_0000u64;
    for _ in 0..ns {
        let pages = 1 + (rng.next() % 6); // 1..6 page views (w215 average ~4)
        let gap = 1 + (rng.next() % 5);
        let lo = va;
        let hi = va + pages * GRANULE;
        spans.push((lo, hi));
        flat.push(lo);
        flat.push(hi);
        va = hi + gap * GRANULE;
    }

    let mut map: BTreeMap<u64, bool> = BTreeMap::new();
    let mut guard = 0usize;
    while map.len() < nf && guard < nf * 40 + 1000 {
        guard += 1;
        let s = spans[(rng.next() as usize) % ns];
        if noop {
            let pick = rng.next() % 2;
            if pick == 0 {
                // Already inside span -> set true (no-op)
                let pages = (s.1 - s.0) / GRANULE;
                let p = s.0 + (rng.next() % pages) * GRANULE;
                map.insert(p, true);
            } else {
                // In gap strictly past s.1 -> set false (no-op)
                map.insert(s.1, false);
            }
        } else {
            let pick = rng.next() % 4;
            match pick {
                0 => {
                    // Clear page inside span (trim/split/remove)
                    let pages = (s.1 - s.0) / GRANULE;
                    let p = s.0 + (rng.next() % pages) * GRANULE;
                    map.insert(p, false);
                }
                1 => {
                    // Extend/bridge at right edge of span
                    map.insert(s.1, true);
                }
                2 => {
                    // Isolated set or prepend in gap before span
                    map.insert(s.0 - GRANULE, true);
                }
                _ => {
                    // No-op (already inside)
                    let pages = (s.1 - s.0) / GRANULE;
                    let p = s.0 + (rng.next() % pages) * GRANULE;
                    map.insert(p, true);
                }
            }
        }
    }
    let flips: Vec<(u64, bool)> = map.into_iter().collect();
    let fva: Vec<u64> = flips.iter().map(|&(v, _)| v).collect();
    let fon: Vec<u8> = flips.iter().map(|&(_, b)| u8::from(b)).collect();
    (spans, flat, flips, fva, fon)
}

fn pct(mut v: Vec<f64>, p: usize) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(v.len() - 1) * p / 100]
}

fn bench_ns(iters: usize, mut f: impl FnMut() -> usize) -> f64 {
    let mut acc = 0usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        acc = acc.wrapping_add(black_box(f()));
    }
    black_box(acc);
    t0.elapsed().as_nanos() as f64 / iters as f64
}

fn run_suite(title: &str, noop: bool) {
    const ROUNDS: usize = 11;
    let span_sizes = [16usize, 128, 1024, 4096];
    let flip_sizes = [1usize, 8, 64, 512];

    println!("=== {title} (p10 / median ns/call, {ROUNDS} rounds) ===");
    println!(
        "{:>5} {:>5} | {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} | {:>6} {:>6} {:>6} {:>6}",
        "spans", "flips", "liveRs", "rsGalBuf", "blGalBuf", "rsGalVec", "blGalVec", "rsPrbVec", "blPrbVec", "B/live", "B/rBuf", "B/rVec", "B/rPrb"
    );
    for &ns in &span_sizes {
        for &nf in &flip_sizes {
            if nf > ns * 4 {
                continue;
            }
            let seed = 0x517c_c1b7_2722_0a95u64 ^ (ns as u64).wrapping_mul(131) ^ (nf as u64);
            let (spans, flat, flips, fva, fon) = make_workload(ns, nf, noop, seed);
            let cap = ns + fva.len();
            let mut out_rs = vec![(0u64, 0u64); cap];
            let mut out_bg = vec![0u64; cap * 2];

            // Correctness check before timing.
            let (want, want_chg) = live_apply_flips_tracked(&spans, &flips);
            let (rc, rchg) = rust_merge_gallop(&spans, &fva, &fon, &mut out_rs);
            assert_eq!(&out_rs[..rc], want.as_slice());
            assert_eq!(rchg, want_chg);
            let (rv, rvchg) = rust_merge_gallop_alloc(&spans, &fva, &fon);
            assert_eq!(rv, want);
            assert_eq!(rvchg, want_chg);
            let (bgc, bgchg) = span_flips::apply_tracked_gallop(&flat, &fva, &fon, GRANULE, &mut out_bg).unwrap();
            assert_eq!(bgc, want.len());
            assert_eq!(bgchg, want_chg);
            let (bv, bvchg) = blood_gallop_alloc(&spans, &fva, &fon);
            assert_eq!(bv, want);
            assert_eq!(bvchg, want_chg);
            let (rp, rpchg) = rust_probe_or_vec(&spans, &fva, &fon);
            assert_eq!(rpchg, want_chg);
            assert_eq!(rp.as_deref(), want_chg.then_some(want.as_slice()));
            let (bp, bpchg) = blood_probe_or_vec(&spans, &flat, &fva, &fon);
            assert_eq!(bpchg, want_chg);
            assert_eq!(bp.as_deref(), want_chg.then_some(want.as_slice()));

            let iters = (4_000_000 / (ns + nf * 6).max(32)).clamp(600, 40_000);
            let mut t: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
            for r in 0..ROUNDS {
                for step in 0..7 {
                    let arm = (r + step) % 7;
                    let ns_call = match arm {
                        0 => bench_ns(iters.min(if nf >= 64 && ns >= 1024 { 40 } else { iters }), || {
                            let (v, c) = live_apply_flips_tracked(black_box(&spans), black_box(&flips));
                            v.len() ^ usize::from(c)
                        }),
                        1 => bench_ns(iters, || {
                            let (n, c) = rust_merge_gallop(black_box(&spans), black_box(&fva), black_box(&fon), black_box(&mut out_rs));
                            n ^ usize::from(c)
                        }),
                        2 => bench_ns(iters, || {
                            let (n, c) = span_flips::apply_tracked_gallop(black_box(&flat), black_box(&fva), black_box(&fon), GRANULE, black_box(&mut out_bg)).unwrap();
                            n ^ usize::from(c)
                        }),
                        3 => bench_ns(iters, || {
                            let (v, c) = rust_merge_gallop_alloc(black_box(&spans), black_box(&fva), black_box(&fon));
                            v.len() ^ usize::from(c)
                        }),
                        4 => bench_ns(iters, || {
                            let (v, c) = blood_gallop_alloc(black_box(&spans), black_box(&fva), black_box(&fon));
                            v.len() ^ usize::from(c)
                        }),
                        5 => bench_ns(iters, || {
                            let (v, c) = rust_probe_or_vec(black_box(&spans), black_box(&fva), black_box(&fon));
                            v.map_or(0, |v| v.len()) ^ usize::from(c)
                        }),
                        _ => bench_ns(iters, || {
                            let (v, c) = blood_probe_or_vec(black_box(&spans), black_box(&flat), black_box(&fva), black_box(&fon));
                            v.map_or(0, |v| v.len()) ^ usize::from(c)
                        }),
                    };
                    t[arm].push(ns_call);
                }
            }
            let p10: [f64; 7] = std::array::from_fn(|i| pct(t[i].clone(), 10));
            let [live, rbuf, bgbuf, rvec, bvec, rprb, bprb] = p10;
            println!(
                "{ns:>5} {:>5} | {live:>9.1} {rbuf:>8.1} {bgbuf:>8.1} {rvec:>8.1} {bvec:>8.1} {rprb:>8.1} {bprb:>8.1} | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x",
                fva.len(),
                live / bvec.min(bprb),
                rbuf / bgbuf,
                rvec / bvec,
                rprb / bprb,
            );
        }
    }
    println!();
}

fn main() {
    run_suite("MIXED REAL+NOOP FLIPS (w215 shape)", false);
    run_suite("ALL NO-OP FLIPS (w215 shape)", true);
}
