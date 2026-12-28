//! Benchmarks for `blood/kernels/devmem_ops.blood`:
//! live Rust vs matched-algorithm safe Rust vs Blood, alternating rounds on one pinned P-core.
//! Also counts heap allocations per call using a lightweight counting allocator.
#![feature(portable_simd)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::simd::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use victory_blood::devmem_ops;

struct CountingAlloc;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(new_size as u64, Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    let a0 = ALLOCS.load(Relaxed);
    let b0 = BYTES.load(Relaxed);
    let r = f();
    (r, ALLOCS.load(Relaxed) - a0, BYTES.load(Relaxed) - b0)
}

const ROUNDS: usize = 61;
const G: u64 = 64 << 10;

fn race<const N: usize>(reps: usize, mut run: impl FnMut(usize)) -> [f64; N] {
    let mut t: [Vec<f64>; N] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
    for r in 0..ROUNDS {
        for k in 0..N {
            let side = (k + r) % N;
            let begun = Instant::now();
            for _ in 0..reps {
                run(side);
            }
            t[side].push(begun.elapsed().as_nanos() as f64 / reps as f64);
        }
    }
    t.map(|mut v| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    })
}

// --- 1. seam_delta_ranges ---
fn live_seam_delta_ranges(shadow: &[u8], mem: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    let n = shadow.len().min(mem.len());
    while i < n {
        if i + 8 <= n && shadow[i..i + 8] == mem[i..i + 8] {
            i += 8;
            continue;
        }
        if shadow[i] == mem[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && shadow[i] != mem[i] {
            i += 1;
        }
        out.push((start, i));
    }
    out
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_seam_delta_ranges(shadow: &[u8], mem: &[u8], out_s: &mut [u64], out_e: &mut [u64]) -> Option<usize> {
    let n = shadow.len();
    if mem.len() != n {
        return None;
    }
    let cap = out_s.len().min(out_e.len());
    let zero = Simd::<u8, 32>::splat(0);
    let (mut k, mut in_run, mut run_start, mut i) = (0usize, false, 0u64, 0usize);
    while i + 128 <= n {
        let x0 = Simd::<u8, 32>::from_slice(&shadow[i..i + 32]) ^ Simd::from_slice(&mem[i..i + 32]);
        let x1 = Simd::<u8, 32>::from_slice(&shadow[i + 32..i + 64]) ^ Simd::from_slice(&mem[i + 32..i + 64]);
        let x2 = Simd::<u8, 32>::from_slice(&shadow[i + 64..i + 96]) ^ Simd::from_slice(&mem[i + 64..i + 96]);
        let x3 = Simd::<u8, 32>::from_slice(&shadow[i + 96..i + 128]) ^ Simd::from_slice(&mem[i + 96..i + 128]);
        let any = (x0 | x1) | (x2 | x3);
        if any.simd_ne(zero).any() {
            for (ci, x) in [x0, x1, x2, x3].into_iter().enumerate() {
                let base = (i + ci * 32) as u64;
                let m32 = x.simd_ne(zero).to_bitmask() as u32;
                if m32 == 0 {
                    if in_run {
                        if k >= cap { return None; }
                        out_s[k] = run_start; out_e[k] = base; k += 1; in_run = false;
                    }
                } else if m32 == u32::MAX {
                    if !in_run { run_start = base; in_run = true; }
                } else {
                    let mut m64 = u64::from(m32);
                    if in_run {
                        if (m64 & 1) == 0 {
                            if k >= cap { return None; }
                            out_s[k] = run_start; out_e[k] = base; k += 1; in_run = false;
                        } else {
                            let rlen = (!m64).trailing_zeros();
                            if rlen >= 32 { continue; }
                            if k >= cap { return None; }
                            out_s[k] = run_start; out_e[k] = base + u64::from(rlen); k += 1; in_run = false;
                            m64 &= u64::MAX << rlen;
                        }
                    }
                    while m64 != 0 {
                        let tz = m64.trailing_zeros();
                        let s = base + u64::from(tz);
                        let rlen = ((!m64) >> tz).trailing_zeros();
                        let e_bit = tz + rlen;
                        if e_bit >= 32 { run_start = s; in_run = true; break; }
                        if k >= cap { return None; }
                        out_s[k] = s; out_e[k] = base + u64::from(e_bit); k += 1;
                        m64 &= u64::MAX << e_bit;
                    }
                }
            }
        } else if in_run {
            if k >= cap { return None; }
            out_s[k] = run_start; out_e[k] = i as u64; k += 1; in_run = false;
        }
        i += 128;
    }
    while i < n {
        if shadow[i] != mem[i] {
            if !in_run { run_start = i as u64; in_run = true; }
        } else if in_run {
            if k >= cap { return None; }
            out_s[k] = run_start; out_e[k] = i as u64; k += 1; in_run = false;
        }
        i += 1;
    }
    if in_run {
        if k >= cap { return None; }
        out_s[k] = run_start; out_e[k] = n as u64; k += 1;
    }
    Some(k)
}

// --- 2. zero_blocks ---
fn live_zero_blocks(vram: &[u8], block: usize, out: &mut [u8]) -> usize {
    let mut k = 0;
    for chunk in vram.chunks(block.max(1)) {
        out[k] = u8::from(chunk.iter().all(|&b| b == 0));
        k += 1;
    }
    k
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_zero_blocks(vram: &[u8], block: usize, out: &mut [u8]) -> usize {
    let zero = Simd::<u8, 32>::splat(0);
    let mut k = 0;
    for chunk in vram.chunks(block.max(1)) {
        let mut is_z = 1u8;
        let mut i = 0;
        let n = chunk.len();
        while i + 128 <= n {
            let v0 = Simd::<u8, 32>::from_slice(&chunk[i..i + 32]);
            let v1 = Simd::<u8, 32>::from_slice(&chunk[i + 32..i + 64]);
            let v2 = Simd::<u8, 32>::from_slice(&chunk[i + 64..i + 96]);
            let v3 = Simd::<u8, 32>::from_slice(&chunk[i + 96..i + 128]);
            if ((v0 | v1) | (v2 | v3)).simd_ne(zero).any() {
                is_z = 0;
                break;
            }
            i += 128;
        }
        if is_z != 0 {
            while i < n {
                if chunk[i] != 0 { is_z = 0; break; }
                i += 1;
            }
        }
        out[k] = is_z;
        k += 1;
    }
    k
}

// --- 3. spans_union ---
fn live_spans_union(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = if j >= b.len() || (i < a.len() && a[i].0 <= b[j].0) { i += 1; a[i - 1] } else { j += 1; b[j - 1] };
        match out.last_mut() {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => out.push(next),
        }
    }
    out
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rust_spans_union(a: &[(u64, u64)], b: &[(u64, u64)], out: &mut [(u64, u64)]) -> usize {
    let (mut ia, mut ib, mut k) = (0usize, 0usize, 0usize);
    if a.is_empty() { out[..b.len()].copy_from_slice(b); return b.len(); }
    if b.is_empty() { out[..a.len()].copy_from_slice(a); return a.len(); }
    let (mut cur_lo, mut cur_hi) = if a[0].0 <= b[0].0 { ia = 1; a[0] } else { ib = 1; b[0] };
    while ia < a.len() && ib < b.len() {
        let (nl, nh) = if a[ia].0 <= b[ib].0 { let v = a[ia]; ia += 1; v } else { let v = b[ib]; ib += 1; v };
        if nl <= cur_hi { cur_hi = cur_hi.max(nh); } else { out[k] = (cur_lo, cur_hi); k += 1; cur_lo = nl; cur_hi = nh; }
    }
    while ia < a.len() && a[ia].0 <= cur_hi { cur_hi = cur_hi.max(a[ia].1); ia += 1; }
    out[k] = (cur_lo, cur_hi); k += 1;
    if ia < a.len() { let rem = a.len() - ia; out[k..k + rem].copy_from_slice(&a[ia..]); return k + rem; }
    let (mut cl, mut ch) = (u64::MAX, 0);
    if ib < b.len() && b[ib].0 <= cur_hi {
        cl = cur_lo; ch = cur_hi; k -= 1;
        while ib < b.len() && b[ib].0 <= ch { ch = ch.max(b[ib].1); ib += 1; }
        out[k] = (cl, ch); k += 1;
    }
    if ib < b.len() { let rem = b.len() - ib; out[k..k + rem].copy_from_slice(&b[ib..]); return k + rem; }
    let _ = (cl, ch);
    k
}

// --- 4. upload_segments ---
fn live_upload_segments(data: &[(u64, u64)], start: u64, len: u64) -> Vec<(u64, u64)> {
    let end = start + len;
    let mut v: Vec<(u64, u64)> = data.iter().filter_map(|&(s, l)| {
        let (a, b) = (s.max(start), (s + l).min(end));
        (a < b).then(|| (a - start, b - a))
    }).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, l) in v {
        match out.last_mut() {
            Some((ps, pl)) if *ps + *pl >= s => *pl = (*pl).max(s + l - *ps),
            _ => out.push((s, l)),
        }
    }
    out
}

fn rust_upload_segments(data: &[(u64, u64)], start: u64, len: u64, out: &mut [(u64, u64)]) -> Option<usize> {
    let end = start.saturating_add(len);
    let (mut k, mut has, mut cs, mut cl) = (0usize, false, 0u64, 0u64);
    for &(s, l) in data {
        let a = s.max(start);
        let b = s.saturating_add(l).min(end);
        if a < b {
            let (rs, rl) = (a - start, b - a);
            if !has { cs = rs; cl = rl; has = true; }
            else if rs < cs { return None; }
            else if rs <= cs.saturating_add(cl) {
                cl = cs.saturating_add(cl).max(rs.saturating_add(rl)) - cs;
            } else {
                out[k] = (cs, cl); k += 1; cs = rs; cl = rl;
            }
        }
    }
    if has { out[k] = (cs, cl); k += 1; }
    Some(k)
}

// --- 5. gap_in_spans ---
fn live_gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    if hi <= lo || address < lo || address >= hi { return None; }
    let idx = spans.partition_point(|&(_, s_hi)| s_hi <= address);
    let prev_hi = idx.checked_sub(1).map_or(lo, |i| spans[i].1);
    let gap_lo = lo.max(prev_hi);
    let gap_hi = match spans.get(idx) {
        Some(&(s_lo, _)) if s_lo <= address => return None,
        Some(&(s_lo, _)) => hi.min(s_lo),
        None => hi,
    };
    (address >= gap_lo && address < gap_hi).then_some((gap_lo, gap_hi))
}

fn rust_gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    if hi <= lo || address < lo || address >= hi { return None; }
    let (mut a, mut rem) = (0usize, spans.len());
    while rem > 0 {
        let half = rem >> 1;
        let mid = a + half;
        let le = spans[mid].1 <= address;
        a = if le { mid + 1 } else { a };
        rem = if le { rem - half - 1 } else { half };
    }
    let prev_hi = if a > 0 { spans[a - 1].1 } else { lo };
    let gap_lo = lo.max(prev_hi);
    let gap_hi = if a < spans.len() {
        let s_lo = spans[a].0;
        if s_lo <= address { return None; }
        hi.min(s_lo)
    } else { hi };
    (address >= gap_lo && address < gap_hi).then_some((gap_lo, gap_hi))
}

fn main() {
    assert!(devmem_ops::supported());
    println!("devmem_ops bench (median of {ROUNDS} alternating rounds, ns/call | heap allocs/bytes)");
    println!("{:<30} {:>10} {:>10} {:>10} {:>8} {:>8} | {:>12}", "case", "live", "Rust", "Blood", "vs live", "vs Rust", "allocs L/R/B");

    // 1. seam_delta_ranges (64 KiB page)
    let shadow = vec![0xA5u8; 65536];
    let mut out_s = vec![0u64; 32768];
    let mut out_e = vec![0u64; 32768];
    for (name, mut mem) in [
        ("seam 64K clean", shadow.clone()),
        ("seam 64K 4 small deltas", {
            let mut m = shadow.clone();
            for off in [17, 1024, 16385, 65500] { m[off] ^= 1; m[off + 1] ^= 2; }
            m
        }),
        ("seam 64K 256B dirty", {
            let mut m = shadow.clone();
            for b in &mut m[8192..8448] { *b ^= 0x5A; }
            m
        }),
        ("seam 64K 128 sparse", {
            let mut m = shadow.clone();
            for i in 0..128 { m[i * 511] ^= 0xFF; }
            m
        }),
    ] {
        let want = live_seam_delta_ranges(&shadow, &mem);
        let nr = unsafe { rust_seam_delta_ranges(&shadow, &mem, &mut out_s, &mut out_e) }.unwrap();
        let rr: Vec<_> = (0..nr).map(|i| (out_s[i] as usize, out_e[i] as usize)).collect();
        let nb = devmem_ops::seam_delta_ranges(&shadow, &mem, &mut out_s, &mut out_e).unwrap();
        let br: Vec<_> = (0..nb).map(|i| (out_s[i] as usize, out_e[i] as usize)).collect();
        assert_eq!(want, rr); assert_eq!(want, br);
        let (_, al, _) = count_allocs(|| black_box(live_seam_delta_ranges(&shadow, &mem)));
        let (_, ar, _) = count_allocs(|| black_box(unsafe { rust_seam_delta_ranges(&shadow, &mem, &mut out_s, &mut out_e) }));
        let (_, ab, _) = count_allocs(|| black_box(devmem_ops::seam_delta_ranges(&shadow, &mem, &mut out_s, &mut out_e)));
        let r = race::<3>(200, |side| {
            let (s, m) = (black_box(&shadow), black_box(&mem));
            match side {
                0 => { black_box(live_seam_delta_ranges(s, m)); }
                1 => { black_box(unsafe { rust_seam_delta_ranges(s, m, &mut out_s, &mut out_e) }); }
                _ => { black_box(devmem_ops::seam_delta_ranges(s, m, &mut out_s, &mut out_e)); }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x | {:>3}/{:>3}/{:>3}", name, r[0], r[1], r[2], r[0] / r[2], r[1] / r[2], al, ar, ab);
        mem.clear();
    }

    // 2. zero_blocks (16 x 64 KiB = 1 MiB)
    for (name, buf) in [
        ("zero_blocks 1M all-zero", vec![0u8; 16 * 65536]),
        ("zero_blocks 1M half-dirty", {
            let mut v = vec![0u8; 16 * 65536];
            for b in (0..16).step_by(2) { v[b * 65536 + 30000] = 1; }
            v
        }),
        ("zero_blocks 1M all-dirty", {
            let mut v = vec![0u8; 16 * 65536];
            for b in 0..16 { v[b * 65536 + 10] = 1; }
            v
        }),
    ] {
        let mut fl = [0u8; 16];
        let mut fr = [0u8; 16];
        let mut fb = [0u8; 16];
        live_zero_blocks(&buf, 65536, &mut fl);
        unsafe { rust_zero_blocks(&buf, 65536, &mut fr) };
        devmem_ops::zero_blocks(&buf, 65536, &mut fb).unwrap();
        assert_eq!(fl, fr); assert_eq!(fl, fb);
        let r = race::<3>(50, |side| {
            let b = black_box(&buf);
            match side {
                0 => { black_box(live_zero_blocks(b, 65536, &mut fl)); }
                1 => { black_box(unsafe { rust_zero_blocks(b, 65536, &mut fr) }); }
                _ => { black_box(devmem_ops::zero_blocks(b, 65536, &mut fb)); }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x |   0/  0/  0", name, r[0], r[1], r[2], r[0] / r[2], r[1] / r[2]);
    }

    // 3. spans_union
    for (na, nb) in [(64usize, 16usize), (1024, 256), (4096, 1024)] {
        let a: Vec<(u64, u64)> = (0..na as u64).map(|i| (i * 4 * G, (i * 4 + 2) * G)).collect();
        let b: Vec<(u64, u64)> = (0..nb as u64).map(|i| (i * 16 * G + G, i * 16 * G + 5 * G)).collect();
        let mut out = vec![(0u64, 0u64); na + nb];
        let want = live_spans_union(&a, &b);
        let nr = unsafe { rust_spans_union(&a, &b, &mut out) };
        assert_eq!(want, &out[..nr]);
        let nbl = devmem_ops::spans_union(&a, &b, &mut out).unwrap();
        assert_eq!(want, &out[..nbl]);
        let (_, al, _) = count_allocs(|| black_box(live_spans_union(&a, &b)));
        let (_, ar, _) = count_allocs(|| black_box(unsafe { rust_spans_union(&a, &b, &mut out) }));
        let (_, ab, _) = count_allocs(|| black_box(devmem_ops::spans_union(&a, &b, &mut out)));
        let reps = (20_000 / (na + nb)).max(20);
        let r = race::<3>(reps, |side| {
            let (xa, xb) = (black_box(&a), black_box(&b));
            match side {
                0 => { black_box(live_spans_union(xa, xb)); }
                1 => { black_box(unsafe { rust_spans_union(xa, xb, &mut out) }); }
                _ => { black_box(devmem_ops::spans_union(xa, xb, &mut out)); }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x | {:>3}/{:>3}/{:>3}", format!("spans_union {na}+{nb}"), r[0], r[1], r[2], r[0] / r[2], r[1] / r[2], al, ar, ab);
    }

    // 4. upload_segments
    for n in [16usize, 256, 2048] {
        let data: Vec<(u64, u64)> = (0..n as u64).map(|i| (i * 0x2000, 0x1000)).collect();
        let mut out = vec![(0u64, 0u64); n];
        let want = live_upload_segments(&data, 0x4000, (n as u64) * 0x2000);
        let nr = rust_upload_segments(&data, 0x4000, (n as u64) * 0x2000, &mut out).unwrap();
        assert_eq!(want, &out[..nr]);
        let devmem_ops::UploadSegsResult::Ok(nbl) = devmem_ops::upload_segments(&data, 0x4000, (n as u64) * 0x2000, &mut out) else { panic!() };
        assert_eq!(want, &out[..nbl]);
        let (_, al, _) = count_allocs(|| black_box(live_upload_segments(&data, 0x4000, (n as u64) * 0x2000)));
        let (_, ar, _) = count_allocs(|| black_box(rust_upload_segments(&data, 0x4000, (n as u64) * 0x2000, &mut out)));
        let (_, ab, _) = count_allocs(|| black_box(devmem_ops::upload_segments(&data, 0x4000, (n as u64) * 0x2000, &mut out)));
        let reps = (20_000 / n).max(20);
        let r = race::<3>(reps, |side| {
            let d = black_box(&data);
            match side {
                0 => { black_box(live_upload_segments(d, 0x4000, (n as u64) * 0x2000)); }
                1 => { black_box(rust_upload_segments(d, 0x4000, (n as u64) * 0x2000, &mut out)); }
                _ => { black_box(devmem_ops::upload_segments(d, 0x4000, (n as u64) * 0x2000, &mut out)); }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x | {:>3}/{:>3}/{:>3}", format!("upload_segments {n}"), r[0], r[1], r[2], r[0] / r[2], r[1] / r[2], al, ar, ab);
    }

    // 5. gap_in_spans (repeated 256 queries = BTB-friendly; 4096 shuffled = unpredicted)
    for n in [64usize, 1024, 16384] {
        let spans: Vec<(u64, u64)> = (0..n as u64).map(|i| ((i * 2 + 1) * G, (i * 2 + 2) * G)).collect();
        let hi = (n as u64 * 2 + 2) * G;
        let queries: Vec<u64> = (0..256u64).map(|i| ((i * 97) % (n as u64 * 2 + 2)) * G).collect();
        for &q in &queries {
            assert_eq!(live_gap_in_spans(&spans, q, 0, hi), rust_gap_in_spans(&spans, q, 0, hi));
            assert_eq!(live_gap_in_spans(&spans, q, 0, hi), devmem_ops::gap_in_spans(&spans, q, 0, hi));
        }
        let r = race::<3>(200, |side| {
            let sp = black_box(&spans);
            for &q in &queries {
                match side {
                    0 => { black_box(live_gap_in_spans(sp, q, 0, hi)); }
                    1 => { black_box(rust_gap_in_spans(sp, q, 0, hi)); }
                    _ => { black_box(devmem_ops::gap_in_spans(sp, q, 0, hi)); }
                }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x |   0/  0/  0", format!("gap_in_spans {n} x256 rep"), r[0], r[1], r[2], r[0] / r[2], r[1] / r[2]);
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ n as u64;
        let rand_q: Vec<u64> = (0..4096).map(|_| {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            (s % (n as u64 * 2 + 2)) * G
        }).collect();
        let rr = race::<3>(10, |side| {
            let sp = black_box(&spans);
            for &q in &rand_q {
                match side {
                    0 => { black_box(live_gap_in_spans(sp, q, 0, hi)); }
                    1 => { black_box(rust_gap_in_spans(sp, q, 0, hi)); }
                    _ => { black_box(devmem_ops::gap_in_spans(sp, q, 0, hi)); }
                }
            }
        });
        println!("{:<30} {:>10.1} {:>10.1} {:>10.1} {:>7.2}x {:>7.2}x |   0/  0/  0", format!("gap_in_spans {n} x4096 rnd"), rr[0], rr[1], rr[2], rr[0] / rr[2], rr[1] / rr[2]);
    }
}
