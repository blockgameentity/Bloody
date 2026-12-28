//! Benchmark: live Rust vs truly matched-algorithm safe Rust vs Blood
//! (`victory_blood::detile_swizzle`) in both ns/op (p25) and heap allocations
//! across real GTA VI texture sizes (64, 256, 1024, 2048), formats
//! (BC1, BC3, BC5, BC7, RGBA8, R8), swizzles (pattern + Xbox 64KiB/4KiB XOR),
//! and staging/mapped row-pack loops.
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

struct CountingAlloc;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards directly to `System` while counting allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let a0 = ALLOCS.load(Relaxed);
    let r = f();
    (r, ALLOCS.load(Relaxed) - a0)
}

thread_local! {
    static RUST_SCRATCH: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

fn fill_nibble_lut(masks: &[u32], bits: u32, lane: usize, lut: &mut [u32]) {
    for nib in 0..4usize {
        let shift = nib * 4;
        let (m0, m1, m2, m3) = (1u32 << shift, 1u32 << (shift + 1), 1u32 << (shift + 2), 1u32 << (shift + 3));
        let (mut b0, mut b1, mut b2, mut b3) = (0u32, 0u32, 0u32, 0u32);
        for b in 0..bits as usize {
            let m = masks[b * 3 + lane];
            let bit = 1u32 << b;
            if m & m0 != 0 { b0 ^= bit; }
            if m & m1 != 0 { b1 ^= bit; }
            if m & m2 != 0 { b2 ^= bit; }
            if m & m3 != 0 { b3 ^= bit; }
        }
        let o = nib * 16;
        lut[o..o + 16].copy_from_slice(&[
            0, b0, b1, b1 ^ b0, b2, b2 ^ b0, b2 ^ b1, b2 ^ b1 ^ b0,
            b3, b3 ^ b0, b3 ^ b1, b3 ^ b1 ^ b0, b3 ^ b2, b3 ^ b2 ^ b0, b3 ^ b2 ^ b1, b3 ^ b2 ^ b1 ^ b0,
        ]);
    }
}

#[inline(always)]
fn lut_lookup(lut: &[u32], v: u32) -> u64 {
    u64::from(
        lut[(v & 15) as usize]
            ^ lut[16 + ((v >> 4) & 15) as usize]
            ^ lut[32 + ((v >> 8) & 15) as usize]
            ^ lut[48 + ((v >> 12) & 15) as usize],
    )
}

#[inline(always)]
fn matched_row_n<const N: usize>(src: &[u8], out: &mut [u8], cols: &[u32], flip: u64) {
    let sl = src.len();
    if sl < N || out.len() < cols.len() * N {
        return;
    }
    let lim = sl - N;
    let out_chunks = out.as_chunks_mut::<N>().0;
    let mut i = 0usize;
    let n = cols.len();
    if flip == 0 {
        while i + 8 <= n {
            let a0 = cols[i] as usize;
            let a1 = cols[i + 1] as usize;
            let a2 = cols[i + 2] as usize;
            let a3 = cols[i + 3] as usize;
            let a4 = cols[i + 4] as usize;
            let a5 = cols[i + 5] as usize;
            let a6 = cols[i + 6] as usize;
            let a7 = cols[i + 7] as usize;
            if (a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7) > lim {
                break;
            }
            let v0: [u8; N] = src[a0..a0 + N].try_into().unwrap();
            let v1: [u8; N] = src[a1..a1 + N].try_into().unwrap();
            let v2: [u8; N] = src[a2..a2 + N].try_into().unwrap();
            let v3: [u8; N] = src[a3..a3 + N].try_into().unwrap();
            let v4: [u8; N] = src[a4..a4 + N].try_into().unwrap();
            let v5: [u8; N] = src[a5..a5 + N].try_into().unwrap();
            let v6: [u8; N] = src[a6..a6 + N].try_into().unwrap();
            let v7: [u8; N] = src[a7..a7 + N].try_into().unwrap();
            out_chunks[i] = v0;
            out_chunks[i + 1] = v1;
            out_chunks[i + 2] = v2;
            out_chunks[i + 3] = v3;
            out_chunks[i + 4] = v4;
            out_chunks[i + 5] = v5;
            out_chunks[i + 6] = v6;
            out_chunks[i + 7] = v7;
            i += 8;
        }
        while i < n {
            let a = cols[i] as usize;
            if a > lim { break; }
            out_chunks[i].copy_from_slice(&src[a..a + N]);
            i += 1;
        }
        return;
    }
    let f = flip as usize;
    while i + 8 <= n {
        let a0 = cols[i] as usize ^ f;
        let a1 = cols[i + 1] as usize ^ f;
        let a2 = cols[i + 2] as usize ^ f;
        let a3 = cols[i + 3] as usize ^ f;
        let a4 = cols[i + 4] as usize ^ f;
        let a5 = cols[i + 5] as usize ^ f;
        let a6 = cols[i + 6] as usize ^ f;
        let a7 = cols[i + 7] as usize ^ f;
        if (a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7) > lim {
            break;
        }
        let v0: [u8; N] = src[a0..a0 + N].try_into().unwrap();
        let v1: [u8; N] = src[a1..a1 + N].try_into().unwrap();
        let v2: [u8; N] = src[a2..a2 + N].try_into().unwrap();
        let v3: [u8; N] = src[a3..a3 + N].try_into().unwrap();
        let v4: [u8; N] = src[a4..a4 + N].try_into().unwrap();
        let v5: [u8; N] = src[a5..a5 + N].try_into().unwrap();
        let v6: [u8; N] = src[a6..a6 + N].try_into().unwrap();
        let v7: [u8; N] = src[a7..a7 + N].try_into().unwrap();
        out_chunks[i] = v0;
        out_chunks[i + 1] = v1;
        out_chunks[i + 2] = v2;
        out_chunks[i + 3] = v3;
        out_chunks[i + 4] = v4;
        out_chunks[i + 5] = v5;
        out_chunks[i + 6] = v6;
        out_chunks[i + 7] = v7;
        i += 8;
    }
    while i < n {
        let a = cols[i] as usize ^ f;
        if a > lim { break; }
        out_chunks[i].copy_from_slice(&src[a..a + N]);
        i += 1;
    }
}

fn matched_detile(layout: &Layout, tiled: &[u8], mip: u32, slice: u32, dst: &mut [u8], row_pitch: usize, depth_pitch: usize) -> bool {
    let Some((g, masks)) = layout.walk_input(mip, slice) else { return false; };
    let [px, py, pz] = layout.pattern_tables();
    if g.kind == 0 {
        let n = g.element_bytes as usize;
        let rb = g.width as usize * n;
        let st = g.pitch as usize * n;
        for z in 0..g.depth {
            let base = ((g.first + z) / g.slab) as usize * g.slice_size as usize + g.mip_offset as usize;
            let zr = z as usize * depth_pitch;
            for y in 0..g.height {
                let from = base + y as usize * st;
                let row = zr + y as usize * row_pitch;
                dst[row..row + rb].copy_from_slice(&tiled[from..from + rb]);
            }
        }
        return true;
    }
    let bits = g.block_log2;
    let need = 192 + g.width as usize + 1;
    RUST_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < need {
            scratch.resize(need.max(192 + 512), 0);
        }
        let (luts, cols) = scratch.split_at_mut(192);
        let (x_lut, rest) = luts.split_at_mut(64);
        let (y_lut, z_lut) = rest.split_at_mut(64);
        if g.kind == 2 {
            fill_nibble_lut(&masks, bits, 0, x_lut);
            fill_nibble_lut(&masks, bits, 1, y_lut);
            fill_nibble_lut(&masks, bits, 2, z_lut);
        }
        let n = g.element_bytes as u64;
        let mut count = 0usize;
        let mut size = 0u64;
        let mut last = 0u64;
        if g.kind == 2 {
            let run = g.xor_run.max(1);
            let mut x = 0u32;
            while x < g.width {
                let xs = x + g.tail_x;
                let len_el = if xs.is_multiple_of(run) && x + run <= g.width { run } else { 1 };
                let len = u64::from(len_el) * n;
                let at = (u64::from(xs / g.block_w) << bits) | lut_lookup(x_lut, xs);
                if count == 0 { size = len; } else if last != size { return false; }
                cols[count] = at as u32;
                count += 1;
                last = len;
                x += len_el;
            }
        } else {
            let bytes = u64::from(g.width) * n;
            let mut tiled_col = (u64::from(g.tail_x / g.block_w) << bits) + u64::from(px[(g.tail_x % g.block_w) as usize]);
            let mut linear = 0u64;
            for x in 1..g.width {
                let xs = x + g.tail_x;
                let off = (u64::from(xs / g.block_w) << bits) + u64::from(px[(xs % g.block_w) as usize]);
                let at_lin = u64::from(x) * n;
                if off != tiled_col + (at_lin - linear) {
                    let len = at_lin - linear;
                    if count == 0 { size = len; } else if last != size { return false; }
                    cols[count] = tiled_col as u32;
                    count += 1;
                    last = len;
                    tiled_col = off;
                    linear = at_lin;
                }
            }
            let len = bytes - linear;
            if count == 0 { size = len; } else if last != size { return false; }
            cols[count] = tiled_col as u32;
            count += 1;
            last = len;
        }
        let body = if last == size { count } else { count - 1 };
        let body_bytes = body * size as usize;
        let blocks = u64::from(g.pitch / g.block_w);
        let cols_body = &cols[..body];
        let copy_fn: fn(&[u8], &mut [u8], &[u32], u64) = match size {
            1 => matched_row_n::<1>,
            2 => matched_row_n::<2>,
            4 => matched_row_n::<4>,
            8 => matched_row_n::<8>,
            16 => matched_row_n::<16>,
            32 => matched_row_n::<32>,
            64 => matched_row_n::<64>,
            128 => matched_row_n::<128>,
            256 => matched_row_n::<256>,
            _ => return false,
        };
        for z in 0..g.depth {
            let zs = g.first + z;
            let base = u64::from(zs / g.slab) * g.slice_size + g.mip_offset;
            let z_row = z as usize * depth_pitch;
            let pz_val = if g.kind == 2 { 0 } else { pz[(zs % g.slab) as usize] };
            let z_flip = if g.kind == 2 { lut_lookup(z_lut, zs) } else { 0 };
            for y in 0..g.height {
                let row = z_row + y as usize * row_pitch;
                let ys = y + g.tail_y;
                let mut from = base + ((u64::from(ys / g.block_h) * blocks) << bits);
                let flip = if g.kind == 2 { lut_lookup(y_lut, ys) ^ z_flip } else { from += u64::from(py[(ys % g.block_h) as usize] | pz_val); 0 };
                copy_fn(&tiled[from as usize..], &mut dst[row..row + body_bytes], cols_body, flip);
                if body < count {
                    let ta = (from + (u64::from(cols[body]) ^ flip)) as usize;
                    let td = row + body_bytes;
                    let l = last as usize;
                    dst[td..td + l].copy_from_slice(&tiled[ta..ta + l]);
                }
            }
        }
        true
    })
}

fn bench_pack_rows() {
    println!("\n=== STAGING / MAPPED ROW PACK (live flat_map vs matched copy_from_slice vs blood pack_rows) ===");
    println!("{:<22} {:>11} {:>11} {:>11} {:>8} {:>8} {:>8}", "case", "live ns", "match ns", "blood ns", "alloc", "b/live", "b/mat");
    let cases = [
        ("rgba8_64_p512", 64usize, 64 * 4, 512),
        ("rgba8_256_p1280", 256, 256 * 4, 1280),
        ("rgba8_1024_p4352", 1024, 1024 * 4, 4352),
        ("bc7_256_p1280", 64, 64 * 16, 1280),
        ("bc7_1024_p4352", 256, 256 * 16, 4352),
        ("bc1_1024_p2304", 256, 256 * 8, 2304),
        ("r8_1024_p1280", 1024, 1024, 1280),
    ];
    for (name, rows, row_bytes, pitch) in cases {
        let src = vec![0x5Au8; rows * pitch];
        let mut dst = vec![0u8; rows * row_bytes];
        let (_, la) = measure_allocs(|| {
            let v: Vec<u8> = src.chunks(pitch).flat_map(|r| &r[..row_bytes]).copied().collect();
            std::hint::black_box(v);
        });
        let (_, ma) = measure_allocs(|| {
            for r in 0..rows {
                dst[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&src[r * pitch..r * pitch + row_bytes]);
            }
        });
        let (ok, ba) = measure_allocs(|| victory_blood::detile_swizzle::pack_rows(&src, &mut dst, rows, row_bytes, pitch, row_bytes));
        assert!(ok);
        let rounds = if rows * row_bytes > 1 << 20 { 120 } else { 300 };
        let mut ts = [const { Vec::<Duration>::new() }; 3];
        for rd in 0..rounds {
            for t in 0..3 {
                let w = (rd + t) % 3;
                let s = Instant::now();
                match w {
                    0 => {
                        let v: Vec<u8> = src.chunks(pitch).flat_map(|r| &r[..row_bytes]).copied().collect();
                        std::hint::black_box(v);
                    }
                    1 => {
                        for r in 0..rows {
                            dst[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&src[r * pitch..r * pitch + row_bytes]);
                        }
                    }
                    _ => {
                        let _ = victory_blood::detile_swizzle::pack_rows(&src, &mut dst, rows, row_bytes, pitch, row_bytes);
                    }
                }
                ts[w].push(s.elapsed());
                std::hint::black_box(&dst);
            }
        }
        for v in &mut ts { v.sort_unstable(); }
        let (ln, mn, bn) = (ts[0][rounds / 4].as_nanos() as f64, ts[1][rounds / 4].as_nanos() as f64, ts[2][rounds / 4].as_nanos() as f64);
        println!(
            "{:<22} {:>11.0} {:>11.0} {:>11.0} {:>8} {:>8} {:>8}",
            name, ln, mn, bn, format!("{la}/{ma}/{ba}"), format!("{:.2}x", ln / bn), format!("{:.2}x", mn / bn)
        );
    }
}

fn main() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(all);
}

fn all() {
    let formats = [("bc1", 8u32, 4u32), ("bc3", 16, 4), ("bc5", 16, 4), ("bc7", 16, 4), ("rgba8", 4, 1), ("r8", 1, 1)];
    let sizes = [64u32, 256, 1024, 2048];
    let swizzles = [
        ("4kb_s", Swizzle::SW_4KB_S, false),
        ("64kb_s", Swizzle::SW_64KB_S, false),
        ("64kb_d", Swizzle::SW_64KB_D, false),
        ("4kb_sx", Swizzle::SW_4KB_S_X, true),
        ("64kb_sx", Swizzle::SW_64KB_S_X, true),
        ("64kb_dx", Swizzle::SW_64KB_D_X, true),
        ("64kb_rx", Swizzle::SW_64KB_R_X, true),
    ];
    println!("=== DETILE / XOR SWIZZLE (p25 ns, live vs matched safe Rust vs Blood detile_swizzle) ===");
    println!("{:<20} {:>10} {:>10} {:>10} {:>10} {:>6} {:>7} {:>7} {:>7}", "case", "live ns", "match ns", "fast ns", "swiz ns", "alloc", "s/live", "s/mat", "s/fast");
    let mut behind_match = 0usize;
    let mut total = 0usize;
    for (fname, eb, blk) in formats {
        for side in sizes {
            if (fname == "bc3" || fname == "bc5") && (side == 64 || side == 256) {
                continue;
            }
            for (sname, sw, xor) in swizzles {
                let desc = Desc { dimension: Dimension::Tex2d, width: side, height: side, depth: 1, mips: side.ilog2() + 1, element_bytes: eb, block: blk, samples: 1, swizzle: sw };
                let Ok(mut layout) = Layout::new(&desc) else { continue };
                if xor { layout.configure_xor(PipeConfig::Pipes32Packers8); }
                if !layout.addressable() { continue; }
                let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i ^ (i >> 9)) as u8).collect();
                let pitch = layout.mips[0].width as usize * eb as usize;
                let mut out = vec![0u8; pitch * layout.mips[0].height as usize];
                let mut ref_out = vec![0u8; out.len()];
                layout.detile(&tiled, 0, 0, &mut ref_out, pitch, 0).unwrap();

                let (_, la) = measure_allocs(|| layout.detile(&tiled, 0, 0, &mut out, pitch, 0).unwrap());
                let (m_ok, ma) = measure_allocs(|| matched_detile(&layout, &tiled, 0, 0, &mut out, pitch, 0));
                assert!(m_ok && out == ref_out, "matched mismatch {fname}_{side}_{sname}");
                let (f_ok, _) = measure_allocs(|| victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut out, pitch, 0));
                assert!(f_ok && out == ref_out, "fast mismatch {fname}_{side}_{sname}");
                let (s_ok, sa) = measure_allocs(|| victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0));
                assert!(s_ok && out == ref_out, "swizzle mismatch {fname}_{side}_{sname}");

                let rounds = if side >= 2048 && eb >= 16 { 80 } else if side >= 1024 { 120 } else { 250 };
                let mut ts = [const { Vec::<Duration>::new() }; 4];
                for r in 0..rounds {
                    for t in 0..4 {
                        let w = (r + t) % 4;
                        let st = Instant::now();
                        match w {
                            0 => { let _ = layout.detile(&tiled, 0, 0, &mut out, pitch, 0); }
                            1 => { let _ = matched_detile(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                            2 => { let _ = victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                            _ => { let _ = victory_blood::detile_swizzle::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0); }
                        }
                        ts[w].push(st.elapsed());
                        std::hint::black_box(&out);
                    }
                }
                for v in &mut ts { v.sort_unstable(); }
                let (ln, mn, fn_, sn) = (
                    ts[0][rounds / 4].as_nanos() as f64,
                    ts[1][rounds / 4].as_nanos() as f64,
                    ts[2][rounds / 4].as_nanos() as f64,
                    ts[3][rounds / 4].as_nanos() as f64,
                );
                total += 1;
                if sn > mn * 1.03 { behind_match += 1; }
                let flag = if sn > mn * 1.03 { " !" } else { "" };
                println!(
                    "{:<20} {:>10.0} {:>10.0} {:>10.0} {:>10.0} {:>6} {:>7} {:>7} {:>7}{flag}",
                    format!("{fname}_{side}_{sname}"),
                    ln, mn, fn_, sn,
                    format!("{la}/{ma}/{sa}"),
                    format!("{:.2}x", ln / sn),
                    format!("{:.2}x", mn / sn),
                    format!("{:.2}x", fn_ / sn),
                );
            }
        }
    }
    println!("--- total: {total}, detile_swizzle slower than matched (>3%): {behind_match}");
    bench_pack_rows();
}
