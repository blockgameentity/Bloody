//! Parity + `--release` benchmark for `blood/kernels/barrier_plan.blood`.
//! Measures runtime (ns/call) AND heap allocations across all 4 hot kernels:
//! live Rust vs matched flat-SoA safe Rust vs 100%-safe zero-trap Blood.

mod matched;
mod ref_impl;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_blood::barrier_plan as blood;

struct CountingAlloc;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc() {
    ALLOCS.store(0, Relaxed);
    ALLOC_BYTES.store(0, Relaxed);
}

fn read_alloc() -> (u64, u64) {
    (ALLOCS.load(Relaxed), ALLOC_BYTES.load(Relaxed))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn bench<T>(iters: usize, mut f: impl FnMut() -> T) -> (f64, u64, u64) {
    for _ in 0..(iters / 10).max(16) {
        black_box(f());
    }
    reset_alloc();
    let rounds = 15usize;
    let per = (iters / rounds).max(16);
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..per {
            black_box(f());
        }
        let dt = t0.elapsed().as_nanos() as f64 / per as f64;
        if dt < best {
            best = dt;
        }
    }
    let (a, b) = read_alloc();
    (best, a, b)
}

fn make_enhanced_batch(rng: &mut Rng, len: usize) -> Vec<[u32; 4]> {
    const SYNCS: [u32; 10] = [0, 0x2, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x800, 0x1000];
    const ACCS: [u32; 10] = [0, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x400, 0x8000_0000];
    (0..len)
        .map(|_| {
            let sb = SYNCS[(rng.next() as usize) % SYNCS.len()];
            let sa = SYNCS[(rng.next() as usize) % SYNCS.len()];
            let ab = ACCS[(rng.next() as usize) % ACCS.len()];
            let aa = ACCS[(rng.next() as usize) % ACCS.len()];
            [sb, sa, ab, aa]
        })
        .collect()
}

fn make_mem_batch(rng: &mut Rng, len: usize) -> Vec<ref_impl::MemB> {
    use ref_impl::*;
    const STAGES: [u64; 8] = [
        PS_COMPUTE_SHADER,
        PS_DRAW_INDIRECT,
        PS_VERTEX_SHADER,
        PS_FRAGMENT_SHADER,
        PS_COLOR_OUT,
        PS_ALL_TRANSFER,
        PS_ALL_GRAPHICS,
        PS_COMPUTE_SHADER | PS_DRAW_INDIRECT,
    ];
    const SRC_A: [u64; 5] = [AC_SHADER_WRITE, AC_SHADER_STORAGE_WRITE, AC_COLOR_WRITE, AC_TRANSFER_WRITE, AC_MEMORY_WRITE];
    const DST_A: [u64; 6] = [
        AC_SHADER_READ,
        AC_SHADER_READ | AC_SHADER_WRITE,
        AC_INDIRECT_CMD_READ,
        AC_SHADER_READ | AC_INDIRECT_CMD_READ,
        AC_COLOR_READ | AC_COLOR_WRITE,
        AC_TRANSFER_READ,
    ];
    (0..len)
        .map(|_| MemB {
            ss: STAGES[(rng.next() as usize) % STAGES.len()],
            ds: STAGES[(rng.next() as usize) % STAGES.len()],
            sa: SRC_A[(rng.next() as usize) % SRC_A.len()],
            da: DST_A[(rng.next() as usize) % DST_A.len()],
        })
        .collect()
}

fn main() {
    let _ = blood::anchor();
    assert!(blood::supported(), "AVX2 + BMI1 required");
    let mut rng = Rng(0x5eed_c0de_cafe_babe);

    // 1. Exhaustive parity check on translate_enhanced across all 8 flag combos.
    for len in [0usize, 1, 2, 4, 8, 16, 32] {
        for round in 0..200 {
            let batch = if round == 0 && len == 1 {
                vec![[0x80, 0x80, 0x10, 0x10]]
            } else {
                make_enhanced_batch(&mut rng, len)
            };
            for flags in 0..8u32 {
                let d = (flags & 1) != 0;
                let s = (flags & 2) != 0;
                let e = (flags & 4) != 0;
                let r_live = ref_impl::enhanced_live(&batch, d, s, e);
                let r_match = matched::enhanced_matched(&batch, d, s, e);
                let r_blood = blood::translate_enhanced(&batch, flags).unwrap();
                assert_eq!(r_live, r_match, "matched mismatch len={len} flags={flags}");
                assert_eq!(r_live, r_blood, "blood mismatch len={len} flags={flags} batch={batch:?}");
            }
        }
    }
    println!("PASS parity: translate_enhanced (11,200 cases)");

    // 2. Parity check on reduce_memory (v1 and v2).
    let mut scratch = blood::ReduceScratch::default();
    for len in [0usize, 1, 2, 4, 8, 16, 32, 64, 128] {
        for _ in 0..40 {
            let base = make_mem_batch(&mut rng, len);
            let mut live_v = base.clone();
            let (l_sub, l_mrg) = ref_impl::reduce_memory_live(&mut live_v, true, true);
            let mut ss: Vec<u64> = base.iter().map(|m| m.ss).collect();
            let mut ds: Vec<u64> = base.iter().map(|m| m.ds).collect();
            let mut sa: Vec<u64> = base.iter().map(|m| m.sa).collect();
            let mut da: Vec<u64> = base.iter().map(|m| m.da).collect();
            let (b_len, b_sub, b_mrg) = blood::reduce_memory(
                &mut ss, &mut ds, &mut sa, &mut da, len,
                blood::REDUCE_TIGHT | blood::REDUCE_TIGHT_V2, &mut scratch,
            ).unwrap();
            let got: Vec<ref_impl::MemB> = (0..b_len)
                .map(|i| ref_impl::MemB { ss: ss[i], ds: ds[i], sa: sa[i], da: da[i] })
                .collect();
            assert_eq!(live_v, got, "reduce_memory mismatch len={len}");
            assert_eq!((l_sub, l_mrg), (b_sub, b_mrg), "reduce_memory counts mismatch len={len}");
        }
    }
    println!("PASS parity: reduce_memory (360 cases)");

    // 3. Parity check on same_layout_images.
    let mut keep_b = vec![0u8; 64];
    for (m_len, i_len) in [(0, 4), (4, 8), (8, 16), (32, 32)] {
        let mem = make_mem_batch(&mut rng, m_len);
        let imgs: Vec<(u64, u64, u64, u64, bool)> = (0..i_len)
            .map(|k| {
                let m = make_mem_batch(&mut rng, 1)[0];
                (m.ss, m.ds, if k % 5 == 0 { 0 } else { m.sa }, if k % 5 == 0 { 0 } else { m.da }, k % 7 != 0)
            })
            .collect();
        let m_ss: Vec<u64> = mem.iter().map(|m| m.ss).collect();
        let m_ds: Vec<u64> = mem.iter().map(|m| m.ds).collect();
        let m_sa: Vec<u64> = mem.iter().map(|m| m.sa).collect();
        let m_da: Vec<u64> = mem.iter().map(|m| m.da).collect();
        let im_ss: Vec<u64> = imgs.iter().map(|x| x.0).collect();
        let im_ds: Vec<u64> = imgs.iter().map(|x| x.1).collect();
        let im_sa: Vec<u64> = imgs.iter().map(|x| x.2).collect();
        let im_da: Vec<u64> = imgs.iter().map(|x| x.3).collect();
        let im_pl: Vec<u8> = imgs.iter().map(|x| u8::from(x.4)).collect();
        let (rk, rd, rr) = matched::same_layout_images_live(&mem, &imgs, true, true);
        let (bd, br) = blood::same_layout_images(
            &m_ss, &m_ds, &m_sa, &m_da, m_len,
            &im_ss, &im_ds, &im_sa, &im_da, &im_pl, i_len,
            blood::IMG_DROP_R2R | blood::IMG_TIGHT, &mut scratch, &mut keep_b[..i_len],
        ).unwrap();
        assert_eq!(&rk[..], &keep_b[..i_len]);
        assert_eq!((rd, rr), (bd, br));
    }
    println!("PASS parity: same_layout_images");

    // 4. Parity check on elide_scan.
    let make_evs = |rng: &mut Rng, n: usize| -> Vec<matched::FlatEv> {
        use ref_impl::*;
        (0..n)
            .map(|_| {
                let kind = match rng.next() % 10 {
                    0..=3 => blood::EV_WORK,
                    4..=6 => blood::EV_GLOBAL | if rng.next() % 8 == 0 { blood::EV_MUST_KEEP } else { 0 },
                    7 => blood::EV_SAME_IMG,
                    8 => blood::EV_DEP_TITLE,
                    _ => blood::EV_FORGET_NON,
                };
                let ss = if rng.next() % 2 == 0 { PS_COMPUTE_SHADER } else { PS_ALL_GRAPHICS };
                let ds = if rng.next() % 2 == 0 { PS_COMPUTE_SHADER } else { PS_DRAW_INDIRECT };
                let sa = if rng.next() % 2 == 0 { AC_SHADER_WRITE } else { AC_COLOR_WRITE };
                let da = if rng.next() % 2 == 0 { AC_SHADER_READ } else { AC_SHADER_READ | AC_SHADER_WRITE };
                matched::FlatEv { kind, ss, ds, sa, da, es: logically_earlier(ss), ed: logically_later(ds) }
            })
            .collect()
    };
    for n in [0usize, 16, 256, 2048] {
        let evs = make_evs(&mut rng, n);
        let kinds: Vec<u8> = evs.iter().map(|e| e.kind).collect();
        let ss: Vec<u64> = evs.iter().map(|e| e.ss).collect();
        let ds: Vec<u64> = evs.iter().map(|e| e.ds).collect();
        let sa: Vec<u64> = evs.iter().map(|e| e.sa).collect();
        let da: Vec<u64> = evs.iter().map(|e| e.da).collect();
        let es: Vec<u64> = evs.iter().map(|e| e.es).collect();
        let ed: Vec<u64> = evs.iter().map(|e| e.ed).collect();
        let mut fl_b = vec![0u8; n];
        let (fl_r, j_r, bl_r, d_r) = matched::elide_live(&evs, 8);
        let (j_b, bl_b, d_b) = blood::elide_scan(&kinds, &ss, &ds, &sa, &da, &es, &ed, n, 8, &mut fl_b).unwrap();
        assert_eq!(fl_r, fl_b, "elide flags mismatch n={n}");
        assert_eq!((j_r, bl_r, d_r), (j_b, bl_b, d_b), "elide stats mismatch n={n}");
    }
    println!("PASS parity: elide_scan\n");

    // ---- Benchmarks ----
    println!("=== translate_enhanced (ns/call, allocs/bytes) ===");
    for len in [1usize, 4, 8, 32] {
        let batch = make_enhanced_batch(&mut rng, len);
        let iters = 200_000 / len.max(1) * 4;
        let flags = blood::FLAG_DROP_CROSS_R2R | blood::FLAG_SYNC_NONE;
        let (tl, al, bl) = bench(iters, || ref_impl::enhanced_live(black_box(&batch), true, true, false));
        let (tm, am, bm) = bench(iters, || matched::enhanced_matched(black_box(&batch), true, true, false));
        let (tb, ab, bb) = bench(iters, || blood::translate_enhanced(black_box(&batch), flags));
        println!("  len={len:>2}: live={tl:6.1}ns ({al}/{bl}B)  matched={tm:6.1}ns ({am}/{bm}B)  blood={tb:6.1}ns ({ab}/{bb}B)  vs_live={:.2}x  vs_matched={:.2}x",
            tl / tb, tm / tb);
    }

    println!("\n=== reduce_memory (ns/call, allocs/bytes) ===");
    for len in [2usize, 8, 32, 128] {
        let base = make_mem_batch(&mut rng, len);
        let b_ss: Vec<u64> = base.iter().map(|m| m.ss).collect();
        let b_ds: Vec<u64> = base.iter().map(|m| m.ds).collect();
        let b_sa: Vec<u64> = base.iter().map(|m| m.sa).collect();
        let b_da: Vec<u64> = base.iter().map(|m| m.da).collect();
        let mut live_v = Vec::with_capacity(len);
        let (mut ss, mut ds, mut sa, mut da) = (vec![0u64; len], vec![0u64; len], vec![0u64; len], vec![0u64; len]);
        scratch.ensure(len);
        let iters = (400_000 / (len * len).max(4)).clamp(1000, 100_000);
        let (tl, al, bl) = bench(iters, || {
            live_v.clear();
            live_v.extend_from_slice(&base);
            ref_impl::reduce_memory_live(&mut live_v, true, true)
        });
        let (tm, am, bm) = bench(iters, || {
            ss.copy_from_slice(&b_ss); ds.copy_from_slice(&b_ds);
            sa.copy_from_slice(&b_sa); da.copy_from_slice(&b_da);
            matched::reduce_memory_matched_soa(&mut ss, &mut ds, &mut sa, &mut da, len, true, true, &mut scratch)
        });
        let (tb, ab, bb) = bench(iters, || {
            ss.copy_from_slice(&b_ss); ds.copy_from_slice(&b_ds);
            sa.copy_from_slice(&b_sa); da.copy_from_slice(&b_da);
            blood::reduce_memory(&mut ss, &mut ds, &mut sa, &mut da, len, blood::REDUCE_TIGHT | blood::REDUCE_TIGHT_V2, &mut scratch)
        });
        println!("  len={len:>3}: live={tl:7.1}ns ({al}/{bl}B)  matched={tm:7.1}ns ({am}/{bm}B)  blood={tb:7.1}ns ({ab}/{bb}B)  vs_live={:.2}x  vs_matched={:.2}x",
            tl / tb, tm / tb);
    }

    println!("\n=== same_layout_images (ns/call, allocs/bytes) ===");
    for (m_len, i_len) in [(4usize, 4usize), (8, 16), (32, 32)] {
        let mem = make_mem_batch(&mut rng, m_len);
        let imgs: Vec<(u64, u64, u64, u64, bool)> = (0..i_len)
            .map(|k| { let m = make_mem_batch(&mut rng, 1)[0]; (m.ss, m.ds, m.sa, m.da, k % 7 != 0) })
            .collect();
        let m_ss: Vec<u64> = mem.iter().map(|m| m.ss).collect();
        let m_ds: Vec<u64> = mem.iter().map(|m| m.ds).collect();
        let m_sa: Vec<u64> = mem.iter().map(|m| m.sa).collect();
        let m_da: Vec<u64> = mem.iter().map(|m| m.da).collect();
        let im_ss: Vec<u64> = imgs.iter().map(|x| x.0).collect();
        let im_ds: Vec<u64> = imgs.iter().map(|x| x.1).collect();
        let im_sa: Vec<u64> = imgs.iter().map(|x| x.2).collect();
        let im_da: Vec<u64> = imgs.iter().map(|x| x.3).collect();
        let im_pl: Vec<u8> = imgs.iter().map(|x| u8::from(x.4)).collect();
        let mut keep = vec![0u8; i_len];
        scratch.ensure(m_len);
        let iters = 100_000 / (i_len.max(1)) * 4;
        let (tl, al, bl) = bench(iters, || matched::same_layout_images_live(&mem, &imgs, true, true));
        let (tb, ab, bb) = bench(iters, || {
            blood::same_layout_images(
                &m_ss, &m_ds, &m_sa, &m_da, m_len,
                &im_ss, &im_ds, &im_sa, &im_da, &im_pl, i_len,
                blood::IMG_DROP_R2R | blood::IMG_TIGHT, &mut scratch, &mut keep,
            )
        });
        println!("  m={m_len:>2},i={i_len:>2}: live={tl:7.1}ns ({al}/{bl}B)  blood={tb:7.1}ns ({ab}/{bb}B)  vs_live={:.2}x",
            tl / tb);
    }

    println!("\n=== elide_scan (ns/call, allocs/bytes) ===");
    for n in [256usize, 2048, 8192] {
        let evs = make_evs(&mut rng, n);
        let kinds: Vec<u8> = evs.iter().map(|e| e.kind).collect();
        let ss: Vec<u64> = evs.iter().map(|e| e.ss).collect();
        let ds: Vec<u64> = evs.iter().map(|e| e.ds).collect();
        let sa: Vec<u64> = evs.iter().map(|e| e.sa).collect();
        let da: Vec<u64> = evs.iter().map(|e| e.da).collect();
        let es: Vec<u64> = evs.iter().map(|e| e.es).collect();
        let ed: Vec<u64> = evs.iter().map(|e| e.ed).collect();
        let mut fl_b = vec![0u8; n];
        let iters = (400_000 / n).max(500);
        let (tl, al, bl) = bench(iters, || matched::elide_live(&evs, 8));
        let (tb, ab, bb) = bench(iters, || blood::elide_scan(&kinds, &ss, &ds, &sa, &da, &es, &ed, n, 8, &mut fl_b));
        println!("  n={n:>4}: live={tl:8.1}ns ({al}/{bl}B)  blood={tb:8.1}ns ({ab}/{bb}B)  vs_live={:.2}x",
            tl / tb);
    }
}
