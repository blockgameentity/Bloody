//! Live Rust vs Matched-Algorithm Safe Rust vs Blood (`blood/kernels/spirv_opt_v3.blood`)
//! on real dumped GTA VI `licm_pressure::block_peaks` input (`19f092b5`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use victory_blood::spirv_opt_v3::{self, LicmPeaksScratch};

const NONE: u32 = u32::MAX;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOC_N: AtomicU64 = AtomicU64::new(0);
static ALLOC_B: AtomicU64 = AtomicU64::new(0);

struct CountingAlloc;
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, ns: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOC_N.fetch_add(1, Ordering::Relaxed);
            ALLOC_B.fetch_add(ns as u64, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, ns) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct Reader<'a> { b: &'a [u8], p: usize }
impl<'a> Reader<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.b[self.p..self.p + 8].try_into().unwrap());
        self.p += 8;
        v
    }
    fn u8(&mut self) -> u8 {
        let v = self.b[self.p];
        self.p += 1;
        v
    }
}

struct Workload {
    nb: usize,
    nv: usize,
    ni: usize,
    set_words: usize,
    cost: Vec<u32>,
    blk_first: Vec<u32>,
    blk_end: Vec<u32>,
    succ_off: Vec<u32>,
    succ_dst: Vec<u32>,
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    def_val: Vec<u32>,
    use_off: Vec<u32>,
    use_val: Vec<u32>,
    is_phi: Vec<u8>,
    phi_triples: Vec<(u32, u32, u64)>,
    var_blk_off: Vec<u32>,
    evt_blk: Vec<u32>,
    evt_flags: Vec<u8>,
    expected: Vec<u32>,
}

fn load_workload(path: &str) -> Workload {
    let bytes = std::fs::read(path).expect("read dump");
    let mut r = Reader { b: &bytes, p: 0 };
    let nb = r.u32() as usize;
    let nv = r.u32() as usize;
    let ni = r.u32() as usize;
    let set_words = r.u32() as usize;
    let total_succ = r.u32() as usize;
    let total_uses = r.u32() as usize;
    let cost: Vec<u32> = (0..nv).map(|_| r.u32()).collect();
    let mut blk_first = Vec::with_capacity(nb);
    let mut blk_end = Vec::with_capacity(nb);
    for _ in 0..nb { blk_first.push(r.u32()); blk_end.push(r.u32()); }
    let succ_off: Vec<u32> = (0..nb + 1).map(|_| r.u32()).collect();
    let succ_dst: Vec<u32> = (0..total_succ).map(|_| r.u32()).collect();
    let def_val: Vec<u32> = (0..ni).map(|_| r.u32()).collect();
    let use_off: Vec<u32> = (0..ni + 1).map(|_| r.u32()).collect();
    let use_val: Vec<u32> = (0..total_uses).map(|_| r.u32()).collect();
    let is_phi: Vec<u8> = (0..ni).map(|_| r.u8()).collect();
    let nz_phi = r.u32() as usize;
    let phi_triples: Vec<(u32, u32, u64)> = (0..nz_phi).map(|_| (r.u32(), r.u32(), r.u64())).collect();
    let expected: Vec<u32> = (0..nb).map(|_| r.u32()).collect();

    // Build pred CSR.
    let mut pred_cnt = vec![0u32; nb];
    for &t in &succ_dst { pred_cnt[t as usize] += 1; }
    let mut pred_off = vec![0u32; nb + 1];
    for i in 0..nb { pred_off[i + 1] = pred_off[i] + pred_cnt[i]; }
    let mut pcur = pred_off[..nb].to_vec();
    let mut pred_dst = vec![0u32; total_succ];
    for b in 0..nb {
        for si in succ_off[b] as usize..succ_off[b + 1] as usize {
            let t = succ_dst[si] as usize;
            let pos = pcur[t] as usize;
            pcur[t] += 1;
            pred_dst[pos] = b as u32;
        }
    }

    let (var_blk_off, evt_blk, evt_flags) = build_events(
        nb, nv, &blk_first, &blk_end, &def_val, &use_off, &use_val, &phi_triples,
    );

    Workload {
        nb, nv, ni, set_words, cost, blk_first, blk_end, succ_off, succ_dst, pred_off, pred_dst,
        def_val, use_off, use_val, is_phi, phi_triples, var_blk_off, evt_blk, evt_flags, expected,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_events(
    nb: usize,
    nv: usize,
    blk_first: &[u32],
    blk_end: &[u32],
    def_val: &[u32],
    use_off: &[u32],
    use_val: &[u32],
    phi_triples: &[(u32, u32, u64)],
) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
    // Group phi_out by block.
    let mut phi_cnt = vec![0u32; nb];
    for &(b, _, mut w) in phi_triples {
        while w != 0 { phi_cnt[b as usize] += 1; w &= w - 1; }
    }
    let mut phi_off = vec![0u32; nb + 1];
    for i in 0..nb { phi_off[i + 1] = phi_off[i] + phi_cnt[i]; }
    let mut phi_cur = phi_off[..nb].to_vec();
    let mut phi_vals = vec![0u32; phi_off[nb] as usize];
    for &(b, wi, mut w) in phi_triples {
        while w != 0 {
            let bit = w.trailing_zeros();
            w &= w - 1;
            let v = wi * 64 + bit;
            if (v as usize) < nv {
                let pos = phi_cur[b as usize] as usize;
                phi_cur[b as usize] += 1;
                phi_vals[pos] = v;
            }
        }
    }

    let mut tag = vec![0u32; nv];
    let mut state = vec![0u8; nv];
    let mut touched: Vec<u32> = Vec::with_capacity(64);
    let mut epoch = 0u32;
    let mut cnt = vec![0u32; nv];
    let mut flat_var: Vec<u32> = Vec::with_capacity(use_val.len() + nv);
    let mut flat_blk: Vec<u32> = Vec::with_capacity(use_val.len() + nv);
    let mut flat_fl: Vec<u8> = Vec::with_capacity(use_val.len() + nv);

    for b in 0..nb {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 { tag.fill(0); epoch = 1; }
        touched.clear();
        for &v in &phi_vals[phi_off[b] as usize..phi_off[b + 1] as usize] {
            let vi = v as usize;
            if tag[vi] != epoch { tag[vi] = epoch; state[vi] = 0; touched.push(v); }
            state[vi] |= 4;
        }
        let first = blk_first[b] as usize;
        let mut k = blk_end[b] as usize;
        while k > first {
            k -= 1;
            let d = def_val[k];
            if d != NONE {
                let di = d as usize;
                if tag[di] != epoch { tag[di] = epoch; state[di] = 0; touched.push(d); }
                // bit 3 = saw_def, clear bit 1 (gen)
                state[di] = (state[di] & !2) | 8;
            }
            for ui in use_off[k] as usize..use_off[k + 1] as usize {
                let u = use_val[ui];
                let ui_s = u as usize;
                if tag[ui_s] != epoch { tag[ui_s] = epoch; state[ui_s] = 0; touched.push(u); }
                state[ui_s] |= 2;
            }
        }
        for &v in &touched {
            let s = state[v as usize];
            let phi_bit = s & 4;
            let gen_bit = s & 2;
            let kill_bit = if gen_bit == 0 && (s & 8) != 0 { 1 } else { 0 };
            let fl = kill_bit | gen_bit | phi_bit;
            if fl != 0 {
                cnt[v as usize] += 1;
                flat_var.push(v);
                flat_blk.push(b as u32);
                flat_fl.push(fl);
            }
        }
    }

    let mut var_blk_off = vec![0u32; nv + 1];
    for v in 0..nv { var_blk_off[v + 1] = var_blk_off[v] + cnt[v]; }
    let mut cur = var_blk_off[..nv].to_vec();
    let total = var_blk_off[nv] as usize;
    let mut evt_blk = vec![0u32; total];
    let mut evt_flags = vec![0u8; total];
    for i in 0..total {
        let v = flat_var[i] as usize;
        let pos = cur[v] as usize;
        cur[v] += 1;
        evt_blk[pos] = flat_blk[i];
        evt_flags[pos] = flat_fl[i];
    }
    (var_blk_off, evt_blk, evt_flags)
}

include!("ref_impl.rs");
fn measure<F: FnMut()>(mut f: F, iters: usize) -> (f64, u64, u64) {
    let mut best = f64::INFINITY;
    let (mut an, mut ab) = (0u64, 0u64);
    for it in 0..iters {
        ALLOC_N.store(0, Ordering::Relaxed);
        ALLOC_B.store(0, Ordering::Relaxed);
        TRACK.store(true, Ordering::Relaxed);
        let t0 = Instant::now();
        f();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        TRACK.store(false, Ordering::Relaxed);
        if it == 0 {
            an = ALLOC_N.load(Ordering::Relaxed);
            ab = ALLOC_B.load(Ordering::Relaxed);
        }
        if ms < best { best = ms; }
    }
    (best, an, ab)
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: spirv_opt_v3 <dump.bin>");
    let w = load_workload(&path);
    eprintln!(
        "Loaded nb={} nv={} ni={} set_words={} events={} total_uses={} phi_triples={}",
        w.nb, w.nv, w.ni, w.set_words, w.evt_blk.len(), w.use_val.len(), w.phi_triples.len()
    );

    let mut sc = LicmPeaksScratch::default();
    let mut out_mr = vec![0u32; w.nb];
    let mut out_bl = vec![0u32; w.nb];

    // Correctness check vs expected dumped output.
    matched_rust(&w, &mut sc, &mut out_mr);
    assert_eq!(out_mr, w.expected, "matched_rust mismatch!");
    let ok = spirv_opt_v3::licm_block_peaks(
        &w.succ_off, &w.succ_dst,
        &w.pred_off, &w.pred_dst, &w.var_blk_off, &w.evt_blk, &w.evt_flags, &w.cost,
        &w.blk_first, &w.blk_end, &w.def_val, &w.use_off, &w.use_val, &w.is_phi,
        &mut sc, &mut out_bl,
    );
    assert!(ok, "blood returned false!");
    assert_eq!(out_bl, w.expected, "blood mismatch!");
    eprintln!("PASS: matched_rust == blood == expected ({} blocks exact)", w.nb);

    // Measure Live Rust (1 iter, ~5.7s).
    let (live_ms, live_n, live_b) = measure(|| { black_box(live_rust(&w)); }, 1);
    eprintln!("live_rust:    {live_ms:8.3} ms  allocs={live_n:10}  bytes={:.1} MB", live_b as f64 / 1e6);

    // Measure Matched Safe Rust (steady-state reused scratch).
    let (mr_ms, mr_n, mr_b) = measure(|| {
        matched_rust(&w, &mut sc, &mut out_mr);
        black_box(&out_mr);
    }, 10);
    eprintln!(
        "matched_rust: {mr_ms:8.3} ms  allocs={mr_n:10}  bytes={:.1} MB  ({:.1}x vs live)",
        mr_b as f64 / 1e6, live_ms / mr_ms
    );

    // Measure Blood (steady-state reused scratch).
    let (bl_ms, bl_n, bl_b) = measure(|| {
        spirv_opt_v3::licm_block_peaks(
            &w.succ_off, &w.succ_dst,
            &w.pred_off, &w.pred_dst, &w.var_blk_off, &w.evt_blk, &w.evt_flags, &w.cost,
            &w.blk_first, &w.blk_end, &w.def_val, &w.use_off, &w.use_val, &w.is_phi,
            &mut sc, &mut out_bl,
        );
        black_box(&out_bl);
    }, 20);
    eprintln!(
        "blood_v3:     {bl_ms:8.3} ms  allocs={bl_n:10}  bytes={:.1} MB  ({:.1}x vs live, {:.3}x vs matched_rust)",
        bl_b as f64 / 1e6, live_ms / bl_ms, mr_ms / bl_ms
    );

    // Also measure cold (fresh scratch + build_events).
    let (cold_mr_ms, cold_mr_n, cold_mr_b) = measure(|| {
        let (vbo, eb, ef) = build_events(
            w.nb, w.nv, &w.blk_first, &w.blk_end, &w.def_val, &w.use_off, &w.use_val, &w.phi_triples,
        );
        let mut s = LicmPeaksScratch::default();
        let mut o = vec![0u32; w.nb];
        let mut ww_vbo = vbo; let mut ww_eb = eb; let mut ww_ef = ef;
        let _ = (&mut ww_vbo, &mut ww_eb, &mut ww_ef);
        matched_rust(&w, &mut s, &mut o);
        black_box(o);
    }, 5);
    let (cold_bl_ms, cold_bl_n, cold_bl_b) = measure(|| {
        let (vbo, eb, ef) = build_events(
            w.nb, w.nv, &w.blk_first, &w.blk_end, &w.def_val, &w.use_off, &w.use_val, &w.phi_triples,
        );
        let mut s = LicmPeaksScratch::default();
        let mut o = vec![0u32; w.nb];
        spirv_opt_v3::licm_block_peaks(
            &w.succ_off, &w.succ_dst,
            &w.pred_off, &w.pred_dst, &vbo, &eb, &ef, &w.cost,
            &w.blk_first, &w.blk_end, &w.def_val, &w.use_off, &w.use_val, &w.is_phi,
            &mut s, &mut o,
        );
        black_box(o);
    }, 5);
    eprintln!(
        "cold_mr (incl build_events): {cold_mr_ms:8.3} ms  allocs={cold_mr_n:6}  bytes={:.1} MB",
        cold_mr_b as f64 / 1e6
    );
    eprintln!(
        "cold_bl (incl build_events): {cold_bl_ms:8.3} ms  allocs={cold_bl_n:6}  bytes={:.1} MB  ({:.1}x vs live, {:.3}x vs cold_mr)",
        cold_bl_b as f64 / 1e6, live_ms / cold_bl_ms, cold_mr_ms / cold_bl_ms
    );
}
