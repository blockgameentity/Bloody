//! 3-way benchmark: Live Rust vs Matched-algorithm safe Rust vs Blood (`cmd_replay.blood`).
//! Measures both ns/op (thread CPU time) and heap allocations/op in `--release`.

mod ref_impl;

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ref_impl::{ALL_COLS, AS_WRITER, CS, Dep, Epoch, VIRTUAL, VIS, earlier, later};
use victory_blood::cmd_replay as blood;

struct CountingAlloc;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[cfg(unix)]
fn cpu_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[cfg(not(unix))]
fn cpu_ns() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

fn to_soa(epochs: &[Epoch]) -> [u64; 128] {
    let mut soa = [0u64; 128];
    for (i, &e) in epochs.iter().enumerate() {
        soa[i] = e.state;
        let dbit = if e.producer <= AS_WRITER { 1u16 << e.producer } else { 0 };
        soa[64 + i] = blood::pack_meta(e.col(), dbit, e.producer);
    }
    soa
}

fn bench<T>(iters: usize, mut f: impl FnMut() -> T) -> (f64, usize) {
    for _ in 0..(iters / 10).max(16) {
        black_box(f());
    }
    let mut best = f64::MAX;
    let mut allocs = 0usize;
    for round in 0..7 {
        let a0 = ALLOCS.load(Relaxed);
        let t0 = cpu_ns();
        for _ in 0..iters {
            black_box(f());
        }
        let dt = (cpu_ns() - t0) as f64 / iters as f64;
        if round == 0 {
            allocs = ALLOCS.load(Relaxed) - a0;
        }
        if dt < best {
            best = dt;
        }
    }
    (best, allocs)
}

fn report(label: &str, live: (f64, usize), matched: (f64, usize), blood_r: (f64, usize)) {
    println!(
        "{label:<28} | live {:6.1} ns ({} alloc) | matched {:6.1} ns ({} alloc) | blood {:6.1} ns ({} alloc) | vs live {:5.2}x | vs matched {:5.2}x",
        live.0, live.1, matched.0, matched.1, blood_r.0, blood_r.1, live.0 / blood_r.0, matched.0 / blood_r.0
    );
}

fn main() {
    assert!(blood::supported(), "AVX2+BMI1 required");
    let _ = blood::anchor();

    let mut epochs = Vec::new();
    for p in 0..12u8 {
        epochs.push(Epoch { producer: p, state: if p % 3 == 0 { 0 } else { (1 << p) | (1 << (p + 12)) } });
    }
    for p in [3u8, 5, 7, 8, 8, 8, 10, 8] {
        epochs.push(Epoch { producer: p, state: (1u64 << 8) | (1u64 << 20) | (1u64 << (24 + 12)) });
    }
    for c in 0..12u8 {
        epochs.push(Epoch { producer: VIRTUAL + c, state: (1 << c) | (1 << (c + 12)) });
    }
    assert_eq!(epochs.len(), 32);
    let soa0 = to_soa(&epochs);

    let d_cs = Dep {
        src: CS,
        dst: CS | (1 << 0) | (1 << 5),
        src_exec: earlier(CS),
        dst_exec: later(CS | (1 << 0) | (1 << 5)),
        writes: CS,
        vis: (0xfu64 << (VIS + 12)) | (1u64 << (VIS + 16)) | (0xfu64 << (VIS + 8)),
        exact: true,
    };
    let d_all = Dep {
        src: ALL_COLS,
        dst: ALL_COLS,
        src_exec: earlier(ALL_COLS),
        dst_exec: later(ALL_COLS),
        writes: 0x1fff,
        vis: ((1u64 << 39) - 1) << VIS,
        exact: true,
    };
    let dp_cs = blood::pack_dep(d_cs.src_exec, d_cs.dst_exec, d_cs.writes, d_cs.src);
    let dvd_cs = blood::pack_vis_dst(d_cs.vis, d_cs.dst);
    let dp_all = blood::pack_dep(d_all.src_exec, d_all.dst_exec, d_all.writes, d_all.src);
    let dvd_all = blood::pack_vis_dst(d_all.vis, d_all.dst);

    {
        let mut e_live = [Epoch { producer: 0, state: 0 }; 64];
        e_live[..epochs.len()].copy_from_slice(&epochs);
        let mut l_live = epochs.len();
        ref_impl::live_flush_single_dedup(&mut e_live, &mut l_live, &d_cs);
        let mut s_m = soa0;
        let l_m = ref_impl::matched_flush_single_dedup(&mut s_m, epochs.len(), dp_cs, d_cs.vis);
        let mut s_b = soa0;
        let l_b = blood::ledger_flush_single_dedup(&mut s_b, epochs.len(), dp_cs, d_cs.vis);
        assert_eq!((l_live, l_m), (l_b, l_b));
        assert_eq!(s_m[..l_m], s_b[..l_b]);
        for i in 0..l_live {
            assert_eq!(e_live[i].state, s_b[i]);
        }

        assert_eq!(ref_impl::live_work_in(&epochs, CS | (1 << 5)), ref_impl::matched_work_in(&soa0, epochs.len(), CS | (1 << 5)));
        assert_eq!(ref_impl::live_work_in(&epochs, CS | (1 << 5)), blood::ledger_work_in(&soa0, epochs.len(), CS | (1 << 5)).unwrap());

        for (d, dp, dvd, wanted) in [
            (&d_cs, dp_cs, dvd_cs, u64::MAX >> 1),
            (&d_cs, dp_cs, dvd_cs, 0u64),
            (&d_all, dp_all, dvd_all, u64::MAX >> 1),
        ] {
            let v_l = ref_impl::live_judge_nobatch(&epochs, d, wanted);
            let v_m = ref_impl::matched_judge_nobatch(&soa0, epochs.len(), dp, dvd, wanted);
            let v_b = blood::ledger_judge_nobatch(&soa0, epochs.len(), true, dp, dvd, wanted);
            assert_eq!(v_l, v_m);
            assert_eq!(v_m, v_b);
        }
    }

    let mut ev_kind = Vec::new();
    let mut ev_arg = Vec::new();
    let mut deps = Vec::new();
    let mut deps_p = Vec::new();
    let mut deps_v = Vec::new();
    let mut cmd = 0u32;
    for i in 0..45u32 {
        ev_kind.push(if i % 6 == 0 { 1 } else { 0 });
        ev_arg.push(if i % 2 == 0 { CS as u64 } else { (1 << 5) | (1 << 7) });
        ev_kind.push(2);
        ev_arg.push((cmd as u64) | ((i as u64) << 32));
        let d = if i % 4 == 0 { d_all } else { d_cs };
        deps.push(Some(d));
        deps_p.push(blood::pack_later_dep(d.src_exec, d.dst_exec, d.writes, d.exact));
        deps_v.push(d.vis);
        cmd += 3;
    }
    let (mut ac_l, mut af_l, mut oc_l) = (vec![0u32; ev_kind.len()], vec![0u32; ev_kind.len()], vec![0u16; deps.len()]);
    let (mut ac_b, mut af_b, mut oc_b) = (vec![0u32; ev_kind.len()], vec![0u32; ev_kind.len()], vec![0u16; deps.len()]);
    let n_l = ref_impl::live_later_back(&ev_kind, &ev_arg, &deps, &mut ac_l, &mut af_l, &mut oc_l);
    let n_b = blood::later_back(&ev_kind, &ev_arg, ev_kind.len(), &deps_p, &deps_v, deps.len(), &mut ac_b, &mut af_b, &mut oc_b).unwrap();
    assert_eq!(n_l, n_b);
    assert_eq!(&ac_l[..n_l], &ac_b[..n_b]);
    assert_eq!(&af_l[..n_l], &af_b[..n_b]);
    assert_eq!(&oc_l, &oc_b);

    let iters = 200_000;
    let r_l = bench(iters, || {
        let mut e = [Epoch { producer: 0, state: 0 }; 64];
        e[..epochs.len()].copy_from_slice(&epochs);
        let mut len = epochs.len();
        ref_impl::live_flush_single_dedup(&mut e, &mut len, &d_cs);
        len
    });
    let r_m = bench(iters, || {
        let mut s = soa0;
        ref_impl::matched_flush_single_dedup(&mut s, epochs.len(), dp_cs, d_cs.vis)
    });
    let r_b = bench(iters, || {
        let mut s = soa0;
        blood::ledger_flush_single_dedup(&mut s, epochs.len(), dp_cs, d_cs.vis)
    });
    report("ledger_flush_single_dedup", r_l, r_m, r_b);

    let r_l = bench(iters, || ref_impl::live_work_in(&epochs, CS | (1 << 5)));
    let r_m = bench(iters, || ref_impl::matched_work_in(&soa0, epochs.len(), CS | (1 << 5)));
    let r_b = bench(iters, || blood::ledger_work_in(&soa0, epochs.len(), CS | (1 << 5)));
    report("ledger_work_in (n=32)", r_l, r_m, r_b);

    let r_l = bench(iters, || ref_impl::live_judge_nobatch(&epochs, &d_cs, u64::MAX >> 1));
    let r_m = bench(iters, || ref_impl::matched_judge_nobatch(&soa0, epochs.len(), dp_cs, dvd_cs, u64::MAX >> 1));
    let r_b = bench(iters, || blood::ledger_judge_nobatch(&soa0, epochs.len(), true, dp_cs, dvd_cs, u64::MAX >> 1));
    report("ledger_judge_cs (narrow)", r_l, r_m, r_b);

    let r_l = bench(iters, || ref_impl::live_judge_nobatch(&epochs, &d_cs, 0));
    let r_m = bench(iters, || ref_impl::matched_judge_nobatch(&soa0, epochs.len(), dp_cs, dvd_cs, 0));
    let r_b = bench(iters, || blood::ledger_judge_nobatch(&soa0, epochs.len(), true, dp_cs, dvd_cs, 0));
    report("ledger_judge_cs (drop)", r_l, r_m, r_b);

    let r_l = bench(iters, || ref_impl::live_judge_nobatch(&epochs, &d_all, u64::MAX >> 1));
    let r_m = bench(iters, || ref_impl::matched_judge_nobatch(&soa0, epochs.len(), dp_all, dvd_all, u64::MAX >> 1));
    let r_b = bench(iters, || blood::ledger_judge_nobatch(&soa0, epochs.len(), true, dp_all, dvd_all, u64::MAX >> 1));
    report("ledger_judge_all (keep)", r_l, r_m, r_b);

    let r_l = bench(iters / 4, || ref_impl::live_later_back(&ev_kind, &ev_arg, &deps, &mut ac_l, &mut af_l, &mut oc_l));
    let r_b = bench(iters / 4, || blood::later_back(&ev_kind, &ev_arg, ev_kind.len(), &deps_p, &deps_v, deps.len(), &mut ac_b, &mut af_b, &mut oc_b));
    report("later_back (90ev/45dep)", r_l, r_l, r_b);
}
