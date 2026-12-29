//! 3-way CPU-0 benchmark: Live-style Rust (HashMap/HashSet) vs Matched Safe Flat Rust
//! vs Zero-Trap Blood (`blood/kernels/spirv_opt_v5.blood`).
//! Also asserts exact bit-for-bit output parity on every kernel.

mod ref_impl;

use std::hint::black_box;
use std::time::Instant;

use ref_impl::{NONE, live_lca_groups, live_licm_loop_scan, live_sink_build_uses, matched_lca_groups, matched_rewrite_ids, matched_sink_build_uses};
use victory_blood::spirv_opt_v5::{self, LicmLoopScratch, MeshLcaScratch};

#[cfg(target_os = "linux")]
fn pin_cpu0() {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(0, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_cpu0() {}

fn bench_ms<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    black_box(f());
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        black_box(f());
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[reps / 2]
}

fn main() {
    pin_cpu0();
    // Giant-shader scale (modeled after `19f092b5` / `e93df671`).
    let (ni, nb, id_len) = (75_000usize, 3_758usize, 158_000usize);
    let mut rng = 0x5eed_c0de_cafe_babeu64;
    let mut next = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (rng >> 32) as u32 };

    // Build tree idom + Euler spans + euler_blk + pred/succ CSR.
    let mut idom = vec![0u32; nb];
    let mut children = vec![Vec::<u32>::new(); nb];
    for (b, slot) in idom.iter_mut().enumerate().skip(1) {
        let p = (b - 1) as u32;
        *slot = p;
        children[p as usize].push(b as u32);
    }
    let mut ss = vec![0u32; nb];
    let mut se = vec![0u32; nb];
    let mut euler_blk = vec![0u32; nb];
    for b in 0..nb {
        ss[b] = b as u32;
        se[b] = nb as u32;
        euler_blk[b] = b as u32;
    }
    let reach = vec![1u8; nb];
    let nest_id: Vec<u32> = (0..nb).map(|b| (b / 200) as u32).collect();
    let mut pred_off = Vec::with_capacity(nb + 1);
    let mut pred_dst = Vec::with_capacity(nb);
    let mut succ_off = Vec::with_capacity(nb + 1);
    let mut succ_dst = Vec::with_capacity(nb);
    let mut pre_br_tgt = vec![NONE; nb];
    let mut blk_tk = vec![0u8; nb];
    let mut blk_tm = vec![NONE; nb];
    let mut loop_after = vec![NONE; nb];
    for b in 0..nb {
        pred_off.push(pred_dst.len() as u32);
        if b > 0 { pred_dst.push((b - 1) as u32); }
        succ_off.push(succ_dst.len() as u32);
        if b + 1 < nb {
            succ_dst.push((b + 1) as u32);
            pre_br_tgt[b] = (b + 1) as u32;
            blk_tk[b] = 1;
            blk_tm[b] = (b + 1) as u32;
        }
        if b > 1 && b % 120 == 0 && b + 40 < nb {
            loop_after[b] = (b + 40) as u32;
        }
    }
    pred_off.push(pred_dst.len() as u32);
    succ_off.push(succ_dst.len() as u32);

    let mut op = Vec::with_capacity(ni);
    let mut ty = Vec::with_capacity(ni);
    let dec = vec![0u8; ni];
    let mut flags = Vec::with_capacity(ni);
    let mut blk = Vec::with_capacity(ni);
    let mut pos = Vec::with_capacity(ni);
    let mut aoff = Vec::with_capacity(ni + 1);
    let mut args = Vec::with_capacity(ni * 3);
    for i in 0..ni {
        blk.push((i * nb / ni) as u32);
        pos.push((i % 20) as u32);
        op.push(128 + (next() % 20));
        ty.push(1 + (next() % 4));
        flags.push(1 | ((i as u8 & 1) << 1));
        aoff.push(args.len() as u32);
        let base = if i % 10 == 0 { (i % 500) as u32 } else { (10 + (i % 50_000)) as u32 };
        let k = 2 + (next() % 2) as usize;
        for j in 0..k { args.push(base + j as u32); }
    }
    aoff.push(args.len() as u32);
    let mut alias: Vec<u32> = (0..id_len as u32).collect();
    for i in (100..id_len).step_by(37) { alias[i] = (i - 17) as u32; }
    let alive = vec![1u8; ni];

    // 1. lca_groups
    let (nl, ll, lc) = live_lca_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id);
    let (mut sb, mut sm) = (MeshLcaScratch::default(), MeshLcaScratch::default());
    let nb_r = spirv_opt_v5::lca_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id, &mut sb).unwrap();
    let ht_need = (ni * 2).next_power_of_two();
    let (mut ht, mut gn, mut gr, mut gc, mut gh, mut gt, mut inext) = (
        vec![NONE; ht_need], vec![0u32; ni], vec![0u32; ni], vec![0u32; ni],
        vec![0u32; ni], vec![0u32; ni], vec![0u32; ni],
    );
    let nm = matched_lca_groups(
        ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id,
        &mut sm, &mut ht, &mut gn, &mut gr, &mut gc, &mut gh, &mut gt, &mut inext,
    );
    assert_eq!(nl, nb_r); assert_eq!(nl, nm);
    assert_eq!(&ll[..], &sb.out_lca[..nb_r]); assert_eq!(&lc[..], &sb.out_chosen[..nb_r]);
    assert_eq!(&sb.out_off[..=nb_r], &sm.out_off[..=nm]);
    assert_eq!(&sb.out_chosen[..nb_r], &sm.out_chosen[..nm]);
    let t_live = bench_ms(7, || live_lca_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id));
    let t_mat = bench_ms(15, || matched_lca_groups(
        ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id,
        &mut sm, &mut ht, &mut gn, &mut gr, &mut gc, &mut gh, &mut gt, &mut inext,
    ));
    let t_bld = bench_ms(15, || spirv_opt_v5::lca_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &ss, &se, &nest_id, &mut sb));
    println!("v5_lca_groups      : Live={t_live:6.3} ms | Matched={t_mat:6.3} ms | Blood={t_bld:6.3} ms | vsLive={:.2}x | vsMat={:.2}x (ndup={nb_r})", t_live / t_bld, t_mat / t_bld);

    // 2. licm_loop_scan
    let mut lsc = LicmLoopScratch::default();
    let l_live = live_licm_loop_scan(nb, &pred_off, &pred_dst, &succ_off, &succ_dst, &idom, &reach, &ss, &se, &loop_after, &pre_br_tgt, &blk_tk, &blk_tm);
    let l_bld = spirv_opt_v5::licm_loop_scan(nb, &pred_off, &pred_dst, &succ_off, &succ_dst, &idom, &reach, &ss, &se, &euler_blk, &loop_after, &pre_br_tgt, &blk_tk, &blk_tm, &mut lsc).unwrap();
    assert_eq!(l_live, l_bld);
    let t_live = bench_ms(15, || live_licm_loop_scan(nb, &pred_off, &pred_dst, &succ_off, &succ_dst, &idom, &reach, &ss, &se, &loop_after, &pre_br_tgt, &blk_tk, &blk_tm));
    let t_bld = bench_ms(30, || spirv_opt_v5::licm_loop_scan(nb, &pred_off, &pred_dst, &succ_off, &succ_dst, &idom, &reach, &ss, &se, &euler_blk, &loop_after, &pre_br_tgt, &blk_tk, &blk_tm, &mut lsc));
    println!("v5_licm_loop_scan  : Live={t_live:6.3} ms | Matched=   n/a ms | Blood={t_bld:6.3} ms | vsLive={:.2}x (loops={l_bld})", t_live / t_bld);

    // 3. sink_build_uses
    let (mut uo1, mut c1, mut ub1, mut us1) = (vec![0u32; id_len + 1], vec![0u32; id_len], vec![0u32; args.len()], vec![0u32; args.len()]);
    let (mut uo2, mut c2, mut ub2, mut us2) = (vec![0u32; id_len + 1], vec![0u32; id_len], vec![0u32; args.len()], vec![0u32; args.len()]);
    let _lm = live_sink_build_uses(ni, &alive, &blk, &aoff, &args);
    let tm = matched_sink_build_uses(ni, id_len, &alive, &blk, &aoff, &args, &mut uo1, &mut c1, &mut ub1, &mut us1);
    let tb = spirv_opt_v5::sink_build_uses(ni, id_len, &alive, &blk, &aoff, &args, &mut uo2, &mut c2, &mut ub2, &mut us2).unwrap();
    assert_eq!(tm, tb); assert_eq!(uo1, uo2); assert_eq!(ub1, ub2); assert_eq!(us1, us2);
    let t_live = bench_ms(7, || live_sink_build_uses(ni, &alive, &blk, &aoff, &args));
    let t_mat = bench_ms(25, || matched_sink_build_uses(ni, id_len, &alive, &blk, &aoff, &args, &mut uo1, &mut c1, &mut ub1, &mut us1));
    let t_bld = bench_ms(25, || spirv_opt_v5::sink_build_uses(ni, id_len, &alive, &blk, &aoff, &args, &mut uo2, &mut c2, &mut ub2, &mut us2));
    println!("v5_sink_build_uses : Live={t_live:6.3} ms | Matched={t_mat:6.3} ms | Blood={t_bld:6.3} ms | vsLive={:.2}x | vsMat={:.2}x (tot={tb})", t_live / t_bld, t_mat / t_bld);

    // 4. rewrite_ids
    let (mut ids1, mut ids2) = (args.clone(), args.clone());
    let cm = matched_rewrite_ids(ids1.len(), &alias, &mut ids1);
    let cb = spirv_opt_v5::rewrite_ids(ids2.len(), &alias, &mut ids2).unwrap();
    assert_eq!(cm, cb); assert_eq!(ids1, ids2);
    let t_mat = bench_ms(30, || { ids1.copy_from_slice(&args); matched_rewrite_ids(ids1.len(), &alias, &mut ids1) });
    let t_bld = bench_ms(30, || { ids2.copy_from_slice(&args); spirv_opt_v5::rewrite_ids(ids2.len(), &alias, &mut ids2) });
    println!("v5_rewrite_ids     : Live=   n/a ms | Matched={t_mat:6.3} ms | Blood={t_bld:6.3} ms | vsMat={:.2}x (chg={cb})", t_mat / t_bld);
}
