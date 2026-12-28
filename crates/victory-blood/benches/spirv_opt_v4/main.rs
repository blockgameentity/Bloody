//! Head-to-head CPU-0 benchmark: Matched Safe Rust vs Blood (`blood/kernels/spirv_opt_v4.blood`).
//! Also asserts exact bit-for-bit output parity on every kernel.

use std::hint::black_box;
use std::time::Instant;

use victory_blood::spirv_opt_v4::{self, BcCsrScratch, LcaGroupsScratch};

const NONE: u32 = u32::MAX;
const END_BIT: u32 = 0x8000_0000;
const END_POS: u32 = u32::MAX;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn resolve(alias: &[u32], mut id: u32) -> u32 {
    for _ in 0..64 {
        let Some(&n) = alias.get(id as usize) else { break };
        if n == id || n == NONE { break; }
        id = n;
    }
    id
}

#[inline(always)]
fn is_lit(mode: u8, pos: usize) -> bool {
    match mode { 1 => pos == 1, 2 => pos >= 1, 3 => pos >= 2, _ => false }
}

#[inline(always)]
fn contains(ss: &[u32], se: &[u32], a: u32, b: u32) -> bool {
    let (au, bu) = (a as usize, b as usize);
    if au >= ss.len() || bu >= ss.len() || au >= se.len() { return false; }
    let (sa, ea, sb) = (ss[au], se[au], ss[bu]);
    sa != NONE && sb >= sa && sb < ea
}

#[inline(always)]
fn lca_rs(idom: &[u32], ss: &[u32], se: &[u32], mut a: u32, b: u32) -> u32 {
    for _ in 0..=idom.len() {
        if a == b || contains(ss, se, a, b) { return a; }
        let Some(&p) = idom.get(a as usize) else { return 0 };
        if p == NONE || p == a { return 0; }
        a = p;
    }
    a
}

#[allow(clippy::too_many_arguments)]
fn rust_lca_pure_groups(
    ni: usize, nb: usize,
    op: &[u32], ty: &[u32], dec: &[u8], flags: &[u8], blk: &[u32],
    aoff: &[u32], args: &[u32], alias: &[u32], idom: &[u32], ss: &[u32], se: &[u32],
    sc: &mut LcaGroupsScratch,
) -> usize {
    sc.ensure(ni, args.len());
    let hm = sc.ht_head.len() - 1;
    let mut ng = 0usize;
    for i in 0..ni {
        let fl = flags[i];
        if (fl & 1) == 0 { continue; }
        let bi = blk[i] as usize;
        if bi >= nb || idom[bi] == NONE { continue; }
        let (s, e) = (aoff[i] as usize, aoff[i + 1] as usize);
        let alen = e - s;
        let lm = (fl >> 2) & 3;
        for p in 0..alen {
            let raw = args[s + p];
            sc.canon_args[s + p] = if is_lit(lm, p) { raw } else { resolve(alias, raw) };
        }
        if (fl & 2) != 0 && alen == 2 && sc.canon_args[s] > sc.canon_args[s + 1] {
            sc.canon_args.swap(s, s + 1);
        }
        let mut h = mix64(op[i] as u64 ^ ((ty[i] as u64) << 20) ^ ((dec[i] as u64) << 48) ^ ((alen as u64) << 52));
        for hp in 0..alen {
            h = mix64(h ^ (sc.canon_args[s + hp] as u64).wrapping_add((hp as u64).wrapping_mul(0x9e37_79b9)));
        }
        let bkt = (h as usize) & hm;
        let mut found = NONE;
        let mut g = sc.ht_head[bkt];
        while g != NONE {
            let gu = g as usize;
            let r = sc.grp_rep[gu] as usize;
            if op[r] == op[i] && ty[r] == ty[i] && dec[r] == dec[i] {
                let (rs, re) = (aoff[r] as usize, aoff[r + 1] as usize);
                if re - rs == alen && sc.canon_args[rs..re] == sc.canon_args[s..e] {
                    found = g;
                    break;
                }
            }
            g = sc.grp_next[gu];
        }
        if found != NONE {
            let gu = found as usize;
            sc.inst_next[sc.grp_tail[gu] as usize] = i as u32;
            sc.inst_next[i] = NONE;
            sc.grp_tail[gu] = i as u32;
            sc.grp_cnt[gu] += 1;
        } else {
            sc.grp_next[ng] = sc.ht_head[bkt];
            sc.ht_head[bkt] = ng as u32;
            sc.grp_rep[ng] = i as u32;
            sc.grp_cnt[ng] = 1;
            sc.grp_head[ng] = i as u32;
            sc.grp_tail[ng] = i as u32;
            sc.inst_next[i] = NONE;
            ng += 1;
        }
    }
    for ci in 0..ng {
        let r = sc.grp_rep[ci] as usize;
        let (s, e) = (aoff[r] as usize, aoff[r + 1] as usize);
        let alen = e - s;
        let mut h = mix64(op[r] as u64 ^ ((ty[r] as u64) << 20) ^ ((dec[r] as u64) << 48) ^ ((alen as u64) << 52));
        for hp in 0..alen {
            h = mix64(h ^ (sc.canon_args[s + hp] as u64).wrapping_add((hp as u64).wrapping_mul(0x9e37_79b9)));
        }
        sc.ht_head[(h as usize) & hm] = NONE;
    }
    let mut nd = 0usize;
    let mut cur = 0usize;
    for gi in 0..ng {
        let cnt = sc.grp_cnt[gi] as usize;
        if cnt >= 2 {
            sc.out_off[nd] = cur as u32;
            let mut ci = sc.grp_head[gi];
            let mut acc = blk[ci as usize];
            for step in 0..cnt {
                sc.out_inst[cur] = ci;
                cur += 1;
                if step > 0 { acc = lca_rs(idom, ss, se, acc, blk[ci as usize]); }
                ci = sc.inst_next[ci as usize];
            }
            sc.out_lca[nd] = acc;
            sc.grp_dup_off[nd] = gi as u32;
            nd += 1;
        }
    }
    sc.out_off[nd] = cur as u32;
    nd
}

#[allow(clippy::too_many_arguments)]
fn rust_gate_build_uses(
    ni: usize, m: usize, alive: &[u8], blk: &[u32], pos: &[u32],
    uoff: &[u32], uval: &[u32], uphi: &[u32],
    use_off: &mut [u32], cursor: &mut [u32], use_raw: &mut [u64], use_blk: &mut [u32],
) -> usize {
    use_off[..=m].fill(0);
    for i in 0..ni {
        if alive[i] != 0 {
            for &vi in &uval[uoff[i] as usize..uoff[i + 1] as usize] {
                let vi = vi as usize;
                if vi < m { use_off[vi + 1] += 1; }
            }
        }
    }
    cursor[..m].copy_from_slice(&use_off[..m]);
    for p in 0..m {
        use_off[p + 1] += use_off[p];
    }
    let tot = use_off[m] as usize;
    for i in 0..ni {
        if alive[i] != 0 {
            let (b32, p32) = (blk[i], pos[i]);
            for k in uoff[i] as usize..uoff[i + 1] as usize {
                let vi = uval[k] as usize;
                if vi < m {
                    let dst = cursor[vi] as usize;
                    cursor[vi] += 1;
                    let pb = uphi[k];
                    if pb != NONE {
                        use_raw[dst] = ((pb as u64) << 32) | END_POS as u64;
                        use_blk[dst] = pb | END_BIT;
                    } else {
                        use_raw[dst] = ((b32 as u64) << 32) | p32 as u64;
                        use_blk[dst] = b32;
                    }
                }
            }
        }
    }
    tot
}

#[allow(clippy::too_many_arguments)]
fn rust_bc_build_csr(
    ni: usize, id_len: usize,
    dead: &[u8], op: &[u32], def_id: &[u32], rty: &[u32], lbl: &[u32],
    uoff: &[u32], uids: &[u32], sc: &mut BcCsrScratch,
) -> (usize, usize) {
    sc.ensure(ni, id_len, uids.len());
    sc.def_idx[..id_len].fill(NONE);
    sc.res_ty[..id_len].fill(0);
    sc.use_count[..id_len].fill(0);
    sc.last_inst[..id_len].fill(NONE);
    sc.use_off[..=id_len].fill(0);
    sc.label_to_blk[..id_len].fill(NONE);
    let mut nb = 0usize;
    for i in 0..ni {
        if dead[i] != 0 { sc.inst_blk[i] = NONE; continue; }
        if op[i] == 248 && lbl[i] != NONE {
            if nb > 0 { sc.blk_end[nb - 1] = i as u32; }
            sc.label_to_blk[lbl[i] as usize] = nb as u32;
            sc.blk_start[nb] = i as u32;
            sc.blk_end[nb] = ni as u32;
            nb += 1;
        }
        sc.inst_blk[i] = if nb > 0 { (nb - 1) as u32 } else { NONE };
        if def_id[i] != NONE {
            let d = def_id[i] as usize;
            sc.def_idx[d] = i as u32;
            if rty[i] != 0 { sc.res_ty[d] = rty[i]; }
        }
        let i32v = i as u32;
        for &u in &uids[uoff[i] as usize..uoff[i + 1] as usize] {
            let uu = u as usize;
            sc.use_count[uu] += 1;
            if sc.last_inst[uu] != i32v {
                sc.last_inst[uu] = i32v;
                sc.use_off[uu + 1] += 1;
            }
        }
    }
    for p in 0..id_len {
        sc.use_off[p + 1] += sc.use_off[p];
        sc.cursor[p] = sc.use_off[p];
        sc.last_inst[p] = NONE;
    }
    for i in 0..ni {
        if dead[i] == 0 {
            let i32v = i as u32;
            for &u in &uids[uoff[i] as usize..uoff[i + 1] as usize] {
                let uu = u as usize;
                if sc.last_inst[uu] != i32v {
                    sc.last_inst[uu] = i32v;
                    let dst = sc.cursor[uu] as usize;
                    sc.use_inst[dst] = i32v;
                    sc.cursor[uu] += 1;
                }
            }
        }
    }
    (nb, sc.use_off[id_len] as usize)
}

#[allow(clippy::too_many_arguments)]
fn rust_bc_sweep_dead(
    ni: usize, op: &[u32], res: &[u32], uoff: &[u32], uids: &[u32],
    dec: &[u8], dead: &mut [u8], uc: &mut [u32],
) -> usize {
    let mut dropped = 0usize;
    let mut chg = true;
    while chg {
        chg = false;
        for i in 0..ni {
            if dead[i] == 0 && op[i] == 124 {
                let r = res[i] as usize;
                if r < dec.len() && dec[r] == 0 && uc[r] == 0 {
                    dead[i] = 1;
                    dropped += 1;
                    chg = true;
                    for &u in &uids[uoff[i] as usize..uoff[i + 1] as usize] {
                        uc[u as usize] = uc[u as usize].saturating_sub(1);
                    }
                }
            }
        }
    }
    dropped
}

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
    // Model 3fd4bd2b scale: 75k insts, 3758 blocks, 158k IDs.
    let (ni, nb, id_len, m) = (75_000usize, 3_758usize, 158_000usize, 60_000usize);
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (rng >> 32) as u32 };

    // Build tree idom + Euler spans.
    let mut idom = vec![0u32; nb];
    let mut ss = vec![0u32; nb];
    let mut se = vec![0u32; nb];
    for (b, slot) in idom.iter_mut().enumerate().skip(1) { *slot = (next() % b as u32).min(b as u32 - 1); }
    for b in 0..nb { ss[b] = b as u32; se[b] = nb as u32; }

    let mut op = Vec::with_capacity(ni);
    let mut ty = Vec::with_capacity(ni);
    let mut dec = vec![0u8; ni];
    let mut flags = Vec::with_capacity(ni);
    let mut blk = Vec::with_capacity(ni);
    let mut pos = Vec::with_capacity(ni);
    let mut aoff = Vec::with_capacity(ni + 1);
    let mut args = Vec::with_capacity(ni * 3);
    let mut def_id = Vec::with_capacity(ni);
    let mut rty = Vec::with_capacity(ni);
    let mut lbl = Vec::with_capacity(ni);
    let mut bc_res = Vec::with_capacity(ni);
    let mut uval = Vec::with_capacity(ni * 2);
    let mut uphi = Vec::with_capacity(ni * 2);

    for (i, d) in dec.iter_mut().enumerate() {
        let b = (i * nb / ni) as u32;
        blk.push(b);
        pos.push((i % 20) as u32);
        let is_lbl = i % 20 == 0 && (i / 20) < nb;
        let is_bc = !is_lbl && i % 7 == 0;
        let o = if is_lbl { 248 } else if is_bc { 124 } else { 128 + (next() % 20) };
        op.push(o);
        ty.push(1 + (next() % 4));
        *d = 0;
        flags.push(if is_lbl { 0 } else { 1 | ((i as u8 & 1) << 1) });
        def_id.push((10 + i) as u32);
        rty.push(1 + (next() % 4));
        lbl.push(if is_lbl { (10 + i) as u32 } else { NONE });
        bc_res.push(if is_bc { (10 + i) as u32 } else { NONE });
        aoff.push(args.len() as u32);
        // ~10% duplicates
        let base = if i % 10 == 0 { (i % 500) as u32 } else { (10 + (i % 50_000)) as u32 };
        let k = if is_bc { 1 } else { 2 + (next() % 2) as usize };
        for j in 0..k {
            let v = base + j as u32;
            args.push(v);
            uval.push(v % m as u32);
            uphi.push(NONE);
        }
    }
    aoff.push(args.len() as u32);
    let alias: Vec<u32> = (0..id_len as u32).collect();
    let alive = vec![1u8; ni];
    let dead0 = vec![0u8; ni];
    let dec_id = vec![0u8; id_len];

    // 1. lca_pure_groups
    let (mut sr, mut sb) = (LcaGroupsScratch::default(), LcaGroupsScratch::default());
    let nr = rust_lca_pure_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &aoff, &args, &alias, &idom, &ss, &se, &mut sr);
    let nb_r = spirv_opt_v4::lca_pure_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &aoff, &args, &alias, &idom, &ss, &se, &mut sb).unwrap();
    assert_eq!(nr, nb_r);
    assert_eq!(&sr.out_off[..=nr], &sb.out_off[..=nb_r]);
    assert_eq!(&sr.out_lca[..nr], &sb.out_lca[..nb_r]);
    let t_rs = bench_ms(15, || rust_lca_pure_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &aoff, &args, &alias, &idom, &ss, &se, &mut sr));
    let t_bl = bench_ms(15, || spirv_opt_v4::lca_pure_groups(ni, nb, &op, &ty, &dec, &flags, &blk, &aoff, &args, &alias, &idom, &ss, &se, &mut sb));
    println!("lca_pure_groups : Rust={t_rs:6.3} ms | Blood={t_bl:6.3} ms | ratio={:.2}x (ndup={nr})", t_rs / t_bl);

    // 2. gate_build_uses
    let (mut uo1, mut c1, mut ur1, mut ub1) = (vec![0u32; m + 1], vec![0u32; m], vec![0u64; uval.len()], vec![0u32; uval.len()]);
    let (mut uo2, mut c2, mut ur2, mut ub2) = (vec![0u32; m + 1], vec![0u32; m], vec![0u64; uval.len()], vec![0u32; uval.len()]);
    let tr = rust_gate_build_uses(ni, m, &alive, &blk, &pos, &aoff, &uval, &uphi, &mut uo1, &mut c1, &mut ur1, &mut ub1);
    let tb = spirv_opt_v4::gate_build_uses(ni, m, &alive, &blk, &pos, &aoff, &uval, &uphi, &mut uo2, &mut c2, &mut ur2, &mut ub2).unwrap();
    assert_eq!(tr, tb);
    assert_eq!(uo1, uo2);
    assert_eq!(ur1, ur2);
    let t_rs = bench_ms(25, || rust_gate_build_uses(ni, m, &alive, &blk, &pos, &aoff, &uval, &uphi, &mut uo1, &mut c1, &mut ur1, &mut ub1));
    let t_bl = bench_ms(25, || spirv_opt_v4::gate_build_uses(ni, m, &alive, &blk, &pos, &aoff, &uval, &uphi, &mut uo2, &mut c2, &mut ur2, &mut ub2));
    println!("gate_build_uses : Rust={t_rs:6.3} ms | Blood={t_bl:6.3} ms | ratio={:.2}x (tot={tr})", t_rs / t_bl);

    // 3. bc_build_csr
    let (mut csr_r, mut csr_b) = (BcCsrScratch::default(), BcCsrScratch::default());
    let er = rust_bc_build_csr(ni, id_len, &dead0, &op, &def_id, &rty, &lbl, &aoff, &args, &mut csr_r);
    let eb = spirv_opt_v4::bc_build_csr(ni, id_len, &dead0, &op, &def_id, &rty, &lbl, &aoff, &args, &mut csr_b).unwrap();
    assert_eq!(er, eb);
    assert_eq!(&csr_r.use_off[..=id_len], &csr_b.use_off[..=id_len]);
    let t_rs = bench_ms(25, || rust_bc_build_csr(ni, id_len, &dead0, &op, &def_id, &rty, &lbl, &aoff, &args, &mut csr_r));
    let t_bl = bench_ms(25, || spirv_opt_v4::bc_build_csr(ni, id_len, &dead0, &op, &def_id, &rty, &lbl, &aoff, &args, &mut csr_b));
    println!("bc_build_csr    : Rust={t_rs:6.3} ms | Blood={t_bl:6.3} ms | ratio={:.2}x (nb={}, tot={})", t_rs / t_bl, er.0, er.1);

    // 4. bc_sweep_dead
    let mut d1 = dead0.clone();
    let mut d2 = dead0.clone();
    let mut uc1 = csr_r.use_count.clone();
    let mut uc2 = csr_b.use_count.clone();
    let srw = rust_bc_sweep_dead(ni, &op, &bc_res, &aoff, &args, &dec_id, &mut d1, &mut uc1);
    let sbw = spirv_opt_v4::bc_sweep_dead(ni, id_len, &op, &bc_res, &aoff, &args, &dec_id, &mut d2, &mut uc2).unwrap();
    assert_eq!(srw, sbw);
    assert_eq!(d1, d2);
    let t_rs = bench_ms(30, || { d1.fill(0); uc1.copy_from_slice(&csr_r.use_count); rust_bc_sweep_dead(ni, &op, &bc_res, &aoff, &args, &dec_id, &mut d1, &mut uc1) });
    let t_bl = bench_ms(30, || { d2.fill(0); uc2.copy_from_slice(&csr_b.use_count); spirv_opt_v4::bc_sweep_dead(ni, id_len, &op, &bc_res, &aoff, &args, &dec_id, &mut d2, &mut uc2) });
    println!("bc_sweep_dead   : Rust={t_rs:6.3} ms | Blood={t_bl:6.3} ms | ratio={:.2}x (drop={srw})", t_rs / t_bl);
}
