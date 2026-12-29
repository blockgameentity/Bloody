//! Parity and edge-case tests for `victory_blood::spirv_opt_v8` (W8-12).

use victory_blood::spirv_opt_v8::{self, NONE_U32};

#[test]
fn fmo_avail_fixpoint_parity() {
    if !spirv_opt_v8::supported() {
        return;
    }
    // Diamond CFG: 0 -> {1, 2} -> 3; 5 vars across u32x8 + scalar tail (nv=11).
    let (nb, nv, bound) = (4usize, 11usize, 32usize);
    let rpo = [0u32, 1, 2, 3];
    let pred_off = [0u32, 0, 1, 2, 4];
    let pred_dst = [0u32, 0, 1, 2];
    let succ_off = [0u32, 2, 3, 4, 4];
    let succ_dst = [1u32, 2, 3, 3];
    let mut entry_init = vec![0u32; nv];
    entry_init[0] = 10; // global param init
    entry_init[9] = 11;
    let mut blk_kill = vec![0u8; nb * nv];
    let mut blk_gen = vec![0u32; nb * nv];
    // Block 1 & 2 both store %12 into var 1, and disagree on var 2 (%13 vs %14).
    blk_kill[nv + 1] = 1; blk_gen[nv + 1] = 12;
    blk_kill[2 * nv + 1] = 1; blk_gen[2 * nv + 1] = 12;
    blk_kill[nv + 2] = 1; blk_gen[nv + 2] = 13;
    blk_kill[2 * nv + 2] = 1; blk_gen[2 * nv + 2] = 14;
    // Block 0 defines %12 (dominates 3); %13 defined in 1, %14 in 2.
    let mut def_blk = vec![NONE_U32; bound];
    def_blk[12] = 0;
    def_blk[13] = 1;
    def_blk[14] = 2;
    // Euler tour: 0 dominates all; 1, 2, 3 are siblings.
    let tin = [0u32, 1, 2, 3];
    let tout = [4u32, 2, 3, 4];

    let mut state_out = vec![0u32; nb * nv];
    let mut visited = vec![0u8; nb];
    let mut dirty = vec![0u8; nb];
    let mut next_dirty = vec![0u8; nb];
    let mut cur = vec![0u32; nv];

    assert!(spirv_opt_v8::fmo_avail_fixpoint(
        nb, nv, bound, &rpo, &pred_off, &pred_dst, &succ_off, &succ_dst,
        &entry_init, &blk_kill, &blk_gen, &def_blk, &tin, &tout,
        &mut state_out, &mut visited, &mut dirty, &mut next_dirty, &mut cur,
    ));
    assert_eq!(visited, vec![1, 1, 1, 1]);
    assert_eq!(state_out[3 * nv], 10);
    assert_eq!(state_out[3 * nv + 1], 12);
    assert_eq!(state_out[3 * nv + 2], 0);
    assert_eq!(state_out[3 * nv + 9], 11);
}

#[test]
fn fmo_dse_live_parity() {
    if !spirv_opt_v8::supported() {
        return;
    }
    // 4-block diamond with loop back-edge 3 -> 1, wlen = 6 (AVX2 u64x4 + 2 tail).
    let (nb, wlen) = (4usize, 6usize);
    let succ_off = [0u32, 2, 3, 4, 5];
    let succ_dst = [1u32, 2, 3, 3, 1];
    let pred_off = [0u32, 0, 2, 3, 5];
    let pred_dst = [0u32, 3, 0, 1, 2];
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    gen_live[3 * wlen] = 0x101;
    gen_live[3 * wlen + 5] = 0x8000_0000_0000_0001;
    kill[wlen] = 0x001; // kills bit 0 in block 1
    let mut live_in = vec![0u64; nb * wlen];
    let mut dirty = vec![0u8; nb];
    let mut next_dirty = vec![0u8; nb];

    assert!(spirv_opt_v8::fmo_dse_live(
        nb, wlen, &succ_off, &succ_dst, &pred_off, &pred_dst,
        &gen_live, &kill, &mut live_in, &mut dirty, &mut next_dirty,
    ));
    assert_eq!(live_in[wlen], 0x100);
    assert_eq!(live_in[2 * wlen], 0x101);
    assert_eq!(live_in[0], 0x101);
    assert_eq!(live_in[5], 0x8000_0000_0000_0001);
}

#[test]
fn remat_live_out_and_choose_scan_parity() {
    if !spirv_opt_v8::supported() {
        return;
    }
    // 2 blocks: b0 defines v0, v1; b1 uses v0 (not v1). wlen = 5.
    let (nb, words, nvals, n_nodes) = (2usize, 5usize, 300usize, 3usize);
    let blk_start = [0u32, 2];
    let blk_end = [2u32, 3];
    let node_def = [0u32, 1, NONE_U32];
    let node_use_off = [0u32, 0, 0];
    let node_use_len = [0u32, 0, 2];
    let uses_pool = [0u32, 290]; // v0 and v290 (tail word!)
    let phi_off = [0u32, 0, 0];
    let phi_dst: Vec<u32> = Vec::new();
    let pred_off = [0u32, 0, 1];
    let pred_dst = [0u32];
    let mut map = vec![NONE_U32; nvals];
    map[0] = 0;
    map[1] = 1;
    map[290] = 290;
    let moving = vec![0u8; nvals];
    let mut used = vec![0u64; nb * words];
    let mut defined = vec![0u64; nb * words];
    let mut live_out = vec![0u64; nb * words];
    let mut block_in = vec![0u64; words];
    let mut queued = vec![0u8; nb];
    let mut work = vec![0u32; nb];

    assert!(spirv_opt_v8::remat_live_out(
        nb, words, nvals, n_nodes,
        &blk_start, &blk_end, &node_def, &node_use_off, &node_use_len, &uses_pool,
        &phi_off, &phi_dst, &pred_off, &pred_dst, &map, &moving,
        &mut used, &mut defined, &mut live_out, &mut block_in, &mut queued, &mut work,
    ));
    assert_eq!(live_out[0] & 1, 1);
    assert_eq!(live_out[0] & 2, 0);
    assert_eq!((live_out[4] >> (290 - 256)) & 1, 1);

    // Choose scan: cand 0 at node 0 wants v0 (live) and v1 (dead at node 2).
    let head = [NONE_U32, NONE_U32, 0u32];
    let list_cand = [0u32];
    let list_next = [NONE_U32];
    let cand_node = [2u32];
    let mut live = vec![0u64; words];
    let mut bad = vec![0u8; 1];
    assert!(spirv_opt_v8::remat_choose_scan(
        nb, words, nvals, n_nodes, 1,
        &blk_start, &blk_end, &node_def, &node_use_off, &node_use_len, &uses_pool,
        &map, &moving, &live_out, &head, &list_cand, &list_next, &cand_node,
        &mut live, &mut bad,
    ));
    assert_eq!(bad, vec![0]);
}

#[test]
#[ignore = "3-way pinned-core kernel benchmark"]
fn bench_v8_3way() {
    use std::time::Instant;
    if !spirv_opt_v8::supported() {
        return;
    }
    // Realistic 19f092b5-scale CFG: nb=8933 linear/diamond mesh with back-edges.
    let nb = 8933usize;
    let nv = 128usize;
    let bound = 64usize;
    let rpo: Vec<u32> = (0..nb as u32).collect();
    let mut pred_off = vec![0u32; nb + 1];
    let mut pred_dst = Vec::with_capacity(nb * 2);
    let mut succ_off = vec![0u32; nb + 1];
    let mut succ_dst = Vec::with_capacity(nb * 2);
    for b in 0..nb {
        pred_off[b] = pred_dst.len() as u32;
        if b > 0 { pred_dst.push((b - 1) as u32); }
        if b > 3 && b % 7 == 0 { pred_dst.push((b - 3) as u32); }
        succ_off[b] = succ_dst.len() as u32;
        if b + 1 < nb { succ_dst.push((b + 1) as u32); }
        if b + 3 < nb && (b + 3) % 7 == 0 { succ_dst.push((b + 3) as u32); }
    }
    pred_off[nb] = pred_dst.len() as u32;
    succ_off[nb] = succ_dst.len() as u32;

    // 1. fmo_avail_fixpoint: nb=8933, nv=128
    let mut entry_init = vec![0u32; nv];
    entry_init[0] = 10;
    let mut blk_kill = vec![0u8; nb * nv];
    let mut blk_gen = vec![0u32; nb * nv];
    for b in (0..nb).step_by(5) {
        let k = (b * 3) % nv;
        blk_kill[b * nv + k] = 1;
        blk_gen[b * nv + k] = 10 + (b % 20) as u32;
    }
    let def_blk = vec![NONE_U32; bound];
    let tin: Vec<u32> = (0..nb as u32).collect();
    let tout: Vec<u32> = (1..=nb as u32).collect();
    let mut state_a = vec![0u32; nb * nv];
    let mut state_b = vec![0u32; nb * nv];
    let mut visited = vec![0u8; nb];
    let mut dirty = vec![0u8; nb];
    let mut next_dirty = vec![0u8; nb];
    let mut cur = vec![0u32; nv];

    let iters = 5;
    let t0 = Instant::now();
    for _ in 0..iters {
        state_a.fill(NONE_U32);
        visited.fill(0);
        dirty.fill(1);
        let mut chg = true;
        while chg {
            chg = false;
            next_dirty.fill(0);
            for b in 0..nb {
                if dirty[b] == 0 && visited[b] != 0 { continue; }
                if b == 0 {
                    cur.copy_from_slice(&entry_init);
                } else {
                    cur.fill(NONE_U32);
                    for &pu in &pred_dst[pred_off[b] as usize..pred_off[b + 1] as usize] {
                        let p = pu as usize;
                        if visited[p] == 0 { continue; }
                        let off = p * nv;
                        for k in 0..nv {
                            let pv = state_a[off + k];
                            if pv == 0 { cur[k] = 0; }
                            else if cur[k] == NONE_U32 { cur[k] = pv; }
                            else if cur[k] != pv { cur[k] = 0; }
                        }
                    }
                    for v in &mut cur { if *v == NONE_U32 { *v = 0; } }
                }
                let off = b * nv;
                for k in 0..nv {
                    if blk_kill[off + k] != 0 || (cur[k] == 0 && blk_gen[off + k] != 0) {
                        cur[k] = blk_gen[off + k];
                    }
                }
                if visited[b] == 0 || state_a[off..off + nv] != cur[..] {
                    state_a[off..off + nv].copy_from_slice(&cur);
                    visited[b] = 1;
                    chg = true;
                    for &su in &succ_dst[succ_off[b] as usize..succ_off[b + 1] as usize] {
                        next_dirty[su as usize] = 1;
                    }
                }
            }
            std::mem::swap(&mut dirty, &mut next_dirty);
        }
        std::hint::black_box(state_a[nb * nv - 1]);
    }
    let dt_rust = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..iters {
        assert!(spirv_opt_v8::fmo_avail_fixpoint(
            nb, nv, bound, &rpo, &pred_off, &pred_dst, &succ_off, &succ_dst,
            &entry_init, &blk_kill, &blk_gen, &def_blk, &tin, &tout,
            &mut state_b, &mut visited, &mut dirty, &mut next_dirty, &mut cur,
        ));
        std::hint::black_box(state_b[nb * nv - 1]);
    }
    let dt_blood = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(state_a, state_b, "fmo_avail_fixpoint mismatch");
    eprintln!("fmo_avail_fixpoint (nb={nb} nv={nv} x{iters}): rust={dt_rust:.2}ms blood_v8={dt_blood:.2}ms ({:.2}x)", dt_rust / dt_blood.max(0.01));

    // 2. fmo_dse_live: nb=8933, wlen=4
    let wlen = 4usize;
    let mut gen_live = vec![0u64; nb * wlen];
    let mut kill = vec![0u64; nb * wlen];
    for b in (0..nb).step_by(3) {
        gen_live[b * wlen + (b % wlen)] = 1u64 << (b % 64);
        kill[b * wlen + ((b + 1) % wlen)] = 1u64 << ((b + 7) % 64);
    }
    let mut live_a = vec![0u64; nb * wlen];
    let mut live_b = vec![0u64; nb * wlen];
    let iters_dse = 20;
    let t2 = Instant::now();
    for _ in 0..iters_dse {
        live_a.fill(0);
        dirty.fill(1);
        let mut chg = true;
        while chg {
            chg = false;
            next_dirty.fill(0);
            for b in (0..nb).rev() {
                if dirty[b] == 0 { continue; }
                let off = b * wlen;
                let mut b_chg = false;
                for w in 0..wlen {
                    let mut out_w = 0u64;
                    for &su in &succ_dst[succ_off[b] as usize..succ_off[b + 1] as usize] {
                        out_w |= live_a[su as usize * wlen + w];
                    }
                    let v = gen_live[off + w] | (out_w & !kill[off + w]);
                    if v != live_a[off + w] { live_a[off + w] = v; b_chg = true; }
                }
                if b_chg {
                    chg = true;
                    for &pu in &pred_dst[pred_off[b] as usize..pred_off[b + 1] as usize] {
                        next_dirty[pu as usize] = 1;
                    }
                }
            }
            std::mem::swap(&mut dirty, &mut next_dirty);
        }
        std::hint::black_box(live_a[0]);
    }
    let dt_dse_rust = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    for _ in 0..iters_dse {
        assert!(spirv_opt_v8::fmo_dse_live(
            nb, wlen, &succ_off, &succ_dst, &pred_off, &pred_dst,
            &gen_live, &kill, &mut live_b, &mut dirty, &mut next_dirty,
        ));
        std::hint::black_box(live_b[0]);
    }
    let dt_dse_blood = t3.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(live_a, live_b, "fmo_dse_live mismatch");
    eprintln!("fmo_dse_live (nb={nb} wlen={wlen} x{iters_dse}): rust={dt_dse_rust:.2}ms blood_v8={dt_dse_blood:.2}ms ({:.2}x)", dt_dse_rust / dt_dse_blood.max(0.01));
}
