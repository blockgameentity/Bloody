//! Parity and edge-case tests for `victory_blood::spirv_opt_v7`.

use victory_blood::spirv_opt_v7::{self, NONE_U32, V7Scratch};

#[test]
fn fill_and_copy_u32_avx2_exact() {
    if !spirv_opt_v7::supported() {
        return;
    }
    for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 127, 1024, 4099] {
        let mut dst = vec![0xdead_beefu32; n + 5];
        assert!(spirv_opt_v7::fill_u32(&mut dst, 0x1234_5678, n));
        assert!(dst[..n].iter().all(|&x| x == 0x1234_5678));
        assert!(dst[n..].iter().all(|&x| x == 0xdead_beef));

        let src: Vec<u32> = (0..n + 7).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let mut out = vec![0u32; n + 9];
        assert!(spirv_opt_v7::copy_u32(&src, 3, &mut out, 4, n));
        assert_eq!(&out[4..4 + n], &src[3..3 + n]);
        assert!(out[..4].iter().all(|&x| x == 0));
        assert!(out[4 + n..].iter().all(|&x| x == 0));
    }
    let mut small = [0u32; 4];
    assert!(!spirv_opt_v7::fill_u32(&mut small, 1, 5));
    assert!(!spirv_opt_v7::copy_u32(&[1, 2], 1, &mut small, 0, 2));
}

fn push_inst(w: &mut Vec<u32>, op: u32, ops: &[u32]) {
    w.push((((ops.len() + 1) as u32) << 16) | op);
    w.extend_from_slice(ops);
}

#[test]
fn parse_cfg_group_and_rewrite_synthetic() {
    if !spirv_opt_v7::supported() {
        return;
    }
    // Two identical IAdd instructions in sibling branches (commutative order swapped).
    let mut w = vec![0x0723_0203u32, 0x0001_0400, 0, 64, 0];
    push_inst(&mut w, 20, &[1]); // TypeBool %1
    push_inst(&mut w, 21, &[2, 32, 0]); // TypeInt u32 %2
    push_inst(&mut w, 33, &[3, 2]); // TypeFunction %3 ()->u32
    push_inst(&mut w, 54, &[2, 4, 0, 3]); // Function %4
    push_inst(&mut w, 248, &[10]); // Label %10 (entry)
    push_inst(&mut w, 247, &[13, 0]); // SelectionMerge %13
    push_inst(&mut w, 250, &[5, 11, 12]); // BranchConditional
    push_inst(&mut w, 248, &[11]); // Label %11
    push_inst(&mut w, 128, &[2, 20, 6, 7]); // IAdd %20 = %6 + %7
    push_inst(&mut w, 249, &[13]);
    push_inst(&mut w, 248, &[12]); // Label %12
    push_inst(&mut w, 128, &[2, 21, 7, 6]); // IAdd %21 = %7 + %6 (commuted!)
    push_inst(&mut w, 249, &[13]);
    push_inst(&mut w, 248, &[13]); // Label %13
    push_inst(&mut w, 245, &[2, 22, 20, 11, 21, 12]); // Phi %22
    push_inst(&mut w, 254, &[22]); // ReturnValue
    push_inst(&mut w, 56, &[]); // FunctionEnd

    let mut op_class = vec![0u8; 65536];
    for op in [20, 21, 33, 54] {
        op_class[op] = 0x01 | 0x02;
    }
    op_class[128] = 0x01 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40;
    op_class[245] = 0x01 | 0x04;
    for op in [56, 247, 248, 249, 250, 254] {
        op_class[op] = 0x01;
    }
    let mut op_use = vec![0u32; 65536];
    op_use[128] = (1 << 8) | 2; // ALL_FROM(2)
    op_use[245] = 5 << 8; // PHI
    op_use[250] = (2 << 8) | (1 << 4); // RANGE(0, 1)
    op_use[254] = (2 << 8) | (1 << 4); // RANGE(0, 1)

    let mut sc = V7Scratch { words: w, ..Default::default() };
    let bound = 64;
    sc.reserve_module(sc.words.len(), bound);
    assert_eq!(spirv_opt_v7::parse_module(&mut sc, &op_class, bound, 1), Some(true));
    assert_eq!(sc.out_meta[3], 1); // 1 function
    let (fs, fe) = (sc.fn_start[0], sc.fn_end[0]);
    sc.reserve_fn(16, 32, sc.words.len());
    let nb = spirv_opt_v7::build_fn_blocks(&mut sc, &op_class, fs, fe, bound).unwrap();
    assert_eq!(nb, 4);

    let mut pos = 0usize;
    for b in 0..nb {
        sc.blk_off[b] = pos as u32;
        for idx in (sc.blk_bs[b] as usize + 1)..(sc.blk_be[b] as usize) {
            sc.blk_insts[pos] = idx as u32;
            pos += 1;
        }
        sc.blk_end[b] = pos as u32;
        sc.idom[b] = 0; // reachable
    }
    sc.alias[..bound].fill(NONE_U32);
    sc.reserve_group(pos);
    let nc = spirv_opt_v7::group_exprs(&mut sc, 0, nb, 0, false, &op_class).unwrap();
    assert_eq!(nc, 1);
    let g = sc.cand_grps[0] as usize;
    assert_eq!(sc.grp_cnt[g], 2);
    let o0 = sc.grp_head[g] as usize;
    let o1 = sc.occ_next[o0] as usize;
    assert_eq!(sc.occ_res[o0], 20);
    assert_eq!(sc.occ_res[o1], 21);

    sc.alias[21] = 20;
    assert_eq!(spirv_opt_v7::rewrite_all(&mut sc, nb, &op_use), Some(0));
    let phi_idx = sc.blk_insts[sc.blk_off[3] as usize] as usize;
    let phi_at = sc.inst_at[phi_idx] as usize;
    assert_eq!(sc.words[phi_at + 3], 20);
    assert_eq!(sc.words[phi_at + 5], 20);
}

#[test]
#[ignore = "3-way microbench pinned core 0"]
fn bench_v7_fill_copy_3way() {
    use std::time::Instant;
    if !spirv_opt_v7::supported() {
        return;
    }
    let n = 603_455usize;
    let iters = 200u32;
    let src: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
    let mut dst_a = vec![0u32; n];
    let mut dst_b = vec![0u32; n];

    let t0 = Instant::now();
    for _ in 0..iters {
        dst_a.fill(0xffff_ffff);
        dst_b.copy_from_slice(&src);
        std::hint::black_box((&dst_a[0], &dst_b[n - 1]));
    }
    let dt_rust = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = spirv_opt_v7::fill_u32(&mut dst_a, 0xffff_ffff, n);
        let _ = spirv_opt_v7::copy_u32(&src, 0, &mut dst_b, 0, n);
        std::hint::black_box((&dst_a[0], &dst_b[n - 1]));
    }
    let dt_blood = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(dst_b, src);
    eprintln!("fill+copy ({n} words x {iters}): safe_rust={dt_rust:.2}ms blood_avx2={dt_blood:.2}ms ({:.2}x)", dt_rust / dt_blood.max(0.01));
}
