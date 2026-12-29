//! Parity and edge-case tests for `victory_blood::spirv_opt_v5`.

use victory_blood::spirv_opt_v5::{self, LicmLoopScratch, MeshLcaScratch};

const NONE: u32 = u32::MAX;

#[test]
fn lca_groups_matches_min_pos_and_nest_filter() {
    // 4 blocks: 0 -> {1, 2}, and 3 in another nest.
    let nb = 4;
    let idom = [0u32, 0, 0, 0];
    let span_s = [0u32, 1, 2, 3];
    let span_e = [4u32, 2, 3, 4];
    let nest_id = [0u32, 0, 0, 1];
    // 3 identical pure ops: inst 0 in blk 1 pos 5, inst 1 in blk 2 pos 2 (should win min_pos!),
    // inst 2 in blk 3 pos 0 (different nest -> group rejected!).
    let op = [128u32, 128, 128];
    let ty = [1u32, 1, 1];
    let dec = [0u8, 0, 0];
    let flags = [3u8, 3, 3]; // alive + commutative
    let blk = [1u32, 2, 3];
    let pos = [5u32, 2, 0];
    let aoff = [0u32, 2, 4, 6];
    let args = [10u32, 20, 20, 10, 10, 20];
    let alias: Vec<u32> = (0..32).collect();
    let mut sc = MeshLcaScratch::default();

    // Cross-nest group must be filtered out.
    let nd = spirv_opt_v5::lca_groups(
        3, nb, &op, &ty, &dec, &flags, &blk, &pos, &aoff, &args, &alias, &idom, &span_s, &span_e, &nest_id, &mut sc,
    )
    .unwrap();
    assert_eq!(nd, 0);

    // Same-nest group picks inst 1 (pos 2 < pos 5) at LCA 0.
    let nd2 = spirv_opt_v5::lca_groups(
        2, nb, &op[..2], &ty[..2], &dec[..2], &flags[..2], &blk[..2], &pos[..2],
        &aoff[..3], &args[..4], &alias, &idom, &span_s, &span_e, &nest_id, &mut sc,
    )
    .unwrap();
    assert_eq!(nd2, 1);
    assert_eq!(sc.out_lca[0], 0);
    assert_eq!(sc.out_chosen[0], 1);
    assert_eq!(&sc.out_inst[..2], &[0, 1]);
}

#[test]
fn licm_loop_scan_and_collect_cands_transitive() {
    // 0 (pre) -> 1 (hdr, loop_after=3) -> 2 (body) -> 1, and 2 -> 3 (after)
    let nb = 4;
    let pred_off = [0u32, 0, 2, 3, 4];
    let pred_dst = [0u32, 2, 1, 2];
    let succ_off = [0u32, 1, 2, 4, 4];
    let succ_dst = [1u32, 2, 1, 3];
    let idom = [0u32, 0, 1, 2];
    let reach = [1u8, 1, 1, 1];
    let span_s = [0u32, 1, 2, 3];
    let span_e = [4u32, 3, 3, 4];
    let euler_blk = [0u32, 1, 2, 3];
    let loop_after = [NONE, 3, NONE, NONE];
    let pre_br_tgt = [1u32, NONE, NONE, NONE];
    let blk_tk = [1u8, 1, 0, 0];
    let blk_tm = [1u32, 2, NONE, NONE];
    let mut sc = LicmLoopScratch::default();
    let nl = spirv_opt_v5::licm_loop_scan(
        nb, &pred_off, &pred_dst, &succ_off, &succ_dst, &idom, &reach, &span_s, &span_e,
        &euler_blk, &loop_after, &pre_br_tgt, &blk_tk, &blk_tm, &mut sc,
    )
    .unwrap();
    assert_eq!(nl, 1);
    assert_eq!(sc.out_hdr[0], 1);
    assert_eq!(sc.out_pre[0], 0);
    assert_eq!(&sc.out_gb_dst[sc.out_gb_off[0] as usize..sc.out_gb_off[1] as usize], &[1, 2]);

    // Test transitive marking in `licm_collect_cands`: inst 0 (def 5, uses 1) -> inst 1 (def 6, uses 5).
    let blk_inst_off = [0u32, 0, 1, 2, 2];
    let blk_insts = [0u32, 1];
    let alive = [1u8, 1];
    let flags = [1u8, 1];
    let def_id = [5u32, 6];
    let aoff = [0u32, 1, 2];
    let args = [1u32, 5];
    let def_blk = [NONE, 0, NONE, NONE, NONE, 1, 2];
    let mut loop_def_mark = [0u32; 7];
    let mut inv_mark = [0u32; 7];
    let skip_mark = [0u32; 2];
    let mut out = [0u32; 2];
    let lb = &sc.out_lb_dst[sc.out_lb_off[0] as usize..sc.out_lb_off[1] as usize];
    assert!(spirv_opt_v5::licm_mark_defs(lb, &blk_inst_off, &blk_insts, &def_id, 1, &mut loop_def_mark));
    let gb = &sc.out_gb_dst[sc.out_gb_off[0] as usize..sc.out_gb_off[1] as usize];
    let nc = spirv_opt_v5::licm_collect_cands(
        gb, &blk_inst_off, &blk_insts, &alive, &flags, &def_id, &aoff, &args,
        &def_blk, &span_s, &span_e, 0, &loop_def_mark, 1, &mut inv_mark, 1, &skip_mark, 1, &mut out,
    )
    .unwrap();
    assert_eq!(nc, 2);
    assert_eq!(out, [0, 1]);
}

#[test]
fn sink_csr_and_check_uses_and_rewrite_ids() {
    let span_s = [0u32, 1, 2, 3];
    let span_e = [4u32, 2, 3, 4];
    let alive = [1u8, 1, 1];
    let blk = [0u32, 1, 2];
    let uoff = [0u32, 0, 1, 2];
    let uraw = [10u32, 11];
    let (mut use_off, mut cur, mut use_bi, mut slot) = (vec![0u32; 16], vec![0u32; 15], vec![0u32; 2], vec![0u32; 2]);
    let tot = spirv_opt_v5::sink_build_uses(3, 15, &alive, &blk, &uoff, &uraw, &mut use_off, &mut cur, &mut use_bi, &mut slot).unwrap();
    assert_eq!(tot, 2);
    assert_eq!(spirv_opt_v5::sink_check_uses(10, 0, 1, 2, &use_off, &use_bi, &span_s, &span_e), Some(1));
    assert_eq!(spirv_opt_v5::sink_check_uses(11, 0, 1, 2, &use_off, &use_bi, &span_s, &span_e), Some(2));
    // Move use of 10 into blk 0 (conflicts with `bi=0`).
    use_bi[slot[0] as usize] = 0;
    assert_eq!(spirv_opt_v5::sink_check_uses(10, 0, 1, 2, &use_off, &use_bi, &span_s, &span_e), None);

    // Chained alias resolution: 4 -> 3 -> 2 -> 2.
    let mut alias: Vec<u32> = (0..8).collect();
    alias[4] = 3;
    alias[3] = 2;
    let mut ids = [1u32, 4, 3, 7];
    let chg = spirv_opt_v5::rewrite_ids(ids.len(), &alias, &mut ids).unwrap();
    assert_eq!(chg, 2);
    assert_eq!(ids, [1, 2, 2, 7]);
}
