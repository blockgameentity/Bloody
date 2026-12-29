//! Safe wrappers for `blood/kernels/spirv_opt_v8.blood` (W8-12):
//! - `fmo_avail_fixpoint`: `fn_mem_opt` cross-block must-available `u32` lattice meet fixpoint (`AVX2 u32x8`).
//! - `fmo_dse_live`: `fn_mem_opt_dse` backward liveness bitset fixpoint (`AVX2 u64x4`).
//! - `remat_live_out`: `reg_opt_remat_live::live_out_mapped` (`AVX2 u64x4`).
//! - `remat_choose_scan`: `reg_opt_remat::choose` reverse block scan (`AVX2 u64x4`).
//! - `m2_fill_ptr_info`: `mesh_opt_v2` single-pass pointer storage/bad/const_sb_ac propagation.
//! - `m2_group_exprs`: `mesh_opt_v2` flat open-addressed expression grouper.
//!
//! Default ON when AVX2+BMI1+BMI2 are supported; override with
//! `VICTORY_BLOOD_SPIRV_OPT_V8=0|off|false|OFF|FALSE`.

use std::sync::LazyLock;

pub const NONE_U32: u32 = u32::MAX;

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    let env_on = !std::env::var_os("VICTORY_BLOOD_SPIRV_OPT_V8").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    });
    env_on && supported()
});

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_v8_fmo_avail_fixpoint(
        nb: u32, nv: u32, bound: u32,
        rpo: *const u32, rpo_len: usize,
        pred_off: *const u32, pred_off_len: usize, pred_dst: *const u32, pred_dst_len: usize,
        succ_off: *const u32, succ_off_len: usize, succ_dst: *const u32, succ_dst_len: usize,
        entry_init: *const u32, entry_init_len: usize,
        blk_kill: *const u8, blk_kill_len: usize, blk_gen: *const u32, blk_gen_len: usize,
        def_blk: *const u32, def_blk_len: usize,
        tin: *const u32, tin_len: usize, tout: *const u32, tout_len: usize,
        state_out: *mut u32, state_out_len: usize,
        visited: *mut u8, visited_len: usize,
        dirty: *mut u8, dirty_len: usize, next_dirty: *mut u8, next_dirty_len: usize,
        cur: *mut u32, cur_len: usize,
    ) -> u32;
    fn victory_blood_v8_fmo_dse_live(
        nb: u32, wlen: u32,
        succ_off: *const u32, succ_off_len: usize, succ_dst: *const u32, succ_dst_len: usize,
        pred_off: *const u32, pred_off_len: usize, pred_dst: *const u32, pred_dst_len: usize,
        gen_live: *const u64, gen_live_len: usize, kill: *const u64, kill_len: usize,
        live_in: *mut u64, live_in_len: usize,
        dirty: *mut u8, dirty_len: usize, next_dirty: *mut u8, next_dirty_len: usize,
    ) -> u32;
    fn victory_blood_v8_remat_live_out(
        nb: u32, words: u32, nvals: u32, n_nodes: u32,
        blk_start: *const u32, blk_start_len: usize, blk_end: *const u32, blk_end_len: usize,
        node_def: *const u32, node_def_len: usize,
        node_use_off: *const u32, node_use_off_len: usize,
        node_use_len: *const u32, node_use_len_len: usize,
        uses_pool: *const u32, uses_pool_len: usize,
        phi_off: *const u32, phi_off_len: usize, phi_dst: *const u32, phi_dst_len: usize,
        pred_off: *const u32, pred_off_len: usize, pred_dst: *const u32, pred_dst_len: usize,
        map: *const u32, map_len: usize, moving: *const u8, moving_len: usize,
        used: *mut u64, used_len: usize, defined: *mut u64, defined_len: usize,
        live_out: *mut u64, live_out_len: usize, block_in: *mut u64, block_in_len: usize,
        queued: *mut u8, queued_len: usize, work: *mut u32, work_len: usize,
    ) -> u32;
    fn victory_blood_v8_remat_choose_scan(
        nb: u32, words: u32, nvals: u32, n_nodes: u32, nc: u32,
        blk_start: *const u32, blk_start_len: usize, blk_end: *const u32, blk_end_len: usize,
        node_def: *const u32, node_def_len: usize,
        node_use_off: *const u32, node_use_off_len: usize,
        node_use_len: *const u32, node_use_len_len: usize,
        uses_pool: *const u32, uses_pool_len: usize,
        qmap: *const u32, qmap_len: usize, moving: *const u8, moving_len: usize,
        live_out: *const u64, live_out_len: usize,
        head: *const u32, head_len: usize,
        list_cand: *const u32, list_cand_len: usize, list_next: *const u32, list_next_len: usize,
        cand_node: *const u32, cand_node_len: usize,
        live: *mut u64, live_len: usize, bad: *mut u8, bad_len: usize,
    ) -> u32;
    fn victory_blood_v8_m2_fill_ptr_info(
        nb: u32, bound: u32, prev_touched: u32,
        words: *const u32, words_len: usize, op_class: *const u8, op_class_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize,
        blk_off: *const u32, blk_off_len: usize, blk_end: *const u32, blk_end_len: usize,
        blk_insts: *const u32, blk_insts_len: usize,
        ptr_sc: *const u32, ptr_sc_len: usize, var_sc: *const u32, var_sc_len: usize,
        bad_vars: *const u8, bad_vars_len: usize, const_ok: *const u8, const_ok_len: usize,
        sc_of: *mut u32, sc_of_len: usize, bad_ptrs: *mut u8, bad_ptrs_len: usize,
        const_sb_ac: *mut u8, const_sb_ac_len: usize,
        ptr_touched: *mut u32, ptr_touched_len: usize,
    ) -> u32;
    fn victory_blood_v8_m2_group_exprs(
        nb: u32, bound: u32, glsl_id: u32, sb_readonly: u32,
        words: *const u32, words_len: usize, op_class: *const u8, op_class_len: usize,
        dec_state: *const u8, dec_state_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize,
        blk_off: *const u32, blk_off_len: usize, blk_end: *const u32, blk_end_len: usize,
        blk_insts: *const u32, blk_insts_len: usize,
        reachable: *const u8, reachable_len: usize,
        sc_of: *const u32, sc_of_len: usize, bad_ptrs: *const u8, bad_ptrs_len: usize,
        const_sb_ac: *const u8, const_sb_ac_len: usize,
        ht_grp: *mut u32, ht_grp_len: usize, ht_hash: *mut u64, ht_hash_len: usize,
        grp_rep: *mut u32, grp_rep_len: usize, grp_head: *mut u32, grp_head_len: usize,
        grp_tail: *mut u32, grp_tail_len: usize, grp_cnt: *mut u32, grp_cnt_len: usize,
        occ_next: *mut u32, occ_next_len: usize, occ_blk: *mut u32, occ_blk_len: usize,
        occ_pos: *mut u32, occ_pos_len: usize, occ_id: *mut u32, occ_id_len: usize,
        occ_res: *mut u32, occ_res_len: usize, cand_grps: *mut u32, cand_grps_len: usize,
        def_blk: *mut u32, def_blk_len: usize, def_touched: *mut u32, def_touched_len: usize,
        out_misc: *mut u32, out_misc_len: usize,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2+BMI1+BMI2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Whether `spirv_opt_v8` is enabled (`VICTORY_BLOOD_SPIRV_OPT_V8` default ON + AVX2+BMI1+BMI2).
#[inline]
pub fn enabled() -> bool {
    *ENABLED
}

/// Runs `fn_mem_opt`'s cross-block must-available `u32` lattice fixpoint in Blood.
#[allow(clippy::too_many_arguments)]
pub fn fmo_avail_fixpoint(
    nb: usize,
    nv: usize,
    bound: usize,
    rpo: &[u32],
    pred_off: &[u32],
    pred_dst: &[u32],
    succ_off: &[u32],
    succ_dst: &[u32],
    entry_init: &[u32],
    blk_kill: &[u8],
    blk_gen: &[u32],
    def_blk: &[u32],
    tin: &[u32],
    tout: &[u32],
    state_out: &mut [u32],
    visited: &mut [u8],
    dirty: &mut [u8],
    next_dirty: &mut [u8],
    cur: &mut [u32],
) -> bool {
    if nb >= NONE_U32 as usize || nv >= NONE_U32 as usize || bound >= NONE_U32 as usize {
        return false;
    }
    // SAFETY: all slices are live with exact lengths; Blood validates bounds without traps.
    unsafe {
        victory_blood_v8_fmo_avail_fixpoint(
            nb as u32, nv as u32, bound as u32,
            rpo.as_ptr(), rpo.len(),
            pred_off.as_ptr(), pred_off.len(), pred_dst.as_ptr(), pred_dst.len(),
            succ_off.as_ptr(), succ_off.len(), succ_dst.as_ptr(), succ_dst.len(),
            entry_init.as_ptr(), entry_init.len(),
            blk_kill.as_ptr(), blk_kill.len(), blk_gen.as_ptr(), blk_gen.len(),
            def_blk.as_ptr(), def_blk.len(),
            tin.as_ptr(), tin.len(), tout.as_ptr(), tout.len(),
            state_out.as_mut_ptr(), state_out.len(),
            visited.as_mut_ptr(), visited.len(),
            dirty.as_mut_ptr(), dirty.len(), next_dirty.as_mut_ptr(), next_dirty.len(),
            cur.as_mut_ptr(), cur.len(),
        ) == 1
    }
}

/// Runs `fn_mem_opt_dse`'s backward liveness bitset fixpoint in Blood.
#[allow(clippy::too_many_arguments)]
pub fn fmo_dse_live(
    nb: usize,
    wlen: usize,
    succ_off: &[u32],
    succ_dst: &[u32],
    pred_off: &[u32],
    pred_dst: &[u32],
    gen_live: &[u64],
    kill: &[u64],
    live_in: &mut [u64],
    dirty: &mut [u8],
    next_dirty: &mut [u8],
) -> bool {
    if nb >= NONE_U32 as usize || wlen >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v8_fmo_dse_live(
            nb as u32, wlen as u32,
            succ_off.as_ptr(), succ_off.len(), succ_dst.as_ptr(), succ_dst.len(),
            pred_off.as_ptr(), pred_off.len(), pred_dst.as_ptr(), pred_dst.len(),
            gen_live.as_ptr(), gen_live.len(), kill.as_ptr(), kill.len(),
            live_in.as_mut_ptr(), live_in.len(),
            dirty.as_mut_ptr(), dirty.len(), next_dirty.as_mut_ptr(), next_dirty.len(),
        ) == 1
    }
}

/// Runs `reg_opt_remat_live::Body::live_out_mapped` in Blood.
#[allow(clippy::too_many_arguments)]
pub fn remat_live_out(
    nb: usize,
    words: usize,
    nvals: usize,
    n_nodes: usize,
    blk_start: &[u32],
    blk_end: &[u32],
    node_def: &[u32],
    node_use_off: &[u32],
    node_use_len: &[u32],
    uses_pool: &[u32],
    phi_off: &[u32],
    phi_dst: &[u32],
    pred_off: &[u32],
    pred_dst: &[u32],
    map: &[u32],
    moving: &[u8],
    used: &mut [u64],
    defined: &mut [u64],
    live_out: &mut [u64],
    block_in: &mut [u64],
    queued: &mut [u8],
    work: &mut [u32],
) -> bool {
    if nb >= NONE_U32 as usize || words >= NONE_U32 as usize || nvals >= NONE_U32 as usize || n_nodes >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v8_remat_live_out(
            nb as u32, words as u32, nvals as u32, n_nodes as u32,
            blk_start.as_ptr(), blk_start.len(), blk_end.as_ptr(), blk_end.len(),
            node_def.as_ptr(), node_def.len(),
            node_use_off.as_ptr(), node_use_off.len(),
            node_use_len.as_ptr(), node_use_len.len(),
            uses_pool.as_ptr(), uses_pool.len(),
            phi_off.as_ptr(), phi_off.len(), phi_dst.as_ptr(), phi_dst.len(),
            pred_off.as_ptr(), pred_off.len(), pred_dst.as_ptr(), pred_dst.len(),
            map.as_ptr(), map.len(), moving.as_ptr(), moving.len(),
            used.as_mut_ptr(), used.len(), defined.as_mut_ptr(), defined.len(),
            live_out.as_mut_ptr(), live_out.len(), block_in.as_mut_ptr(), block_in.len(),
            queued.as_mut_ptr(), queued.len(), work.as_mut_ptr(), work.len(),
        ) == 1
    }
}

/// Runs `reg_opt_remat::choose`'s reverse block scan in Blood.
#[allow(clippy::too_many_arguments)]
pub fn remat_choose_scan(
    nb: usize,
    words: usize,
    nvals: usize,
    n_nodes: usize,
    nc: usize,
    blk_start: &[u32],
    blk_end: &[u32],
    node_def: &[u32],
    node_use_off: &[u32],
    node_use_len: &[u32],
    uses_pool: &[u32],
    qmap: &[u32],
    moving: &[u8],
    live_out: &[u64],
    head: &[u32],
    list_cand: &[u32],
    list_next: &[u32],
    cand_node: &[u32],
    live: &mut [u64],
    bad: &mut [u8],
) -> bool {
    if nb >= NONE_U32 as usize || words >= NONE_U32 as usize || nvals >= NONE_U32 as usize || n_nodes >= NONE_U32 as usize || nc >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v8_remat_choose_scan(
            nb as u32, words as u32, nvals as u32, n_nodes as u32, nc as u32,
            blk_start.as_ptr(), blk_start.len(), blk_end.as_ptr(), blk_end.len(),
            node_def.as_ptr(), node_def.len(),
            node_use_off.as_ptr(), node_use_off.len(),
            node_use_len.as_ptr(), node_use_len.len(),
            uses_pool.as_ptr(), uses_pool.len(),
            qmap.as_ptr(), qmap.len(), moving.as_ptr(), moving.len(),
            live_out.as_ptr(), live_out.len(),
            head.as_ptr(), head.len(),
            list_cand.as_ptr(), list_cand.len(), list_next.as_ptr(), list_next.len(),
            cand_node.as_ptr(), cand_node.len(),
            live.as_mut_ptr(), live.len(), bad.as_mut_ptr(), bad.len(),
        ) == 1
    }
}

/// Runs `mesh_opt_v2`'s `fill_ptr_info` directly over `V7Scratch` arrays.
#[allow(clippy::too_many_arguments)]
pub fn m2_fill_ptr_info(
    nb: usize,
    bound: usize,
    prev_touched: usize,
    words: &[u32],
    op_class: &[u8],
    inst_op: &[u32],
    inst_at: &[u32],
    inst_len: &[u32],
    blk_off: &[u32],
    blk_end: &[u32],
    blk_insts: &[u32],
    ptr_sc: &[u32],
    var_sc: &[u32],
    bad_vars: &[u8],
    const_ok: &[u8],
    sc_of: &mut [u32],
    bad_ptrs: &mut [u8],
    const_sb_ac: &mut [u8],
    ptr_touched: &mut [u32],
) -> Option<usize> {
    if nb >= NONE_U32 as usize || bound >= NONE_U32 as usize || prev_touched >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v8_m2_fill_ptr_info(
            nb as u32, bound as u32, prev_touched as u32,
            words.as_ptr(), words.len(), op_class.as_ptr(), op_class.len(),
            inst_op.as_ptr(), inst_op.len(), inst_at.as_ptr(), inst_at.len(),
            inst_len.as_ptr(), inst_len.len(),
            blk_off.as_ptr(), blk_off.len(), blk_end.as_ptr(), blk_end.len(),
            blk_insts.as_ptr(), blk_insts.len(),
            ptr_sc.as_ptr(), ptr_sc.len(), var_sc.as_ptr(), var_sc.len(),
            bad_vars.as_ptr(), bad_vars.len(), const_ok.as_ptr(), const_ok.len(),
            sc_of.as_mut_ptr(), sc_of.len(), bad_ptrs.as_mut_ptr(), bad_ptrs.len(),
            const_sb_ac.as_mut_ptr(), const_sb_ac.len(),
            ptr_touched.as_mut_ptr(), ptr_touched.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Runs `mesh_opt_v2`'s flat open-addressed expression grouper directly over `V7Scratch` arrays.
#[allow(clippy::too_many_arguments)]
pub fn m2_group_exprs(
    nb: usize,
    bound: usize,
    glsl_id: u32,
    sb_readonly: bool,
    words: &[u32],
    op_class: &[u8],
    dec_state: &[u8],
    inst_op: &[u32],
    inst_at: &[u32],
    inst_len: &[u32],
    blk_off: &[u32],
    blk_end: &[u32],
    blk_insts: &[u32],
    reachable: &[u8],
    sc_of: &[u32],
    bad_ptrs: &[u8],
    const_sb_ac: &[u8],
    ht_grp: &mut [u32],
    ht_hash: &mut [u64],
    grp_rep: &mut [u32],
    grp_head: &mut [u32],
    grp_tail: &mut [u32],
    grp_cnt: &mut [u32],
    occ_next: &mut [u32],
    occ_blk: &mut [u32],
    occ_pos: &mut [u32],
    occ_id: &mut [u32],
    occ_res: &mut [u32],
    cand_grps: &mut [u32],
    def_blk: &mut [u32],
    def_touched: &mut [u32],
    out_misc: &mut [u32; 4],
) -> Option<usize> {
    let ht_len = ht_grp.len().min(ht_hash.len());
    let ht_pow2 = if ht_len.is_power_of_two() { ht_len } else { ht_len.next_power_of_two() / 2 };
    if ht_pow2 < 16 || nb >= NONE_U32 as usize || bound >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v8_m2_group_exprs(
            nb as u32, bound as u32, glsl_id, u32::from(sb_readonly),
            words.as_ptr(), words.len(), op_class.as_ptr(), op_class.len(),
            dec_state.as_ptr(), dec_state.len(),
            inst_op.as_ptr(), inst_op.len(), inst_at.as_ptr(), inst_at.len(),
            inst_len.as_ptr(), inst_len.len(),
            blk_off.as_ptr(), blk_off.len(), blk_end.as_ptr(), blk_end.len(),
            blk_insts.as_ptr(), blk_insts.len(),
            reachable.as_ptr(), reachable.len(),
            sc_of.as_ptr(), sc_of.len(), bad_ptrs.as_ptr(), bad_ptrs.len(),
            const_sb_ac.as_ptr(), const_sb_ac.len(),
            ht_grp.as_mut_ptr(), ht_pow2, ht_hash.as_mut_ptr(), ht_pow2,
            grp_rep.as_mut_ptr(), grp_rep.len(), grp_head.as_mut_ptr(), grp_head.len(),
            grp_tail.as_mut_ptr(), grp_tail.len(), grp_cnt.as_mut_ptr(), grp_cnt.len(),
            occ_next.as_mut_ptr(), occ_next.len(), occ_blk.as_mut_ptr(), occ_blk.len(),
            occ_pos.as_mut_ptr(), occ_pos.len(), occ_id.as_mut_ptr(), occ_id.len(),
            occ_res.as_mut_ptr(), occ_res.len(), cand_grps.as_mut_ptr(), cand_grps.len(),
            def_blk.as_mut_ptr(), def_blk.len(), def_touched.as_mut_ptr(), def_touched.len(),
            out_misc.as_mut_ptr(), out_misc.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}
