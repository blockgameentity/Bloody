//! Safe wrappers for `blood/kernels/spirv_opt_v5.blood` (W5-16: `mesh_opt`):
//! - `lca_groups`: single-pass flat open-addressed CSE grouping + Euler-tour LCA + exact `chosen` + nest filter.
//! - `licm_loop_scan`: Euler-subtree natural loop discovery + preheader check + guaranteed blocks.
//! - `licm_mark_defs`: epoch-marks all result IDs defined inside a loop's blocks.
//! - `licm_collect_cands`: scans guaranteed loop blocks for pure loop-invariant hoist candidates.
//! - `sink_build_uses`: single-pass CSR `id -> (use_bi, inst_use_slot)` builder.
//! - `sink_check_uses`: checks all uses of a result ID are strictly dominated by a branch arm.
//! - `rewrite_ids`: dense alias resolution over flat ID slices.

const NONE_U32: u32 = u32::MAX;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v5_lca_groups(
        ni: u32, nb: u32,
        inst_op: *const u32, inst_op_len: usize,
        inst_ty: *const u32, inst_ty_len: usize,
        inst_dec: *const u8, inst_dec_len: usize,
        inst_flags: *const u8, inst_flags_len: usize,
        inst_blk: *const u32, inst_blk_len: usize,
        inst_pos: *const u32, inst_pos_len: usize,
        inst_arg_off: *const u32, inst_arg_off_len: usize,
        inst_args: *const u32, inst_args_len: usize,
        alias: *const u32, alias_len: usize,
        idom: *const u32, idom_len: usize,
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
        nest_id: *const u32, nest_id_len: usize,
        canon_args: *mut u32, canon_args_len: usize,
        ht_head: *mut u32, ht_head_len: usize,
        grp_next: *mut u32, grp_next_len: usize,
        grp_rep: *mut u32, grp_rep_len: usize,
        grp_cnt: *mut u32, grp_cnt_len: usize,
        grp_head: *mut u32, grp_head_len: usize,
        grp_tail: *mut u32, grp_tail_len: usize,
        inst_next: *mut u32, inst_next_len: usize,
        out_off: *mut u32, out_off_len: usize,
        out_inst: *mut u32, out_inst_len: usize,
        out_lca: *mut u32, out_lca_len: usize,
        out_chosen: *mut u32, out_chosen_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v5_licm_loop_scan(
        nb: u32,
        pred_off: *const u32, pred_off_len: usize,
        pred_dst: *const u32, pred_dst_len: usize,
        succ_off: *const u32, succ_off_len: usize,
        succ_dst: *const u32, succ_dst_len: usize,
        idom: *const u32, idom_len: usize,
        reachable: *const u8, reachable_len: usize,
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
        euler_blk: *const u32, euler_blk_len: usize,
        loop_after: *const u32, loop_after_len: usize,
        pre_br_tgt: *const u32, pre_br_tgt_len: usize,
        blk_term_kind: *const u8, blk_term_kind_len: usize,
        blk_term_merge: *const u32, blk_term_merge_len: usize,
        loop_mark: *mut u32, loop_mark_len: usize,
        seen_mark: *mut u32, seen_mark_len: usize,
        guar_mark: *mut u32, guar_mark_len: usize,
        queue: *mut u32, queue_len: usize,
        out_hdr: *mut u32, out_hdr_len: usize,
        out_pre: *mut u32, out_pre_len: usize,
        out_lb_off: *mut u32, out_lb_off_len: usize,
        out_lb_dst: *mut u32, out_lb_dst_len: usize,
        out_gb_off: *mut u32, out_gb_off_len: usize,
        out_gb_dst: *mut u32, out_gb_dst_len: usize,
    ) -> u32;

    fn victory_blood_v5_licm_mark_defs(
        loop_blks: *const u32, loop_blks_len: usize,
        blk_inst_off: *const u32, blk_inst_off_len: usize,
        blk_insts: *const u32, blk_insts_len: usize,
        inst_def_id: *const u32, inst_def_id_len: usize,
        epoch: u32,
        loop_def_mark: *mut u32, loop_def_mark_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v5_licm_collect_cands(
        guar_blks: *const u32, guar_blks_len: usize,
        blk_inst_off: *const u32, blk_inst_off_len: usize,
        blk_insts: *const u32, blk_insts_len: usize,
        inst_alive: *const u8, inst_alive_len: usize,
        inst_flags: *const u8, inst_flags_len: usize,
        inst_def_id: *const u32, inst_def_id_len: usize,
        inst_arg_off: *const u32, inst_arg_off_len: usize,
        inst_args: *const u32, inst_args_len: usize,
        def_blk: *const u32, def_blk_len: usize,
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
        pre: u32,
        loop_def_mark: *const u32, loop_def_mark_len: usize,
        loop_ep: u32,
        inv_mark: *mut u32, inv_mark_len: usize,
        inv_ep: u32,
        skip_mark: *const u32, skip_mark_len: usize,
        skip_ep: u32,
        out_cands: *mut u32, out_cands_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v5_sink_build_uses(
        ni: u32, id_len: u32,
        inst_alive: *const u8, inst_alive_len: usize,
        inst_blk: *const u32, inst_blk_len: usize,
        inst_use_off: *const u32, inst_use_off_len: usize,
        inst_use_raw_id: *const u32, inst_use_raw_id_len: usize,
        use_off: *mut u32, use_off_len: usize,
        cursor: *mut u32, cursor_len: usize,
        use_bi: *mut u32, use_bi_len: usize,
        inst_use_slot: *mut u32, inst_use_slot_len: usize,
    ) -> u32;

    fn victory_blood_v5_sink_check_uses(
        res_id: u32, bi: u32, cand0: u32, cand1: u32,
        use_off: *const u32, use_off_len: usize,
        use_bi: *const u32, use_bi_len: usize,
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
    ) -> u32;

    fn victory_blood_v5_rewrite_ids(
        count: u32,
        alias: *const u32, alias_len: usize,
        ids: *mut u32, ids_len: usize,
    ) -> u32;

    fn victory_blood_spirv_opt_v5_anchor() -> u64;
}

/// Ensures the linker retains all `victory_blood_v5_*` symbols.
#[inline]
pub fn anchor() -> u64 {
    unsafe { victory_blood_spirv_opt_v5_anchor() }
}

/// Always `true` when linked with `spirv_opt_v5.blood`.
#[inline]
pub fn supported() -> bool {
    anchor() != 0 || true
}

/// Reusable scratch buffers for [`lca_groups`].
#[derive(Default)]
pub struct MeshLcaScratch {
    pub canon_args: Vec<u32>,
    ht_head: Vec<u32>,
    grp_next: Vec<u32>,
    grp_rep: Vec<u32>,
    grp_cnt: Vec<u32>,
    grp_head: Vec<u32>,
    grp_tail: Vec<u32>,
    inst_next: Vec<u32>,
    pub out_off: Vec<u32>,
    pub out_inst: Vec<u32>,
    pub out_lca: Vec<u32>,
    pub out_chosen: Vec<u32>,
}

impl MeshLcaScratch {
    pub fn ensure(&mut self, ni: usize, n_args: usize) {
        let ht_need = (ni.saturating_mul(2).max(16)).next_power_of_two();
        if self.ht_head.len() < ht_need {
            self.ht_head.resize(ht_need, NONE_U32);
        }
        if self.canon_args.len() < n_args { self.canon_args.resize(n_args, 0); }
        if self.grp_next.len() < ni { self.grp_next.resize(ni, 0); }
        if self.grp_rep.len() < ni { self.grp_rep.resize(ni, 0); }
        if self.grp_cnt.len() < ni { self.grp_cnt.resize(ni, 0); }
        if self.grp_head.len() < ni { self.grp_head.resize(ni, 0); }
        if self.grp_tail.len() < ni { self.grp_tail.resize(ni, 0); }
        if self.inst_next.len() < ni { self.inst_next.resize(ni, 0); }
        let out_g = (ni / 2) + 1;
        if self.out_off.len() < out_g + 1 { self.out_off.resize(out_g + 1, 0); }
        if self.out_inst.len() < ni { self.out_inst.resize(ni, 0); }
        if self.out_lca.len() < out_g { self.out_lca.resize(out_g, 0); }
        if self.out_chosen.len() < out_g { self.out_chosen.resize(out_g, 0); }
    }
}

/// Safe wrapper for `victory_blood_v5_lca_groups`. Returns `n_dup` or `None` on overflow.
#[allow(clippy::too_many_arguments)]
pub fn lca_groups(
    ni: usize, nb: usize,
    inst_op: &[u32], inst_ty: &[u32], inst_dec: &[u8], inst_flags: &[u8],
    inst_blk: &[u32], inst_pos: &[u32], inst_arg_off: &[u32], inst_args: &[u32],
    alias: &[u32], idom: &[u32], span_s: &[u32], span_e: &[u32], nest_id: &[u32],
    sc: &mut MeshLcaScratch,
) -> Option<usize> {
    if ni > u32::MAX as usize - 1 || nb > u32::MAX as usize - 1 { return None; }
    sc.ensure(ni, inst_args.len());
    let ret = unsafe {
        victory_blood_v5_lca_groups(
            ni as u32, nb as u32,
            inst_op.as_ptr(), inst_op.len(), inst_ty.as_ptr(), inst_ty.len(),
            inst_dec.as_ptr(), inst_dec.len(), inst_flags.as_ptr(), inst_flags.len(),
            inst_blk.as_ptr(), inst_blk.len(), inst_pos.as_ptr(), inst_pos.len(),
            inst_arg_off.as_ptr(), inst_arg_off.len(), inst_args.as_ptr(), inst_args.len(),
            alias.as_ptr(), alias.len(), idom.as_ptr(), idom.len(),
            span_s.as_ptr(), span_s.len(), span_e.as_ptr(), span_e.len(),
            nest_id.as_ptr(), nest_id.len(),
            sc.canon_args.as_mut_ptr(), sc.canon_args.len(),
            sc.ht_head.as_mut_ptr(), sc.ht_head.len(),
            sc.grp_next.as_mut_ptr(), sc.grp_next.len(),
            sc.grp_rep.as_mut_ptr(), sc.grp_rep.len(),
            sc.grp_cnt.as_mut_ptr(), sc.grp_cnt.len(),
            sc.grp_head.as_mut_ptr(), sc.grp_head.len(),
            sc.grp_tail.as_mut_ptr(), sc.grp_tail.len(),
            sc.inst_next.as_mut_ptr(), sc.inst_next.len(),
            sc.out_off.as_mut_ptr(), sc.out_off.len(),
            sc.out_inst.as_mut_ptr(), sc.out_inst.len(),
            sc.out_lca.as_mut_ptr(), sc.out_lca.len(),
            sc.out_chosen.as_mut_ptr(), sc.out_chosen.len(),
        )
    };
    (ret != NONE_U32).then_some(ret as usize)
}

/// Reusable scratch buffers for [`licm_loop_scan`].
#[derive(Default)]
pub struct LicmLoopScratch {
    loop_mark: Vec<u32>,
    seen_mark: Vec<u32>,
    guar_mark: Vec<u32>,
    queue: Vec<u32>,
    pub out_hdr: Vec<u32>,
    pub out_pre: Vec<u32>,
    pub out_lb_off: Vec<u32>,
    pub out_lb_dst: Vec<u32>,
    pub out_gb_off: Vec<u32>,
    pub out_gb_dst: Vec<u32>,
}

impl LicmLoopScratch {
    pub fn ensure(&mut self, nb: usize, max_loops: usize, lb_cap: usize, gb_cap: usize) {
        if self.loop_mark.len() < nb { self.loop_mark.resize(nb, 0); }
        if self.seen_mark.len() < nb { self.seen_mark.resize(nb, 0); }
        if self.guar_mark.len() < nb { self.guar_mark.resize(nb, 0); }
        if self.queue.len() < nb { self.queue.resize(nb, 0); }
        if self.out_hdr.len() < max_loops { self.out_hdr.resize(max_loops, 0); }
        if self.out_pre.len() < max_loops { self.out_pre.resize(max_loops, 0); }
        if self.out_lb_off.len() < max_loops + 1 { self.out_lb_off.resize(max_loops + 1, 0); }
        if self.out_lb_dst.len() < lb_cap { self.out_lb_dst.resize(lb_cap, 0); }
        if self.out_gb_off.len() < max_loops + 1 { self.out_gb_off.resize(max_loops + 1, 0); }
        if self.out_gb_dst.len() < gb_cap { self.out_gb_dst.resize(gb_cap, 0); }
    }
}

/// Safe wrapper for `victory_blood_v5_licm_loop_scan`. Retries once with larger output buffers if needed.
#[allow(clippy::too_many_arguments)]
pub fn licm_loop_scan(
    nb: usize,
    pred_off: &[u32], pred_dst: &[u32], succ_off: &[u32], succ_dst: &[u32],
    idom: &[u32], reachable: &[u8], span_s: &[u32], span_e: &[u32], euler_blk: &[u32],
    loop_after: &[u32], pre_br_tgt: &[u32], blk_term_kind: &[u8], blk_term_merge: &[u32],
    sc: &mut LicmLoopScratch,
) -> Option<usize> {
    if nb > u32::MAX as usize - 1 { return None; }
    let max_loops = loop_after.iter().filter(|&&a| a != NONE_U32).count().max(1);
    let mut lb_cap = (nb.saturating_mul(4)).max(64);
    let mut gb_cap = (nb.saturating_mul(2)).max(64);
    for _attempt in 0..4 {
        sc.ensure(nb, max_loops, lb_cap, gb_cap);
        let ret = unsafe {
            victory_blood_v5_licm_loop_scan(
                nb as u32,
                pred_off.as_ptr(), pred_off.len(), pred_dst.as_ptr(), pred_dst.len(),
                succ_off.as_ptr(), succ_off.len(), succ_dst.as_ptr(), succ_dst.len(),
                idom.as_ptr(), idom.len(), reachable.as_ptr(), reachable.len(),
                span_s.as_ptr(), span_s.len(), span_e.as_ptr(), span_e.len(),
                euler_blk.as_ptr(), euler_blk.len(),
                loop_after.as_ptr(), loop_after.len(), pre_br_tgt.as_ptr(), pre_br_tgt.len(),
                blk_term_kind.as_ptr(), blk_term_kind.len(), blk_term_merge.as_ptr(), blk_term_merge.len(),
                sc.loop_mark.as_mut_ptr(), sc.loop_mark.len(),
                sc.seen_mark.as_mut_ptr(), sc.seen_mark.len(),
                sc.guar_mark.as_mut_ptr(), sc.guar_mark.len(),
                sc.queue.as_mut_ptr(), sc.queue.len(),
                sc.out_hdr.as_mut_ptr(), sc.out_hdr.len(),
                sc.out_pre.as_mut_ptr(), sc.out_pre.len(),
                sc.out_lb_off.as_mut_ptr(), sc.out_lb_off.len(),
                sc.out_lb_dst.as_mut_ptr(), sc.out_lb_dst.len(),
                sc.out_gb_off.as_mut_ptr(), sc.out_gb_off.len(),
                sc.out_gb_dst.as_mut_ptr(), sc.out_gb_dst.len(),
            )
        };
        if ret != NONE_U32 { return Some(ret as usize); }
        lb_cap = lb_cap.checked_mul(4)?;
        gb_cap = gb_cap.checked_mul(4)?;
        if lb_cap > 64 * 1024 * 1024 { return None; }
    }
    None
}

/// Safe wrapper for `victory_blood_v5_licm_mark_defs`.
pub fn licm_mark_defs(
    loop_blks: &[u32], blk_inst_off: &[u32], blk_insts: &[u32], inst_def_id: &[u32],
    epoch: u32, loop_def_mark: &mut [u32],
) -> bool {
    let ret = unsafe {
        victory_blood_v5_licm_mark_defs(
            loop_blks.as_ptr(), loop_blks.len(),
            blk_inst_off.as_ptr(), blk_inst_off.len(),
            blk_insts.as_ptr(), blk_insts.len(),
            inst_def_id.as_ptr(), inst_def_id.len(),
            epoch,
            loop_def_mark.as_mut_ptr(), loop_def_mark.len(),
        )
    };
    ret == 0
}

/// Safe wrapper for `victory_blood_v5_licm_collect_cands`.
/// Marks newly-invariant result IDs into `inv_mark` immediately for exact single-pass order.
#[allow(clippy::too_many_arguments)]
pub fn licm_collect_cands(
    guar_blks: &[u32], blk_inst_off: &[u32], blk_insts: &[u32],
    inst_alive: &[u8], inst_flags: &[u8], inst_def_id: &[u32],
    inst_arg_off: &[u32], inst_args: &[u32],
    def_blk: &[u32], span_s: &[u32], span_e: &[u32], pre: u32,
    loop_def_mark: &[u32], loop_ep: u32,
    inv_mark: &mut [u32], inv_ep: u32,
    skip_mark: &[u32], skip_ep: u32,
    out_cands: &mut [u32],
) -> Option<usize> {
    let ret = unsafe {
        victory_blood_v5_licm_collect_cands(
            guar_blks.as_ptr(), guar_blks.len(),
            blk_inst_off.as_ptr(), blk_inst_off.len(),
            blk_insts.as_ptr(), blk_insts.len(),
            inst_alive.as_ptr(), inst_alive.len(),
            inst_flags.as_ptr(), inst_flags.len(),
            inst_def_id.as_ptr(), inst_def_id.len(),
            inst_arg_off.as_ptr(), inst_arg_off.len(),
            inst_args.as_ptr(), inst_args.len(),
            def_blk.as_ptr(), def_blk.len(),
            span_s.as_ptr(), span_s.len(), span_e.as_ptr(), span_e.len(),
            pre,
            loop_def_mark.as_ptr(), loop_def_mark.len(), loop_ep,
            inv_mark.as_mut_ptr(), inv_mark.len(), inv_ep,
            skip_mark.as_ptr(), skip_mark.len(), skip_ep,
            out_cands.as_mut_ptr(), out_cands.len(),
        )
    };
    (ret != NONE_U32).then_some(ret as usize)
}

/// Safe wrapper for `victory_blood_v5_sink_build_uses`.
#[allow(clippy::too_many_arguments)]
pub fn sink_build_uses(
    ni: usize, id_len: usize,
    inst_alive: &[u8], inst_blk: &[u32], inst_use_off: &[u32], inst_use_raw_id: &[u32],
    use_off: &mut [u32], cursor: &mut [u32], use_bi: &mut [u32], inst_use_slot: &mut [u32],
) -> Option<usize> {
    if ni > u32::MAX as usize - 1 || id_len > u32::MAX as usize - 1 { return None; }
    let ret = unsafe {
        victory_blood_v5_sink_build_uses(
            ni as u32, id_len as u32,
            inst_alive.as_ptr(), inst_alive.len(),
            inst_blk.as_ptr(), inst_blk.len(),
            inst_use_off.as_ptr(), inst_use_off.len(),
            inst_use_raw_id.as_ptr(), inst_use_raw_id.len(),
            use_off.as_mut_ptr(), use_off.len(),
            cursor.as_mut_ptr(), cursor.len(),
            use_bi.as_mut_ptr(), use_bi.len(),
            inst_use_slot.as_mut_ptr(), inst_use_slot.len(),
        )
    };
    (ret != NONE_U32).then_some(ret as usize)
}

/// Safe wrapper for `victory_blood_v5_sink_check_uses`. Returns matching target block or `None`.
#[allow(clippy::too_many_arguments)]
pub fn sink_check_uses(
    res_id: u32, bi: u32, cand0: u32, cand1: u32,
    use_off: &[u32], use_bi: &[u32], span_s: &[u32], span_e: &[u32],
) -> Option<u32> {
    let ret = unsafe {
        victory_blood_v5_sink_check_uses(
            res_id, bi, cand0, cand1,
            use_off.as_ptr(), use_off.len(), use_bi.as_ptr(), use_bi.len(),
            span_s.as_ptr(), span_s.len(), span_e.as_ptr(), span_e.len(),
        )
    };
    (ret != NONE_U32).then_some(ret)
}

/// Safe wrapper for `victory_blood_v5_rewrite_ids`. Returns count modified.
pub fn rewrite_ids(count: usize, alias: &[u32], ids: &mut [u32]) -> Option<usize> {
    if count > u32::MAX as usize - 1 { return None; }
    let ret = unsafe {
        victory_blood_v5_rewrite_ids(count as u32, alias.as_ptr(), alias.len(), ids.as_mut_ptr(), ids.len())
    };
    (ret != NONE_U32).then_some(ret as usize)
}
