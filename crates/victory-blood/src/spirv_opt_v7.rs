//! Safe wrappers for `blood/kernels/spirv_opt_v7.blood` (W7-11: `lca_hoist`,
//! `ptr_guard_hoist`, and `guard_range_coalesce`):
//! - `fill_u32` / `copy_u32`: AVX2 `u32x8` vectorized fill and copy.
//! - `parse_module`: single-pass SPIR-V parser, globals, decorations, widths, constants, `def_idx`.
//! - `build_fn_blocks`: flat block splitter, CSR preds/succs, BFS reachability, `def_blk`.
//! - `loop_nests`: Euler-tour O(sum of loop sizes) loop-nest hash, depth, and exact CSR headers.
//! - `group_exprs`: flat open-addressed expression grouper directly over raw `words`.
//! - `single_load_addrs`: single-pass `ptr_guard_hoist::find_single_load_addrs`.
//! - `build_live_csr` / `live_gate_init` / `compute_peaks`: direct-from-`words` `FastGate` builders.
//! - `rewrite_all`: direct-from-`words` alias rewriter via `op_use_info`.

pub const NONE_U32: u32 = u32::MAX;
pub const END_BIT: u32 = 0x8000_0000;

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_v7_fill_u32(dst: *mut u32, dst_len: usize, val: u32, n: u32) -> u32;
    fn victory_blood_v7_copy_u32(
        src: *const u32, src_len: usize, src_off: u32,
        dst: *mut u32, dst_len: usize, dst_off: u32, n: u32,
    ) -> u32;
    fn victory_blood_v7_parse_module(
        words: *const u32, words_len: usize, op_class: *const u8, op_class_len: usize,
        bound: u32, hg_bool: u32,
        inst_op: *mut u32, inst_op_len: usize, inst_at: *mut u32, inst_at_len: usize,
        inst_len: *mut u32, inst_len_len: usize,
        fn_start: *mut u32, fn_start_len: usize, fn_end: *mut u32, fn_end_len: usize,
        def_idx: *mut u32, def_idx_len: usize, dec_state: *mut u8, dec_state_len: usize,
        scalar_types: *mut u8, scalar_types_len: usize,
        type_words: *mut u32, type_words_len: usize,
        is_wide: *mut u8, is_wide_len: usize, is_const: *mut u8, is_const_len: usize,
        const_u32: *mut u32, const_u32_len: usize, has_u32: *mut u8, has_u32_len: usize,
        const_i32: *mut u32, const_i32_len: usize, has_i32: *mut u8, has_i32_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v7_build_fn_blocks(
        words: *const u32, words_len: usize, op_class: *const u8, op_class_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, fstart: u32, fend: u32, bound: u32,
        blk_lbl: *mut u32, blk_lbl_len: usize, blk_bs: *mut u32, blk_bs_len: usize,
        blk_be: *mut u32, blk_be_len: usize, lbl_to_blk: *mut u32, lbl_to_blk_len: usize,
        pred_off: *mut u32, pred_off_len: usize, pred_dst: *mut u32, pred_dst_len: usize,
        succ_off: *mut u32, succ_off_len: usize, succ_dst: *mut u32, succ_dst_len: usize,
        cursor: *mut u32, cursor_len: usize, reachable: *mut u8, reachable_len: usize,
        bfs_q: *mut u32, bfs_q_len: usize, def_blk: *mut u32, def_blk_len: usize,
        out_misc: *mut u32, out_misc_len: usize,
    ) -> u32;
    fn victory_blood_v7_loop_nests(
        nb: u32, words: *const u32, words_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        blk_bs: *const u32, blk_bs_len: usize, blk_be: *const u32, blk_be_len: usize,
        lbl_to_blk: *const u32, lbl_to_blk_len: usize, idom: *const u32, idom_len: usize,
        span_s: *const u32, span_s_len: usize, span_e: *const u32, span_e_len: usize,
        tour_blk: *mut u32, tour_blk_len: usize, loop_hdrs: *mut u32, loop_hdrs_len: usize,
        loop_after: *mut u32, loop_after_len: usize, nest_hash: *mut u64, nest_hash_len: usize,
        nest_depth: *mut u32, nest_depth_len: usize, nest_inner: *mut u32, nest_inner_len: usize,
        nest_off: *mut u32, nest_off_len: usize, nest_hdrs: *mut u32, nest_hdrs_len: usize,
        cursor: *mut u32, cursor_len: usize,
    ) -> u32;
    fn victory_blood_v7_group_exprs(
        mode: u32, nb: u32, glsl_id: u32, allow_umul: u32,
        words: *const u32, words_len: usize, op_class: *const u8, op_class_len: usize,
        scalar_types: *const u8, scalar_types_len: usize, dec_state: *const u8, dec_state_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, blk_off: *const u32, blk_off_len: usize,
        blk_end: *const u32, blk_end_len: usize, blk_insts: *const u32, blk_insts_len: usize,
        idom: *const u32, idom_len: usize, alias: *const u32, alias_len: usize,
        ht_grp: *mut u32, ht_grp_len: usize, ht_hash: *mut u64, ht_hash_len: usize,
        grp_rep: *mut u32, grp_rep_len: usize, grp_head: *mut u32, grp_head_len: usize,
        grp_tail: *mut u32, grp_tail_len: usize, grp_cnt: *mut u32, grp_cnt_len: usize,
        occ_next: *mut u32, occ_next_len: usize, occ_blk: *mut u32, occ_blk_len: usize,
        occ_pos: *mut u32, occ_pos_len: usize, occ_id: *mut u32, occ_id_len: usize,
        occ_res: *mut u32, occ_res_len: usize, cand_grps: *mut u32, cand_grps_len: usize,
        out_misc: *mut u32, out_misc_len: usize,
    ) -> u32;
    fn victory_blood_v7_single_load_addrs(
        nb: u32, bound: u32, words: *const u32, words_len: usize,
        op_use: *const u32, op_use_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, blk_off: *const u32, blk_off_len: usize,
        blk_end: *const u32, blk_end_len: usize, blk_insts: *const u32, blk_insts_len: usize,
        idom: *const u32, idom_len: usize, alias: *const u32, alias_len: usize,
        use_cnt: *mut u32, use_cnt_len: usize, u2p_ptr: *mut u32, u2p_ptr_len: usize,
        u2p_addrs: *mut u32, u2p_addrs_len: usize, ptr_load: *mut u8, ptr_load_len: usize,
        single_load: *mut u8, single_load_len: usize, complex_out: *mut u32, complex_out_len: usize,
    ) -> u32;
    fn victory_blood_v7_build_live_csr(
        nb: u32, bound: u32, words: *const u32, words_len: usize,
        op_class: *const u8, op_class_len: usize, op_use: *const u32, op_use_len: usize,
        type_words: *const u32, type_words_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, blk_off: *const u32, blk_off_len: usize,
        blk_end: *const u32, blk_end_len: usize, blk_insts: *const u32, blk_insts_len: usize,
        lbl_to_blk: *const u32, lbl_to_blk_len: usize, id_to_idx: *mut u32, id_to_idx_len: usize,
        val_def: *mut u32, val_def_len: usize, val_w: *mut u32, val_w_len: usize,
        use_off: *mut u32, use_off_len: usize, cursor: *mut u32, cursor_len: usize,
        use_raw: *mut u64, use_raw_len: usize, use_blk: *mut u32, use_blk_len: usize,
        out_misc: *mut u32, out_misc_len: usize,
    ) -> u32;
    fn victory_blood_v7_live_gate_init(
        nb: u32, m: u32, pred_off: *const u32, pred_off_len: usize,
        pred_dst: *const u32, pred_dst_len: usize, val_def: *const u32, val_def_len: usize,
        val_w: *const u32, val_w_len: usize, use_off: *const u32, use_off_len: usize,
        use_blk: *const u32, use_blk_len: usize, seen_top: *mut u32, seen_top_len: usize,
        seen_end: *mut u32, seen_end_len: usize, stack: *mut u32, stack_len: usize,
        top: *mut u32, top_len: usize, end: *mut u32, end_len: usize,
        pair_blk: *mut u32, pair_blk_len: usize, pair_val: *mut u32, pair_val_len: usize,
    ) -> u64;
    fn victory_blood_v7_compute_peaks(
        nb: u32, m: u32, pair_n: u32, words: *const u32, words_len: usize,
        op_class: *const u8, op_class_len: usize, op_use: *const u32, op_use_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, blk_off: *const u32, blk_off_len: usize,
        blk_end: *const u32, blk_end_len: usize, blk_insts: *const u32, blk_insts_len: usize,
        id_to_idx: *const u32, id_to_idx_len: usize, val_w: *const u32, val_w_len: usize,
        top: *const u32, top_len: usize, end: *const u32, end_len: usize,
        pair_blk: *const u32, pair_blk_len: usize, pair_val: *const u32, pair_val_len: usize,
        end_off: *mut u32, end_off_len: usize, end_cur: *mut u32, end_cur_len: usize,
        end_vals: *mut u32, end_vals_len: usize, in_set: *mut u32, in_set_len: usize,
        peak: *mut u32, peak_len: usize,
    ) -> u32;
    fn victory_blood_v7_rewrite_all(
        nb: u32, words: *mut u32, words_len: usize, op_use: *const u32, op_use_len: usize,
        inst_op: *const u32, inst_op_len: usize, inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize, blk_off: *const u32, blk_off_len: usize,
        blk_end: *const u32, blk_end_len: usize, blk_insts: *const u32, blk_insts_len: usize,
        alias: *const u32, alias_len: usize, complex_out: *mut u32, complex_out_len: usize,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2+BMI1+BMI2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Reusable scratch buffers for `spirv_opt_v7` passes.
#[derive(Default)]
pub struct V7Scratch {
    pub words: Vec<u32>, pub inst_op: Vec<u32>, pub inst_at: Vec<u32>, pub inst_len: Vec<u32>,
    pub fn_start: Vec<u32>, pub fn_end: Vec<u32>, pub def_idx: Vec<u32>,
    pub dec_state: Vec<u8>, pub scalar_types: Vec<u8>, pub type_words: Vec<u32>,
    pub is_wide: Vec<u8>, pub is_const: Vec<u8>, pub const_u32: Vec<u32>,
    pub has_u32: Vec<u8>, pub const_i32: Vec<u32>, pub has_i32: Vec<u8>,
    pub out_meta: [u32; 10], pub out_misc: [u32; 4],
    pub blk_lbl: Vec<u32>, pub blk_bs: Vec<u32>, pub blk_be: Vec<u32>,
    pub blk_off: Vec<u32>, pub blk_end: Vec<u32>, pub blk_insts: Vec<u32>,
    pub lbl_to_blk: Vec<u32>, pub pred_off: Vec<u32>, pub pred_dst: Vec<u32>,
    pub succ_off: Vec<u32>, pub succ_dst: Vec<u32>, pub cursor: Vec<u32>,
    pub reachable: Vec<u8>, pub bfs_q: Vec<u32>, pub def_blk: Vec<u32>,
    pub idom: Vec<u32>, pub span_s: Vec<u32>, pub span_e: Vec<u32>,
    pub tour_blk: Vec<u32>, pub loop_hdrs: Vec<u32>, pub loop_after: Vec<u32>,
    pub nest_hash: Vec<u64>, pub nest_depth: Vec<u32>, pub nest_inner: Vec<u32>,
    pub nest_off: Vec<u32>, pub nest_hdrs: Vec<u32>,
    pub alias: Vec<u32>, pub ht_grp: Vec<u32>, pub ht_hash: Vec<u64>,
    pub grp_rep: Vec<u32>, pub grp_head: Vec<u32>, pub grp_tail: Vec<u32>, pub grp_cnt: Vec<u32>,
    pub occ_next: Vec<u32>, pub occ_blk: Vec<u32>, pub occ_pos: Vec<u32>,
    pub occ_id: Vec<u32>, pub occ_res: Vec<u32>, pub cand_grps: Vec<u32>,
    pub use_cnt: Vec<u32>, pub u2p_ptr: Vec<u32>, pub u2p_addrs: Vec<u32>,
    pub ptr_load: Vec<u8>, pub single_load: Vec<u8>, pub complex_out: Vec<u32>,
    pub id_to_idx: Vec<u32>, pub val_def: Vec<u32>, pub val_w: Vec<u32>,
    pub use_off: Vec<u32>, pub use_raw: Vec<u64>, pub use_blk: Vec<u32>,
    pub seen_top: Vec<u32>, pub seen_end: Vec<u32>, pub stack: Vec<u32>,
    pub top: Vec<u32>, pub end: Vec<u32>, pub peak: Vec<u32>,
    pub pair_blk: Vec<u32>, pub pair_val: Vec<u32>,
    pub end_off: Vec<u32>, pub end_cur: Vec<u32>, pub end_vals: Vec<u32>, pub in_set: Vec<u32>,
}

impl V7Scratch {
    pub fn reserve_module(&mut self, word_count: usize, bound: usize) {
        if self.inst_op.len() < word_count {
            self.inst_op.resize(word_count, 0);
            self.inst_at.resize(word_count, 0);
            self.inst_len.resize(word_count, 0);
        }
        if self.fn_start.len() < 1024 {
            self.fn_start.resize(1024, 0);
            self.fn_end.resize(1024, 0);
        }
        if self.def_idx.len() < bound {
            for v in [&mut self.def_idx, &mut self.lbl_to_blk, &mut self.def_blk, &mut self.alias, &mut self.id_to_idx] {
                v.resize(bound, NONE_U32);
            }
            for v in [&mut self.type_words, &mut self.const_u32, &mut self.const_i32] {
                v.resize(bound, 0);
            }
            for v in [&mut self.dec_state, &mut self.scalar_types, &mut self.is_wide, &mut self.is_const, &mut self.has_u32, &mut self.has_i32] {
                v.resize(bound, 0);
            }
        }
        if self.complex_out.len() < 4096 {
            self.complex_out.resize(4096, 0);
        }
    }

    pub fn reserve_fn(&mut self, nb: usize, edge_cap: usize, inst_cap: usize) {
        if self.blk_lbl.len() < nb + 1 {
            let cap = (nb + 1).max(256);
            for v in [
                &mut self.blk_lbl, &mut self.blk_bs, &mut self.blk_be, &mut self.blk_off, &mut self.blk_end,
                &mut self.cursor, &mut self.bfs_q, &mut self.tour_blk, &mut self.loop_hdrs, &mut self.nest_depth,
                &mut self.seen_top, &mut self.seen_end, &mut self.stack, &mut self.top, &mut self.end,
                &mut self.peak, &mut self.end_cur,
            ] { v.resize(cap, 0); }
            for v in [&mut self.idom, &mut self.span_s, &mut self.span_e, &mut self.loop_after, &mut self.nest_inner] {
                v.resize(cap, NONE_U32);
            }
            for v in [&mut self.pred_off, &mut self.succ_off, &mut self.nest_off, &mut self.end_off] {
                v.resize(cap + 1, 0);
            }
            self.reachable.resize(cap, 0);
            self.nest_hash.resize(cap, 0);
        }
        if self.pred_dst.len() < edge_cap {
            let ec = edge_cap.max(512);
            self.pred_dst.resize(ec, 0);
            self.succ_dst.resize(ec, 0);
        }
        if self.blk_insts.len() < inst_cap { self.blk_insts.resize(inst_cap.max(1024), 0); }
        if self.nest_hdrs.len() < nb * 4 + 256 { self.nest_hdrs.resize(nb * 4 + 256, 0); }
    }

    pub fn reserve_group(&mut self, inst_count: usize) {
        let ht_cap = (inst_count * 2).max(64).next_power_of_two();
        if self.ht_grp.len() < ht_cap {
            self.ht_grp.resize(ht_cap, NONE_U32);
            self.ht_hash.resize(ht_cap, 0);
        }
        if self.grp_rep.len() < inst_count + 16 {
            let c = (inst_count + 16).max(256);
            for v in [
                &mut self.grp_rep, &mut self.grp_head, &mut self.grp_tail, &mut self.grp_cnt,
                &mut self.occ_blk, &mut self.occ_pos, &mut self.occ_id, &mut self.occ_res, &mut self.cand_grps,
            ] { v.resize(c, 0); }
            self.occ_next.resize(c, NONE_U32);
        }
    }

    pub fn reserve_single_load(&mut self, bound: usize) {
        if self.use_cnt.len() < bound {
            self.use_cnt.resize(bound, 0);
            self.u2p_ptr.resize(bound, NONE_U32);
            self.u2p_addrs.resize(bound, 0);
            self.ptr_load.resize(bound, 0);
            self.single_load.resize(bound, 0);
        }
    }

    pub fn reserve_live(&mut self, val_cap: usize, use_cap: usize, pair_cap: usize) {
        if self.val_def.len() < val_cap {
            let m = val_cap.max(256);
            self.val_def.resize(m, 0);
            self.val_w.resize(m, 0);
            self.use_off.resize(m + 1, 0);
            self.in_set.resize(m, 0);
            if self.cursor.len() < m { self.cursor.resize(m, 0); }
        }
        if self.use_raw.len() < use_cap {
            let u = use_cap.max(1024);
            self.use_raw.resize(u, 0);
            self.use_blk.resize(u, 0);
        }
        if self.pair_blk.len() < pair_cap {
            let p = pair_cap.max(4096);
            self.pair_blk.resize(p, 0);
            self.pair_val.resize(p, 0);
            self.end_vals.resize(p, 0);
        }
    }
}

pub fn fill_u32(dst: &mut [u32], val: u32, n: usize) -> bool {
    if n > dst.len() || n > u32::MAX as usize - 1 { return false; }
    unsafe { victory_blood_v7_fill_u32(dst.as_mut_ptr(), dst.len(), val, n as u32) != NONE_U32 }
}

pub fn copy_u32(src: &[u32], src_off: usize, dst: &mut [u32], dst_off: usize, n: usize) -> bool {
    let (Some(se), Some(de)) = (src_off.checked_add(n), dst_off.checked_add(n)) else { return false };
    if se > src.len() || de > dst.len() || se > u32::MAX as usize - 1 || de > u32::MAX as usize - 1 { return false; }
    unsafe {
        victory_blood_v7_copy_u32(src.as_ptr(), src.len(), src_off as u32, dst.as_mut_ptr(), dst.len(), dst_off as u32, n as u32) != NONE_U32
    }
}

pub fn parse_module(sc: &mut V7Scratch, op_class: &[u8], bound: usize, hg_bool: u32) -> Option<bool> {
    if bound > u32::MAX as usize - 1 || sc.words.len() > u32::MAX as usize - 1 { return Some(false); }
    let rc = unsafe {
        victory_blood_v7_parse_module(
            sc.words.as_ptr(), sc.words.len(), op_class.as_ptr(), op_class.len(), bound as u32, hg_bool,
            sc.inst_op.as_mut_ptr(), sc.inst_op.len(), sc.inst_at.as_mut_ptr(), sc.inst_at.len(),
            sc.inst_len.as_mut_ptr(), sc.inst_len.len(), sc.fn_start.as_mut_ptr(), sc.fn_start.len(),
            sc.fn_end.as_mut_ptr(), sc.fn_end.len(), sc.def_idx.as_mut_ptr(), sc.def_idx.len(),
            sc.dec_state.as_mut_ptr(), sc.dec_state.len(), sc.scalar_types.as_mut_ptr(), sc.scalar_types.len(),
            sc.type_words.as_mut_ptr(), sc.type_words.len(), sc.is_wide.as_mut_ptr(), sc.is_wide.len(),
            sc.is_const.as_mut_ptr(), sc.is_const.len(), sc.const_u32.as_mut_ptr(), sc.const_u32.len(),
            sc.has_u32.as_mut_ptr(), sc.has_u32.len(), sc.const_i32.as_mut_ptr(), sc.const_i32.len(),
            sc.has_i32.as_mut_ptr(), sc.has_i32.len(), sc.out_meta.as_mut_ptr(), sc.out_meta.len(),
        )
    };
    match rc { 1 => Some(true), 0 => Some(false), _ => None }
}

pub fn build_fn_blocks(sc: &mut V7Scratch, op_class: &[u8], fstart: u32, fend: u32, bound: usize) -> Option<usize> {
    let rc = unsafe {
        victory_blood_v7_build_fn_blocks(
            sc.words.as_ptr(), sc.words.len(), op_class.as_ptr(), op_class.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), fstart, fend, bound as u32,
            sc.blk_lbl.as_mut_ptr(), sc.blk_lbl.len(), sc.blk_bs.as_mut_ptr(), sc.blk_bs.len(),
            sc.blk_be.as_mut_ptr(), sc.blk_be.len(), sc.lbl_to_blk.as_mut_ptr(), sc.lbl_to_blk.len(),
            sc.pred_off.as_mut_ptr(), sc.pred_off.len(), sc.pred_dst.as_mut_ptr(), sc.pred_dst.len(),
            sc.succ_off.as_mut_ptr(), sc.succ_off.len(), sc.succ_dst.as_mut_ptr(), sc.succ_dst.len(),
            sc.cursor.as_mut_ptr(), sc.cursor.len(), sc.reachable.as_mut_ptr(), sc.reachable.len(),
            sc.bfs_q.as_mut_ptr(), sc.bfs_q.len(), sc.def_blk.as_mut_ptr(), sc.def_blk.len(),
            sc.out_misc.as_mut_ptr(), sc.out_misc.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

pub fn loop_nests(sc: &mut V7Scratch, nb: usize) -> Option<usize> {
    let rc = unsafe {
        victory_blood_v7_loop_nests(
            nb as u32, sc.words.as_ptr(), sc.words.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.blk_bs.as_ptr(), sc.blk_bs.len(), sc.blk_be.as_ptr(), sc.blk_be.len(),
            sc.lbl_to_blk.as_ptr(), sc.lbl_to_blk.len(), sc.idom.as_ptr(), sc.idom.len(),
            sc.span_s.as_ptr(), sc.span_s.len(), sc.span_e.as_ptr(), sc.span_e.len(),
            sc.tour_blk.as_mut_ptr(), sc.tour_blk.len(), sc.loop_hdrs.as_mut_ptr(), sc.loop_hdrs.len(),
            sc.loop_after.as_mut_ptr(), sc.loop_after.len(), sc.nest_hash.as_mut_ptr(), sc.nest_hash.len(),
            sc.nest_depth.as_mut_ptr(), sc.nest_depth.len(), sc.nest_inner.as_mut_ptr(), sc.nest_inner.len(),
            sc.nest_off.as_mut_ptr(), sc.nest_off.len(), sc.nest_hdrs.as_mut_ptr(), sc.nest_hdrs.len(),
            sc.cursor.as_mut_ptr(), sc.cursor.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

pub fn group_exprs(sc: &mut V7Scratch, mode: u32, nb: usize, glsl_id: u32, allow_umul: bool, op_class: &[u8]) -> Option<usize> {
    let ht_len = sc.ht_grp.len().min(sc.ht_hash.len());
    let ht_pow2 = if ht_len.is_power_of_two() { ht_len } else { ht_len.next_power_of_two() / 2 };
    if ht_pow2 < 16 { return None; }
    let rc = unsafe {
        victory_blood_v7_group_exprs(
            mode, nb as u32, glsl_id, u32::from(allow_umul),
            sc.words.as_ptr(), sc.words.len(), op_class.as_ptr(), op_class.len(),
            sc.scalar_types.as_ptr(), sc.scalar_types.len(), sc.dec_state.as_ptr(), sc.dec_state.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), sc.blk_off.as_ptr(), sc.blk_off.len(),
            sc.blk_end.as_ptr(), sc.blk_end.len(), sc.blk_insts.as_ptr(), sc.blk_insts.len(),
            sc.idom.as_ptr(), sc.idom.len(), sc.alias.as_ptr(), sc.alias.len(),
            sc.ht_grp.as_mut_ptr(), ht_pow2, sc.ht_hash.as_mut_ptr(), ht_pow2,
            sc.grp_rep.as_mut_ptr(), sc.grp_rep.len(), sc.grp_head.as_mut_ptr(), sc.grp_head.len(),
            sc.grp_tail.as_mut_ptr(), sc.grp_tail.len(), sc.grp_cnt.as_mut_ptr(), sc.grp_cnt.len(),
            sc.occ_next.as_mut_ptr(), sc.occ_next.len(), sc.occ_blk.as_mut_ptr(), sc.occ_blk.len(),
            sc.occ_pos.as_mut_ptr(), sc.occ_pos.len(), sc.occ_id.as_mut_ptr(), sc.occ_id.len(),
            sc.occ_res.as_mut_ptr(), sc.occ_res.len(), sc.cand_grps.as_mut_ptr(), sc.cand_grps.len(),
            sc.out_misc.as_mut_ptr(), sc.out_misc.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

pub fn single_load_addrs(sc: &mut V7Scratch, nb: usize, bound: usize, op_use: &[u32]) -> Option<usize> {
    let rc = unsafe {
        victory_blood_v7_single_load_addrs(
            nb as u32, bound as u32, sc.words.as_ptr(), sc.words.len(), op_use.as_ptr(), op_use.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), sc.blk_off.as_ptr(), sc.blk_off.len(),
            sc.blk_end.as_ptr(), sc.blk_end.len(), sc.blk_insts.as_ptr(), sc.blk_insts.len(),
            sc.idom.as_ptr(), sc.idom.len(), sc.alias.as_ptr(), sc.alias.len(),
            sc.use_cnt.as_mut_ptr(), sc.use_cnt.len(), sc.u2p_ptr.as_mut_ptr(), sc.u2p_ptr.len(),
            sc.u2p_addrs.as_mut_ptr(), sc.u2p_addrs.len(), sc.ptr_load.as_mut_ptr(), sc.ptr_load.len(),
            sc.single_load.as_mut_ptr(), sc.single_load.len(), sc.complex_out.as_mut_ptr(), sc.complex_out.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

pub fn build_live_csr(sc: &mut V7Scratch, nb: usize, bound: usize, op_class: &[u8], op_use: &[u32]) -> Option<(usize, usize, usize)> {
    let rc = unsafe {
        victory_blood_v7_build_live_csr(
            nb as u32, bound as u32, sc.words.as_ptr(), sc.words.len(),
            op_class.as_ptr(), op_class.len(), op_use.as_ptr(), op_use.len(),
            sc.type_words.as_ptr(), sc.type_words.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), sc.blk_off.as_ptr(), sc.blk_off.len(),
            sc.blk_end.as_ptr(), sc.blk_end.len(), sc.blk_insts.as_ptr(), sc.blk_insts.len(),
            sc.lbl_to_blk.as_ptr(), sc.lbl_to_blk.len(), sc.id_to_idx.as_mut_ptr(), sc.id_to_idx.len(),
            sc.val_def.as_mut_ptr(), sc.val_def.len(), sc.val_w.as_mut_ptr(), sc.val_w.len(),
            sc.use_off.as_mut_ptr(), sc.use_off.len(), sc.cursor.as_mut_ptr(), sc.cursor.len(),
            sc.use_raw.as_mut_ptr(), sc.use_raw.len(), sc.use_blk.as_mut_ptr(), sc.use_blk.len(),
            sc.out_misc.as_mut_ptr(), sc.out_misc.len(),
        )
    };
    (rc != NONE_U32).then_some((sc.out_misc[0] as usize, sc.out_misc[1] as usize, sc.out_misc[2] as usize))
}

pub fn live_gate_init(sc: &mut V7Scratch, nb: usize, m: usize) -> Option<usize> {
    let rc = unsafe {
        victory_blood_v7_live_gate_init(
            nb as u32, m as u32, sc.pred_off.as_ptr(), sc.pred_off.len(),
            sc.pred_dst.as_ptr(), sc.pred_dst.len(), sc.val_def.as_ptr(), sc.val_def.len(),
            sc.val_w.as_ptr(), sc.val_w.len(), sc.use_off.as_ptr(), sc.use_off.len(),
            sc.use_blk.as_ptr(), sc.use_blk.len(), sc.seen_top.as_mut_ptr(), sc.seen_top.len(),
            sc.seen_end.as_mut_ptr(), sc.seen_end.len(), sc.stack.as_mut_ptr(), sc.stack.len(),
            sc.top.as_mut_ptr(), sc.top.len(), sc.end.as_mut_ptr(), sc.end.len(),
            sc.pair_blk.as_mut_ptr(), sc.pair_blk.len(), sc.pair_val.as_mut_ptr(), sc.pair_val.len(),
        )
    };
    (rc != u64::MAX).then_some(rc as usize)
}

pub fn compute_peaks(sc: &mut V7Scratch, nb: usize, m: usize, pair_n: usize, op_class: &[u8], op_use: &[u32]) -> bool {
    unsafe {
        victory_blood_v7_compute_peaks(
            nb as u32, m as u32, pair_n as u32, sc.words.as_ptr(), sc.words.len(),
            op_class.as_ptr(), op_class.len(), op_use.as_ptr(), op_use.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), sc.blk_off.as_ptr(), sc.blk_off.len(),
            sc.blk_end.as_ptr(), sc.blk_end.len(), sc.blk_insts.as_ptr(), sc.blk_insts.len(),
            sc.id_to_idx.as_ptr(), sc.id_to_idx.len(), sc.val_w.as_ptr(), sc.val_w.len(),
            sc.top.as_ptr(), sc.top.len(), sc.end.as_ptr(), sc.end.len(),
            sc.pair_blk.as_ptr(), sc.pair_blk.len(), sc.pair_val.as_ptr(), sc.pair_val.len(),
            sc.end_off.as_mut_ptr(), sc.end_off.len(), sc.end_cur.as_mut_ptr(), sc.end_cur.len(),
            sc.end_vals.as_mut_ptr(), sc.end_vals.len(), sc.in_set.as_mut_ptr(), sc.in_set.len(),
            sc.peak.as_mut_ptr(), sc.peak.len(),
        ) == 1
    }
}

pub fn rewrite_all(sc: &mut V7Scratch, nb: usize, op_use: &[u32]) -> Option<usize> {
    let rc = unsafe {
        victory_blood_v7_rewrite_all(
            nb as u32, sc.words.as_mut_ptr(), sc.words.len(), op_use.as_ptr(), op_use.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(), sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(), sc.blk_off.as_ptr(), sc.blk_off.len(),
            sc.blk_end.as_ptr(), sc.blk_end.len(), sc.blk_insts.as_ptr(), sc.blk_insts.len(),
            sc.alias.as_ptr(), sc.alias.len(), sc.complex_out.as_mut_ptr(), sc.complex_out.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}
