//! Safe wrappers for `blood/kernels/spirv_opt_v4.blood` (W3-08: `lca_load_hoist` + `bitcast_opt`):
//! - `lca_pure_groups`: single-pass flat open-addressed CSE grouping + Euler-tour LCA.
//! - `gate_build_uses`: flat CSR `val -> (use_raw, use_blk)` builder for `FastGate`.
//! - `gate_peaks`: epoch-stamped reverse block scan computing exact `peak[b]`.
//! - `bc_build_csr`: single-pass dense `def_idx`, `res_ty`, `use_count`, deduplicated CSR
//!   `use_off`/`use_inst`, and block map builder for `bitcast_opt::index_fn`.
//! - `bc_sweep_dead`: fixpoint dead-`OpBitcast` sweep over dense `use_count`.
//! - `rewrite_ids`: dense alias resolution over flat ID slices.

const NONE_U32: u32 = u32::MAX;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v4_lca_pure_groups(
        ni: u32,
        nb: u32,
        inst_op: *const u32,
        inst_op_len: usize,
        inst_ty: *const u32,
        inst_ty_len: usize,
        inst_dec: *const u8,
        inst_dec_len: usize,
        inst_flags: *const u8,
        inst_flags_len: usize,
        inst_blk: *const u32,
        inst_blk_len: usize,
        inst_arg_off: *const u32,
        inst_arg_off_len: usize,
        inst_args: *const u32,
        inst_args_len: usize,
        alias: *const u32,
        alias_len: usize,
        idom: *const u32,
        idom_len: usize,
        span_s: *const u32,
        span_s_len: usize,
        span_e: *const u32,
        span_e_len: usize,
        canon_args: *mut u32,
        canon_args_len: usize,
        ht_head: *mut u32,
        ht_head_len: usize,
        grp_next: *mut u32,
        grp_next_len: usize,
        grp_rep: *mut u32,
        grp_rep_len: usize,
        grp_cnt: *mut u32,
        grp_cnt_len: usize,
        grp_head: *mut u32,
        grp_head_len: usize,
        grp_tail: *mut u32,
        grp_tail_len: usize,
        inst_next: *mut u32,
        inst_next_len: usize,
        grp_dup_off: *mut u32,
        grp_dup_off_len: usize,
        out_off: *mut u32,
        out_off_len: usize,
        out_inst: *mut u32,
        out_inst_len: usize,
        out_lca: *mut u32,
        out_lca_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v4_gate_build_uses(
        ni: u32,
        m_in: u32,
        inst_alive: *const u8,
        inst_alive_len: usize,
        inst_blk: *const u32,
        inst_blk_len: usize,
        inst_pos: *const u32,
        inst_pos_len: usize,
        inst_use_off: *const u32,
        inst_use_off_len: usize,
        inst_use_val: *const u32,
        inst_use_val_len: usize,
        inst_use_phi_blk: *const u32,
        inst_use_phi_blk_len: usize,
        use_off: *mut u32,
        use_off_len: usize,
        cursor: *mut u32,
        cursor_len: usize,
        use_raw: *mut u64,
        use_raw_len: usize,
        use_blk: *mut u32,
        use_blk_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v4_gate_peaks(
        nb: u32,
        m_in: u32,
        pair_n: u32,
        blk_inst_off: *const u32,
        blk_inst_off_len: usize,
        blk_insts: *const u32,
        blk_insts_len: usize,
        inst_is_phi: *const u8,
        inst_is_phi_len: usize,
        inst_def_val: *const u32,
        inst_def_val_len: usize,
        inst_use_off: *const u32,
        inst_use_off_len: usize,
        inst_use_val: *const u32,
        inst_use_val_len: usize,
        val_w: *const u32,
        val_w_len: usize,
        top: *const u32,
        top_len: usize,
        end: *const u32,
        end_len: usize,
        pair_blk: *const u32,
        pair_blk_len: usize,
        pair_val: *const u32,
        pair_val_len: usize,
        end_off: *mut u32,
        end_off_len: usize,
        end_cur: *mut u32,
        end_cur_len: usize,
        end_vals: *mut u32,
        end_vals_len: usize,
        in_set: *mut u32,
        in_set_len: usize,
        peak: *mut u32,
        peak_len: usize,
    ) -> u32;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v4_bc_build_csr(
        ni: u32,
        id_len_in: u32,
        inst_dead: *const u8,
        inst_dead_len: usize,
        inst_op: *const u32,
        inst_op_len: usize,
        inst_def_id: *const u32,
        inst_def_id_len: usize,
        inst_res_ty: *const u32,
        inst_res_ty_len: usize,
        inst_label_id: *const u32,
        inst_label_id_len: usize,
        inst_use_off: *const u32,
        inst_use_off_len: usize,
        inst_use_ids: *const u32,
        inst_use_ids_len: usize,
        def_idx: *mut u32,
        def_idx_len: usize,
        res_ty: *mut u32,
        res_ty_len: usize,
        use_count: *mut u32,
        use_count_len: usize,
        last_inst: *mut u32,
        last_inst_len: usize,
        use_off: *mut u32,
        use_off_len: usize,
        cursor: *mut u32,
        cursor_len: usize,
        use_inst: *mut u32,
        use_inst_len: usize,
        inst_blk: *mut u32,
        inst_blk_len: usize,
        blk_start: *mut u32,
        blk_start_len: usize,
        blk_end: *mut u32,
        blk_end_len: usize,
        label_to_blk: *mut u32,
        label_to_blk_len: usize,
    ) -> u64;

    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v4_bc_sweep_dead(
        ni: u32,
        id_len_in: u32,
        inst_op: *const u32,
        inst_op_len: usize,
        inst_res: *const u32,
        inst_res_len: usize,
        inst_use_off: *const u32,
        inst_use_off_len: usize,
        inst_use_ids: *const u32,
        inst_use_ids_len: usize,
        decorated: *const u8,
        decorated_len: usize,
        inst_dead: *mut u8,
        inst_dead_len: usize,
        use_count: *mut u32,
        use_count_len: usize,
    ) -> u32;

    fn victory_blood_v4_rewrite_ids(
        count: u32,
        alias: *const u32,
        alias_len: usize,
        ids: *mut u32,
        ids_len: usize,
    ) -> u32;
}

/// Reusable scratch/output workspace for [`lca_pure_groups`].
#[derive(Default)]
pub struct LcaGroupsScratch {
    pub canon_args: Vec<u32>,
    pub ht_head: Vec<u32>,
    pub grp_next: Vec<u32>,
    pub grp_rep: Vec<u32>,
    pub grp_cnt: Vec<u32>,
    pub grp_head: Vec<u32>,
    pub grp_tail: Vec<u32>,
    pub inst_next: Vec<u32>,
    pub grp_dup_off: Vec<u32>,
    pub out_off: Vec<u32>,
    pub out_inst: Vec<u32>,
    pub out_lca: Vec<u32>,
}

impl LcaGroupsScratch {
    pub fn ensure(&mut self, ni: usize, total_args: usize) {
        let ht_need = (ni * 2).next_power_of_two().max(64);
        if self.ht_head.len() < ht_need {
            self.ht_head.clear();
            self.ht_head.resize(ht_need, NONE_U32);
        }
        let g_cap = ni.max(16);
        let out_g_cap = (ni / 2 + 1).max(16);
        if self.canon_args.len() < total_args { self.canon_args.resize(total_args, 0); }
        if self.grp_next.len() < g_cap { self.grp_next.resize(g_cap, 0); }
        if self.grp_rep.len() < g_cap { self.grp_rep.resize(g_cap, 0); }
        if self.grp_cnt.len() < g_cap { self.grp_cnt.resize(g_cap, 0); }
        if self.grp_head.len() < g_cap { self.grp_head.resize(g_cap, 0); }
        if self.grp_tail.len() < g_cap { self.grp_tail.resize(g_cap, 0); }
        if self.inst_next.len() < ni { self.inst_next.resize(ni, 0); }
        if self.grp_dup_off.len() < g_cap { self.grp_dup_off.resize(g_cap, 0); }
        if self.out_off.len() < out_g_cap + 1 { self.out_off.resize(out_g_cap + 1, 0); }
        if self.out_inst.len() < ni { self.out_inst.resize(ni, 0); }
        if self.out_lca.len() < out_g_cap { self.out_lca.resize(out_g_cap, 0); }
    }
}

/// Groups alive CSE-eligible pure instructions and emits only duplicate groups (`count >= 2`)
/// with their dominator LCA into `scratch.{out_off, out_inst, out_lca}`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn lca_pure_groups(
    ni: usize,
    nb: usize,
    inst_op: &[u32],
    inst_ty: &[u32],
    inst_dec: &[u8],
    inst_flags: &[u8],
    inst_blk: &[u32],
    inst_arg_off: &[u32],
    inst_args: &[u32],
    alias: &[u32],
    idom: &[u32],
    span_s: &[u32],
    span_e: &[u32],
    scratch: &mut LcaGroupsScratch,
) -> Option<usize> {
    scratch.ensure(ni, inst_args.len());
    // SAFETY: all slices are live with exact lengths; inputs and outputs are disjoint.
    let rc = unsafe {
        victory_blood_v4_lca_pure_groups(
            ni as u32, nb as u32,
            inst_op.as_ptr(), inst_op.len(),
            inst_ty.as_ptr(), inst_ty.len(),
            inst_dec.as_ptr(), inst_dec.len(),
            inst_flags.as_ptr(), inst_flags.len(),
            inst_blk.as_ptr(), inst_blk.len(),
            inst_arg_off.as_ptr(), inst_arg_off.len(),
            inst_args.as_ptr(), inst_args.len(),
            alias.as_ptr(), alias.len(),
            idom.as_ptr(), idom.len(),
            span_s.as_ptr(), span_s.len(),
            span_e.as_ptr(), span_e.len(),
            scratch.canon_args.as_mut_ptr(), scratch.canon_args.len(),
            scratch.ht_head.as_mut_ptr(), scratch.ht_head.len(),
            scratch.grp_next.as_mut_ptr(), scratch.grp_next.len(),
            scratch.grp_rep.as_mut_ptr(), scratch.grp_rep.len(),
            scratch.grp_cnt.as_mut_ptr(), scratch.grp_cnt.len(),
            scratch.grp_head.as_mut_ptr(), scratch.grp_head.len(),
            scratch.grp_tail.as_mut_ptr(), scratch.grp_tail.len(),
            scratch.inst_next.as_mut_ptr(), scratch.inst_next.len(),
            scratch.grp_dup_off.as_mut_ptr(), scratch.grp_dup_off.len(),
            scratch.out_off.as_mut_ptr(), scratch.out_off.len(),
            scratch.out_inst.as_mut_ptr(), scratch.out_inst.len(),
            scratch.out_lca.as_mut_ptr(), scratch.out_lca.len(),
        )
    };
    if rc == NONE_U32 {
        scratch.ht_head.fill(NONE_U32);
        return None;
    }
    Some(rc as usize)
}

/// Builds flat CSR `(use_off, use_raw, use_blk)` for `FastGate`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gate_build_uses(
    ni: usize,
    m: usize,
    inst_alive: &[u8],
    inst_blk: &[u32],
    inst_pos: &[u32],
    inst_use_off: &[u32],
    inst_use_val: &[u32],
    inst_use_phi_blk: &[u32],
    use_off: &mut [u32],
    cursor: &mut [u32],
    use_raw: &mut [u64],
    use_blk: &mut [u32],
) -> Option<usize> {
    // SAFETY: all slices are live with exact lengths and disjoint.
    let rc = unsafe {
        victory_blood_v4_gate_build_uses(
            ni as u32, m as u32,
            inst_alive.as_ptr(), inst_alive.len(),
            inst_blk.as_ptr(), inst_blk.len(),
            inst_pos.as_ptr(), inst_pos.len(),
            inst_use_off.as_ptr(), inst_use_off.len(),
            inst_use_val.as_ptr(), inst_use_val.len(),
            inst_use_phi_blk.as_ptr(), inst_use_phi_blk.len(),
            use_off.as_mut_ptr(), use_off.len(),
            cursor.as_mut_ptr(), cursor.len(),
            use_raw.as_mut_ptr(), use_raw.len(),
            use_blk.as_mut_ptr(), use_blk.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Computes exact `peak[0..nb]` for `FastGate` in a single zero-alloc reverse block scan.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gate_peaks(
    nb: usize,
    m: usize,
    pair_n: usize,
    blk_inst_off: &[u32],
    blk_insts: &[u32],
    inst_is_phi: &[u8],
    inst_def_val: &[u32],
    inst_use_off: &[u32],
    inst_use_val: &[u32],
    val_w: &[u32],
    top: &[u32],
    end: &[u32],
    pair_blk: &[u32],
    pair_val: &[u32],
    end_off: &mut [u32],
    end_cur: &mut [u32],
    end_vals: &mut [u32],
    in_set: &mut [u32],
    peak: &mut [u32],
) -> bool {
    // SAFETY: all slices are live with exact lengths and disjoint.
    let rc = unsafe {
        victory_blood_v4_gate_peaks(
            nb as u32, m as u32, pair_n as u32,
            blk_inst_off.as_ptr(), blk_inst_off.len(),
            blk_insts.as_ptr(), blk_insts.len(),
            inst_is_phi.as_ptr(), inst_is_phi.len(),
            inst_def_val.as_ptr(), inst_def_val.len(),
            inst_use_off.as_ptr(), inst_use_off.len(),
            inst_use_val.as_ptr(), inst_use_val.len(),
            val_w.as_ptr(), val_w.len(),
            top.as_ptr(), top.len(),
            end.as_ptr(), end.len(),
            pair_blk.as_ptr(), pair_blk.len(),
            pair_val.as_ptr(), pair_val.len(),
            end_off.as_mut_ptr(), end_off.len(),
            end_cur.as_mut_ptr(), end_cur.len(),
            end_vals.as_mut_ptr(), end_vals.len(),
            in_set.as_mut_ptr(), in_set.len(),
            peak.as_mut_ptr(), peak.len(),
        )
    };
    rc == 1
}

/// Reusable CSR buffers for [`bc_build_csr`].
#[derive(Default)]
pub struct BcCsrScratch {
    pub def_idx: Vec<u32>,
    pub res_ty: Vec<u32>,
    pub use_count: Vec<u32>,
    pub last_inst: Vec<u32>,
    pub use_off: Vec<u32>,
    pub cursor: Vec<u32>,
    pub use_inst: Vec<u32>,
    pub inst_blk: Vec<u32>,
    pub blk_start: Vec<u32>,
    pub blk_end: Vec<u32>,
    pub label_to_blk: Vec<u32>,
}

impl BcCsrScratch {
    pub fn ensure(&mut self, ni: usize, id_len: usize, total_uses: usize) {
        if self.def_idx.len() < id_len { self.def_idx.resize(id_len, NONE_U32); }
        if self.res_ty.len() < id_len { self.res_ty.resize(id_len, 0); }
        if self.use_count.len() < id_len { self.use_count.resize(id_len, 0); }
        if self.last_inst.len() < id_len { self.last_inst.resize(id_len, NONE_U32); }
        if self.use_off.len() < id_len + 1 { self.use_off.resize(id_len + 1, 0); }
        if self.cursor.len() < id_len { self.cursor.resize(id_len, 0); }
        if self.use_inst.len() < total_uses { self.use_inst.resize(total_uses, 0); }
        if self.inst_blk.len() < ni { self.inst_blk.resize(ni, NONE_U32); }
        let b_cap = ni.max(16);
        if self.blk_start.len() < b_cap { self.blk_start.resize(b_cap, 0); }
        if self.blk_end.len() < b_cap { self.blk_end.resize(b_cap, 0); }
        if self.label_to_blk.len() < id_len { self.label_to_blk.resize(id_len, NONE_U32); }
    }
}

/// Builds dense `bitcast_opt` index tables and deduplicated CSR use lists.
/// Returns `(nb, total_dedup_uses)` on success.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bc_build_csr(
    ni: usize,
    id_len: usize,
    inst_dead: &[u8],
    inst_op: &[u32],
    inst_def_id: &[u32],
    inst_res_ty: &[u32],
    inst_label_id: &[u32],
    inst_use_off: &[u32],
    inst_use_ids: &[u32],
    scratch: &mut BcCsrScratch,
) -> Option<(usize, usize)> {
    scratch.ensure(ni, id_len, inst_use_ids.len());
    // SAFETY: all slices are live with exact lengths and disjoint.
    let packed = unsafe {
        victory_blood_v4_bc_build_csr(
            ni as u32, id_len as u32,
            inst_dead.as_ptr(), inst_dead.len(),
            inst_op.as_ptr(), inst_op.len(),
            inst_def_id.as_ptr(), inst_def_id.len(),
            inst_res_ty.as_ptr(), inst_res_ty.len(),
            inst_label_id.as_ptr(), inst_label_id.len(),
            inst_use_off.as_ptr(), inst_use_off.len(),
            inst_use_ids.as_ptr(), inst_use_ids.len(),
            scratch.def_idx.as_mut_ptr(), scratch.def_idx.len(),
            scratch.res_ty.as_mut_ptr(), scratch.res_ty.len(),
            scratch.use_count.as_mut_ptr(), scratch.use_count.len(),
            scratch.last_inst.as_mut_ptr(), scratch.last_inst.len(),
            scratch.use_off.as_mut_ptr(), scratch.use_off.len(),
            scratch.cursor.as_mut_ptr(), scratch.cursor.len(),
            scratch.use_inst.as_mut_ptr(), scratch.use_inst.len(),
            scratch.inst_blk.as_mut_ptr(), scratch.inst_blk.len(),
            scratch.blk_start.as_mut_ptr(), scratch.blk_start.len(),
            scratch.blk_end.as_mut_ptr(), scratch.blk_end.len(),
            scratch.label_to_blk.as_mut_ptr(), scratch.label_to_blk.len(),
        )
    };
    if packed == u64::MAX {
        return None;
    }
    Some(((packed >> 32) as usize, (packed & 0xffff_ffff) as usize))
}

/// Fixpoint dead-`OpBitcast` sweep over dense `use_count`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bc_sweep_dead(
    ni: usize,
    id_len: usize,
    inst_op: &[u32],
    inst_res: &[u32],
    inst_use_off: &[u32],
    inst_use_ids: &[u32],
    decorated: &[u8],
    inst_dead: &mut [u8],
    use_count: &mut [u32],
) -> Option<usize> {
    // SAFETY: all slices are live with exact lengths and disjoint.
    let rc = unsafe {
        victory_blood_v4_bc_sweep_dead(
            ni as u32, id_len as u32,
            inst_op.as_ptr(), inst_op.len(),
            inst_res.as_ptr(), inst_res.len(),
            inst_use_off.as_ptr(), inst_use_off.len(),
            inst_use_ids.as_ptr(), inst_use_ids.len(),
            decorated.as_ptr(), decorated.len(),
            inst_dead.as_mut_ptr(), inst_dead.len(),
            use_count.as_mut_ptr(), use_count.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Resolves IDs in `ids[0..count]` through dense `alias[]`.
#[inline]
pub fn rewrite_ids(count: usize, alias: &[u32], ids: &mut [u32]) -> Option<usize> {
    // SAFETY: `alias` and `ids` are live and disjoint.
    let rc = unsafe {
        victory_blood_v4_rewrite_ids(count as u32, alias.as_ptr(), alias.len(), ids.as_mut_ptr(), ids.len())
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    super::root_scan::supported()
}
