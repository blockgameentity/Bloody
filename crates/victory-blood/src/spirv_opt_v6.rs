//! Safe wrappers for `blood/kernels/spirv_opt_v6.blood` (W6-16: `guard_dyn_coalesce`):
//! - `fill_u32`: AVX2 `u32x8` vectorized fill.
//! - `copy_u32`: AVX2 `u32x8` vectorized word slice copy.
//! - `parse_index`: single-pass SPIR-V parser, `scan_meta`, `scan_extra`, and `find_functions`.
//! - `build_fn_stats`: single-pass flat block table + dense CFG/use counters for one function.
//! - `find_chain`: exact `guard_dyn_coalesce` chain discovery (zero `HashMap`/`HashSet`).

pub const NONE_U32: u32 = u32::MAX;
pub const LOAD_STRIDE: usize = 20;

unsafe extern "C" {
    fn victory_blood_v6_fill_u32(dst: *mut u32, dst_len: usize, val: u32, n: u32) -> u32;
    fn victory_blood_v6_copy_u32(
        src: *const u32,
        src_len: usize,
        src_off: u32,
        dst: *mut u32,
        dst_len: usize,
        dst_off: u32,
        n: u32,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v6_parse_index(
        words: *const u32,
        words_len: usize,
        op_class: *const u8,
        op_class_len: usize,
        bound: u32,
        inst_op: *mut u32,
        inst_op_len: usize,
        inst_at: *mut u32,
        inst_at_len: usize,
        inst_len: *mut u32,
        inst_len_len: usize,
        fn_start: *mut u32,
        fn_start_len: usize,
        fn_end: *mut u32,
        fn_end_len: usize,
        def_idx: *mut u32,
        def_idx_len: usize,
        res_ty: *mut u32,
        res_ty_len: usize,
        const_u32: *mut u32,
        const_u32_len: usize,
        has_u32: *mut u8,
        has_u32_len: usize,
        const_i32: *mut u32,
        const_i32_len: usize,
        has_i32: *mut u8,
        has_i32_len: usize,
        is_zero: *mut u8,
        is_zero_len: usize,
        psb_ptr: *mut u32,
        psb_ptr_len: usize,
        vec_elem: *mut u32,
        vec_elem_len: usize,
        vec_lanes: *mut u8,
        vec_lanes_len: usize,
        out_meta: *mut u32,
        out_meta_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v6_build_fn_stats(
        words: *const u32,
        words_len: usize,
        op_class: *const u8,
        op_class_len: usize,
        inst_op: *const u32,
        inst_op_len: usize,
        inst_at: *const u32,
        inst_at_len: usize,
        inst_len: *const u32,
        inst_len_len: usize,
        fstart: u32,
        fend: u32,
        bound: u32,
        blk_lbl: *mut u32,
        blk_lbl_len: usize,
        blk_bs: *mut u32,
        blk_bs_len: usize,
        blk_be: *mut u32,
        blk_be_len: usize,
        lbl_to_blk: *mut u32,
        lbl_to_blk_len: usize,
        refs: *mut u32,
        refs_len: usize,
        phi_refs: *mut u32,
        phi_refs_len: usize,
        val_uses: *mut u32,
        val_uses_len: usize,
        pinned: *mut u8,
        pinned_len: usize,
        pred_cnt: *mut u32,
        pred_cnt_len: usize,
        pred0: *mut u32,
        pred0_len: usize,
    ) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_v6_find_chain(
        nb: u32,
        bound: u32,
        meta: *const u32,
        meta_len: usize,
        words: *const u32,
        words_len: usize,
        op_class: *const u8,
        op_class_len: usize,
        inst_op: *const u32,
        inst_op_len: usize,
        inst_at: *const u32,
        inst_at_len: usize,
        inst_len: *const u32,
        inst_len_len: usize,
        def_idx: *const u32,
        def_idx_len: usize,
        has_u32: *const u8,
        has_u32_len: usize,
        const_u32: *const u32,
        const_u32_len: usize,
        has_i32: *const u8,
        has_i32_len: usize,
        const_i32: *const u32,
        const_i32_len: usize,
        is_zero: *const u8,
        is_zero_len: usize,
        psb_ptr: *const u32,
        psb_ptr_len: usize,
        vec_elem: *const u32,
        vec_elem_len: usize,
        vec_lanes: *const u8,
        vec_lanes_len: usize,
        blk_lbl: *const u32,
        blk_lbl_len: usize,
        blk_bs: *const u32,
        blk_bs_len: usize,
        blk_be: *const u32,
        blk_be_len: usize,
        lbl_to_blk: *const u32,
        lbl_to_blk_len: usize,
        refs: *const u32,
        refs_len: usize,
        phi_refs: *const u32,
        phi_refs_len: usize,
        val_uses: *const u32,
        val_uses_len: usize,
        pinned: *const u8,
        pinned_len: usize,
        pred_cnt: *const u32,
        pred_cnt_len: usize,
        pred0: *const u32,
        pred0_len: usize,
        forbid: *mut u32,
        forbid_len: usize,
        out_loads: *mut u32,
        out_loads_len: usize,
        out_lanes: *mut u32,
        out_lanes_len: usize,
        out_seps: *mut u32,
        out_seps_len: usize,
        out_n_seps: *mut u32,
        out_n_seps_len: usize,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Reusable scratch storage for `parse_index`, `build_fn_stats`, and `find_chain`.
#[derive(Default)]
pub struct DynCoalesceScratch {
    pub words: Vec<u32>,
    pub inst_op: Vec<u32>,
    pub inst_at: Vec<u32>,
    pub inst_len: Vec<u32>,
    pub fn_start: Vec<u32>,
    pub fn_end: Vec<u32>,
    pub def_idx: Vec<u32>,
    pub res_ty: Vec<u32>,
    pub const_u32: Vec<u32>,
    pub has_u32: Vec<u8>,
    pub const_i32: Vec<u32>,
    pub has_i32: Vec<u8>,
    pub is_zero: Vec<u8>,
    pub psb_ptr: Vec<u32>,
    pub vec_elem: Vec<u32>,
    pub vec_lanes: Vec<u8>,
    pub blk_lbl: Vec<u32>,
    pub blk_bs: Vec<u32>,
    pub blk_be: Vec<u32>,
    pub lbl_to_blk: Vec<u32>,
    pub refs: Vec<u32>,
    pub phi_refs: Vec<u32>,
    pub val_uses: Vec<u32>,
    pub pinned: Vec<u8>,
    pub pred_cnt: Vec<u32>,
    pub pred0: Vec<u32>,
    pub forbid: Vec<u32>,
    pub out_loads: Vec<u32>,
    pub out_lanes: Vec<u32>,
    pub out_seps: Vec<u32>,
    pub out_meta: [u32; 8],
    pub out_n_seps: [u32; 1],
    pub out_words: Vec<u32>,
    pub remap_mark: Vec<u32>,
    pub remap_val: Vec<u32>,
    pub remap_epoch: u32,
}

impl DynCoalesceScratch {
    pub fn reserve_for(&mut self, word_count: usize, bound: usize) {
        let cap_i = word_count;
        if self.inst_op.len() < cap_i {
            self.inst_op.resize(cap_i, 0);
            self.inst_at.resize(cap_i, 0);
            self.inst_len.resize(cap_i, 0);
        }
        if self.fn_start.len() < 1024 {
            self.fn_start.resize(1024, 0);
            self.fn_end.resize(1024, 0);
        }
        if self.def_idx.len() < bound {
            self.def_idx.resize(bound, NONE_U32);
            self.res_ty.resize(bound, 0);
            self.const_u32.resize(bound, 0);
            self.has_u32.resize(bound, 0);
            self.const_i32.resize(bound, 0);
            self.has_i32.resize(bound, 0);
            self.is_zero.resize(bound, 0);
            self.psb_ptr.resize(bound, 0);
            self.vec_elem.resize(bound, 0);
            self.vec_lanes.resize(bound, 0);
            self.lbl_to_blk.resize(bound, NONE_U32);
            self.refs.resize(bound, 0);
            self.phi_refs.resize(bound, 0);
            self.val_uses.resize(bound, 0);
            self.pinned.resize(bound, 0);
            self.pred_cnt.resize(bound, 0);
            self.pred0.resize(bound, NONE_U32);
            self.forbid.resize(bound, 0);
        }
        let max_b = (word_count / 2).max(256);
        if self.blk_lbl.len() < max_b {
            self.blk_lbl.resize(max_b, 0);
            self.blk_bs.resize(max_b, 0);
            self.blk_be.resize(max_b, 0);
        }
        if self.out_loads.len() < 256 * LOAD_STRIDE {
            self.out_loads.resize(256 * LOAD_STRIDE, 0);
            self.out_lanes.resize(256 * 8, 0);
        }
        if self.out_seps.len() < 4096 {
            self.out_seps.resize(4096, 0);
        }
    }

    pub fn grow_fn_bufs(&mut self) {
        let n = self.fn_start.len().max(1024) * 2;
        self.fn_start.resize(n, 0);
        self.fn_end.resize(n, 0);
    }

    pub fn grow_chain_bufs(&mut self) {
        let nc = (self.out_loads.len() / LOAD_STRIDE).max(256) * 2;
        self.out_loads.resize(nc * LOAD_STRIDE, 0);
        self.out_lanes.resize(nc * 8, 0);
        self.out_seps.resize(self.out_seps.len().max(4096) * 2, 0);
    }

    pub fn next_remap_epoch(&mut self, bound: usize) -> u32 {
        if self.remap_mark.len() < bound {
            self.remap_mark.resize(bound, 0);
            self.remap_val.resize(bound, 0);
        }
        self.remap_epoch = self.remap_epoch.wrapping_add(1);
        if self.remap_epoch == 0 {
            self.remap_mark[..bound].fill(0);
            self.remap_epoch = 1;
        }
        self.remap_epoch
    }
}

/// Result of `parse_index`: `Some(true)` = valid + required types present,
/// `Some(false)` = invalid/missing types, `None` = scratch buffer too small.
pub fn parse_index(sc: &mut DynCoalesceScratch, op_class: &[u8], bound: usize) -> Option<bool> {
    if bound > u32::MAX as usize - 1 || sc.words.len() > u32::MAX as usize - 1 {
        return Some(false);
    }
    let rc = unsafe {
        victory_blood_v6_parse_index(
            sc.words.as_ptr(), sc.words.len(),
            op_class.as_ptr(), op_class.len(),
            bound as u32,
            sc.inst_op.as_mut_ptr(), sc.inst_op.len(),
            sc.inst_at.as_mut_ptr(), sc.inst_at.len(),
            sc.inst_len.as_mut_ptr(), sc.inst_len.len(),
            sc.fn_start.as_mut_ptr(), sc.fn_start.len(),
            sc.fn_end.as_mut_ptr(), sc.fn_end.len(),
            sc.def_idx.as_mut_ptr(), sc.def_idx.len(),
            sc.res_ty.as_mut_ptr(), sc.res_ty.len(),
            sc.const_u32.as_mut_ptr(), sc.const_u32.len(),
            sc.has_u32.as_mut_ptr(), sc.has_u32.len(),
            sc.const_i32.as_mut_ptr(), sc.const_i32.len(),
            sc.has_i32.as_mut_ptr(), sc.has_i32.len(),
            sc.is_zero.as_mut_ptr(), sc.is_zero.len(),
            sc.psb_ptr.as_mut_ptr(), sc.psb_ptr.len(),
            sc.vec_elem.as_mut_ptr(), sc.vec_elem.len(),
            sc.vec_lanes.as_mut_ptr(), sc.vec_lanes.len(),
            sc.out_meta.as_mut_ptr(), sc.out_meta.len(),
        )
    };
    match rc {
        1 => Some(true),
        0 => Some(false),
        _ => None,
    }
}

/// Builds block ranges and dense CFG/use stats for function `[fstart, fend]`.
/// Returns `Some(nb)` on success (0 = skipped), `None` on buffer overflow.
pub fn build_fn_stats(
    sc: &mut DynCoalesceScratch,
    op_class: &[u8],
    fstart: u32,
    fend: u32,
    bound: usize,
) -> Option<u32> {
    if bound > u32::MAX as usize - 1 {
        return Some(0);
    }
    let rc = unsafe {
        victory_blood_v6_build_fn_stats(
            sc.words.as_ptr(), sc.words.len(),
            op_class.as_ptr(), op_class.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(),
            sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(),
            fstart, fend, bound as u32,
            sc.blk_lbl.as_mut_ptr(), sc.blk_lbl.len(),
            sc.blk_bs.as_mut_ptr(), sc.blk_bs.len(),
            sc.blk_be.as_mut_ptr(), sc.blk_be.len(),
            sc.lbl_to_blk.as_mut_ptr(), sc.lbl_to_blk.len(),
            sc.refs.as_mut_ptr(), sc.refs.len(),
            sc.phi_refs.as_mut_ptr(), sc.phi_refs.len(),
            sc.val_uses.as_mut_ptr(), sc.val_uses.len(),
            sc.pinned.as_mut_ptr(), sc.pinned.len(),
            sc.pred_cnt.as_mut_ptr(), sc.pred_cnt.len(),
            sc.pred0.as_mut_ptr(), sc.pred0.len(),
        )
    };
    (rc != NONE_U32).then_some(rc)
}

/// Finds the first matching dynamic-base chain in the current function.
/// Returns `Some((chain_len, n_seps))`, or `None` if output buffers need growing.
pub fn find_chain(
    sc: &mut DynCoalesceScratch,
    op_class: &[u8],
    nb: u32,
    bound: usize,
) -> Option<(usize, usize)> {
    if bound > u32::MAX as usize - 1 {
        return Some((0, 0));
    }
    let rc = unsafe {
        victory_blood_v6_find_chain(
            nb, bound as u32,
            sc.out_meta.as_ptr(), sc.out_meta.len(),
            sc.words.as_ptr(), sc.words.len(),
            op_class.as_ptr(), op_class.len(),
            sc.inst_op.as_ptr(), sc.inst_op.len(),
            sc.inst_at.as_ptr(), sc.inst_at.len(),
            sc.inst_len.as_ptr(), sc.inst_len.len(),
            sc.def_idx.as_ptr(), sc.def_idx.len(),
            sc.has_u32.as_ptr(), sc.has_u32.len(),
            sc.const_u32.as_ptr(), sc.const_u32.len(),
            sc.has_i32.as_ptr(), sc.has_i32.len(),
            sc.const_i32.as_ptr(), sc.const_i32.len(),
            sc.is_zero.as_ptr(), sc.is_zero.len(),
            sc.psb_ptr.as_ptr(), sc.psb_ptr.len(),
            sc.vec_elem.as_ptr(), sc.vec_elem.len(),
            sc.vec_lanes.as_ptr(), sc.vec_lanes.len(),
            sc.blk_lbl.as_ptr(), sc.blk_lbl.len(),
            sc.blk_bs.as_ptr(), sc.blk_bs.len(),
            sc.blk_be.as_ptr(), sc.blk_be.len(),
            sc.lbl_to_blk.as_ptr(), sc.lbl_to_blk.len(),
            sc.refs.as_ptr(), sc.refs.len(),
            sc.phi_refs.as_ptr(), sc.phi_refs.len(),
            sc.val_uses.as_ptr(), sc.val_uses.len(),
            sc.pinned.as_ptr(), sc.pinned.len(),
            sc.pred_cnt.as_ptr(), sc.pred_cnt.len(),
            sc.pred0.as_ptr(), sc.pred0.len(),
            sc.forbid.as_mut_ptr(), sc.forbid.len(),
            sc.out_loads.as_mut_ptr(), sc.out_loads.len(),
            sc.out_lanes.as_mut_ptr(), sc.out_lanes.len(),
            sc.out_seps.as_mut_ptr(), sc.out_seps.len(),
            sc.out_n_seps.as_mut_ptr(), sc.out_n_seps.len(),
        )
    };
    (rc != NONE_U32).then_some((rc as usize, sc.out_n_seps[0] as usize))
}

/// AVX2 `u32x8` vectorized fill of `dst[..n]` with `val`.
pub fn fill_u32(dst: &mut [u32], val: u32, n: usize) -> bool {
    if n > dst.len() || n > u32::MAX as usize - 1 {
        return false;
    }
    unsafe { victory_blood_v6_fill_u32(dst.as_mut_ptr(), dst.len(), val, n as u32) != NONE_U32 }
}

/// AVX2 `u32x8` vectorized copy of `src[src_off..src_off+n]` to `dst[dst_off..dst_off+n]`.
pub fn copy_u32(src: &[u32], src_off: usize, dst: &mut [u32], dst_off: usize, n: usize) -> bool {
    let Some(se) = src_off.checked_add(n) else { return false };
    let Some(de) = dst_off.checked_add(n) else { return false };
    if se > src.len() || de > dst.len() || se > u32::MAX as usize - 1 || de > u32::MAX as usize - 1 {
        return false;
    }
    unsafe {
        victory_blood_v6_copy_u32(
            src.as_ptr(), src.len(), src_off as u32,
            dst.as_mut_ptr(), dst.len(), dst_off as u32,
            n as u32,
        ) != NONE_U32
    }
}
