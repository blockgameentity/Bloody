//! Safe wrappers for `blood/kernels/spirv_opt_v9.blood` (W10-02):
//! - `u8_any_nz`: 4x-unrolled Patch #13 `u8x32.movemask` (`vpmovmskb`) nonzero detector.
//! - `u8_collect_nz`: Patch #13 `u8x32.movemask` (`vpmovmskb`) + `tzcnt` + `blsr` index collector.
//! - `u32_any_nz`: 4x-unrolled AVX2 `u32x8` nonzero detector.
//! - `classify_words`: single-pass raw-word SPIR-V instruction header scanner.
//! - `gvn_dom`: zero-alloc dominator-tree GVN over raw `words` for `gvn.rs`.
//! - `late_gvn_dom`: zero-alloc dominator-tree GVN/CSE over raw `words` for `late_gvn.rs`.
//! - `m2r_liveness_avx2`: multi-local packed backward liveness fixpoint (`AVX2 u64x4` + `u8x32.movemask`).
//! - `m2r_sweep_check`: pure-DCE mark-sweep dead-pure detector (`u8x32.movemask`).
//!
//! Default ON when AVX2+BMI1+BMI2 are supported; override with
//! `VICTORY_BLOOD_SPIRV_OPT_V9=0|off|false|OFF|FALSE`.

use std::sync::LazyLock;

pub const NONE_U32: u32 = u32::MAX;

/// `gvn::role_flag` bits.
pub const ROLE_TABLE: u8 = 0x01;
pub const ROLE_LOAD: u8 = 0x02;

/// `late_gvn::op_cls` bits.
pub const LCLS_CSE: u8 = 0x01;
pub const LCLS_COMM: u8 = 0x02;
pub const LCLS_UMUL_EXT: u8 = 0x04;
pub const LCLS_AC: u8 = 0x08;
pub const LCLS_EXT: u8 = 0x10;

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    let env_on = !std::env::var_os("VICTORY_BLOOD_SPIRV_OPT_V9").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    });
    env_on && supported()
});

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_v9_u8_any_nz(src: *const u8, src_len: usize, n: u32) -> u32;
    fn victory_blood_v9_u8_collect_nz(
        src: *const u8, src_len: usize, n: u32,
        out_idx: *mut u32, out_idx_len: usize,
    ) -> u32;
    fn victory_blood_v9_u32_any_nz(src: *const u32, src_len: usize, n: u32) -> u32;
    fn victory_blood_v9_classify_words(
        words: *const u32, words_len: usize, n_words: u32,
        inst_op: *mut u32, inst_op_len: usize,
        inst_at: *mut u32, inst_at_len: usize,
        inst_len: *mut u32, inst_len_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v9_gvn_dom(
        words: *const u32, words_len: usize,
        inst_op: *const u32, inst_op_len: usize,
        inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize,
        body_start: u32, body_len: u32, nb: u32, bound: u32,
        writes_sb: u32, writes_mem: u32,
        class_of_ptr: *const u32, class_of_ptr_len: usize,
        role_flag: *const u8, role_flag_len: usize,
        smem_lo: *const u32, smem_lo_len: usize,
        smem_hi: *const u32, smem_hi_len: usize,
        blk_first: *const u32, blk_first_len: usize,
        blk_end: *const u32, blk_end_len: usize,
        child_off: *const u32, child_off_len: usize,
        child_dst: *const u32, child_dst_len: usize,
        vn: *mut u32, vn_len: usize,
        replaced: *mut u32, replaced_len: usize,
        buckets: *mut u32, buckets_len: usize,
        e_hash: *mut u64, e_hash_len: usize,
        e_op: *mut u32, e_op_len: usize,
        e_ty: *mut u32, e_ty_len: usize,
        e_aoff: *mut u32, e_aoff_len: usize,
        e_alen: *mut u32, e_alen_len: usize,
        e_val: *mut u32, e_val_len: usize,
        e_bkt: *mut u32, e_bkt_len: usize,
        e_next: *mut u32, e_next_len: usize,
        args_pool: *mut u32, args_pool_len: usize,
        stk_blk: *mut u32, stk_blk_len: usize,
        stk_leave: *mut u8, stk_leave_len: usize,
        stk_emark: *mut u32, stk_emark_len: usize,
        stk_amark: *mut u32, stk_amark_len: usize,
    ) -> u32;
    fn victory_blood_v9_late_gvn_dom(
        words: *const u32, words_len: usize,
        inst_op: *const u32, inst_op_len: usize,
        inst_at: *const u32, inst_at_len: usize,
        inst_len: *const u32, inst_len_len: usize,
        op_cls: *const u8, op_cls_len: usize,
        dec_state: *const u8, dec_state_len: usize,
        glsl_id: u32, extended: u32, allow_umul: u32, nb: u32, bound: u32,
        blk_bs: *const u32, blk_bs_len: usize,
        blk_be: *const u32, blk_be_len: usize,
        child_off: *const u32, child_off_len: usize,
        child_dst: *const u32, child_dst_len: usize,
        dead: *mut u8, dead_len: usize,
        alias: *mut u32, alias_len: usize,
        buckets: *mut u32, buckets_len: usize,
        e_hash: *mut u64, e_hash_len: usize,
        e_op: *mut u32, e_op_len: usize,
        e_ty: *mut u32, e_ty_len: usize,
        e_dec: *mut u8, e_dec_len: usize,
        e_aoff: *mut u32, e_aoff_len: usize,
        e_alen: *mut u32, e_alen_len: usize,
        e_val: *mut u32, e_val_len: usize,
        e_bkt: *mut u32, e_bkt_len: usize,
        e_next: *mut u32, e_next_len: usize,
        args_pool: *mut u32, args_pool_len: usize,
        stk_blk: *mut u32, stk_blk_len: usize,
        stk_leave: *mut u8, stk_leave_len: usize,
        stk_emark: *mut u32, stk_emark_len: usize,
        stk_amark: *mut u32, stk_amark_len: usize,
    ) -> u32;
    fn victory_blood_v9_m2r_liveness_avx2(
        nb: u32, wlen: u32,
        succ_off: *const u32, succ_off_len: usize,
        succ_dst: *const u32, succ_dst_len: usize,
        pred_off: *const u32, pred_off_len: usize,
        pred_dst: *const u32, pred_dst_len: usize,
        gen_live: *const u64, gen_live_len: usize,
        kill: *const u64, kill_len: usize,
        live_in: *mut u64, live_in_len: usize,
        dirty: *mut u8, dirty_len: usize,
        next_dirty: *mut u8, next_dirty_len: usize,
    ) -> u32;
    fn victory_blood_v9_m2r_sweep_check(
        n_pure: u32,
        pure_ids: *const u32, pure_ids_len: usize,
        dep_off: *const u32, dep_off_len: usize,
        dep_dst: *const u32, dep_dst_len: usize,
        bound: u32,
        pure_flag: *mut u8, pure_flag_len: usize,
        mark: *mut u8, mark_len: usize,
        work: *mut u32, work_len: usize,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2+BMI1+BMI2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Whether `spirv_opt_v9` is enabled (`VICTORY_BLOOD_SPIRV_OPT_V9` default ON + AVX2+BMI1+BMI2).
#[inline]
pub fn enabled() -> bool {
    *ENABLED
}

/// Returns `Some(true)` if any byte in `src[..n]` is nonzero (Patch #13 `u8x32.movemask`).
#[inline]
pub fn u8_any_nz(src: &[u8]) -> Option<bool> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slice with exact length; zero-trap Blood kernel.
    let rc = unsafe { victory_blood_v9_u8_any_nz(src.as_ptr(), src.len(), src.len() as u32) };
    (rc != NONE_U32).then_some(rc != 0)
}

/// Collects indices of all nonzero bytes in `src` into `out_idx` (Patch #13 `u8x32.movemask`).
#[inline]
pub fn u8_collect_nz(src: &[u8], out_idx: &mut [u32]) -> Option<usize> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slices with exact lengths; `out_idx` is exclusive; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v9_u8_collect_nz(
            src.as_ptr(), src.len(), src.len() as u32,
            out_idx.as_mut_ptr(), out_idx.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Returns `Some(true)` if any word in `src` is nonzero (AVX2 `u32x8`).
#[inline]
pub fn u32_any_nz(src: &[u32]) -> Option<bool> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slice with exact length; zero-trap Blood kernel.
    let rc = unsafe { victory_blood_v9_u32_any_nz(src.as_ptr(), src.len(), src.len() as u32) };
    (rc != NONE_U32).then_some(rc != 0)
}

/// Single-pass raw-word SPIR-V instruction header scanner.
/// Returns `Some(n_insts)` and writes `[n_insts, n_fns, n_lbls, n_fn_vars, n_decs]` to `out_meta`.
pub fn classify_words(
    words: &[u32],
    inst_op: &mut [u32],
    inst_at: &mut [u32],
    inst_len: &mut [u32],
    out_meta: &mut [u32; 5],
) -> Option<usize> {
    if words.len() >= NONE_U32 as usize || words.len() < 6 {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v9_classify_words(
            words.as_ptr(), words.len(), words.len() as u32,
            inst_op.as_mut_ptr(), inst_op.len(),
            inst_at.as_mut_ptr(), inst_at.len(),
            inst_len.as_mut_ptr(), inst_len.len(),
            out_meta.as_mut_ptr(), out_meta.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Reusable scratch buffers for `gvn_dom` and `late_gvn_dom`.
#[derive(Default)]
pub struct DomGvnScratch {
    pub vn_or_alias: Vec<u32>,
    pub replaced: Vec<u32>,
    pub buckets: Vec<u32>,
    pub e_hash: Vec<u64>,
    pub e_op: Vec<u32>,
    pub e_ty: Vec<u32>,
    pub e_dec: Vec<u8>,
    pub e_aoff: Vec<u32>,
    pub e_alen: Vec<u32>,
    pub e_val: Vec<u32>,
    pub e_bkt: Vec<u32>,
    pub e_next: Vec<u32>,
    pub args_pool: Vec<u32>,
    pub stk_blk: Vec<u32>,
    pub stk_leave: Vec<u8>,
    pub stk_emark: Vec<u32>,
    pub stk_amark: Vec<u32>,
}

impl DomGvnScratch {
    pub fn ensure(&mut self, bound: usize, body_len: usize, nb: usize, max_ent: usize, max_args: usize) {
        let ecap = max_ent.max(64);
        let bcap = (ecap.saturating_mul(2)).next_power_of_two().max(64);
        let acap = max_args.max(ecap.saturating_mul(4)).max(256);
        let scap = nb.saturating_mul(3).max(64);
        if self.vn_or_alias.len() < bound { self.vn_or_alias.resize(bound, 0); }
        if self.replaced.len() < body_len { self.replaced.resize(body_len, 0); }
        if self.buckets.len() < bcap { self.buckets.resize(bcap, NONE_U32); }
        if self.e_hash.len() < ecap {
            self.e_hash.resize(ecap, 0);
            self.e_op.resize(ecap, 0);
            self.e_ty.resize(ecap, 0);
            self.e_dec.resize(ecap, 0);
            self.e_aoff.resize(ecap, 0);
            self.e_alen.resize(ecap, 0);
            self.e_val.resize(ecap, 0);
            self.e_bkt.resize(ecap, 0);
            self.e_next.resize(ecap, NONE_U32);
        }
        if self.args_pool.len() < acap { self.args_pool.resize(acap, 0); }
        if self.stk_blk.len() < scap {
            self.stk_blk.resize(scap, 0);
            self.stk_leave.resize(scap, 0);
            self.stk_emark.resize(scap, 0);
            self.stk_amark.resize(scap, 0);
        }
    }
}

/// Runs `gvn.rs`'s dominator-tree value numbering in Blood.
/// Returns `Some(n_replaced)` on success (`sc.replaced[..body_len]` holds `0` or representative ID).
#[allow(clippy::too_many_arguments)]
pub fn gvn_dom(
    words: &[u32],
    inst_op: &[u32],
    inst_at: &[u32],
    inst_len: &[u32],
    body_start: usize,
    body_len: usize,
    nb: usize,
    bound: usize,
    writes_sb: bool,
    writes_mem: bool,
    class_of_ptr: &[u32],
    role_flag: &[u8],
    smem_lo: &[u32],
    smem_hi: &[u32],
    blk_first: &[u32],
    blk_end: &[u32],
    child_off: &[u32],
    child_dst: &[u32],
    sc: &mut DomGvnScratch,
) -> Option<usize> {
    if nb == 0 || nb >= NONE_U32 as usize || bound >= NONE_U32 as usize || body_len >= NONE_U32 as usize {
        return None;
    }
    let ecap = sc.e_hash.len();
    let bpow2 = if sc.buckets.len().is_power_of_two() {
        sc.buckets.len()
    } else {
        sc.buckets.len().next_power_of_two() / 2
    };
    if bpow2 < 16 || ecap == 0 {
        return None;
    }
    // SAFETY: all slices are live with exact lengths; Blood validates bounds without traps.
    let rc = unsafe {
        victory_blood_v9_gvn_dom(
            words.as_ptr(), words.len(),
            inst_op.as_ptr(), inst_op.len(),
            inst_at.as_ptr(), inst_at.len(),
            inst_len.as_ptr(), inst_len.len(),
            body_start as u32, body_len as u32, nb as u32, bound as u32,
            u32::from(writes_sb), u32::from(writes_mem),
            class_of_ptr.as_ptr(), class_of_ptr.len(),
            role_flag.as_ptr(), role_flag.len(),
            smem_lo.as_ptr(), smem_lo.len(),
            smem_hi.as_ptr(), smem_hi.len(),
            blk_first.as_ptr(), blk_first.len(),
            blk_end.as_ptr(), blk_end.len(),
            child_off.as_ptr(), child_off.len(),
            child_dst.as_ptr(), child_dst.len(),
            sc.vn_or_alias.as_mut_ptr(), sc.vn_or_alias.len(),
            sc.replaced.as_mut_ptr(), sc.replaced.len(),
            sc.buckets.as_mut_ptr(), bpow2,
            sc.e_hash.as_mut_ptr(), sc.e_hash.len(),
            sc.e_op.as_mut_ptr(), sc.e_op.len(),
            sc.e_ty.as_mut_ptr(), sc.e_ty.len(),
            sc.e_aoff.as_mut_ptr(), sc.e_aoff.len(),
            sc.e_alen.as_mut_ptr(), sc.e_alen.len(),
            sc.e_val.as_mut_ptr(), sc.e_val.len(),
            sc.e_bkt.as_mut_ptr(), sc.e_bkt.len(),
            sc.e_next.as_mut_ptr(), sc.e_next.len(),
            sc.args_pool.as_mut_ptr(), sc.args_pool.len(),
            sc.stk_blk.as_mut_ptr(), sc.stk_blk.len(),
            sc.stk_leave.as_mut_ptr(), sc.stk_leave.len(),
            sc.stk_emark.as_mut_ptr(), sc.stk_emark.len(),
            sc.stk_amark.as_mut_ptr(), sc.stk_amark.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Runs `late_gvn.rs`'s dominator-tree GVN/CSE for one function in Blood.
/// Returns `Some(n_dead)` on success; `dead[idx] == 1` marks eliminated instructions and
/// `alias[res]` holds the dominating replacement ID.
#[allow(clippy::too_many_arguments)]
pub fn late_gvn_dom(
    words: &[u32],
    inst_op: &[u32],
    inst_at: &[u32],
    inst_len: &[u32],
    op_cls: &[u8],
    dec_state: &[u8],
    glsl_id: u32,
    extended: bool,
    allow_umul: bool,
    nb: usize,
    bound: usize,
    blk_bs: &[u32],
    blk_be: &[u32],
    child_off: &[u32],
    child_dst: &[u32],
    dead: &mut [u8],
    alias: &mut [u32],
    sc: &mut DomGvnScratch,
) -> Option<usize> {
    if nb == 0 || nb >= NONE_U32 as usize || bound >= NONE_U32 as usize {
        return None;
    }
    let bpow2 = if sc.buckets.len().is_power_of_two() {
        sc.buckets.len()
    } else {
        sc.buckets.len().next_power_of_two() / 2
    };
    if bpow2 < 16 || sc.e_hash.is_empty() {
        return None;
    }
    // SAFETY: all slices are live with exact lengths; Blood validates bounds without traps.
    let rc = unsafe {
        victory_blood_v9_late_gvn_dom(
            words.as_ptr(), words.len(),
            inst_op.as_ptr(), inst_op.len(),
            inst_at.as_ptr(), inst_at.len(),
            inst_len.as_ptr(), inst_len.len(),
            op_cls.as_ptr(), op_cls.len(),
            dec_state.as_ptr(), dec_state.len(),
            glsl_id, u32::from(extended), u32::from(allow_umul),
            nb as u32, bound as u32,
            blk_bs.as_ptr(), blk_bs.len(),
            blk_be.as_ptr(), blk_be.len(),
            child_off.as_ptr(), child_off.len(),
            child_dst.as_ptr(), child_dst.len(),
            dead.as_mut_ptr(), dead.len(),
            alias.as_mut_ptr(), alias.len(),
            sc.buckets.as_mut_ptr(), bpow2,
            sc.e_hash.as_mut_ptr(), sc.e_hash.len(),
            sc.e_op.as_mut_ptr(), sc.e_op.len(),
            sc.e_ty.as_mut_ptr(), sc.e_ty.len(),
            sc.e_dec.as_mut_ptr(), sc.e_dec.len(),
            sc.e_aoff.as_mut_ptr(), sc.e_aoff.len(),
            sc.e_alen.as_mut_ptr(), sc.e_alen.len(),
            sc.e_val.as_mut_ptr(), sc.e_val.len(),
            sc.e_bkt.as_mut_ptr(), sc.e_bkt.len(),
            sc.e_next.as_mut_ptr(), sc.e_next.len(),
            sc.args_pool.as_mut_ptr(), sc.args_pool.len(),
            sc.stk_blk.as_mut_ptr(), sc.stk_blk.len(),
            sc.stk_leave.as_mut_ptr(), sc.stk_leave.len(),
            sc.stk_emark.as_mut_ptr(), sc.stk_emark.len(),
            sc.stk_amark.as_mut_ptr(), sc.stk_amark.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Runs `mem2reg.rs`'s multi-local packed backward liveness bitset fixpoint in Blood (`AVX2 u64x4` + `u8x32.movemask`).
#[allow(clippy::too_many_arguments)]
pub fn m2r_liveness_avx2(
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
    // SAFETY: all slices are live with exact lengths; Blood validates bounds without traps.
    unsafe {
        victory_blood_v9_m2r_liveness_avx2(
            nb as u32, wlen as u32,
            succ_off.as_ptr(), succ_off.len(),
            succ_dst.as_ptr(), succ_dst.len(),
            pred_off.as_ptr(), pred_off.len(),
            pred_dst.as_ptr(), pred_dst.len(),
            gen_live.as_ptr(), gen_live.len(),
            kill.as_ptr(), kill.len(),
            live_in.as_mut_ptr(), live_in.len(),
            dirty.as_mut_ptr(), dirty.len(),
            next_dirty.as_mut_ptr(), next_dirty.len(),
        ) == 1
    }
}

/// Runs `mem2reg::sweep`'s pure-DCE mark-sweep check over compact pure-slot indices in Blood.
/// Returns `Some(true)` if any pure instruction is dead, `Some(false)` if all are live.
#[allow(clippy::too_many_arguments)]
pub fn m2r_sweep_check(
    n_pure: usize,
    pure_ids: &[u32],
    dep_off: &[u32],
    dep_dst: &[u32],
    bound: usize,
    pure_flag: &mut [u8],
    mark: &mut [u8],
    work: &mut [u32],
) -> Option<bool> {
    if n_pure >= NONE_U32 as usize || bound >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: all slices are live with exact lengths; Blood validates bounds without traps.
    let rc = unsafe {
        victory_blood_v9_m2r_sweep_check(
            n_pure as u32,
            pure_ids.as_ptr(), pure_ids.len(),
            dep_off.as_ptr(), dep_off.len(),
            dep_dst.as_ptr(), dep_dst.len(),
            bound as u32,
            pure_flag.as_mut_ptr(), pure_flag.len(),
            mark.as_mut_ptr(), mark.len(),
            work.as_mut_ptr(), work.len(),
        )
    };
    (rc != NONE_U32).then_some(rc != 0)
}
