//! Safe wrappers for `blood/kernels/spirv_opt_v10.blood` (W11-04, Patch #14 `vmovmskps`):
//! - `u32_any_nz` / `u32_collect_nz` / `u32_collect_zero` / `u32_count_eq` / `u32_find_eq`:
//!   AVX2 `u32x8` + `std.simd.u32x8.movemask` (`vmovmskps`) primitives.
//! - `scan_zero_len_headers`: bulk SPIR-V header word-count validator (`vmovmskps`).
//! - `defined_id_index_batch`: batch `defined_id_index` LUT mapper (`vmovmskps` range gate).
//! - `remap_words`: `u32x8` bounds-masked bulk ID remapper with path compression.
//! - `index_func_section`: single-pass `Section::Function` validator and indexer.
//! - `seed_zero_uses`: `u32x8.movemask` zero-use DCE worklist seeder.
//! - `dce_live_mark`: `u8x32.movemask` CSR live-mark propagation.
//! - `mark_deleted_and_count`: `u8x32.movemask` dead-ID marker & `u32x8` word counter.
//! - `compact_live_words`: `u8x32.movemask` run-coalescing compactor with `u32x8` bulk copy.
//! - `filter_section_ids`: single-pass `Debug`/`Annotation` word compactor.
//! - `liveness_fixpoint`: `AVX2 u64x4` backward liveness bitset fixpoint.
//!
//! Default ON when AVX2+BMI1+BMI2 are supported; override with
//! `VICTORY_BLOOD_SPIRV_OPT_V10=0|off|false|OFF|FALSE`.

use std::sync::LazyLock;

pub const NONE_U32: u32 = u32::MAX;
pub const NO_CHANGE_U32: u32 = u32::MAX - 1;

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    let env_on = !std::env::var_os("VICTORY_BLOOD_SPIRV_OPT_V10").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    });
    env_on && supported()
});

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_v10_u32_any_nz(src: *const u32, src_len: usize, n: u32) -> u32;
    fn victory_blood_v10_u32_collect_nz(
        src: *const u32, src_len: usize, n: u32,
        out_idx: *mut u32, out_idx_len: usize,
    ) -> u32;
    fn victory_blood_v10_u32_collect_zero(
        src: *const u32, src_len: usize, n: u32,
        out_idx: *mut u32, out_idx_len: usize,
    ) -> u32;
    fn victory_blood_v10_u32_count_eq(src: *const u32, src_len: usize, n: u32, needle: u32) -> u32;
    fn victory_blood_v10_u32_find_eq(src: *const u32, src_len: usize, n: u32, needle: u32) -> u32;
    fn victory_blood_v10_scan_zero_len_headers(words: *const u32, words_len: usize, n: u32) -> u32;
    fn victory_blood_v10_defined_id_index_batch(
        ops: *const u32, ops_len: usize, n: u32,
        def_off_lut: *const u8, def_off_lut_len: usize,
        out_idx: *mut u8, out_idx_len: usize,
    ) -> u32;
    fn victory_blood_v10_remap_words(
        words: *mut u32, words_len: usize, n: u32,
        alias: *mut u32, alias_len: usize, bound: u32,
    ) -> u32;
    fn victory_blood_v10_index_func_section(
        func_words: *const u32, func_words_len: usize, n_words: u32,
        op_flags: *const u8, op_flags_len: usize,
        out_offset: *mut u32, out_offset_len: usize,
        out_words_op: *mut u32, out_words_op_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v10_seed_zero_uses(
        use_count: *const u32, use_count_len: usize,
        def_inst: *const u32, def_inst_len: usize,
        dead: *const u8, dead_len: usize,
        pure_ok: *const u8, pure_ok_len: usize,
        bound: u32,
        out_work: *mut u32, out_work_len: usize,
    ) -> u32;
    fn victory_blood_v10_dce_live_mark(
        n_nodes: u32,
        roots: *const u8, roots_len: usize,
        dep_off: *const u32, dep_off_len: usize,
        dep_dst: *const u32, dep_dst_len: usize,
        live: *mut u8, live_len: usize,
        work: *mut u32, work_len: usize,
    ) -> u32;
    fn victory_blood_v10_mark_deleted_and_count(
        func_words: *const u32, func_words_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_head: *const u32, inst_head_len: usize,
        op_has_res: *const u8, op_has_res_len: usize,
        dead: *const u8, dead_len: usize,
        n_insts: u32, bound: u32,
        deleted_id: *mut u8, deleted_id_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v10_compact_live_words(
        func_words: *const u32, func_words_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_head: *const u32, inst_head_len: usize,
        dead: *const u8, dead_len: usize,
        n_insts: u32,
        out_words: *mut u32, out_words_len: usize,
    ) -> u32;
    fn victory_blood_v10_filter_section_ids(
        src: *const u32, src_len: usize, n: u32,
        deleted: *const u8, deleted_len: usize,
        op_a: u32, op_b: u32,
        out_words: *mut u32, out_words_len: usize,
    ) -> u32;
    fn victory_blood_v10_liveness_fixpoint(
        nb: u32, wlen: u32,
        pred_off: *const u32, pred_off_len: usize,
        pred_dst: *const u32, pred_dst_len: usize,
        gen_: *const u64, gen_len: usize,
        kill: *const u64, kill_len: usize,
        live_out: *mut u64, live_out_len: usize,
        block_in: *mut u64, block_in_len: usize,
        queued: *mut u32, queued_len: usize,
        qep: u32,
        work: *mut u32, work_len: usize,
        init_wlen: u32,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2+BMI1+BMI2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Whether `spirv_opt_v10` is enabled (`VICTORY_BLOOD_SPIRV_OPT_V10` default ON + AVX2+BMI1+BMI2).
#[inline]
pub fn enabled() -> bool {
    *ENABLED
}

/// Returns `Some(true)` if any word in `src` is nonzero (`u32x8.movemask` / `vmovmskps`).
#[inline]
pub fn u32_any_nz(src: &[u32]) -> Option<bool> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slice with exact length; zero-trap Blood kernel.
    let rc = unsafe { victory_blood_v10_u32_any_nz(src.as_ptr(), src.len(), src.len() as u32) };
    (rc != NONE_U32).then_some(rc != 0)
}

/// Collects indices of all nonzero words in `src` into `out_idx` (`u32x8.movemask`).
#[inline]
pub fn u32_collect_nz(src: &[u32], out_idx: &mut [u32]) -> Option<usize> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_u32_collect_nz(
            src.as_ptr(), src.len(), src.len() as u32,
            out_idx.as_mut_ptr(), out_idx.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Collects indices of all zero words in `src` into `out_idx` (`u32x8.movemask`).
#[inline]
pub fn u32_collect_zero(src: &[u32], out_idx: &mut [u32]) -> Option<usize> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_u32_collect_zero(
            src.as_ptr(), src.len(), src.len() as u32,
            out_idx.as_mut_ptr(), out_idx.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Counts occurrences of `needle` in `src` (`u32x8.movemask` + `popcnt`).
#[inline]
pub fn u32_count_eq(src: &[u32], needle: u32) -> Option<usize> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe { victory_blood_v10_u32_count_eq(src.as_ptr(), src.len(), src.len() as u32, needle) };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Returns the index of the first `needle` in `src`, or `Some(src.len())` if absent.
#[inline]
pub fn u32_find_eq(src: &[u32], needle: u32) -> Option<usize> {
    if src.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe { victory_blood_v10_u32_find_eq(src.as_ptr(), src.len(), src.len() as u32, needle) };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Returns the index of the first word with `(w >> 16) == 0`, or `Some(words.len())`.
#[inline]
pub fn scan_zero_len_headers(words: &[u32]) -> Option<usize> {
    if words.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_scan_zero_len_headers(words.as_ptr(), words.len(), words.len() as u32)
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Batch maps `ops` through `def_off_lut` (`0xff` for out-of-range opcodes).
#[inline]
pub fn defined_id_index_batch(ops: &[u32], def_off_lut: &[u8], out_idx: &mut [u8]) -> Option<usize> {
    if ops.len() >= NONE_U32 as usize || ops.len() > out_idx.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_defined_id_index_batch(
            ops.as_ptr(), ops.len(), ops.len() as u32,
            def_off_lut.as_ptr(), def_off_lut.len(),
            out_idx.as_mut_ptr(), out_idx.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Bulk remaps ID words in `words` through `alias` (iterative chase + path compression).
/// Returns `Some(num_changed)` on success.
#[inline]
pub fn remap_words(words: &mut [u32], alias: &mut [u32]) -> Option<usize> {
    if words.len() >= NONE_U32 as usize || alias.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_remap_words(
            words.as_mut_ptr(), words.len(), words.len() as u32,
            alias.as_mut_ptr(), alias.len(), alias.len() as u32,
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Single-pass `Section::Function` validator & indexer.
/// `out_meta` receives `[n_insts, n_fns, n_lbls, n_res]`.
pub fn index_func_section(
    func_words: &[u32],
    op_flags: &[u8],
    out_offset: &mut [u32],
    out_words_op: &mut [u32],
    out_meta: &mut [u32; 4],
) -> Option<usize> {
    if func_words.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_index_func_section(
            func_words.as_ptr(), func_words.len(), func_words.len() as u32,
            op_flags.as_ptr(), op_flags.len(),
            out_offset.as_mut_ptr(), out_offset.len(),
            out_words_op.as_mut_ptr(), out_words_op.len(),
            out_meta.as_mut_ptr(), out_meta.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Scans `use_count` via `u32x8.movemask` (`vmovmskps`) to seed zero-use pure DCE worklist entries.
#[allow(clippy::too_many_arguments)]
pub fn seed_zero_uses(
    use_count: &[u32],
    def_inst: &[u32],
    dead: &[u8],
    pure_ok: &[u8],
    out_work: &mut [u32],
) -> Option<usize> {
    let bound = use_count.len().min(def_inst.len());
    if bound >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_seed_zero_uses(
            use_count.as_ptr(), use_count.len(),
            def_inst.as_ptr(), def_inst.len(),
            dead.as_ptr(), dead.len(),
            pure_ok.as_ptr(), pure_ok.len(),
            bound as u32,
            out_work.as_mut_ptr(), out_work.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// CSR live-mark propagation DCE using `u8x32.movemask`. Returns `Some(dead_count)`.
pub fn dce_live_mark(
    roots: &[u8],
    dep_off: &[u32],
    dep_dst: &[u32],
    live: &mut [u8],
    work: &mut [u32],
) -> Option<usize> {
    let n = roots.len();
    if n >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_dce_live_mark(
            n as u32,
            roots.as_ptr(), roots.len(),
            dep_off.as_ptr(), dep_off.len(),
            dep_dst.as_ptr(), dep_dst.len(),
            live.as_mut_ptr(), live.len(),
            work.as_mut_ptr(), work.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Marks `deleted_id[res]` for dead instructions and computes `[any_dead, kept_words, dead_count]`.
#[allow(clippy::too_many_arguments)]
pub fn mark_deleted_and_count(
    func_words: &[u32],
    inst_off: &[u32],
    inst_head: &[u32],
    op_has_res: &[u8],
    dead: &[u8],
    deleted_id: &mut [u8],
    out_meta: &mut [u32; 3],
) -> bool {
    let n = dead.len();
    if n >= NONE_U32 as usize || deleted_id.len() >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v10_mark_deleted_and_count(
            func_words.as_ptr(), func_words.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_head.as_ptr(), inst_head.len(),
            op_has_res.as_ptr(), op_has_res.len(),
            dead.as_ptr(), dead.len(),
            n as u32, deleted_id.len() as u32,
            deleted_id.as_mut_ptr(), deleted_id.len(),
            out_meta.as_mut_ptr(), out_meta.len(),
        ) == 1
    }
}

/// Compacts surviving instructions using `u8x32.movemask` run coalescing + `u32x8` copy.
pub fn compact_live_words(
    func_words: &[u32],
    inst_off: &[u32],
    inst_head: &[u32],
    dead: &[u8],
    out_words: &mut [u32],
) -> Option<usize> {
    let n = dead.len();
    if n >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v10_compact_live_words(
            func_words.as_ptr(), func_words.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_head.as_ptr(), inst_head.len(),
            dead.as_ptr(), dead.len(),
            n as u32,
            out_words.as_mut_ptr(), out_words.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Result of [`filter_section_ids`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterOutcome {
    Unchanged,
    Compacted(usize),
    Invalid,
}

/// Filters `op == op_a || op == op_b` instructions targeting a `deleted[id] != 0` ID.
pub fn filter_section_ids(
    src: &[u32],
    deleted: &[u8],
    op_a: u32,
    op_b: u32,
    out_words: &mut [u32],
) -> FilterOutcome {
    if src.len() >= NO_CHANGE_U32 as usize {
        return FilterOutcome::Invalid;
    }
    let rc = unsafe {
        victory_blood_v10_filter_section_ids(
            src.as_ptr(), src.len(), src.len() as u32,
            deleted.as_ptr(), deleted.len(),
            op_a, op_b,
            out_words.as_mut_ptr(), out_words.len(),
        )
    };
    match rc {
        NO_CHANGE_U32 => FilterOutcome::Unchanged,
        NONE_U32 => FilterOutcome::Invalid,
        n => FilterOutcome::Compacted(n as usize),
    }
}

/// Runs `victory-spirv/src/opt/liveness.rs`'s backward bitset fixpoint (`AVX2 u64x4`).
#[allow(clippy::too_many_arguments)]
pub fn liveness_fixpoint(
    nb: usize,
    wlen: usize,
    pred_off: &[u32],
    pred_dst: &[u32],
    gen_: &[u64],
    kill: &[u64],
    live_out: &mut [u64],
    block_in: &mut [u64],
    queued: &mut [u32],
    qep: u32,
    work: &mut [u32],
    init_wlen: usize,
) -> bool {
    if nb >= NONE_U32 as usize || wlen >= NONE_U32 as usize || init_wlen >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v10_liveness_fixpoint(
            nb as u32, wlen as u32,
            pred_off.as_ptr(), pred_off.len(),
            pred_dst.as_ptr(), pred_dst.len(),
            gen_.as_ptr(), gen_.len(),
            kill.as_ptr(), kill.len(),
            live_out.as_mut_ptr(), live_out.len(),
            block_in.as_mut_ptr(), block_in.len(),
            queued.as_mut_ptr(), queued.len(),
            qep,
            work.as_mut_ptr(), work.len(),
            init_wlen as u32,
        ) == 1
    }
}
