//! Safe wrappers for `blood/kernels/spirv_opt_v11.blood` (W12-05, Patch #14 + #15 AVX2):
//! - `spirv_parse_insts`: single-pass zero-trap SPIR-V instruction record decoder.
//! - `spirv_validate_headers`: 4x-unrolled `u32x8.movemask` (`vmovmskps`) header validator.
//! - `classify_opcodes_vpshufb`: 32-wide split-nibble LUT classifier (`vpshufb` + `vpblendvb`).
//! - `spirv_index_defs_hist`: single-pass opcode histogram + def-table + `max_id` builder.
//! - `spirv_use_hist_batch`: `u32x8.movemask` (`vmovmskps`) bulk ID use-count histogram.
//! - `dom_contains_bitmask` / `dom_contains_all_linear` / `dom_contains_pairs`:
//!   `u32x8` + `vmovmskps` dominator Euler-tour interval batch queries.
//! - `dom_lca_batch`: interval-based dominator-tree LCA batch query (no `dom_depth` needed).
//! - `dom_any_unseen_reach`: `vpmovmskb` + `vpblendvb` reachability mismatch check.
//! - `live_pressure_sweep`: AVX2 `i32x8` Hillis-Steele linear live-range prefix-sum + block peaks.
//! - `live_cost_blend_f32`: `f32x8.blendv` (`vblendvps`) + `vmovmskps` branchless cost select.
//! - `live_pack_u16_sat` / `live_pack_u8_sat`: `vpackusdw` / `vpackuswb` saturating packers.
//!
//! Default ON when AVX2+BMI1+BMI2 are supported; override with
//! `VICTORY_BLOOD_SPIRV_OPT_V11=0|off|false|OFF|FALSE`.

use std::mem::MaybeUninit;
use std::sync::LazyLock;

pub const NONE_U32: u32 = u32::MAX;

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    let env_on = !std::env::var_os("VICTORY_BLOOD_SPIRV_OPT_V11").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    });
    env_on && supported()
});

/// One decoded SPIR-V instruction matching `victory_blood::spirv_scan::Inst`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub at: u64,
    pub len: u64,
    pub op: u32,
    pub head: u32,
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_v11_spirv_parse_insts(
        module: *const u32, module_len: usize,
        out: *mut Inst, out_len: usize,
        base: u64,
    ) -> u64;
    fn victory_blood_v11_spirv_validate_headers(
        headers: *const u32, headers_len: usize, n: u32,
        max_wc: u32, max_op: u32,
    ) -> u32;
    fn victory_blood_v11_classify_opcodes_vpshufb(
        ops_lo: *const u8, ops_lo_len: usize,
        ops_hi: *const u8, ops_hi_len: usize,
        n: u32,
        lut_lo: *const u8, lut_lo_len: usize,
        lut_hi: *const u8, lut_hi_len: usize,
        ext_class: u8,
        out: *mut u8, out_len: usize,
    ) -> u32;
    fn victory_blood_v11_spirv_index_defs_hist(
        words: *const u32, words_len: usize,
        def_off_lut: *const u8, def_off_lut_len: usize,
        op_hist: *mut u32, op_hist_len: usize,
        def_inst: *mut u32, def_inst_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v11_spirv_use_hist_batch(
        ids: *const u32, ids_len: usize, n: u32,
        use_count: *mut u32, use_count_len: usize, bound: u32,
    ) -> u32;
    fn victory_blood_v11_dom_contains_bitmask(
        node_start: *const u32, node_start_len: usize, n: u32,
        s_h: u32, e_h: u32,
        out_words: *mut u32, out_words_len: usize,
    ) -> u32;
    fn victory_blood_v11_dom_contains_all_linear(
        node_start: *const u32, node_start_len: usize, n: u32,
        s_h: u32, e_h: u32,
    ) -> u32;
    fn victory_blood_v11_dom_contains_pairs(
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
        hs: *const u32, hs_len: usize,
        us: *const u32, us_len: usize,
        n: u32,
        out_flags: *mut u8, out_flags_len: usize,
    ) -> u32;
    fn victory_blood_v11_dom_lca_batch(
        idom: *const u32, idom_len: usize,
        span_s: *const u32, span_s_len: usize,
        span_e: *const u32, span_e_len: usize,
        as_: *const u32, as_len: usize,
        bs: *const u32, bs_len: usize,
        n: u32,
        out_lca: *mut u32, out_lca_len: usize,
    ) -> u32;
    fn victory_blood_v11_dom_any_unseen_reach(
        reach: *const u8, reach_len: usize,
        seen: *const u8, seen_len: usize,
        n: u32,
    ) -> u32;
    fn victory_blood_v11_live_pressure_sweep(
        inst_delta: *const i32, inst_delta_len: usize,
        blk_start: *const u32, blk_start_len: usize,
        blk_end: *const u32, blk_end_len: usize,
        blk_live_in: *const i32, blk_live_in_len: usize,
        n_blocks: u32, cap: i32,
        out_cur: *mut i32, out_cur_len: usize,
        blk_peak: *mut i32, blk_peak_len: usize,
        blk_live_out: *mut i32, blk_live_out_len: usize,
        out_meta: *mut u32, out_meta_len: usize,
    ) -> u32;
    fn victory_blood_v11_live_cost_blend_f32(
        prev: *const f32, prev_len: usize,
        cand: *const f32, cand_len: usize,
        sel_mask: *const u32, sel_mask_len: usize,
        n: u32, threshold: f32,
        out: *mut f32, out_len: usize,
    ) -> u32;
    fn victory_blood_v11_live_pack_u16_sat(
        src: *const i32, src_len: usize, n: u32,
        dst: *mut u16, dst_len: usize,
    ) -> u32;
    fn victory_blood_v11_live_pack_u8_sat(
        src: *const i16, src_len: usize, n: u32,
        dst: *mut u8, dst_len: usize,
    ) -> u32;
}

/// Whether this processor supports the x86-64-v3 / AVX2+BMI1+BMI2 Blood kernels.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Whether `spirv_opt_v11` is enabled (`VICTORY_BLOOD_SPIRV_OPT_V11` default ON + AVX2+BMI1+BMI2).
#[inline]
pub fn enabled() -> bool {
    *ENABLED
}

/// Decodes a SPIR-V word stream into `out`, returning the initialized prefix or `None`.
#[inline]
pub fn spirv_parse_insts<'a>(module: &[u32], out: &'a mut [MaybeUninit<Inst>]) -> Option<&'a [Inst]> {
    let base = module.as_ptr().expose_provenance() as u64;
    // SAFETY: live slices with exact lengths; Blood checks header, word counts, and `out` room.
    let n = unsafe {
        victory_blood_v11_spirv_parse_insts(
            module.as_ptr(), module.len(),
            out.as_mut_ptr().cast(), out.len(),
            base,
        )
    };
    // SAFETY: Blood initialized the first `n` elements when `n != u64::MAX`.
    (n != u64::MAX).then(|| unsafe { std::slice::from_raw_parts(out.as_ptr().cast(), n as usize) })
}

/// Returns the index of the first invalid header `(wc == 0 || wc > max_wc || op > max_op)`,
/// or `Some(headers.len())` if all are valid.
#[inline]
pub fn spirv_validate_headers(headers: &[u32], max_wc: u32, max_op: u32) -> Option<usize> {
    if headers.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_spirv_validate_headers(
            headers.as_ptr(), headers.len(), headers.len() as u32, max_wc, max_op,
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// 32-wide split-nibble opcode classifier using `vpshufb` + `vpblendvb`.
#[inline]
pub fn classify_opcodes_vpshufb(
    ops_lo: &[u8],
    ops_hi: &[u8],
    lut_lo: &[u8; 16],
    lut_hi: &[u8; 16],
    ext_class: u8,
    out: &mut [u8],
) -> Option<usize> {
    let n = ops_lo.len();
    if n >= NONE_U32 as usize || n > ops_hi.len() || n > out.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_classify_opcodes_vpshufb(
            ops_lo.as_ptr(), ops_lo.len(),
            ops_hi.as_ptr(), ops_hi.len(),
            n as u32,
            lut_lo.as_ptr(), lut_lo.len(),
            lut_hi.as_ptr(), lut_hi.len(),
            ext_class,
            out.as_mut_ptr(), out.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Single-pass SPIR-V opcode histogram, `def_inst[id]`, and `max_id` builder.
/// `out_meta` receives `[n_insts, max_id, n_defs]`.
pub fn spirv_index_defs_hist(
    words: &[u32],
    def_off_lut: &[u8],
    op_hist: &mut [u32],
    def_inst: &mut [u32],
    out_meta: &mut [u32; 3],
) -> Option<usize> {
    if words.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_spirv_index_defs_hist(
            words.as_ptr(), words.len(),
            def_off_lut.as_ptr(), def_off_lut.len(),
            op_hist.as_mut_ptr(), op_hist.len(),
            def_inst.as_mut_ptr(), def_inst.len(),
            out_meta.as_mut_ptr(), out_meta.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Increments `use_count[id]` for each `1 <= id < use_count.len()` in `ids`.
#[inline]
pub fn spirv_use_hist_batch(ids: &[u32], use_count: &mut [u32]) -> Option<usize> {
    if ids.len() >= NONE_U32 as usize || use_count.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_spirv_use_hist_batch(
            ids.as_ptr(), ids.len(), ids.len() as u32,
            use_count.as_mut_ptr(), use_count.len(), use_count.len() as u32,
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Writes bit `u` = 1 in `out_words` iff `s_h <= node_start[u] && node_start[u] < e_h`.
/// Returns total dominated nodes.
#[inline]
pub fn dom_contains_bitmask(
    node_start: &[u32],
    s_h: u32,
    e_h: u32,
    out_words: &mut [u32],
) -> Option<usize> {
    if node_start.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_dom_contains_bitmask(
            node_start.as_ptr(), node_start.len(), node_start.len() as u32,
            s_h, e_h,
            out_words.as_mut_ptr(), out_words.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Returns `Some(true)` iff every `x` in `node_start` satisfies `s_h <= x && x < e_h`.
#[inline]
pub fn dom_contains_all_linear(node_start: &[u32], s_h: u32, e_h: u32) -> Option<bool> {
    if node_start.len() >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_dom_contains_all_linear(
            node_start.as_ptr(), node_start.len(), node_start.len() as u32, s_h, e_h,
        )
    };
    (rc != NONE_U32).then_some(rc != 0)
}

/// Tests arbitrary `(hs[i], us[i])` dominator-interval pairs into `out_flags[i]`.
#[inline]
pub fn dom_contains_pairs(
    span_s: &[u32],
    span_e: &[u32],
    hs: &[u32],
    us: &[u32],
    out_flags: &mut [u8],
) -> Option<usize> {
    let n = hs.len();
    if n >= NONE_U32 as usize || n > us.len() || n > out_flags.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_dom_contains_pairs(
            span_s.as_ptr(), span_s.len(),
            span_e.as_ptr(), span_e.len(),
            hs.as_ptr(), hs.len(),
            us.as_ptr(), us.len(),
            n as u32,
            out_flags.as_mut_ptr(), out_flags.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Batch dominator-tree `LCA(as_[i], bs[i])` using Euler-tour intervals `(span_s, span_e)`.
pub fn dom_lca_batch(
    idom: &[u32],
    span_s: &[u32],
    span_e: &[u32],
    as_: &[u32],
    bs: &[u32],
    out_lca: &mut [u32],
) -> Option<usize> {
    let n = as_.len();
    if n >= NONE_U32 as usize || n > bs.len() || n > out_lca.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_dom_lca_batch(
            idom.as_ptr(), idom.len(),
            span_s.as_ptr(), span_s.len(),
            span_e.as_ptr(), span_e.len(),
            as_.as_ptr(), as_.len(),
            bs.as_ptr(), bs.len(),
            n as u32,
            out_lca.as_mut_ptr(), out_lca.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Returns `Some(true)` iff any `i` has `reach[i] != 0 && seen[i] == 0`.
#[inline]
pub fn dom_any_unseen_reach(reach: &[u8], seen: &[u8]) -> Option<bool> {
    let n = reach.len().min(seen.len());
    if n >= NONE_U32 as usize {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_dom_any_unseen_reach(
            reach.as_ptr(), reach.len(),
            seen.as_ptr(), seen.len(),
            n as u32,
        )
    };
    (rc != NONE_U32).then_some(rc != 0)
}

/// Linear register-pressure prefix-sum + per-block peak sweep over basic blocks.
/// `out_meta` receives `[global_peak as u32, first_block_over_cap_or_NONE]`.
#[allow(clippy::too_many_arguments)]
pub fn live_pressure_sweep(
    inst_delta: &[i32],
    blk_start: &[u32],
    blk_end: &[u32],
    blk_live_in: &[i32],
    cap: i32,
    out_cur: &mut [i32],
    blk_peak: &mut [i32],
    blk_live_out: &mut [i32],
    out_meta: &mut [u32; 2],
) -> bool {
    let nb = blk_start.len();
    if nb >= NONE_U32 as usize {
        return false;
    }
    unsafe {
        victory_blood_v11_live_pressure_sweep(
            inst_delta.as_ptr(), inst_delta.len(),
            blk_start.as_ptr(), blk_start.len(),
            blk_end.as_ptr(), blk_end.len(),
            blk_live_in.as_ptr(), blk_live_in.len(),
            nb as u32, cap,
            out_cur.as_mut_ptr(), out_cur.len(),
            blk_peak.as_mut_ptr(), blk_peak.len(),
            blk_live_out.as_mut_ptr(), blk_live_out.len(),
            out_meta.as_mut_ptr(), out_meta.len(),
        ) == 1
    }
}

/// Branchless bitwise `f32x8.blendv` (`vblendvps`): selects `cand[i]` if bit 31 of `sel_mask[i]`
/// is set, else `prev[i]`. Returns count of `out[i] > threshold`.
#[inline]
pub fn live_cost_blend_f32(
    prev: &[f32],
    cand: &[f32],
    sel_mask: &[u32],
    threshold: f32,
    out: &mut [f32],
) -> Option<usize> {
    let n = prev.len();
    if n >= NONE_U32 as usize || n > cand.len() || n > sel_mask.len() || n > out.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_live_cost_blend_f32(
            prev.as_ptr(), prev.len(),
            cand.as_ptr(), cand.len(),
            sel_mask.as_ptr(), sel_mask.len(),
            n as u32, threshold,
            out.as_mut_ptr(), out.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Saturating `i32 -> u16` packer using AVX2 `vpackusdw` 128-bit lane-local ordering
/// (`[a[0..4], b[0..4], a[4..8], b[4..8]]` per 16-element group).
#[inline]
pub fn live_pack_u16_sat(src: &[i32], dst: &mut [u16]) -> Option<usize> {
    let n = src.len();
    if n >= NONE_U32 as usize || n > dst.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_live_pack_u16_sat(
            src.as_ptr(), src.len(), n as u32,
            dst.as_mut_ptr(), dst.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Saturating `i16 -> u8` packer using AVX2 `vpackuswb` 128-bit lane-local ordering
/// (`[a[0..8], b[0..8], a[8..16], b[8..16]]` per 32-element group).
#[inline]
pub fn live_pack_u8_sat(src: &[i16], dst: &mut [u8]) -> Option<usize> {
    let n = src.len();
    if n >= NONE_U32 as usize || n > dst.len() {
        return None;
    }
    let rc = unsafe {
        victory_blood_v11_live_pack_u8_sat(
            src.as_ptr(), src.len(), n as u32,
            dst.as_mut_ptr(), dst.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}
