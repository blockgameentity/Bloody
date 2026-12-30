//! Safe Rust wrappers for `blood/kernels/spirv_opt_v12.blood` (W13-07, AVX2 Patch #13-16):
//! - `alias_flatten`: `u32x8.movemask` (`vmovmskps`) union-find path compression.
//! - `id_remap_stream`: `u32x8.movemask` (`vmovmskps`) bulk ID array remapper.
//! - `id_remap_insts`: `u8x32.movemask` (`vpmovmskb`) instruction-stream operand remapper.
//! - `count_defs_uses_insts`: single-pass `def_inst` / `use_count` / `load_count` builder.
//! - `dce_seed_zero`: fused zero-use DCE worklist seeder (no intermediate `zeros` buffer).
//! - `count_dead_sad`: `u8x32.sad_u64` (`vpsadbw`) + `u8x32.blendv` (`vpblendvb`) flag counter.
//! - `count_fn_blocks`: `u32x8.movemask` (`vmovmskps`) basic-block counter per function.
//! - `classify_opcodes_p16`: 32-wide split-nibble opcode classifier (`vpshufb` + `vpblendvb`).
//! - `filter_section_ids`: run-coalescing `u32x8` `Debug`/`Annotation` section filter.
//! - `pack_wc_u8_sat`: `i16x16.pack_us_u8` (`vpackuswb`) saturating word-count packer.
//! - `diff_bytes_sad`: `u8x32.sad_u64` (`vpsadbw`) + `u8x32.blendv` (`vpblendvb`) byte-SAD verifier.
//! - `mark_simple_vars`: single-pass `classify_fn_vars` operand-clearing helper.
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; override with
//! `VICTORY_BLOOD_SPIRV_OPT_V12=0|off|false|OFF|FALSE`.

use std::sync::LazyLock;

pub const NONE_U32: u32 = u32::MAX;
pub const NO_CHANGE_U32: u32 = u32::MAX - 1;

pub const OPK_NO_IDS: u8 = 0;
pub const OPK_ALL_FROM_0: u8 = 1;
pub const OPK_ALL_FROM_2: u8 = 2;
pub const OPK_RANGE_0_1: u8 = 3;
pub const OPK_RANGE_0_2: u8 = 4;
pub const OPK_RANGE_0_3: u8 = 5;
pub const OPK_RANGE_2_3: u8 = 6;
pub const OPK_RANGE_2_4: u8 = 7;
pub const OPK_GROUP_OR_EXT: u8 = 8;
pub const OPK_FN_OR_VAR: u8 = 9;
pub const OPK_LOAD: u8 = 10;
pub const OPK_STORE: u8 = 11;
pub const OPK_IMG_2_4: u8 = 12;
pub const OPK_IMG_2_5: u8 = 13;
pub const OPK_IMG_0_3: u8 = 14;
pub const OPK_SPECIAL: u8 = 15;

static ENABLED: LazyLock<bool> = LazyLock::new(|| parse_enabled(
    std::env::var("VICTORY_BLOOD_SPIRV_OPT_V12").ok().as_deref(),
) && supported());

/// Parses `VICTORY_BLOOD_SPIRV_OPT_V12` (`0|off|false` disables; default ON).
pub fn parse_enabled(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" {
    fn victory_blood_spirv_opt_v12_anchor() -> u64;
    fn victory_blood_v12_alias_flatten(alias: *mut u32, alias_len: usize, bound: u32) -> u32;
    fn victory_blood_v12_id_remap_stream(
        words: *mut u32, words_len: usize, n: u32,
        alias: *mut u32, alias_len: usize, bound: u32,
    ) -> u32;
    fn victory_blood_v12_id_remap_insts(
        func_buf: *mut u32, func_buf_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_words: *const u16, inst_words_len: usize,
        inst_op: *const u16, inst_op_len: usize,
        op_kind_lut: *const u8, op_kind_lut_len: usize,
        dead: *const u8, dead_len: usize,
        alias: *mut u32, alias_len: usize,
        n_insts: u32,
        out_special: *mut u32, out_special_len: usize,
    ) -> u32;
    fn victory_blood_v12_count_defs_uses_insts(
        func_buf: *const u32, func_buf_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_words: *const u16, inst_words_len: usize,
        inst_op: *const u16, inst_op_len: usize,
        op_kind_lut: *const u8, op_kind_lut_len: usize,
        op_has_res_lut: *const u8, op_has_res_lut_len: usize,
        dead: *const u8, dead_len: usize,
        def_inst: *mut u32, def_inst_len: usize,
        use_count: *mut u32, use_count_len: usize,
        load_count: *mut u32, load_count_len: usize,
        n_insts: u32,
        out_special: *mut u32, out_special_len: usize,
    ) -> u32;
    fn victory_blood_v12_dce_seed_zero(
        use_count: *const u32, use_count_len: usize,
        def_inst: *const u32, def_inst_len: usize,
        dead: *const u8, dead_len: usize,
        pure_flag: *const u8, pure_flag_len: usize,
        bound: u32,
        out_work: *mut u32, out_work_len: usize,
    ) -> u32;
    fn victory_blood_v12_count_dead_sad(flags: *const u8, flags_len: usize, n: u32) -> u32;
    fn victory_blood_v12_count_fn_blocks(
        func_buf: *const u32, func_buf_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_op: *const u16, inst_op_len: usize,
        n_insts: u32,
        fn_blocks: *mut u32, fn_blocks_len: usize,
        bound: u32,
    ) -> u32;
    fn victory_blood_v12_classify_opcodes_p16(
        ops_lo: *const u8, ops_lo_len: usize,
        ops_hi: *const u8, ops_hi_len: usize,
        n: u32,
        lut_lo: *const u8, lut_lo_len: usize,
        lut_hi: *const u8, lut_hi_len: usize,
        ext_class: u8,
        out: *mut u8, out_len: usize,
    ) -> u32;
    fn victory_blood_v12_filter_section_ids(
        src: *const u32, src_len: usize, n: u32,
        deleted: *const u8, deleted_len: usize,
        op_a: u32, op_b: u32,
        out_words: *mut u32, out_words_len: usize,
    ) -> u32;
    fn victory_blood_v12_pack_wc_u8_sat(
        src: *const i16, src_len: usize, n: u32,
        dst: *mut u8, dst_len: usize,
    ) -> u32;
    fn victory_blood_v12_diff_bytes_sad(
        a: *const u8, a_len: usize,
        b: *const u8, b_len: usize,
        n: u32,
    ) -> u64;
    fn victory_blood_v12_mark_simple_vars(
        func_buf: *const u32, func_buf_len: usize,
        inst_off: *const u32, inst_off_len: usize,
        inst_words: *const u16, inst_words_len: usize,
        inst_op: *const u16, inst_op_len: usize,
        op_kind_lut: *const u8, op_kind_lut_len: usize,
        simple_var: *mut u8, simple_var_len: usize,
        n_insts: u32,
        out_special: *mut u32, out_special_len: usize,
    ) -> u32;
}

/// Ensures the linker retains all `spirv_opt_v12` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no side effects.
    unsafe { victory_blood_spirv_opt_v12_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `spirv_opt_v12.blood`.
#[inline]
pub fn supported() -> bool {
    super::root_scan::supported()
}

/// Whether `spirv_opt_v12` is active (`VICTORY_BLOOD_SPIRV_OPT_V12` default ON when supported).
#[inline]
pub fn enabled() -> bool {
    *ENABLED
}

/// Flattens `alias` in place using `u32x8.movemask` (`vmovmskps`).
/// Returns `Some(rewritten_entries)`.
#[inline]
pub fn alias_flatten(alias: &mut [u32]) -> Option<usize> {
    if alias.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: exclusive live slice with exact length; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_alias_flatten(alias.as_mut_ptr(), alias.len(), alias.len() as u32)
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Bulk ID-array remapper with path compression (`u32x8.movemask`).
#[inline]
pub fn id_remap_stream(words: &mut [u32], alias: &mut [u32]) -> Option<usize> {
    if words.len() >= NONE_U32 as usize || alias.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: exclusive live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_id_remap_stream(
            words.as_mut_ptr(), words.len(), words.len() as u32,
            alias.as_mut_ptr(), alias.len(), alias.len() as u32,
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Instruction-stream operand remapper (`vpmovmskb` dead-skip).
/// Returns `Some(n_special)` written to `out_special`.
#[allow(clippy::too_many_arguments)]
pub fn id_remap_insts(
    func_buf: &mut [u32],
    inst_off: &[u32],
    inst_words: &[u16],
    inst_op: &[u16],
    op_kind_lut: &[u8],
    dead: &[u8],
    alias: &mut [u32],
    out_special: &mut [u32],
) -> Option<usize> {
    let n = inst_off.len();
    if n >= NONE_U32 as usize || n > inst_words.len() || n > inst_op.len() || n > dead.len() {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel checks bounds.
    let rc = unsafe {
        victory_blood_v12_id_remap_insts(
            func_buf.as_mut_ptr(), func_buf.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_words.as_ptr(), inst_words.len(),
            inst_op.as_ptr(), inst_op.len(),
            op_kind_lut.as_ptr(), op_kind_lut.len(),
            dead.as_ptr(), dead.len(),
            alias.as_mut_ptr(), alias.len(),
            n as u32,
            out_special.as_mut_ptr(), out_special.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Single-pass `def_inst` / `use_count` / `load_count` builder (`vpmovmskb` dead-skip).
/// Returns `Some(n_special)` written to `out_special` (not yet counted).
#[allow(clippy::too_many_arguments)]
pub fn count_defs_uses_insts(
    func_buf: &[u32],
    inst_off: &[u32],
    inst_words: &[u16],
    inst_op: &[u16],
    op_kind_lut: &[u8],
    op_has_res_lut: &[u8],
    dead: &[u8],
    def_inst: &mut [u32],
    use_count: &mut [u32],
    load_count: &mut [u32],
    out_special: &mut [u32],
) -> Option<usize> {
    let n = inst_off.len();
    if n >= NONE_U32 as usize
        || n > inst_words.len()
        || n > inst_op.len()
        || n > dead.len()
        || use_count.len() != def_inst.len()
        || use_count.len() != load_count.len()
    {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel checks bounds.
    let rc = unsafe {
        victory_blood_v12_count_defs_uses_insts(
            func_buf.as_ptr(), func_buf.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_words.as_ptr(), inst_words.len(),
            inst_op.as_ptr(), inst_op.len(),
            op_kind_lut.as_ptr(), op_kind_lut.len(),
            op_has_res_lut.as_ptr(), op_has_res_lut.len(),
            dead.as_ptr(), dead.len(),
            def_inst.as_mut_ptr(), def_inst.len(),
            use_count.as_mut_ptr(), use_count.len(),
            load_count.as_mut_ptr(), load_count.len(),
            n as u32,
            out_special.as_mut_ptr(), out_special.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Fused zero-use DCE worklist seeder (`vmovmskps`, zero intermediate allocation).
#[inline]
pub fn dce_seed_zero(
    use_count: &[u32],
    def_inst: &[u32],
    dead: &[u8],
    pure_flag: &[u8],
    out_work: &mut [u32],
) -> Option<usize> {
    let b = use_count.len().min(def_inst.len());
    if b >= NONE_U32 as usize || dead.len() != pure_flag.len() {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel checks bounds.
    let rc = unsafe {
        victory_blood_v12_dce_seed_zero(
            use_count.as_ptr(), use_count.len(),
            def_inst.as_ptr(), def_inst.len(),
            dead.as_ptr(), dead.len(),
            pure_flag.as_ptr(), pure_flag.len(),
            b as u32,
            out_work.as_mut_ptr(), out_work.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Counts nonzero bytes in `flags` using `vpsadbw` + `vpblendvb` tail masking.
#[inline]
pub fn count_dead_sad(flags: &[u8]) -> Option<usize> {
    if flags.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slice with exact length; zero-trap Blood kernel.
    let rc = unsafe { victory_blood_v12_count_dead_sad(flags.as_ptr(), flags.len(), flags.len() as u32) };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Counts basic blocks per function (`vmovmskps` 8-way opcode scan).
#[inline]
pub fn count_fn_blocks(
    func_buf: &[u32],
    inst_off: &[u32],
    inst_op: &[u16],
    fn_blocks: &mut [u32],
) -> Option<usize> {
    let n = inst_off.len();
    if n >= NONE_U32 as usize || n > inst_op.len() || fn_blocks.len() >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_count_fn_blocks(
            func_buf.as_ptr(), func_buf.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_op.as_ptr(), inst_op.len(),
            n as u32,
            fn_blocks.as_mut_ptr(), fn_blocks.len(),
            fn_blocks.len() as u32,
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// 32-wide split-nibble opcode classifier using `vpshufb` + `vpblendvb` + `vpmovmskb`.
#[inline]
pub fn classify_opcodes_p16(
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
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_classify_opcodes_p16(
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

/// Result of [`filter_section_ids`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterOutcome {
    Unchanged,
    Compacted(usize),
    Invalid,
}

/// Run-coalescing `u32x8` `Debug`/`Annotation` section filter.
#[inline]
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
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_filter_section_ids(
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

/// Saturating `i16 -> u8` packer using AVX2 `vpackuswb` 128-bit lane-local ordering.
#[inline]
pub fn pack_wc_u8_sat(src: &[i16], dst: &mut [u8]) -> Option<usize> {
    let n = src.len();
    if n >= NONE_U32 as usize || n > dst.len() {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let rc = unsafe {
        victory_blood_v12_pack_wc_u8_sat(
            src.as_ptr(), src.len(), n as u32,
            dst.as_mut_ptr(), dst.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}

/// Computes exact sum of absolute byte differences via `vpsadbw` + `vpblendvb` tail masking.
#[inline]
pub fn diff_bytes_sad(a: &[u8], b: &[u8]) -> Option<u64> {
    let n = a.len().min(b.len());
    if n >= NONE_U32 as usize {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel.
    let sad = unsafe {
        victory_blood_v12_diff_bytes_sad(a.as_ptr(), a.len(), b.as_ptr(), b.len(), n as u32)
    };
    (sad != u64::MAX).then_some(sad)
}

/// Single-pass `classify_fn_vars` operand-clearing helper.
/// Returns `Some(n_special)` written to `out_special`.
#[allow(clippy::too_many_arguments)]
pub fn mark_simple_vars(
    func_buf: &[u32],
    inst_off: &[u32],
    inst_words: &[u16],
    inst_op: &[u16],
    op_kind_lut: &[u8],
    simple_var: &mut [u8],
    out_special: &mut [u32],
) -> Option<usize> {
    let n = inst_off.len();
    if n >= NONE_U32 as usize || n > inst_words.len() || n > inst_op.len() {
        return None;
    }
    // SAFETY: live slices with exact lengths; zero-trap Blood kernel checks bounds.
    let rc = unsafe {
        victory_blood_v12_mark_simple_vars(
            func_buf.as_ptr(), func_buf.len(),
            inst_off.as_ptr(), inst_off.len(),
            inst_words.as_ptr(), inst_words.len(),
            inst_op.as_ptr(), inst_op.len(),
            op_kind_lut.as_ptr(), op_kind_lut.len(),
            simple_var.as_mut_ptr(), simple_var.len(),
            n as u32,
            out_special.as_mut_ptr(), out_special.len(),
        )
    };
    (rc != NONE_U32).then_some(rc as usize)
}
