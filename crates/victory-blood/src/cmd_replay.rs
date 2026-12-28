//! Safe Rust wrappers for `blood/kernels/cmd_replay.blood`.
//!
//! Zero-`setjmp`, 100%-safe AVX2/branchless kernels for `victory-vulkan`'s
//! hottest per-command-list replay loops (`title_barrier::ledger` and
//! `title_barrier::later::back`).

pub const SOA_CAP: usize = 64;
pub const SOA_META_OFF: usize = 64;
pub const SOA_LEN: usize = 128;

pub const JUDGE_DROP: u64 = 0;
pub const JUDGE_KEEP: u64 = u64::MAX;
pub const DEP_NONE: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JudgeVerdict {
    Drop,
    Keep,
    Narrow { src: u16, dst: u16 },
}

unsafe extern "C" {
    fn victory_blood_cr_anchor() -> u64;
    fn victory_blood_cr_ledger_flush_single(
        soa: *mut u64,
        soa_len: usize,
        n: u64,
        d_packed: u64,
        d_vis: u64,
    ) -> u32;
    fn victory_blood_cr_ledger_dedup(soa: *mut u64, soa_len: usize, n: u64) -> u64;
    fn victory_blood_cr_ledger_flush_single_dedup(
        soa: *mut u64,
        soa_len: usize,
        n: u64,
        d_packed: u64,
        d_vis: u64,
    ) -> u64;
    fn victory_blood_cr_ledger_work_in(
        soa: *const u64,
        soa_len: usize,
        n: u64,
        cols: u64,
    ) -> u64;
    fn victory_blood_cr_ledger_judge_nobatch(
        soa: *const u64,
        soa_len: usize,
        n_lean: u64,
        d_packed: u64,
        d_vis_dst: u64,
        wanted: u64,
    ) -> u64;
    fn victory_blood_cr_ledger_judge_batch(
        soa: *const u64,
        soa_len: usize,
        n_lean: u64,
        batch_soa: *const u64,
        batch_len: usize,
        bn: u64,
        d_packed: u64,
        d_vis_dst: u64,
        wanted: u64,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_cr_later_back(
        ev_kind: *const u8,
        ev_kind_len: usize,
        ev_arg: *const u64,
        ev_arg_len: usize,
        ev_n: u64,
        deps_packed: *const u64,
        deps_packed_len: usize,
        deps_vis: *const u64,
        deps_vis_len: usize,
        deps_n: u64,
        out_at_cmd: *mut u32,
        out_at_cmd_len: usize,
        out_at_first: *mut u32,
        out_at_first_len: usize,
        out_cols: *mut u16,
        out_cols_len: usize,
    ) -> u64;
}

/// Whether this CPU supports AVX2 + BMI1 for the Blood `cmd_replay` kernels.
#[inline]
pub fn supported() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Anchor symbol proving `cmd_replay.blood` is linked.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant-returning zero-arg C ABI export.
    unsafe { victory_blood_cr_anchor() }
}

/// Packs `(col, direct_bit, producer)` into one SoA `meta` lane.
#[inline]
pub const fn pack_meta(col: u16, direct_bit: u16, producer: u8) -> u64 {
    (col as u64) | ((direct_bit as u64) << 16) | ((producer as u64) << 32)
}

/// Packs `(src_exec, dst_exec, writes, src)` into one `Dep` word.
#[inline]
pub const fn pack_dep(src_exec: u16, dst_exec: u16, writes: u16, src: u16) -> u64 {
    (src_exec as u64)
        | ((dst_exec as u64) << 16)
        | ((writes as u64) << 32)
        | ((src as u64) << 48)
}

/// Packs `d_vis | d_dst` (bits `24..63` = `vis`, bits `0..12` = `dst`).
#[inline]
pub const fn pack_vis_dst(vis: u64, dst: u16) -> u64 {
    vis | (dst as u64 & 0xfff)
}

/// Packs `(src_exec, dst_exec, writes, exact)` for `later_back`.
#[inline]
pub const fn pack_later_dep(src_exec: u16, dst_exec: u16, writes: u16, exact: bool) -> u64 {
    (src_exec as u64)
        | ((dst_exec as u64) << 16)
        | ((writes as u64) << 32)
        | ((exact as u64) << 48)
}

#[inline]
fn decode_verdict(raw: u64) -> JudgeVerdict {
    if raw == JUDGE_DROP {
        JudgeVerdict::Drop
    } else if raw == JUDGE_KEEP {
        JudgeVerdict::Keep
    } else {
        JudgeVerdict::Narrow {
            src: ((raw >> 16) & 0xfff) as u16,
            dst: ((raw >> 32) & 0xfff) as u16,
        }
    }
}

/// Runs the AVX2 single-global-barrier `Ledger::flush` fast path in place.
/// Returns `true` if any epoch state changed.
#[inline]
pub fn ledger_flush_single(soa: &mut [u64], n: usize, d_packed: u64, d_vis: u64) -> bool {
    debug_assert!(soa.len() >= SOA_LEN && n <= SOA_CAP);
    // SAFETY: `soa` is exclusively borrowed and length is passed to Blood.
    unsafe {
        victory_blood_cr_ledger_flush_single(
            soa.as_mut_ptr(),
            soa.len(),
            n as u64,
            d_packed,
            d_vis,
        ) != 0
    }
}

/// Runs in-place `Ledger::dedup`, returning the new epoch count.
#[inline]
pub fn ledger_dedup(soa: &mut [u64], n: usize) -> usize {
    debug_assert!(soa.len() >= SOA_LEN && n <= SOA_CAP);
    // SAFETY: `soa` is exclusively borrowed and length is passed to Blood.
    unsafe { victory_blood_cr_ledger_dedup(soa.as_mut_ptr(), soa.len(), n as u64) as usize }
}

/// Runs `Ledger::flush_single` and `dedup` (only when changed), returning new length.
#[inline]
pub fn ledger_flush_single_dedup(soa: &mut [u64], n: usize, d_packed: u64, d_vis: u64) -> usize {
    debug_assert!(soa.len() >= SOA_LEN && n <= SOA_CAP);
    // SAFETY: `soa` is exclusively borrowed and length is passed to Blood.
    unsafe {
        victory_blood_cr_ledger_flush_single_dedup(
            soa.as_mut_ptr(),
            soa.len(),
            n as u64,
            d_packed,
            d_vis,
        ) as usize
    }
}

/// Runs `Ledger::work_in` census over `soa[0..n]`.
/// Returns `Some((push_mask, merge_mask))`, or `None` if `n > SOA_CAP`.
#[inline]
pub fn ledger_work_in(soa: &[u64], n: usize, cols: u16) -> Option<(u16, u16)> {
    if n > SOA_CAP || soa.len() < SOA_LEN {
        return None;
    }
    // SAFETY: `soa` is a valid shared slice with exact length.
    let raw = unsafe {
        victory_blood_cr_ledger_work_in(soa.as_ptr(), soa.len(), n as u64, cols as u64)
    };
    if raw == u64::MAX {
        return None;
    }
    Some(((raw & 0x1fff) as u16, ((raw >> 16) & 0x1fff) as u16))
}

/// Zero-stack-arg AVX2 `Ledger::judge` when no pending global barriers exist.
#[inline]
pub fn ledger_judge_nobatch(
    soa: &[u64],
    n: usize,
    lean: bool,
    d_packed: u64,
    d_vis_dst: u64,
    wanted: u64,
) -> JudgeVerdict {
    debug_assert!(soa.len() >= SOA_LEN && n <= SOA_CAP);
    let n_lean = (n as u64) | (u64::from(lean) << 8);
    // SAFETY: `soa` is a valid shared slice with exact length.
    let raw = unsafe {
        victory_blood_cr_ledger_judge_nobatch(
            soa.as_ptr(),
            soa.len(),
            n_lean,
            d_packed,
            d_vis_dst,
            wanted,
        )
    };
    decode_verdict(raw)
}

/// General AVX2 `Ledger::judge` with `bn` pending global barriers in `batch_soa`.
#[inline]
#[allow(clippy::too_many_arguments)] // mirrors victory_blood_cr_ledger_judge_batch FFI args
pub fn ledger_judge_batch(
    soa: &[u64],
    n: usize,
    lean: bool,
    batch_soa: &[u64],
    bn: usize,
    d_packed: u64,
    d_vis_dst: u64,
    wanted: u64,
) -> JudgeVerdict {
    debug_assert!(soa.len() >= SOA_LEN && n <= SOA_CAP && batch_soa.len() >= bn * 2);
    let n_lean = (n as u64) | (u64::from(lean) << 8);
    // SAFETY: all slices are valid with exact lengths.
    let raw = unsafe {
        victory_blood_cr_ledger_judge_batch(
            soa.as_ptr(),
            soa.len(),
            n_lean,
            batch_soa.as_ptr(),
            batch_soa.len(),
            bn as u64,
            d_packed,
            d_vis_dst,
            wanted,
        )
    };
    decode_verdict(raw)
}

/// Runs `title_barrier::later::back` in Blood.
/// Returns `Some(at_count)` on success (outputs already sorted ascending by command).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn later_back(
    ev_kind: &[u8],
    ev_arg: &[u64],
    ev_n: usize,
    deps_packed: &[u64],
    deps_vis: &[u64],
    deps_n: usize,
    out_at_cmd: &mut [u32],
    out_at_first: &mut [u32],
    out_cols: &mut [u16],
) -> Option<usize> {
    if ev_n == 0 {
        return Some(0);
    }
    // SAFETY: all input/output slices are valid, disjoint, and carry exact lengths.
    let raw = unsafe {
        victory_blood_cr_later_back(
            ev_kind.as_ptr(),
            ev_kind.len(),
            ev_arg.as_ptr(),
            ev_arg.len(),
            ev_n as u64,
            deps_packed.as_ptr(),
            deps_packed.len(),
            deps_vis.as_ptr(),
            deps_vis.len(),
            deps_n as u64,
            out_at_cmd.as_mut_ptr(),
            out_at_cmd.len(),
            out_at_first.as_mut_ptr(),
            out_at_first.len(),
            out_cols.as_mut_ptr(),
            out_cols.len(),
        )
    };
    (raw != u64::MAX).then_some(raw as usize)
}
