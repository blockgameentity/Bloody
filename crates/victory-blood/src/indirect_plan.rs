//! Safe Rust wrappers for `blood/kernels/indirect_plan.blood`.
//!
//! Compact zero-`setjmp`, 100%-safe AVX2 kernels for `victory-vulkan::indirect_clamp`
//! (`precise::Writers`, `dedup::Cache`, `hoist`, `writes::scan`).

pub const W_CAP: usize = 96;
pub const W_ENDS: usize = 96;
pub const W_LEN: usize = 192;

pub const D_CAP: usize = 128;
pub const D_OFF: usize = 128;
pub const D_CB: usize = 256;
pub const D_CO: usize = 384;
pub const D_DST: usize = 512;
pub const D_EPOCH: usize = 640;
pub const D_RS: usize = 768;
pub const D_RE: usize = 896;
pub const D_U64_LEN: usize = 1024;
pub const D_KW: usize = 128;
pub const D_U32_LEN: usize = 256;

pub const OVERFLOW: u64 = 0x7fff_ffff_ffff_ffff;
pub const MISS: u64 = u64::MAX;

unsafe extern "C" {
    fn victory_blood_ip_anchor() -> u64;
    fn victory_blood_ip_writers_overlap_1(
        w_soa: *const u64,
        w_soa_len: usize,
        n_flags: u64,
        qs: u64,
        qe: u64,
    ) -> u32;
    fn victory_blood_ip_writers_may_hold_records(
        w_soa: *const u64,
        w_soa_len: usize,
        n_flags: u64,
        recs_flat: *const u64,
        recs_flat_len: usize,
        rec_n: u64,
    ) -> u32;
    fn victory_blood_ip_writers_note_pairs(
        w_soa: *mut u64,
        w_soa_len: usize,
        n_flags: u64,
        in_pairs: *const u64,
        in_pairs_len: usize,
        in_n: u64,
    ) -> u64;
    fn victory_blood_ip_dedup_lookup(
        d_u64: *const u64,
        d_u64_len: usize,
        d_u32: *const u32,
        d_u32_len: usize,
        len: u64,
        q: *const u64,
        q_len: usize,
    ) -> u64;
    fn victory_blood_ip_dedup_find_subrange(
        d_u64: *const u64,
        d_u64_len: usize,
        d_u32: *const u32,
        d_u32_len: usize,
        len: u64,
        q: *const u64,
        q_len: usize,
    ) -> u64;
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_ip_dedup_invalidate(
        d_u64: *const u64,
        d_u64_len: usize,
        flags: *const u8,
        flags_len: usize,
        len: u64,
        w_pairs: *const u64,
        w_pairs_len: usize,
        w_n: u64,
        is_heap: u32,
        keep_out: *mut u64,
        keep_out_len: usize,
    ) -> u32;
    fn victory_blood_ip_hoist_anchor(tags: *const u8, tags_len: usize, start: u64) -> u64;
    fn victory_blood_ip_hoist_has_opens(
        tags: *const u8,
        tags_len: usize,
        from: u64,
        to: u64,
    ) -> u32;
    fn victory_blood_ip_spirv_writes(
        words: *const u32,
        words_len: usize,
        id_class: *mut u8,
        id_class_len: usize,
    ) -> u32;
}

/// Ensures the linker retains the `indirect_plan` `@c_fn` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory dereference.
    unsafe { victory_blood_ip_anchor() }
}

/// Whether this CPU supports the AVX2 + BMI1 instructions the Blood kernels use.
pub fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Packs `(n, has_hi)` for `writers_overlap_1` and `writers_note_pairs`.
#[inline]
pub const fn pack_w_flags(n: usize, has_hi: bool) -> u64 {
    (n as u64) | ((has_hi as u64) << 63)
}

/// Checks whether `[qs, qe)` overlaps any range in compact `w_soa`.
#[inline]
pub fn writers_overlap_1(w_soa: &[u64; W_LEN], n_flags: u64, qs: u64, qe: u64) -> bool {
    // SAFETY: fixed-size live array paired with its exact length.
    unsafe { victory_blood_ip_writers_overlap_1(w_soa.as_ptr(), W_LEN, n_flags, qs, qe) != 0 }
}

/// Checks `Record`-shaped `(start, len, in_uav)` triples (stride 3 `u64`s) against compact `w_soa`.
#[inline]
pub fn writers_may_hold_records(
    w_soa: &[u64; W_LEN],
    n: usize,
    has_hi: bool,
    heap: bool,
    recs_flat: &[u64],
    rec_n: usize,
) -> bool {
    let n_flags = (n as u64) | ((heap as u64) << 62) | ((has_hi as u64) << 63);
    // SAFETY: live slices paired with their lengths.
    unsafe {
        victory_blood_ip_writers_may_hold_records(
            w_soa.as_ptr(),
            W_LEN,
            n_flags,
            recs_flat.as_ptr(),
            recs_flat.len(),
            rec_n as u64,
        ) != 0
    }
}

/// Inserts deduplicated non-empty `(start, len)` pairs from `in_pairs` into compact `w_soa`.
/// Returns `Some(new_n_flags)` on success or `None` on overflow (`> W_CAP`).
#[inline]
pub fn writers_note_pairs(
    w_soa: &mut [u64; W_LEN],
    n_flags: u64,
    in_pairs: &[u64],
    in_n: usize,
) -> Option<u64> {
    // SAFETY: live slices paired with their lengths; `w_soa` is exclusive.
    let res = unsafe {
        victory_blood_ip_writers_note_pairs(
            w_soa.as_mut_ptr(),
            W_LEN,
            n_flags,
            in_pairs.as_ptr(),
            in_pairs.len(),
            in_n as u64,
        )
    };
    (res != OVERFLOW).then_some(res)
}

/// Packs `(kind, has_count, words)` into the single `u32` tag used by dedup kernels.
#[inline]
pub const fn pack_kw(kind: u32, has_count: bool, words: u32) -> u32 {
    (kind & 3) | ((has_count as u32) << 2) | (words << 3)
}

/// Reverse AVX2 lookup in compact SoA `dedup::Cache`. Returns matched index or `None`.
#[inline]
pub fn dedup_lookup(
    d_u64: &[u64; D_U64_LEN],
    d_u32: &[u32; D_U32_LEN],
    len: usize,
    q: &[u64; 14],
) -> Option<usize> {
    // SAFETY: fixed-size live arrays paired with their exact lengths.
    let idx = unsafe {
        victory_blood_ip_dedup_lookup(
            d_u64.as_ptr(),
            D_U64_LEN,
            d_u32.as_ptr(),
            D_U32_LEN,
            len as u64,
            q.as_ptr(),
            q.len(),
        )
    };
    (idx != MISS).then_some(idx as usize)
}

/// Forward AVX2 intra-pass subrange search over compact SoA `missing` groups.
#[inline]
pub fn dedup_find_subrange(
    d_u64: &[u64; D_U64_LEN],
    d_u32: &[u32; D_U32_LEN],
    len: usize,
    q: &[u64; 9],
) -> Option<usize> {
    // SAFETY: fixed-size live arrays paired with their exact lengths.
    let idx = unsafe {
        victory_blood_ip_dedup_find_subrange(
            d_u64.as_ptr(),
            D_U64_LEN,
            d_u32.as_ptr(),
            D_U32_LEN,
            len as u64,
            q.as_ptr(),
            q.len(),
        )
    };
    (idx != MISS).then_some(idx as usize)
}

/// Computes the keep bitmask for `dedup::Cache` invalidation; returns kept entry count.
#[inline]
pub fn dedup_invalidate(
    d_u64: &[u64; D_U64_LEN],
    flags: &[u8; D_CAP],
    len: usize,
    w_pairs: &[u64],
    w_n: usize,
    is_heap: bool,
    keep_out: &mut [u64; 2],
) -> usize {
    // SAFETY: live arrays/slices paired with their lengths; `keep_out` is exclusive.
    unsafe {
        victory_blood_ip_dedup_invalidate(
            d_u64.as_ptr(),
            D_U64_LEN,
            flags.as_ptr(),
            D_CAP,
            len as u64,
            w_pairs.as_ptr(),
            w_pairs.len(),
            w_n as u64,
            u32::from(is_heap),
            keep_out.as_mut_ptr(),
            2,
        ) as usize
    }
}

/// Finds the hoist anchor for `start` over 1-byte command class tags.
#[inline]
pub fn hoist_anchor(tags: &[u8], start: usize) -> usize {
    // SAFETY: live slice paired with its length.
    unsafe { victory_blood_ip_hoist_anchor(tags.as_ptr(), tags.len(), start as u64) as usize }
}

/// Returns whether any tag in `tags[from..to]` has bit 3 (`opens`) set.
#[inline]
pub fn hoist_has_opens(tags: &[u8], from: usize, to: usize) -> bool {
    // SAFETY: live slice paired with its length.
    unsafe {
        victory_blood_ip_hoist_has_opens(tags.as_ptr(), tags.len(), from as u64, to as u64) != 0
    }
}

/// Zero-allocation SPIR-V write scan (single-pass fast path + exact 3-pass fallback).
/// Returns `Some((pointer, image))`, or `None` if `id_class` is smaller than the module's ID bound.
#[inline]
pub fn spirv_writes(words: &[u32], id_class: &mut [u8]) -> Option<(bool, bool)> {
    // SAFETY: live slices paired with their lengths; `id_class` is exclusive.
    let res = unsafe {
        victory_blood_ip_spirv_writes(
            words.as_ptr(),
            words.len(),
            id_class.as_mut_ptr(),
            id_class.len(),
        )
    };
    if (res & 4) != 0 {
        return None;
    }
    Some(((res & 1) != 0, (res & 2) != 0))
}
