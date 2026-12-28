//! Safe Rust wrappers for `blood/kernels/vk_sanitize.blood`.
//!
//! Zero-`setjmp`, 100%-safe AVX2 kernels for `victory-vulkan::sanitize` and `guard_dir`.

pub const MAX_ENTRIES: usize = 1024;
pub const BUCKETS: usize = 8192;
pub const TABLE_WORDS: usize = 45_120;

unsafe extern "C" {
    fn victory_blood_vk_sanitize_anchor() -> u64;
    fn victory_blood_vk_sanitize_contains_scan_u64x4(
        bases: *const u64,
        bases_len: usize,
        ends: *const u64,
        ends_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        spans: *const u64,
        spans_len: usize,
        out: *mut u8,
        out_len: usize,
    ) -> u32;
    fn victory_blood_vk_sanitize_contains_bsearch(
        bases: *const u64,
        bases_len: usize,
        ends: *const u64,
        ends_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        spans: *const u64,
        spans_len: usize,
        out: *mut u8,
        out_len: usize,
    ) -> u32;
    fn victory_blood_vk_sanitize_contains_dir(
        bases: *const u64,
        bases_len: usize,
        ends: *const u64,
        ends_len: usize,
        dir: *const u32,
        dir_len: usize,
        addrs: *const u64,
        addrs_len: usize,
        spans: *const u64,
        spans_len: usize,
        out: *mut u8,
        out_len: usize,
    ) -> u32;
    fn victory_blood_vk_sanitize_dir_write(
        bases: *const u64,
        bases_len: usize,
        out: *mut u32,
        out_len: usize,
    ) -> u32;
    fn victory_blood_vk_sanitize_hot2(
        bases: *const u64,
        bases_len: usize,
        spans: *const u64,
        spans_len: usize,
        out: *mut u64,
        out_len: usize,
    ) -> u32;
    fn victory_blood_vk_sanitize_encode_words(
        bases: *const u64,
        bases_len: usize,
        spans: *const u64,
        spans_len: usize,
        out: *mut u32,
        out_len: usize,
    ) -> u32;
}

/// Ensures the linker retains the `vk_sanitize` `@c_fn` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure symbol-address XOR with no memory dereference.
    unsafe { victory_blood_vk_sanitize_anchor() }
}

/// Whether this CPU supports the AVX2 instructions the Blood kernels use.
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

/// Batch containment check via AVX2 `u64x4` linear scan.
#[inline]
pub fn contains_scan(
    bases: &[u64],
    ends: &[u64],
    addrs: &[u64],
    spans: &[u64],
    out: &mut [u8],
) -> bool {
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    unsafe {
        victory_blood_vk_sanitize_contains_scan_u64x4(
            bases.as_ptr(),
            bases.len(),
            ends.as_ptr(),
            ends.len(),
            addrs.as_ptr(),
            addrs.len(),
            spans.as_ptr(),
            spans.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

/// Batch containment check via 4-way interleaved branchless power-of-two binary search.
#[inline]
pub fn contains_bsearch(
    bases: &[u64],
    ends: &[u64],
    addrs: &[u64],
    spans: &[u64],
    out: &mut [u8],
) -> bool {
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    unsafe {
        victory_blood_vk_sanitize_contains_bsearch(
            bases.as_ptr(),
            bases.len(),
            ends.as_ptr(),
            ends.len(),
            addrs.as_ptr(),
            addrs.len(),
            spans.as_ptr(),
            spans.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

/// Batch containment check using the 8192-bucket `guard_dir` window table.
#[inline]
pub fn contains_dir(
    bases: &[u64],
    ends: &[u64],
    dir: &[u32],
    addrs: &[u64],
    spans: &[u64],
    out: &mut [u8],
) -> bool {
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    unsafe {
        victory_blood_vk_sanitize_contains_dir(
            bases.as_ptr(),
            bases.len(),
            ends.as_ptr(),
            ends.len(),
            dir.as_ptr(),
            dir.len(),
            addrs.as_ptr(),
            addrs.len(),
            spans.as_ptr(),
            spans.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

/// Fills the 8192 bucket window words in `out` for ascending `bases`.
#[inline]
pub fn dir_write(bases: &[u64], out: &mut [u32]) -> bool {
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    unsafe {
        victory_blood_vk_sanitize_dir_write(
            bases.as_ptr(),
            bases.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}

/// Finds the top-2 widest ranges (`span` desc, tie-broken by `base` asc).
/// Returns `(Option<(base, end)>, Option<(base, end)>)`.
#[inline]
#[allow(clippy::type_complexity)] // public API returning top-2 optional (base, end) pairs
pub fn hot2(bases: &[u64], spans: &[u64]) -> (Option<(u64, u64)>, Option<(u64, u64)>) {
    let mut out = [0u64; 5];
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    let ok = unsafe {
        victory_blood_vk_sanitize_hot2(
            bases.as_ptr(),
            bases.len(),
            spans.as_ptr(),
            spans.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    };
    if !ok {
        return (None, None);
    }
    let h0 = (out[4] >= 1).then_some((out[0], out[1]));
    let h1 = (out[4] >= 2).then_some((out[2], out[3]));
    (h0, h1)
}

/// Encodes the full `ImportTable::words()` buffer (`TABLE_WORDS = 45120`) in one pass.
#[inline]
pub fn encode_words(bases: &[u64], spans: &[u64], out: &mut [u32]) -> bool {
    // SAFETY: all pointers are live slices paired with their lengths; `out` is exclusive.
    unsafe {
        victory_blood_vk_sanitize_encode_words(
            bases.as_ptr(),
            bases.len(),
            spans.as_ptr(),
            spans.len(),
            out.as_mut_ptr(),
            out.len(),
        ) == 1
    }
}
