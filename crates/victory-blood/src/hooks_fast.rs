//! Safe Rust wrappers for `blood/kernels/hooks_fast.blood` (W2-08 CPU critical-path hotspots).
//!
//! Default ON when AVX2 + BMI1 + BMI2 are supported; `VICTORY_BLOOD_HOOKS_FAST=0|off|false` disables.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub const SHAPE_WORDS: usize = 14;
pub const DESC_WORDS: usize = 16;
pub const KEPT_ENTRY_WORDS: usize = 8;
pub const KEPT_MAX_ENTRIES: usize = 4;
pub const META_WORDS: usize = 20;
pub const ROOT_SLOTS: usize = 64;
pub const ROOT_WORDS: usize = ROOT_SLOTS * 2;
pub const MISS: u32 = u32::MAX;

unsafe extern "C" {
    fn victory_blood_hooks_fast_anchor() -> u64;
    fn victory_blood_placed_norm_pack(
        unordered: u32,
        resource: *mut u32,
        resource_len: usize,
        desc: *mut u32,
        desc_len: usize,
        out_rest: *mut u32,
        out_rest_len: usize,
        out_hash: *mut u64,
        out_hash_len: usize,
    ) -> u64;
    fn victory_blood_shape_hash(
        unordered: u32,
        res: *const u32,
        res_len: usize,
        rest: *const u32,
        rest_len: usize,
    ) -> u64;
    fn victory_blood_shape_eq(
        a_flag: u32,
        a_res: *const u32,
        a_res_len: usize,
        a_rest: *const u32,
        a_rest_len: usize,
        b_flag: u32,
        b_res: *const u32,
        b_res_len: usize,
        b_rest: *const u32,
        b_rest_len: usize,
    ) -> u32;
    fn victory_blood_view_entry_hash(
        kind: u32,
        res: u64,
        counter: u64,
        has_desc: u32,
        desc: *const u32,
        desc_len: usize,
    ) -> u64;
    fn victory_blood_kept_shape_find(
        entries: *const u64,
        entries_len: usize,
        count: u64,
        query: *const u64,
        query_len: usize,
    ) -> u32;
    fn victory_blood_dynamic_meta_diff(
        before: *const u64,
        before_len: usize,
        after: *const u64,
        after_len: usize,
    ) -> u32;
    fn victory_blood_root_collect_pairs(
        roots: *const u64,
        roots_len: usize,
        mask: u64,
        out_words: *mut u64,
        out_words_len: usize,
        slot_first: u32,
    ) -> u32;
    fn victory_blood_root_pack_constants(
        slot_ids: *const u32,
        slot_ids_len: usize,
        slot_lens: *const u32,
        slot_lens_len: usize,
        words: *const u32,
        words_len: usize,
        out_slots: *mut u32,
        out_slots_len: usize,
        out_vals: *mut u64,
        out_vals_len: usize,
    ) -> u32;
    fn victory_blood_indirect_span_overlap(
        starts: *const u64,
        starts_len: usize,
        ends: *const u64,
        ends_len: usize,
        q_start: u64,
        q_end: u64,
    ) -> u32;
    fn victory_blood_indirect_span_merge(
        in_starts: *const u64,
        in_starts_len: usize,
        in_ends: *const u64,
        in_ends_len: usize,
        out_starts: *mut u64,
        out_starts_len: usize,
        out_ends: *mut u64,
        out_ends_len: usize,
    ) -> u32;
}

/// Ensures the linker retains `hooks_fast` symbols.
#[inline]
pub fn anchor() -> u64 {
    // SAFETY: pure constant XOR with no memory access.
    unsafe { victory_blood_hooks_fast_anchor() }
}

/// Whether this CPU supports AVX2 + BMI1 + BMI2 required by `hooks_fast.blood`.
#[inline]
pub fn supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Whether `VICTORY_BLOOD_HOOKS_FAST` is enabled (default ON when AVX2 + BMI1/2 are supported;
/// `0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => init_enabled(&STATE),
        s => s == 2,
    }
}

#[cold]
fn init_enabled(state: &AtomicU8) -> bool {
    let env_on = std::env::var("VICTORY_BLOOD_HOOKS_FAST")
        .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && supported();
    state.store(1 + u8::from(on), Relaxed);
    on
}

/// Normalizes `(resource, desc)` in place, packs `out_rest` (without address words `10..12`),
/// writes the shape hash to `out_hash`, and returns the 64-bit address.
#[inline]
pub fn placed_norm_pack(
    unordered: bool,
    resource: &mut [u32; SHAPE_WORDS],
    desc: &mut [u32; DESC_WORDS],
    out_rest: &mut [u32; SHAPE_WORDS],
) -> (u64, u64) {
    let mut hash = 0u64;
    // SAFETY: fixed-size arrays match the exact slice lengths checked in Blood.
    let addr = unsafe {
        victory_blood_placed_norm_pack(
            u32::from(unordered),
            resource.as_mut_ptr(),
            SHAPE_WORDS,
            desc.as_mut_ptr(),
            DESC_WORDS,
            out_rest.as_mut_ptr(),
            SHAPE_WORDS,
            &mut hash,
            1,
        )
    };
    (addr, hash)
}

/// Parallel AVX2 hash over a placed-view shape `(unordered, res, rest)`.
#[inline]
pub fn shape_hash(unordered: bool, res: &[u32; SHAPE_WORDS], rest: &[u32; SHAPE_WORDS]) -> u64 {
    // SAFETY: fixed-size arrays match the exact lengths checked in Blood.
    unsafe { victory_blood_shape_hash(u32::from(unordered), res.as_ptr(), SHAPE_WORDS, rest.as_ptr(), SHAPE_WORDS) }
}

/// Branchless 112-byte AVX2 equality check over two placed-view shapes.
#[inline]
pub fn shape_eq(
    a_flag: bool,
    a_res: &[u32; SHAPE_WORDS],
    a_rest: &[u32; SHAPE_WORDS],
    b_flag: bool,
    b_res: &[u32; SHAPE_WORDS],
    b_rest: &[u32; SHAPE_WORDS],
) -> bool {
    // SAFETY: fixed-size arrays match the exact lengths checked in Blood.
    unsafe {
        victory_blood_shape_eq(
            u32::from(a_flag),
            a_res.as_ptr(),
            SHAPE_WORDS,
            a_rest.as_ptr(),
            SHAPE_WORDS,
            u32::from(b_flag),
            b_res.as_ptr(),
            SHAPE_WORDS,
            b_rest.as_ptr(),
            SHAPE_WORDS,
        ) != 0
    }
}

/// Parallel AVX2 hash for `descriptor::entry_cache`.
#[inline]
pub fn view_entry_hash(kind: u32, res: u64, counter: u64, desc: Option<&[u32; 10]>) -> u64 {
    match desc {
        // SAFETY: `d` is a live 10-word array.
        Some(d) => unsafe { victory_blood_view_entry_hash(kind, res, counter, 1, d.as_ptr(), 10) },
        // SAFETY: `has_desc == 0` never reads `desc`.
        None => unsafe { victory_blood_view_entry_hash(kind, res, counter, 0, [0u32; 10].as_ptr(), 0) },
    }
}

/// AVX2 search over up to 4 packed 64-byte (`8 x u64`) `kept::Shape + shader_ptr` entries.
#[inline]
pub fn kept_shape_find(entries: &[u64], count: usize, query: &[u64; KEPT_ENTRY_WORDS]) -> Option<usize> {
    // SAFETY: Blood validates `entries.len() >= min(count, 4) * 8`.
    let idx = unsafe {
        victory_blood_kept_shape_find(
            entries.as_ptr(),
            entries.len(),
            count as u64,
            query.as_ptr(),
            KEPT_ENTRY_WORDS,
        )
    };
    (idx != MISS).then_some(idx as usize)
}

/// Lossless 160-byte (5×AVX2 `u64x4`) `DynamicMeta` diff returning the dirty-group bitmask.
#[inline]
pub fn dynamic_meta_diff(before: &[u64; META_WORDS], after: &[u64; META_WORDS]) -> u32 {
    // SAFETY: fixed-size 20-`u64` arrays match the exact guard in Blood.
    unsafe { victory_blood_dynamic_meta_diff(before.as_ptr(), META_WORDS, after.as_ptr(), META_WORDS) }
}

/// Directly extracts `(slot, addr)` pairs from 64 `#[repr(C, u64)]` `Root` entries into `out_words`.
///
/// # Safety
/// `roots` must point to 128 readable `u64` words (`[tag, value] * 64`).
/// `out_words` must point to at least `out_cap_pairs * 2` writable `u64` words (disjoint from `roots`).
#[inline]
pub unsafe fn root_collect_pairs_raw(
    roots: *const u64,
    mask: u64,
    out_words: *mut u64,
    out_cap_pairs: usize,
    slot_first: bool,
) -> usize {
    // SAFETY: caller upholds pointer validity and disjointness; Blood bounds-checks `out_cap_pairs * 2`.
    unsafe {
        victory_blood_root_collect_pairs(
            roots,
            ROOT_WORDS,
            mask,
            out_words,
            out_cap_pairs * 2,
            u32::from(slot_first),
        ) as usize
    }
}

/// Packs inline 32-bit root constant slices into `(out_slots, out_vals)` entries (`slots 64..128`).
#[inline]
pub fn root_pack_constants(
    slot_ids: &[u32],
    slot_lens: &[u32],
    words: &[u32],
    out_slots: &mut [u32],
    out_vals: &mut [u64],
) -> usize {
    // SAFETY: all pointers come from live slices with their exact lengths; Blood validates bounds.
    unsafe {
        victory_blood_root_pack_constants(
            slot_ids.as_ptr(),
            slot_ids.len(),
            slot_lens.as_ptr(),
            slot_lens.len(),
            words.as_ptr(),
            words.len(),
            out_slots.as_mut_ptr(),
            out_slots.len(),
            out_vals.as_mut_ptr(),
            out_vals.len(),
        ) as usize
    }
}

/// AVX2 4-wide SoA overlap scan returning the first index where `q_start < ends[i] && starts[i] < q_end`.
#[inline]
pub fn indirect_span_overlap(starts: &[u64], ends: &[u64], q_start: u64, q_end: u64) -> Option<usize> {
    // SAFETY: live slices with exact lengths.
    let idx = unsafe {
        victory_blood_indirect_span_overlap(
            starts.as_ptr(),
            starts.len(),
            ends.as_ptr(),
            ends.len(),
            q_start,
            q_end,
        )
    };
    (idx != MISS).then_some(idx as usize)
}

/// Merges sorted half-open `[in_starts[i], in_ends[i])` spans into disjoint sorted output spans.
#[inline]
pub fn indirect_span_merge(
    in_starts: &[u64],
    in_ends: &[u64],
    out_starts: &mut [u64],
    out_ends: &mut [u64],
) -> usize {
    // SAFETY: live slices with exact lengths; output slices are exclusive.
    unsafe {
        victory_blood_indirect_span_merge(
            in_starts.as_ptr(),
            in_starts.len(),
            in_ends.as_ptr(),
            in_ends.len(),
            out_starts.as_mut_ptr(),
            out_starts.len(),
            out_ends.as_mut_ptr(),
            out_ends.len(),
        ) as usize
    }
}
