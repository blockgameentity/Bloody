//! Glue for `blood/kernels/root_args.blood` (`VICTORY_BLOOD_ROOT_ARGS`, default ON when
//! AVX2 + BMI1 + BMI2 are present; `=0` disables and restores the Rust loops).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::store::{Root, SLOTS};

const _: () = {
    assert!(std::mem::size_of::<Root>() == 16);
    assert!(std::mem::align_of::<Root>() == 8);
    assert!(SLOTS == victory_blood::root_args::ROOT_SLOTS);
};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides `VICTORY_BLOOD_ROOT_ARGS` on this thread.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(on: Option<bool>) {
    TEST_ON.with(|c| c.set(on));
}

#[cold]
fn init() -> bool {
    let env_on = std::env::var_os("VICTORY_BLOOD_ROOT_ARGS").is_none_or(|v| v != "0");
    let on = env_on && victory_blood::root_args::supported();
    STATE.store(1 + u8::from(on), Relaxed);
    on
}

static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the Blood `root_args` kernels are enabled (default ON when supported;
/// `VICTORY_BLOOD_ROOT_ARGS=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on && victory_blood::root_args::supported();
    }
    match STATE.load(Relaxed) {
        0 => init(),
        s => s == 2,
    }
}

/// Whether the Blood `root_args_v2` AVX2+P13-16 kernels & lock-free root paths are enabled
/// (default ON when supported; `VICTORY_BLOOD_ROOT_ARGS_V2=0|off|false` disables).
#[inline]
pub(crate) fn v2_enabled() -> bool {
    victory_blood::root_args_v2::enabled()
}

/// Exact 64-slot `[Root; 64]` dirty-diff returning the bitmask of changed slots (`0` = identical).
#[allow(dead_code)]
#[inline]
pub(super) fn diff_mask_64(prev: &[Root; SLOTS], cur: &[Root; SLOTS]) -> u64 {
    if v2_enabled() {
        // SAFETY: `Root` is `#[repr(C, u64)]` (16 B, 1024 B total); size/align/SLOTS asserted above.
        return unsafe {
            victory_blood::root_args_v2::diff_mask_64_raw(
                prev.as_ptr().cast::<u64>(),
                cur.as_ptr().cast::<u64>(),
            )
        };
    }
    let mut m = 0u64;
    for slot in 0..SLOTS {
        if prev[slot] != cur[slot] {
            m |= 1u64 << slot;
        }
    }
    m
}

/// Fast AVX2 64-slot root-arg hash over `[Root; 64]` (1024 B).
#[allow(dead_code)]
#[inline]
pub(super) fn hash_64(roots: &[Root; SLOTS]) -> u64 {
    // SAFETY: `Root` is `#[repr(C, u64)]` (16 B * 64 = 1024 B).
    let bytes: &[u8; victory_blood::root_args_v2::RA2_ROOT_BYTES] =
        unsafe { &*roots.as_ptr().cast() };
    victory_blood::root_args_v2::hash_64(bytes)
}

/// AVX2 64-slot `Root::Address` discriminant scan via Blood.
#[inline]
pub(super) fn address_mask(roots: &[Root; SLOTS]) -> u64 {
    // SAFETY: `Root` is `#[repr(C, u64)]` (16 bytes: discriminant 0=None, 1=Address,
    // 2=Constants at +0, payload at +8); size/align/SLOTS asserted above.
    unsafe { victory_blood::root_args::addr_mask_raw(roots.as_ptr().cast::<u64>()) }
}

/// Zero-alloc masked extraction of active `(slot, address)` pairs via Blood.
/// When `VICTORY_BLOOD_HOOKS_FAST` is enabled, writes directly into `SmallVec`'s backing
/// buffer with zero intermediate stack arrays and zero copy loop.
#[inline]
pub(super) fn collect_roots_masked(
    roots: &[Root; SLOTS],
    mask: u64,
) -> smallvec::SmallVec<[(u32, u64); 16]> {
    let mut out: smallvec::SmallVec<[(u32, u64); 16]> = smallvec::SmallVec::new();
    if mask == 0 {
        return out;
    }
    if victory_blood::hooks_fast::enabled()
        && std::mem::size_of::<(u32, u64)>() == 16
        && std::mem::align_of::<(u32, u64)>() == 8
    {
        let need = mask.count_ones() as usize;
        out.reserve(need);
        let slot_off = std::mem::offset_of!((u32, u64), 0);
        let addr_off = std::mem::offset_of!((u32, u64), 1);
        let slot_first = slot_off == 0 && addr_off == 8;
        if slot_first || (addr_off == 0 && slot_off == 8) {
            // SAFETY: layout of `(u32, u64)` is checked above (16 B, align 8, field offsets
            // `(0, 8)` or `(8, 0)`). Writing both 8-byte words initializes the full 16 B slot
            // including padding, and `out.reserve(need)` guarantees capacity for all set bits.
            let n = unsafe {
                victory_blood::hooks_fast::root_collect_pairs_raw(
                    roots.as_ptr().cast::<u64>(),
                    mask,
                    out.as_mut_ptr().cast::<u64>(),
                    need,
                    slot_first,
                )
            };
            debug_assert!(n <= need);
            // SAFETY: Blood initialized `0..n` pairs in place.
            unsafe { out.set_len(n) };
            return out;
        }
    }
    let mut slots = [0u32; SLOTS];
    let mut addrs = [0u64; SLOTS];
    // SAFETY: `Root` layout matches `victory_blood::root_args`; buffers are disjoint & 64 long.
    let n = unsafe {
        victory_blood::root_args::collect_masked_raw(
            roots.as_ptr().cast::<u64>(),
            mask,
            slots.as_mut_ptr(),
            addrs.as_mut_ptr(),
        )
    };
    out.reserve(n);
    for i in 0..n {
        out.push((slots[i], addrs[i]));
    }
    out
}

#[cfg(test)]
#[path = "blood_tests.rs"]
mod tests;
