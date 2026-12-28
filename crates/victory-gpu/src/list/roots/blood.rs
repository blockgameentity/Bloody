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

/// AVX2 64-slot `Root::Address` discriminant scan via Blood.
#[inline]
pub(super) fn address_mask(roots: &[Root; SLOTS]) -> u64 {
    // SAFETY: `Root` is `#[repr(C, u64)]` (16 bytes: discriminant 0=None, 1=Address,
    // 2=Constants at +0, payload at +8); size/align/SLOTS asserted above.
    unsafe { victory_blood::root_args::addr_mask_raw(roots.as_ptr().cast::<u64>()) }
}

/// Zero-alloc masked extraction of active `(slot, address)` pairs via Blood.
#[inline]
pub(super) fn collect_roots_masked(
    roots: &[Root; SLOTS],
    mask: u64,
) -> smallvec::SmallVec<[(u32, u64); 16]> {
    let mut out = smallvec::SmallVec::new();
    if mask == 0 {
        return out;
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
