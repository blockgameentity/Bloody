//! Glue for Blood `table_shared_ops` kernels (`VICTORY_BLOOD_TABLE_SHARED=0` disables).
//! Reuses `table_shared_blood::enabled()` so one escape hatch toggles Blood across `table_shared`.

use std::sync::atomic::Ordering;

use victory_blood::stamp_memo::RecordedTex;
use victory_blood::table_shared_ops::{DedupScratch, TsoTex, validate_bucket_raw};

use super::table_shared::{KEY_EPOCH, Tex, UsedBuf, key_epochs_ptr};

const _: () = {
    assert!(std::mem::size_of::<Tex>() == std::mem::size_of::<TsoTex>());
    assert!(std::mem::align_of::<Tex>() == std::mem::align_of::<TsoTex>());
    assert!(std::mem::offset_of!(Tex, key) == std::mem::offset_of!(TsoTex, key));
    assert!(std::mem::offset_of!(Tex, epoch) == std::mem::offset_of!(TsoTex, epoch));
    assert!(std::mem::offset_of!(Tex, volatile) == std::mem::offset_of!(TsoTex, volatile));
    assert!(std::mem::offset_of!(Tex, bucket) == std::mem::offset_of!(TsoTex, bucket));
};

#[inline]
pub(super) fn enabled() -> bool {
    super::table_shared_blood::enabled()
}

/// Validates every texture epoch in `tex` (Blood 4-way parallel acquire loads when enabled).
#[inline]
pub(super) fn epochs_valid(tex: &[Tex]) -> bool {
    if tex.is_empty() {
        return true;
    }
    if enabled() {
        // SAFETY: `Tex` and `TsoTex` have identical `#[repr(C)]` layout (asserted above);
        // `key_epochs_ptr()` points to the static `[AtomicU32; 65536]` array.
        return unsafe { validate_bucket_raw(tex.as_ptr().cast::<TsoTex>(), tex.len(), key_epochs_ptr()) };
    }
    !tex.iter()
        .any(|t| KEY_EPOCH[usize::from(t.bucket)].load(Ordering::Acquire) != t.epoch)
}

/// Attempts to deduplicate `items` into `u` via Blood `dedup_into_raw`.
/// Returns `true` if handled, `false` to fall back to Rust `TexBloom`.
#[inline]
pub(super) fn try_note_batch(u: &mut UsedBuf, items: &[RecordedTex], scratch: &mut DedupScratch) -> bool {
    if !enabled() {
        return false;
    }
    let cur_len = u.items.len();
    let Some(need) = cur_len.checked_add(items.len()) else {
        return false;
    };
    if need > 96 {
        return false;
    }
    if u.keys.len() != cur_len {
        u.keys.clear();
        u.keys.extend(u.items.iter().map(|t| t.key as u64));
    }
    if u.items.capacity() < need {
        u.items.reserve(need - cur_len);
    }
    if u.keys.capacity() < need {
        u.keys.reserve(need - cur_len);
    }
    let cap = u.items.capacity().min(u.keys.capacity());
    // SAFETY: `cap >= need`, `u.keys[..cur_len]` is initialized, and Blood writes
    // every live field of `TsoTex` (`key`, `epoch`, `volatile`, `bucket`) for `cur_len..new_len`.
    let Some(new_len) = (unsafe {
        scratch.dedup_into_raw(
            u.keys.as_mut_ptr(),
            u.items.as_mut_ptr().cast::<TsoTex>(),
            cap,
            cur_len,
            items,
        )
    }) else {
        return false;
    };
    // SAFETY: `new_len <= cap` and `cur_len..new_len` were initialized by Blood.
    unsafe {
        u.keys.set_len(new_len);
        u.items.set_len(new_len);
    }
    // `u.bloom` is no longer in sync with the appended entries.
    u.bloom_active = false;
    true
}
