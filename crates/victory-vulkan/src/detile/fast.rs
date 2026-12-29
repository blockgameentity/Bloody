//! Default-off `VICTORY_PUBLISH_DETILE_FAST=1` switch, batch caps, and counters
//! shared by the detile batcher/combiner and `victory-gpu`'s `heap-publish` path.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::DetileDispatch;

/// Max textures queued in one thread-local detile batch before flushing early.
pub(super) const FAST_MAX_BATCH_JOBS: usize = 8;
/// Max estimated detile payload bytes queued in one thread-local batch (8 MiB).
pub(super) const FAST_MAX_BATCH_BYTES: u64 = 8 * 1024 * 1024;
/// Max wall-clock age a queued texture waits in a local batch before flushing (4 ms).
pub(super) const FAST_MAX_BATCH_AGE_US: u64 = 4_000;
/// Max command buffers / queued items submitted in a single `vkQueueSubmit2`.
pub(super) const FAST_MAX_COMBINE_ITEMS: usize = 8;

/// Offset of `PushParams::elem_bytes` inside the 72-byte detile push payload.
const PUSH_ELEM_BYTES_OFF: usize = 20;

static SWITCH: AtomicU8 = AtomicU8::new(0);
static DETILE_FLUSHES_CAPPED: AtomicU64 = AtomicU64::new(0);
static DETILE_PREP_UNLOCKED_US: AtomicU64 = AtomicU64::new(0);

/// Snapshot of `victory-vulkan`'s `publish_detile_fast.*` counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PublishDetileFastStats {
    pub detile_flushes_capped: u64,
    pub detile_prep_unlocked_us: u64,
}

/// Parses a boolean runtime switch (`1|on|true`, trimmed ASCII case-insensitive).
/// Anything else (including unset/empty/`0`) returns `false` (default OFF).
#[inline]
pub fn parse_switch(val: Option<&str>) -> bool {
    val.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = parse_switch(std::env::var("VICTORY_PUBLISH_DETILE_FAST").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_PUBLISH_DETILE_FAST` is enabled (cached `AtomicU8`, default OFF).
#[inline]
pub fn enabled() -> bool {
    match SWITCH.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&SWITCH),
    }
}

/// Returns the current `detile_flushes_capped` and `detile_prep_unlocked_us` counters.
#[inline]
pub fn stats() -> PublishDetileFastStats {
    PublishDetileFastStats {
        detile_flushes_capped: DETILE_FLUSHES_CAPPED.load(Relaxed),
        detile_prep_unlocked_us: DETILE_PREP_UNLOCKED_US.load(Relaxed),
    }
}

#[inline]
pub(super) fn record_flush_capped() {
    DETILE_FLUSHES_CAPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn record_prep_unlocked_us(us: u64) {
    DETILE_PREP_UNLOCKED_US.fetch_add(us, Relaxed);
}

/// Estimates the detile output byte size of a texture's dispatches without locking.
#[inline]
pub(super) fn estimate_dispatch_bytes(dispatches: &[DetileDispatch]) -> u64 {
    dispatches
        .iter()
        .map(|d| {
            let elem = u32::from_ne_bytes([
                d.push_bytes[PUSH_ELEM_BYTES_OFF],
                d.push_bytes[PUSH_ELEM_BYTES_OFF + 1],
                d.push_bytes[PUSH_ELEM_BYTES_OFF + 2],
                d.push_bytes[PUSH_ELEM_BYTES_OFF + 3],
            ])
            .max(1) as u64;
            u64::from(d.width_blocks)
                .saturating_mul(u64::from(d.height_blocks))
                .saturating_mul(elem)
        })
        .fold(0u64, u64::saturating_add)
}

/// Returns `true` when fast mode should flush the currently queued local batch
/// before appending a new texture of `new_bytes`.
#[inline]
pub(super) fn should_flush_early(
    queued_jobs: usize,
    pending_bytes: u64,
    new_bytes: u64,
    oldest_at: Option<Instant>,
    now: Instant,
) -> bool {
    if queued_jobs == 0 {
        return false;
    }
    if queued_jobs >= FAST_MAX_BATCH_JOBS {
        return true;
    }
    if pending_bytes.saturating_add(new_bytes) > FAST_MAX_BATCH_BYTES {
        return true;
    }
    oldest_at.is_some_and(|t| {
        now.saturating_duration_since(t).as_micros() >= u128::from(FAST_MAX_BATCH_AGE_US)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn fake_dispatch(w: u32, h: u32, elem: u32) -> DetileDispatch {
        let mut push_bytes = [0u8; super::super::PUSH_BYTES];
        push_bytes[PUSH_ELEM_BYTES_OFF..PUSH_ELEM_BYTES_OFF + 4]
            .copy_from_slice(&elem.to_ne_bytes());
        DetileDispatch {
            mip: 0,
            layer: 0,
            width_blocks: w,
            height_blocks: h,
            push_bytes,
        }
    }

    #[test]
    fn parse_switch_is_default_off_and_case_insensitive() {
        assert!(!parse_switch(None));
        assert!(!parse_switch(Some("")));
        assert!(!parse_switch(Some("0")));
        assert!(!parse_switch(Some("off")));
        assert!(!parse_switch(Some("false")));
        assert!(!parse_switch(Some("yes")));
        assert!(parse_switch(Some("1")));
        assert!(parse_switch(Some(" 1 ")));
        assert!(parse_switch(Some("on")));
        assert!(parse_switch(Some("ON")));
        assert!(parse_switch(Some(" On ")));
        assert!(parse_switch(Some("true")));
        assert!(parse_switch(Some("TrUe")));
        assert!(parse_switch(Some("  TRUE\n")));
    }

    #[test]
    fn estimate_dispatch_bytes_uses_elem_size_and_saturates() {
        let d = [
            fake_dispatch(256, 256, 16), // 1 MiB
            fake_dispatch(128, 128, 16), // 256 KiB
        ];
        assert_eq!(estimate_dispatch_bytes(&d), 1_048_576 + 262_144);
        assert_eq!(estimate_dispatch_bytes(&[fake_dispatch(16, 16, 0)]), 256);
    }

    #[test]
    fn should_flush_early_enforces_job_byte_and_age_caps() {
        let t0 = Instant::now();
        assert!(!should_flush_early(0, 0, FAST_MAX_BATCH_BYTES * 2, None, t0));
        assert!(!should_flush_early(1, 1024, 1024, Some(t0), t0));
        assert!(should_flush_early(FAST_MAX_BATCH_JOBS, 0, 16, Some(t0), t0));
        assert!(should_flush_early(1, FAST_MAX_BATCH_BYTES, 1, Some(t0), t0));
        assert!(should_flush_early(
            1,
            1024,
            1024,
            Some(t0),
            t0 + Duration::from_micros(FAST_MAX_BATCH_AGE_US)
        ));
    }
}
