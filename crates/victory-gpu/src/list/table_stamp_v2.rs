//! Runtime switch `VICTORY_TABLE_STAMP_V2=1` (default **OFF**, no warm).
//!
//! Live data (`target/loop/r200-rt-all`):
//! - `table_stamp`: 24.46 ms/f summed (6,896 calls/f, 3.55 us/call), 5.41 ms/f on crit path.
//! - `table_store.recent_evicted = 18,341,173` matches `table_shared.miss_new = 18,435,839`:
//!   one-shot ring-buffer `(table, fill_gen)` rotation through the 32,768-entry `recent` array
//!   (only 6 / 4,196 samples in `guest-23/24/25.folded`, 0.14%).
//! - Actual CPU cost in `guest-23/24/25.folded` (`4,196` `table_stamp` samples):
//!   - `stamp_slot_with`: 2,636 samples (62.8%), fed by 11.45M `stamp_memo.retire_scoped` hits
//!     kicked out of `scan_batch_record_inner` whenever any unrelated import bumps `RETIRED_GEN`.
//!   - `maybe_request_promote`: 1,196 samples (28.5%), with 7.35M / 12.66M calls (58.1%) taking
//!     the global `QUEUE.lock()` only to find the span already queued/cooling because
//!     `STAMP_CACHE.misses` is 64 slots and `vram_tiles_front` wipes on every tile remap.
//!
//! When enabled (`VICTORY_TABLE_STAMP_V2=1`):
//! 1. `scan_batch_record_fast_skip_v2_raw` handles scoped-retire renewals (`RENEW_GENS`) inline
//!    inside the batch scanner instead of kicking 11.45M live buffer records to `stamp_slot_with`.
//! 2. `vram_tiles_front` keeps cooldown entries across unrelated tile-map remaps (invalidated
//!    only by `answers_shortened`, identical to `VICTORY_PROMOTE_FRONT_KEEP=1`).
//! 3. `StampCache` keeps a lazy 1,024-slot `misses_v2` table keyed by `(page, front_epoch, frame)`
//!    so `maybe_request_promote` stays a ~3 ns TLS hit across remaps and >64 pages/frame.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_TABLE_STAMP_V2` on this thread.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !matches!(std::env::var("VICTORY_TABLE_STAMP_V2").ok().as_deref().map(str::trim), Some("0" | "false" | "off"));
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_TABLE_STAMP_V2` is enabled (default ON; `=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cfg(test)]
#[path = "table_stamp_v2_tests.rs"]
mod tests;

#[path = "table_stamp_v5.rs"]
pub(crate) mod v5;
