//! `VICTORY_HOOKS_SLIM_V2=1` (`=1|on|true`, default OFF, runtime, no warm):
//! low-overhead, lock-free / zero-`RefCell` fast paths for owned recording hook files
//! (`ei_notes`, `ei_phase`, `compute_bind`), cleanly composable with `VICTORY_EI_DISPATCH_V2=1`.
//!
//! 1. **`ei_notes` inline single-page TLS cache (`ei_notes_slim`)**:
//!    - Replaces the `RefCell<Option<Box<[(u64, u64, u64); 1024]>>>` probe on the hot path with a
//!      zero-`RefCell`, zero-indirection 32-slot direct-mapped `Cell<u64>` cache plus split
//!      `last_addr`/`last_ctr` slots keyed by the current even `owns_generation()`.
//!    - Reads `args::page_keyed()` once per `note()` call instead of twice when `counter.is_some()`.
//!    - Deduplicates same-page counters (`page_keyed && ak == ck`) and identical `(addr, 4)`
//!      counters into a single cache probe / `memoised_gen_key` call.
//! 2. **`ei_phase` zero-cost default-off under slim mode**:
//!    - When `VICTORY_EI_PHASES` is unset and `VICTORY_HOOKS_SLIM_V2=1`, `ei_phase` skips
//!      `LOCAL.with` / `LOCAL.try_with` and `Instant::now()` on every `begin()`, `mark()`, and
//!      `Drop` (including unrelated `flush_roots` marks from direct `Dispatch` and `Draw`).
//!    - Explicit `VICTORY_EI_PHASES=all|1|on|true|sampled` continues to take effect as asked.
//! 3. **`compute_bind` zero-copy `Arc` fast paths**:
//!    - Forces the zero-copy `Arc` fast paths (`target::note_compute_bound_arc`,
//!      `dispatch_hint::set_bound_fast`, `skin_alloc::set_pipeline_fast`) without requiring
//!      `VICTORY_BIND_DESC_FAST=1` separately.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

/// Parses a `VICTORY_HOOKS_SLIM_V2` env value (default OFF; accepts `1|on|true`).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init() -> bool {
    let on = parse_flag(std::env::var("VICTORY_HOOKS_SLIM_V2").ok().as_deref());
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_HOOKS_SLIM_V2=1` is enabled (default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Test/bench override: `Some(true)` = ON, `Some(false)` = OFF, `None` = env.
#[cfg(test)]
pub(crate) fn force_for_test(on: Option<bool>) {
    TEST_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Relaxed,
    );
}

#[cfg(test)]
#[path = "hooks_slim_v2_tests.rs"]
mod tests;
