//! `VICTORY_DISPATCH_LEAN=1` (`=1|on|true`, default OFF, runtime, no warm): trims remaining
//! host CPU overhead on the `ExecuteIndirect` and direct `Dispatch` critical paths measured in
//! live RTX 4090 runs (`s60-emit-slim-v2` / `s60-blood-v5-warm`):
//!
//! 1. **Table trace memo (`stamp_trace`, `trace_once`, `trace_tables`)**: enables `trace_once`
//!    and `trace_tables` (unless explicitly forced `=0`) so unchanged bound tables are scanned
//!    once per recording instead of on every flush (`t.ei.flush_bind`: 16.2 s / 36.7% of EI).
//!    Short-circuits `stamp_trace::after_flush_with` immediately when `filter.watched && !filter.trace`
//!    and `counters::watching().is_empty()`.
//! 2. **Lean `dispatch_hint` / `dispatch_access` (`VICTORY_INDIRECT_CLAMP=0` path)**: when only
//!    `barrier_ranges` is active (`HINT_RANGES` without `HINT_ENABLED`), skips `bound_on()` and
//!    `Arc<str>` cloning, short-circuits unresolvable programs without `Instant::now()` / `NS`
//!    contention, uses stack `SmallVec` buffers in `dispatch_access::resolve` (via
//!    `parameters_into` instead of allocating a `Vec`), and reuses `Access::default()` when empty.
//! 3. **Empty-write fast exit in `taint::notes::tell`**: skips `rare::note`, `out_witness::note`,
//!    and `written::note_told_batch` when all four write lists are empty.
//! 4. **Single `LAST_LIST` borrow in `roots::write_and_record_same_last`** across `write_slice`
//!    and metadata/carry update.
//! 5. **Fewer `vram_tiles::owns` probes in `resource::span_memo::get_or`**: checks
//!    `window_buffer` before `owns` on the miss path and remembers when the hit check already
//!    found the range owned by a tile.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

#[cold]
fn init() -> bool {
    let on = parse_flag(std::env::var("VICTORY_DISPATCH_LEAN").ok().as_deref());
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_DISPATCH_LEAN` is enabled (default ON since `r200-w1-rt-clean`; `=0|off|false` disables).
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

#[path = "hooks_slim_v2.rs"]
pub(crate) mod hooks_slim_v2;

#[path = "dispatch_fast_v3.rs"]
pub(crate) mod fast_v3;

#[cfg(test)]
#[path = "dispatch_lean_tests.rs"]
mod tests;
