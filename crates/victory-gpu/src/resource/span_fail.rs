//! A multi-VMA span import the driver refused is not asked again at once.
//!
//! `import_span` coalesces adjacent title mappings into one `VK_EXT_external_memory_host` import.
//! When the NVIDIA driver cannot pin a range it logs `Cannot map memory with base addr .. and
//! size of .. pages` three to six times and answers `ERROR_OUT_OF_DEVICE_MEMORY`; a few times a
//! run it also logs `NVRM: dmaAllocMapping_GM107: can't update VA space for mapping @vaddr=..`
//! (`_gvaspaceMappingInsert` `NV_ERR_INVALID_ARGUMENT`), the VA it had reserved for the import
//! it then abandoned. Measured on the b19/b20/b21 loads: the same five spans (`0xf0e5b70000`
//! 0xb49000, `0xf0d7770000` 0x320000, ...) failed from their *first* attempt and were retried
//! on every stamp (8,697 refused driver calls in three minutes of `b21`, every NVRM burst in
//! that window), while the warning is said only 8 times. The single-run fallback that follows
//! each failure works, so the retry buys nothing.
//!
//! A refused span is remembered; a later request whose span overlaps it goes straight to the
//! fallback until a back-off has passed (1 s, doubling to 32 s per range: the title remaps, a
//! protected pool view comes back, so a refusal is not for ever). `VICTORY_SPAN_RETRY=1` = old
//! (asked every time). Counters: `span_fail.{refused,skipped,retried}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

/// First back-off and its ceiling, in milliseconds.
const FIRST_MS: u64 = 1_000;
const MAX_MS: u64 = 32_000;
/// Refused ranges kept (oldest dropped past this).
const KEEP: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Refused {
    start: u64,
    end: u64,
    /// Not before this time (ms on the caller's clock) is the range asked again.
    until: u64,
    /// Refusals so far (the back-off doubles with it).
    count: u32,
}

#[derive(Default)]
pub(crate) struct SpanFails {
    list: Vec<Refused>,
}

impl SpanFails {
    pub(crate) const fn new() -> Self {
        Self { list: Vec::new() }
    }

    /// The driver refused `start..end` at `now`.
    pub(crate) fn note(&mut self, start: u64, end: u64, now: u64) {
        if let Some(r) = self.list.iter_mut().find(|r| r.start == start && r.end == end) {
            r.count = r.count.saturating_add(1);
            r.until = now + backoff(r.count);
            return;
        }
        if self.list.len() >= KEEP {
            self.list.remove(0);
        }
        self.list.push(Refused { start, end, until: now + backoff(1), count: 1 });
    }

    /// Whether `start..end` overlaps a refused range still inside its back-off at `now`.
    pub(crate) fn blocked(&self, start: u64, end: u64, now: u64) -> bool {
        self.list.iter().any(|r| r.start < end && start < r.end && now < r.until)
    }

    /// `start..end` is imported after all: forget the refusals it covers.
    pub(crate) fn made(&mut self, start: u64, end: u64) {
        self.list.retain(|r| !(start <= r.start && r.end <= end));
    }
}

fn backoff(count: u32) -> u64 {
    (FIRST_MS << count.saturating_sub(1).min(5)).min(MAX_MS)
}

static FAILS: Mutex<SpanFails> = Mutex::new(SpanFails::new());
static REFUSED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static RETRIED: AtomicU64 = AtomicU64::new(0);

fn retry_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPAN_RETRY").is_some_and(|v| v == "1"))
}

fn now_ms() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| {
            out.push(("span_fail.refused".into(), REFUSED.load(Relaxed)));
            out.push(("span_fail.skipped".into(), SKIPPED.load(Relaxed)));
            out.push(("span_fail.retried".into(), RETRIED.load(Relaxed)));
        });
    });
}

/// Whether the span `start..end` should not be offered to the driver now.
pub(crate) fn skip(start: u64, end: u64) -> bool {
    if retry_always() || REFUSED.load(Relaxed) == 0 {
        return false;
    }
    let now = now_ms();
    let book = FAILS.lock();
    if book.blocked(start, end, now) {
        SKIPPED.fetch_add(1, Relaxed);
        return true;
    }
    if book.list.iter().any(|r| r.start < end && start < r.end) {
        RETRIED.fetch_add(1, Relaxed);
    }
    false
}

/// The driver refused `start..end`.
pub(crate) fn refused(start: u64, end: u64) {
    register();
    if REFUSED.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            "a multi-VMA span import was refused by the driver: spans that overlap it are not asked again for a while (VICTORY_SPAN_RETRY=1 asks every time)"
        );
    }
    FAILS.lock().note(start, end, now_ms());
}

/// `start..end` was imported.
pub(crate) fn made(start: u64, end: u64) {
    if REFUSED.load(Relaxed) != 0 {
        FAILS.lock().made(start, end);
    }
}

#[cfg(test)]
#[path = "span_fail_tests.rs"]
mod tests;
