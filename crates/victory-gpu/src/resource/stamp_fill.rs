//! `VICTORY_STAMP_FILL`: a stamped view whose tail is readable title memory covers its full length.
//!
//! b42 (pool off): `stamp_room.clamped_short` 4,941, `clamped_short_tail_readable` 4,941 (every cut
//! tail IS readable title memory); of 714 distinct logged cuts 491 end at a Gap (the next title
//! pages have no import yet), 92 at another buffer, 131 at a window of the same buffer; every
//! one of them was a view under 4 MiB (`MIN_SPAN_IMPORT`) that `import_span` handed to
//! `import_at`, which enters the one title run `phys::place` names and nothing after it. A load
//! past the cut reads 0 (`VICTORY_LOAD_BOUNDS`), a store is dropped: skin palettes, vertex
//! views and instance data lose 50-85 % of their bytes.
//!
//! Two steps, cheapest first, never a copy:
//! 1. **grow**: place the runs that follow (`phys::vram_grow::grow`) while their device address
//!    continues the window's: the chunk the first run lies in already holds them (a Gap that was
//!    only "not entered yet"). No new `VkDeviceMemory`.
//! 2. **span**: where the backing pages are scattered (the device addresses jump: the other two
//!    classes), the view's *host* range is contiguous, so one `VK_EXT_external_memory_host`
//!    import of `[address, address + len)` (the multi-VMA path of `import_span`) makes it one
//!    device range. The pages are the title's own, the same ones the chunk imports pin: a second
//!    GPU mapping of them, not a second copy of a byte (host RAM is unchanged; the cost is device
//!    VA and pinning bookkeeping, so the bytes are capped, `VICTORY_STAMP_FILL_MAX_MIB`, 2048).
//!
//! Not for pool views served from VRAM (their pages are protected: `vram_grow`/`span_pool`).
//! A view that still falls short is not retried for 2 s. `VICTORY_STAMP_FILL=0` = old.
//! Counters `stamp_fill.*`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

static WANTED: AtomicU64 = AtomicU64::new(0);
static GROWN: AtomicU64 = AtomicU64::new(0);
static GROWN_PIECES: AtomicU64 = AtomicU64::new(0);
static SPANS: AtomicU64 = AtomicU64::new(0);
static SPAN_WHOLE: AtomicU64 = AtomicU64::new(0);
static STILL_CUT: AtomicU64 = AtomicU64::new(0);
static SKIP_MEMO: AtomicU64 = AtomicU64::new(0);
static SKIP_TAIL: AtomicU64 = AtomicU64::new(0);
static SKIP_POOL: AtomicU64 = AtomicU64::new(0);
static SKIP_CAP: AtomicU64 = AtomicU64::new(0);
static SPAN_BYTES: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("wanted", &WANTED),
        ("grown_whole", &GROWN),
        ("grown_pieces", &GROWN_PIECES),
        ("span_tried", &SPANS),
        ("span_whole", &SPAN_WHOLE),
        ("span_bytes", &SPAN_BYTES),
        ("still_cut", &STILL_CUT),
        ("skipped_memo", &SKIP_MEMO),
        ("skipped_tail_unreadable", &SKIP_TAIL),
        ("skipped_pool", &SKIP_POOL),
        ("skipped_cap", &SKIP_CAP),
    ] {
        out.push((format!("stamp_fill.{n}"), v.load(Relaxed)));
    }
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_STAMP_FILL").is_some_and(|v| v == "0"))
}

fn cap_bytes() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_STAMP_FILL_MAX_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048u64) << 20)
}

/// What to do with a view of `size` bytes at a device `room`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Need {
    /// Fits, or nothing to fill from.
    No,
    /// Cut short and the tail is readable title memory.
    Fill,
    /// Cut short, tail not readable: a real end of the allocation.
    TailUnreadable,
}

/// Pure: `room` bytes of device range from the view's address (`None`: no import yet), `readable`
/// the end of the readable title memory from the address.
pub(super) fn need(address: u64, size: u64, room: Option<u64>, readable: Option<u64>) -> Need {
    if size == 0 || room.is_some_and(|r| r >= size) {
        return Need::No;
    }
    if readable.is_some_and(|e| e >= address.saturating_add(size)) { Need::Fill } else { Need::TailUnreadable }
}

/// The answer of [`wants`].
pub(super) enum Fill {
    /// Nothing to do: the caller's path goes on as before.
    No,
    /// Step 1 made it one device range, in this buffer.
    Done(u64),
    /// Step 2: the caller makes the host span import over the view.
    Span(u64, u64),
}

static FAILED: parking_lot::Mutex<Option<HashMap<(u64, u64), Instant>>> = parking_lot::Mutex::new(None);

fn recently_failed(key: (u64, u64)) -> bool {
    FAILED.lock().as_ref().and_then(|m| m.get(&key)).is_some_and(|t| t.elapsed() < Duration::from_secs(2))
}

fn note_failed(key: (u64, u64)) {
    let mut f = FAILED.lock();
    let m = f.get_or_insert_with(Default::default);
    if m.len() > 1 << 14 {
        m.clear();
    }
    m.insert(key, Instant::now());
}

/// [`crate::resource::import_span`]'s hook for a view under `MIN_SPAN_IMPORT`.
pub(super) fn wants(address: u64, size: u64) -> Fill {
    if !enabled() || size == 0 {
        return Fill::No;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    if crate::devmem::pool::contains(address) && crate::phys::vram::config().is_ok()
        && (!crate::phys::vram_tiles::whole_views() || crate::phys::vram_tiles::owns(address, size))
    {
        // Served from VRAM: `vram_grow` / `span_pool` own it.
        if super::device_room(address).is_none_or(|r| r < size) {
            SKIP_POOL.fetch_add(1, Relaxed);
        }
        return Fill::No;
    }
    let mut room = super::device_room(address);
    if room.is_none() {
        let _ = super::import_at(address);
        room = super::device_room(address);
    }
    let readable = super::readable_end(address);
    match need(address, size, room, readable) {
        Need::No => return Fill::No,
        Need::TailUnreadable => {
            SKIP_TAIL.fetch_add(1, Relaxed);
            return Fill::No;
        }
        Need::Fill => {}
    }
    let Some(room) = room else { return Fill::No };
    let key = (address, size);
    if recently_failed(key) {
        SKIP_MEMO.fetch_add(1, Relaxed);
        return Fill::No;
    }
    WANTED.fetch_add(1, Relaxed);
    // Step 1: the runs that follow, while the chunk holds them device-contiguously.
    let held_end = address + room;
    if let Some(first) = crate::phys::place(address) {
        let end = address.saturating_add(size);
        let (n, reached) = crate::phys::vram_grow::grow(&first, end, crate::phys::place, |p| {
            if p.va_hi > held_end {
                crate::resource::hold_chunk(p);
            }
        });
        GROWN_PIECES.fetch_add(u64::from(n), Relaxed);
        if reached && super::device_room(address).is_some_and(|r| r >= size) {
            GROWN.fetch_add(1, Relaxed);
            return Fill::Done(first.buffer);
        }
    }
    // Step 2: one host import of the view rounded out to a grid cell (`stamp_fill_window`).
    let end = (address + size + 4095) & !4095;
    let prev = (address & !4095).saturating_sub(1);
    let next_limit = end.saturating_add(512 << 20);
    let (existing, next, live) = super::with_imports(|imports| {
        let range = |a: u64| imports.get_key_value(&a).map(|(r, _)| (r.start, r.end));
        let existing = range(address)
            .or_else(|| range(prev))
            .filter(|&(_, e)| e >= address & !4095);
        let next = imports
            .overlapping(&(end..next_limit.max(end + 1)))
            .map(|(r, _)| r.start.max(end))
            .min()
            .unwrap_or(u64::MAX);
        let live = super::stamp_fill_window::live_bytes(|b, e| range(b) == Some((b, e)));
        (existing, next, live)
    });
    let (grid, tune) = super::stamp_fill_window::adapted(address, existing.map(|(b, _)| b), next);
    let (lo, hi) = super::stamp_fill_window::window_with(
        address,
        size,
        grid,
        existing,
        |a| if a == address { readable } else { super::readable_end(a) },
        tune,
    );
    if live.saturating_add(hi - lo) > cap_bytes() {
        SKIP_CAP.fetch_add(1, Relaxed);
        return Fill::No;
    }
    SPANS.fetch_add(1, Relaxed);
    SPAN_BYTES.fetch_add(hi - lo, Relaxed);
    Fill::Span(lo, hi)
}

/// After the span import: whether the view is one device range now.
pub(super) fn after(address: u64, size: u64) {
    if let Some((b, e)) = super::import_range(address) {
        super::stamp_fill_window::note(b, e);
    }
    if super::device_room(address).is_some_and(|r| r >= size) {
        SPAN_WHOLE.fetch_add(1, Relaxed);
    } else {
        STILL_CUT.fetch_add(1, Relaxed);
        note_failed((address, size));
    }
}

#[cfg(test)]
#[path = "stamp_fill_tests.rs"]
mod tests;
