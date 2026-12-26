//! `VICTORY_TITLE_ADDR=1` (off): a buffer view whose answer is a plain host import is stamped with its title
//! address (tagged), and the shader takes the device address from a table (`victory_vulkan::title_pages`)
//! this module keeps in step with [`IMPORTS`](super::IMPORTS).
//!
//! The rule that keeps it sound (`docs/status/table-stamp-structural-2026-12-22.md`):
//! - an entry is written only while the import table, held for reading, maps the whole granule there;
//! - a change of the import table queues a [`Refresh`] on the retire list of `crate::remap`, so it runs when
//!   the GPU work from before the change has drained: that work may still read the old entry, and the retire
//!   list keeps the old memory listed in the pointer guard just as long;
//! - whatever a reader finds, the guard checks the translated address like any other.

use std::ops::Range;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use parking_lot::Mutex;
use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_ENTRY_SHIFT, TITLE_SPAN_BITS, TITLE_WINDOW_BASE};
use victory_vulkan::title_pages::{GRANULE, TitleTable};

use super::IMPORTS;

#[path = "title_census.rs"]
pub(crate) mod census;

/// Device-local windows published into the import table (`devmem_publish`): never tagged, their memory has
/// owners of its own.
static WINDOWS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Bumped whenever [`WINDOWS`] changes so `stamp_cbv::Run` can validate window-freedom lock-free.
static WINDOWS_GEN: AtomicU64 = AtomicU64::new(0);

static TAGGED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static FAST_SKIP: crate::sharded::Sharded = crate::sharded::Sharded::new();
static RUN_TAGGED: crate::sharded::Sharded = crate::sharded::Sharded::new();

fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| {
            out.push(("title_addr.tagged".into(), TAGGED.get()));
            out.push(("title_addr.fast_skip".into(), FAST_SKIP.get()));
            out.push(("title_addr.run_tagged".into(), RUN_TAGGED.get()));
        });
    });
}

#[inline]
pub(crate) fn add_fast_skip(n: u64) {
    if n != 0 {
        register_counters();
        FAST_SKIP.add(n);
    }
}

#[cfg(test)]
pub(crate) fn fast_skip_count() -> u64 {
    FAST_SKIP.get()
}

#[inline]
pub(crate) fn add_run_tagged(n: u64) {
    if n != 0 {
        register_counters();
        RUN_TAGGED.add(n);
    }
}

#[inline]
pub(crate) fn windows_gen() -> u64 {
    WINDOWS_GEN.load(Ordering::Acquire)
}

thread_local! {
    /// Tests: a table in place of the run's.
    static TEST_TABLE: std::cell::Cell<Option<&'static TitleTable>> = const { std::cell::Cell::new(None) };
    /// Tests: overrides `VICTORY_TITLE_ADDR_FAST` on this thread.
    static TEST_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_table(table: Option<&'static TitleTable>) {
    TEST_TABLE.with(|c| c.set(table));
}

#[cfg(test)]
pub(crate) fn set_test_fast(on: Option<bool>) {
    TEST_FAST.with(|c| c.set(on));
}

/// Features that read a stamped address back on the host, or write it to a file another process reads: with
/// any of them nothing is tagged, so none of them sees a tagged address.
const HOST_READERS: &[&str] = &[
    "VICTORY_CAPTURE",
    "VICTORY_FRAME_DUMP",
    "VICTORY_DUMP_VIEWS",
    "VICTORY_DUMP_BUFFER",
    "VICTORY_DESC_TRACE",
    "VICTORY_STAMP_VERIFY",
    "VICTORY_DUMP_IMAGES",
    "VICTORY_PLACEMENT_KERNELS",
    "VICTORY_SHADOW_SCRATCH_KERNELS",
    "VICTORY_TRACE_TABLE_BYTES",
    "VICTORY_REPAIR_SMALL_STAMP",
];

/// The table in use, `None` when nothing is tagged.
fn active() -> Option<&'static TitleTable> {
    if let Some(t) = TEST_TABLE.with(std::cell::Cell::get) {
        return Some(t);
    }
    let table = victory_vulkan::title_pages::installed()?;
    static READ_BACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let read_back = *READ_BACK.get_or_init(|| {
        let found = HOST_READERS.iter().find(|v| std::env::var_os(v).is_some_and(|x| !x.is_empty()));
        if let Some(v) = found {
            tracing::warn!(switch = v, "VICTORY_TITLE_ADDR: nothing is tagged, this switch reads stamped addresses");
        }
        found.is_some()
    });
    (!read_back).then_some(table)
}

/// `VICTORY_TITLE_ADDR_FAST=1` (off by default, requires `VICTORY_TITLE_ADDR=1`): Stage 2b fast path
/// tags `kind 0/1/2` unclamped buffer views, clears `+16..+24` on view creation, and skips full
/// memo/CAS/index work for already-tagged root-table slots inside a validated `stamp_cbv::Run`.
#[inline]
pub(crate) fn fast_enabled() -> bool {
    let switch = {
        #[cfg(test)]
        {
            match TEST_FAST.with(std::cell::Cell::get) {
                Some(on) => on,
                None => fast_env(),
            }
        }
        #[cfg(not(test))]
        {
            fast_env()
        }
    };
    switch && active().is_some()
}

#[inline]
fn fast_env() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_fast_env(&ON),
    }
}

#[cold]
fn init_fast_env(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_TITLE_ADDR_FAST").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    if on {
        register_counters();
    }
    on
}

/// The word to stamp at `+16` for the buffer view `title .. title + len` whose device address is `device`:
/// the tagged title address when a plain import covers its whole granules and answers `device`, else
/// `device` itself.
pub(crate) fn word(title: u64, device: u64, len: u64) -> u64 {
    word_published(title, device, len).map_or(device, |(w, _, _, _)| w)
}

/// Like [`word`], also returning the exact published window-free granule span `(first, last)` and the
/// [`windows_gen`] observed under `WINDOWS.lock()`, for caching inside `stamp_cbv::Run`.
pub(crate) fn word_published(title: u64, device: u64, len: u64) -> Option<(u64, u64, u64, u64)> {
    let table = active()?;
    if device == 0 {
        return None;
    }
    let len = len.max(1);
    // Asked before the lock: many addresses are outside.
    let (first, last) = granules(title, len)?;
    outside(first, last).is_none().then_some(())?;
    // Held over the write of the entries: a retire cannot slip between the question and the write.
    let imports = IMPORTS.read();
    let Plain { range, at_start, first, last, win_gen } = refusal(&imports, title, device, len, false).ok()?;
    let tagged = table.publish(range, at_start, title, len)?;
    register_counters();
    TAGGED.add(1);
    Some((tagged, first, last, win_gen))
}

/// Why a buffer view is not stamped with its title address, or `Ok`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    Ok,
    /// Below the table's window, and nothing else against it.
    Low,
    /// Past the window's end, and nothing else against it.
    High,
    /// No import holds the address, or it has no device address.
    NoImport,
    /// The import there has another device address than the stamp (a mirrored heap, a change under way).
    OtherDevice,
    /// The stamp's address is a VRAM tile's.
    Tile,
    /// A device-local window (a VRAM shadow) lies on its granules.
    Shadow,
    /// The low 12 bits of title and device address differ, or an entry cannot hold the device address.
    Misaligned,
    /// The view itself runs past the end of its import.
    PastImport,
    /// The import starts inside the view's first granule.
    PartialFirst,
    /// The import ends inside the view's last granule.
    PartialLast,
}

impl Why {
    /// In the order of the discriminants.
    pub(crate) const ALL: [Why; 11] = [
        Why::Ok,
        Why::Low,
        Why::High,
        Why::NoImport,
        Why::OtherDevice,
        Why::Tile,
        Why::Shadow,
        Why::Misaligned,
        Why::PastImport,
        Why::PartialFirst,
        Why::PartialLast,
    ];

    fn name(self) -> &'static str {
        match self {
            Why::Ok => "ok",
            Why::Low => "low",
            Why::High => "high",
            Why::NoImport => "no_import",
            Why::OtherDevice => "other_device",
            Why::Tile => "tile",
            Why::Shadow => "shadow",
            Why::Misaligned => "misaligned",
            Why::PastImport => "past_import",
            Why::PartialFirst => "partial_first",
            Why::PartialLast => "partial_last",
        }
    }
}

/// A view that can be tagged: the import that holds its granules `first..last`, and the [`windows_gen`] at which
/// no window lay on them.
struct Plain<'a> {
    range: &'a Range<u64>,
    at_start: u64,
    first: u64,
    last: u64,
    win_gen: u64,
}

/// The granules `title .. title + len` touches, as `(first byte, end)`.
fn granules(title: u64, len: u64) -> Option<(u64, u64)> {
    let end = title.checked_add(len)?.checked_add(GRANULE - 1)?;
    Some((title & !(GRANULE - 1), end & !(GRANULE - 1)))
}

/// On which side the granules `first..last` leave the table's window.
fn outside(first: u64, last: u64) -> Option<Why> {
    if first < TITLE_WINDOW_BASE {
        Some(Why::Low)
    } else {
        (last - TITLE_WINDOW_BASE > (1u64 << TITLE_SPAN_BITS)).then_some(Why::High)
    }
}

/// Whether the view `title .. title + len`, stamped with `device`, can be tagged. Where several reasons are against
/// it the one named is the hardest to lift: `Low`, `High` and the partial granules (a second window, a length in the
/// entry) come last, so a low address that is also misaligned counts as misaligned. `on_tile`: `device` is a VRAM tile's.
fn refusal<'a>(
    imports: &'a rangemap::RangeMap<u64, (u64, u64, u64)>,
    title: u64,
    device: u64,
    len: u64,
    on_tile: bool,
) -> Result<Plain<'a>, Why> {
    if device == 0 {
        return Err(Why::NoImport);
    }
    if on_tile {
        return Err(Why::Tile);
    }
    let len = len.max(1);
    let (first, last) = granules(title, len).ok_or(Why::High)?;
    let (range, &(_, at_start, _)) = imports.get_key_value(&title).ok_or(Why::NoImport)?;
    if at_start.wrapping_add(title - range.start) != device {
        return Err(Why::OtherDevice);
    }
    let win_gen = {
        let windows = WINDOWS.lock();
        if windows.iter().any(|&(s, e)| s < last && e > first) {
            return Err(Why::Shadow);
        }
        WINDOWS_GEN.load(Ordering::Acquire)
    };
    // What `TitleTable::publish` can write: whole 4 KiB units that fit a `u32`, at both ends.
    let at_first = device.wrapping_sub(title - first);
    let fits = |at: u64| at != 0 && at & ((1 << TITLE_ENTRY_SHIFT) - 1) == 0 && at >> TITLE_ENTRY_SHIFT <= u64::from(u32::MAX);
    if !fits(at_first) || !fits(at_first.wrapping_add(last - first - GRANULE)) {
        return Err(Why::Misaligned);
    }
    if title + len > range.end {
        return Err(Why::PastImport);
    }
    if first < range.start {
        return Err(Why::PartialFirst);
    }
    if last > range.end {
        return Err(Why::PartialLast);
    }
    match outside(first, last) {
        Some(why) => Err(why),
        None => Ok(Plain { range, at_start, first, last, win_gen }),
    }
}

/// Whether the slot word `stamped` stands for the device address `device` (a tagged word whose entry says
/// so). A stamp that finds it has nothing to write.
pub(crate) fn stands_for(stamped: u64, device: u64) -> bool {
    stamped & TITLE_ADDR_TAG != 0 && device != 0 && active().is_some_and(|t| t.translate(stamped) == device)
}

/// The import table is about to change over `range`: entries there are brought up to date once the GPU work
/// from before has drained. Called with the table held for writing.
pub(crate) fn changing(range: Range<u64>) {
    let Some(table) = active() else { return };
    let was = table.entries(&range);
    if !was.is_empty() {
        crate::remap::retire(Box::new(Refresh { table, was }));
    }
}

/// `va .. va + len` is (`on`) or no longer is a device-local window.
pub(crate) fn window(va: u64, len: u64, on: bool) {
    if active().is_none() && !census::enabled() {
        return;
    }
    let mut windows = WINDOWS.lock();
    let end = va.saturating_add(len);
    windows.retain(|&(s, e)| (s, e) != (va, end));
    if on {
        windows.push((va, end));
    }
    WINDOWS_GEN.fetch_add(1, Ordering::AcqRel);
}

/// What a change of the import table leaves to do, run when it is dropped by the retire list: the entries as
/// they were at the change follow the map, or go. One published since is a later change's business: its memory
/// is held for longer.
struct Refresh {
    table: &'static TitleTable,
    was: Vec<(u64, u32)>,
}

impl Drop for Refresh {
    fn drop(&mut self) {
        // Never blocks (the retire list is emptied on the submission path): busy = later.
        let Some(imports) = IMPORTS.try_read() else {
            crate::remap::retire(Box::new(Refresh { table: self.table, was: std::mem::take(&mut self.was) }));
            return;
        };
        for &(at, was) in &self.was {
            let now = imports
                .get_key_value(&at)
                .and_then(|(range, &(_, at_start, _))| (range.end - at >= GRANULE).then(|| at_start + (at - range.start)));
            self.table.replace(at, was, now);
        }
    }
}

#[cfg(test)]
#[path = "title_stamp_tests.rs"]
mod tests;
