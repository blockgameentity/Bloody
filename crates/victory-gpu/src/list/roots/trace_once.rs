//! A table is looked at once a recording, not at every flush.
//!
//! `VICTORY_TRACE_ONCE=1` (off, `=0` = every slot of every bound table at every flush). While a counter may move, [`super`] looks at all tables
//! a flush binds: the one the draw brought and those that were there before, and one whose length nobody knows (a material's, filled long ago) to 256
//! slots. At a change of scene the trace is armed for seconds and the title binds most then: in w411, 112 to 116 s after the first world frame,
//! `execute_indirect.flush` went from 1.4 to 11.6 us a call and `dispatch.roots` from 1.1 to 8.2, 5,400 flushes a frame.
//!
//! **Why once is enough.** A sample is kept under the slice of its flush, but it repairs the table's slot, and a submission takes the samples of
//! every slice its lists wrote since their `Reset` (`carry::of`). The samples of a table's first flush in a recording are thus there whenever the
//! list is issued. A table is looked at again when
//!
//! * nobody tells the title's fills (no hook);
//! * the list was reset (its first slice, index and lap, names the recording) or another set of ranges is watched;
//! * the title filled it again (`table_fill`), a descriptor was written into it (`write_gen`), or an import its stamps may name changed
//!   (`table_cache::meaning_untouched`);
//! * a slot could not be judged: a record of a watched range without a stamp yet, or one that names nothing yet.
//!
//! A slot stamped again by another list's bind holds another address than the sample: the repair then starts from the one it reads.
//!
//! Counters `vram_shadow.trace.once_{skipped,looked}` (told every 256 tables of a thread).
use crate::list::{table_cache, table_fill, write_gen};
use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Tables a thread remembers (64 bytes each), by list and address.
const KEPT: usize = 512;

/// What a table's look depends on.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Look {
    /// 0 = empty.
    base: u64,
    list: usize,
    recording: u64,
    names: u64,
    /// The fill's generation + 1 (0: no fill known).
    fill: u64,
    written: u32,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    look: Look,
    meaning: u64,
}

#[derive(Default)]
struct Kept {
    entries: Vec<Entry>,
    skipped: u64,
    looked: u64,
}

thread_local! {
    static KEEP: RefCell<Kept> = const { RefCell::new(Kept { entries: Vec::new(), skipped: 0, looked: 0 }) };
}

static SKIPPED: AtomicU64 = AtomicU64::new(0);
static LOOKED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    match *EXPLICIT.get_or_init(|| {
        std::env::var("VICTORY_TRACE_ONCE").ok().map(|v| match v.trim() {
            "0" | "off" | "false" => false,
            "1" | "on" | "true" => true,
            _ => false,
        })
    }) {
        Some(on) => on,
        None => crate::list::dispatch_lean::enabled(),
    }
}

pub(super) fn counts() -> [(&'static str, u64); 2] {
    [("once_skipped", SKIPPED.load(Relaxed)), ("once_looked", LOOKED.load(Relaxed))]
}

fn at(list: usize, base: u64) -> usize {
    ((base ^ (list as u64).rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - KEPT.ilog2())) as usize
}

/// A look at the table `base` that `list` is about to take, with the generation to give to [`done`]. `None`: it was taken in this recording.
pub(super) fn due(list: usize, recording: u64, base: u64, names: u64) -> Option<(Look, u64)> {
    if !table_fill::hooked() {
        // A table filled again would not be noticed: never remembered.
        return Some((Look::default(), 0));
    }
    // Read before the slots are: what comes in between only makes the next flush look again.
    let meaning = table_cache::meaning_generation();
    let filled = table_fill::record_at(base);
    let bytes = 32 * filled.map_or(256, |(_, count)| count.clamp(1, 256));
    let look = Look { base, list, recording, names, fill: filled.map_or(0, |(g, _)| g + 1), written: write_gen::write_gen_for(base, bytes) };
    KEEP.with_borrow_mut(|k| {
        if k.entries.is_empty() {
            k.entries.resize(KEPT, Entry::default());
        }
        if k.skipped + k.looked >= 256 {
            SKIPPED.fetch_add(std::mem::take(&mut k.skipped), Relaxed);
            LOOKED.fetch_add(std::mem::take(&mut k.looked), Relaxed);
        }
        let e = &mut k.entries[at(list, base)];
        if e.look == look && (e.meaning == meaning || table_cache::meaning_untouched(base, bytes, e.meaning)) {
            e.meaning = meaning;
            k.skipped += 1;
            return None;
        }
        k.looked += 1;
        Some((look, meaning))
    })
}

/// The look was taken, every slot was judged and its samples are kept.
pub(super) fn done((look, meaning): (Look, u64)) {
    if look.base == 0 {
        return;
    }
    KEEP.with_borrow_mut(|k| k.entries[at(look.list, look.base)] = Entry { look, meaning });
}

/// Whether a slot without a sample may get one later although nothing above changes: it holds a record that names nothing yet, or (`size` 0)
/// has no stamp yet and names a watched range.
pub(super) fn open(record: [u32; 3], size: u64, holds: impl Fn(u64, u64) -> bool) -> bool {
    if crate::descriptor::record_kind(record).is_none() {
        return false;
    }
    match super::trace_memo::resolve(record) {
        Some((host, len)) => size == 0 && holds(host, len),
        // An image names no bytes, now or later.
        None => crate::descriptor::view_of_record(record).is_none(),
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "trace_once_tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "trace_burst_bench.rs"]
mod burst_bench;
