//! The lean stamp of a constant buffer view (`VICTORY_CBV_FAST`: unset = on, `=0` the old whole stamp, `=memo` the lean
//! stamp only after the stamp memo missed).
//!
//! w142 (`target/loop/w142-ab/0-plain`, job threads `guest-23..27`, 2.16M tables, 22.1 s of `table_stamp`): one whole
//! stamp a table (2.2M, 5.5 s, mean 2.5 us, p50 1 us), 54 % of them placed views, 29 % table entries and 17 % constant
//! views (`stamp_memo.whole_{placed,entry,constant}`). A constant view's record is its address and size, whole
//! (`descriptor::constant_of`), and the title writes the per-draw one anew each draw, into a ring: a new address in
//! the same import range as the last one, which no memo level has seen. Its whole stamp then asked, one after the
//! other, every table that already knew the answer for the neighbouring address: the tile map twice
//! (`vram_tiles::stamp_device_address` and `maybe_request_promote`, each a promotion request with a clock read and a
//! ring scan), the room cache (a tile snapshot, a counter shared by every stamping thread), the covered address for the
//! memo's `fixed` rule, two stage timers and the decode timer, and the memo's lookup and fill around them.
//!
//! Here a thread keeps the runs its constant views mapped through: the title addresses `lo..hi` of a plain host
//! import range (no tile inside, no mirror sharing it: `import_cache::host_span`) that are also device-contiguous
//! for the room check (`room_cache::cached_end`), with the keys they were found under (mirror, import and retire
//! generations, the tile map's generation and liveness). A record whose address lies in a valid run gets
//! `device + (address - lo)` and its own length (it fits: the run ends where the room does) without asking any
//! table, and without the memo (`Mode::Front`: the run is asked before the memo, whose entry for a record that
//! recurs is a few cold dependent loads, the one thing the run does not need). Everything else (no run, a clamped
//! length, a promoted tile, a tile map in flux, a coherence observer) goes the old way, memo first, and the whole
//! stamp may start a run. The words written and the memo entry kept are the old stamp's; the proof is
//! `tests::the_lean_stamp_writes_the_words_of_the_whole_stamp`.
//!
//! Placed buffer views (SRV and UAV of a buffer, `VICTORY_PLACED_FAST`) take the same runs: `stamp_cbv_placed`.
//!
//! Not kept, on purpose: `stamp_room.checked` and the second promotion request of the old path are not counted.
//! Counters `cbv_fast.{run_hit,run_built,whole,declined,memo_hit}` (`memo_hit`: constant views the memo answered,
//! the share of recurring records), `cbv_fast.placed_*` the same for placed buffer views, and
//! `cbv_fast.whole_placed_{srv_buffer,uav_buffer,texture}`, the placed views that still go the whole way; stage timer `t.stamp_cbv.*` times the lean stamps that start from the tables (the
//! old stamp's `t.stamp.*` no longer includes constant views; a run hit has no timer: it is ~100 ns, a clock pair
//! a third of that).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::stamp::{self, Stamp};
use super::stamp_cbv_placed as placed;
use super::stamp_memo::{self, Fill};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    /// The lean stamp after the memo missed: a recurring record is the memo's.
    Memo,
    /// A run is asked before the memo.
    Front,
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(mode)` overrides the switch on this thread.
    pub(super) static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    /// Tests: the same for placed buffer views.
    pub(super) static TEST_PLACED: Cell<Option<Mode>> = const { Cell::new(None) };
}

pub(super) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(Cell::get) {
        return m;
    }
    // Other tests of the stamp paths expect the whole stamp's side effects (memo entries, witnesses).
    #[cfg(test)]
    return Mode::Off;
    #[cfg(not(test))]
    mode_from_env()
}

#[cfg_attr(test, allow(dead_code))]
fn mode_from_env() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_CBV_FAST").ok().as_deref()))
}

#[cfg_attr(test, allow(dead_code))]
fn mode_of(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("0") => Mode::Off,
        Some("memo") => Mode::Memo,
        _ => Mode::Front,
    }
}

/// `VICTORY_PLACED_FAST` (unset = on, `=0` off, `=memo`): the lean stamp of placed buffer views.
fn placed_mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_PLACED.with(Cell::get) {
        return m;
    }
    #[cfg(test)]
    return Mode::Off;
    #[cfg(not(test))]
    {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| mode_of(std::env::var("VICTORY_PLACED_FAST").ok().as_deref()))
    }
}

/// What a run's answers hold under: all of it unchanged since the run was found.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Keys {
    /// Mirror table generation plus the import retire generation (`stamp_memo::gens_now`).
    gens: u64,
    imports: u64,
    tiles_on: bool,
    tiles_gen: u64,
    live: bool,
}

impl Keys {
    /// `None` while a tile map is being published or a coherence observer wants every stamp (the old path).
    fn now() -> Option<Keys> {
        if crate::phys::vram_tiles::coherent::observing() {
            return None;
        }
        let tiles_on = crate::phys::vram_tiles::enabled();
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        if tiles_gen & 1 != 0 {
            return None;
        }
        let (_, imports) = crate::resource::tables_generation();
        Some(Keys { gens: stamp_memo::gens_now(), imports, tiles_on, tiles_gen, live: tiles_on && crate::phys::vram_tiles::live() })
    }
}

/// Title addresses `lo..hi` map to `device + (address - lo)` and have `hi - address` bytes of room, under `keys`.
#[derive(Clone, Copy)]
struct Run {
    keys: Keys,
    lo: u64,
    hi: u64,
    device: u64,
}

const RUNS: usize = 4;
const TALLIES: usize = 13;

thread_local! {
    static RUNS_HERE: Cell<([Option<Run>; RUNS], usize)> = const { Cell::new(([None; RUNS], 0)) };
    static TALLY: Cell<[u32; TALLIES]> = const { Cell::new([0; TALLIES]) };
}

/// Forgets this thread's runs (tests).
#[cfg(test)]
pub(super) fn clear() {
    RUNS_HERE.with(|r| r.set(([None; RUNS], 0)));
}

static TOTALS: [AtomicU64; TALLIES] = [const { AtomicU64::new(0) }; TALLIES];
const NAMES: [&str; TALLIES] = [
    "run_hit",
    "run_built",
    "whole",
    "declined",
    "memo_hit",
    "placed_run_hit",
    "placed_run_built",
    "placed_whole",
    "placed_declined",
    "placed_memo_hit",
    "whole_placed_srv_buffer",
    "whole_placed_uav_buffer",
    "whole_placed_texture",
];
const RUN_HIT: usize = 0;
const RUN_BUILT: usize = 1;
const WHOLE: usize = 2;
const DECLINED: usize = 3;
const MEMO_HIT: usize = 4;
/// A placed buffer view's twin of each of those: `PLACED + counter`.
const PLACED: usize = 5;
const WHOLE_PLACED: usize = 10;

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("cbv_fast.{name}"), v.load(Relaxed)));
    }
}

/// Counted in this thread and added to the shared row every 256 (as `stamp_memo::count`).
fn count(i: usize) {
    TALLY.with(|t| {
        let mut a = t.get();
        a[i] += 1;
        if a[i] < 256 {
            t.set(a);
            return;
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
        TOTALS[i].fetch_add(u64::from(a[i]), Relaxed);
        a[i] = 0;
        t.set(a);
    });
}

/// A memo hit of a constant view or a placed view (`stamp_slot_inner`; `kind` = `words[2] >> 30`): how often the
/// records the lean stamp fills are asked again.
pub(super) fn memo_hit(kind: u32) {
    count(if kind == 2 { PLACED + MEMO_HIT } else { MEMO_HIT });
}

/// A placed view that goes the whole way: of which kind (what the lean stamp does not take).
pub(super) fn note_whole_placed(view: &crate::descriptor::View) {
    if let crate::descriptor::View::Placed(unordered, res, _) = view {
        count(WHOLE_PLACED + if res[0] != 1 { 2 } else { usize::from(*unordered) });
    }
}

/// The counters so far, this thread's unflushed counts included (tests, bench).
#[cfg(test)]
pub(super) fn totals() -> [u64; TALLIES] {
    let here = TALLY.with(Cell::get);
    std::array::from_fn(|i| TOTALS[i].load(Relaxed) + u64::from(here[i]))
}

/// The device address of `buf` when a run of this thread holds `buf..buf + size` under `keys`.
fn lookup(keys: &Keys, buf: u64, size: u32) -> Option<u64> {
    let end = buf.checked_add(u64::from(size.max(1)))?;
    RUNS_HERE.with(|r| r.get().0.iter().flatten().find(|r| r.lo <= buf && end <= r.hi && r.keys == *keys).map(|r| r.device + (buf - r.lo)))
}

/// Starts a run from the answers the tables just gave for `buf..buf + size` (`dev`), when `keys` still hold.
fn build(keys: Keys, buf: u64, size: u32, dev: u64, placed: bool) {
    if dev == 0 || dev == buf || size == 0 {
        return;
    }
    let Some(span) = crate::resource::host_span(buf, u64::from(size)) else { return };
    if span.device + (buf - span.start) != dev {
        return;
    }
    let Some(room_end) = crate::resource::device_room_end(buf, dev) else { return };
    let hi = span.end.min(room_end);
    if hi <= buf || Keys::now() != Some(keys) {
        return;
    }
    RUNS_HERE.with(|r| {
        let (mut runs, next) = r.get();
        // The same range again replaces itself; else the oldest slot goes.
        let at = runs.iter().position(|e| e.is_none_or(|e| e.lo == span.start)).unwrap_or(next);
        runs[at] = Some(Run { keys, lo: span.start, hi, device: span.device });
        r.set((runs, if runs.iter().all(Option::is_some) { (at + 1) % RUNS } else { next }));
    });
    count(if placed { PLACED + RUN_BUILT } else { RUN_BUILT });
}

/// What a lean stamp needs of the view a record names.
#[derive(Clone, Copy)]
struct Lean {
    buf: u64,
    size: u32,
    /// Word 6 of the slot: a constant view's stride, a buffer view's element stride.
    word6: u32,
    /// A placed buffer view: its shape (its own address is `owner`), `None` for a constant view.
    placed: Option<placed::Shape>,
    /// A placed buffer view's own address (the heap owner note, its table cache key).
    owner: u64,
}

impl Lean {
    fn counter(&self, i: usize) -> usize {
        if self.placed.is_some() { PLACED + i } else { i }
    }

    /// What the whole stamp does for a buffer UAV before it asks the tables: tells the tile map the range is written.
    fn note_unordered(&self) {
        if self.placed.is_some_and(|s| s.unordered) {
            let len = u64::from(self.size).max(1);
            crate::phys::vram_tiles_wait::note_view(self.buf, len);
            crate::phys::vram_tiles::written::note_range(self.buf, len);
        }
    }
}

/// The view `words` names, when the lean path takes it at all, and the mode that governs it.
fn view(words: [u32; 3]) -> Option<(Lean, Mode)> {
    #[cfg(target_arch = "x86_64")]
    if crate::dxr_host::enabled() {
        return None;
    }
    match words[2] >> 30 {
        1 => {
            let mode = mode();
            if mode == Mode::Off {
                return None;
            }
            let (buf, size) = crate::descriptor::constant_view(words)?;
            (buf >= 0x10000).then(|| (Lean { buf, size, word6: super::stamp_view::cbv_stride(), placed: None, owner: 0 }, mode))
        }
        2 => {
            let mode = placed_mode();
            if mode == Mode::Off {
                return None;
            }
            let (id, addr) = crate::descriptor::placed_record(words)?;
            if addr == 0 {
                return None;
            }
            let shape = placed::shape(id)?;
            // A mapped SRV swizzle is counted by the whole stamp's `resolved_shape`.
            if !shape.unordered && victory_vulkan::component_mapping::enabled() {
                return None;
            }
            let buf = addr.wrapping_add(shape.off);
            (buf >= 0x10000).then(|| (Lean { buf, size: shape.size, word6: shape.word6, placed: Some(shape), owner: addr }, mode))
        }
        _ => None,
    }
}

/// What a stamp writes and answers once the view's device address and length are known: the whole stamp's tail.
fn finish(slot: u64, words: [u32; 3], heap: Option<usize>, lean: &Lean, at: (u64, u64, u32), since: u64, memo: Option<Fill>) -> Stamp {
    let (buf, dev, len) = at;
    let word6 = lean.word6;
    let srv_shape = lean.placed.filter(|s| !s.unordered);
    // The table cache's keys of a buffer SRV: its address and the owner of the image it is not (as the whole stamp).
    if let Some(s) = srv_shape
        && super::table_shared::recording()
    {
        super::table_shared::note_texture(lean.owner as usize, s.volatile);
        super::table_shared::note_texture(crate::hazard::placed_owner(lean.owner, &s.desc), s.volatile);
    }
    let retry_binding = stamp::missing_buffer(buf, dev, len, 0);
    // The title may have rewritten the slot meanwhile (as the whole stamp checks).
    if crate::descriptor::record_at(slot) != Some(words) {
        return Stamp::Nothing;
    }
    if srv_shape.is_some() && !super::heap_transient::is(slot) {
        super::heap_owners::note(slot, lean.owner);
    }
    if !stamp::write_words(slot, dev, len, word6) {
        stamp::REFUSED_UNSEALED.fetch_add(1, Relaxed);
        return Stamp::Nothing;
    }
    if let Some(memo) = memo
        && !retry_binding
    {
        memo.keep(word6, 0, srv_shape.map(|_| lean.owner));
    }
    stamp::note_stamped(slot, dev, len, Some(buf), since);
    let mirror_failed = heap.is_some_and(|i| !retry_binding && buf != dev && !super::heap_roots::heap_stamp::mirror_buffer(i, dev, len));
    if retry_binding || mirror_failed {
        Stamp::Retry
    } else if dev != 0 {
        Stamp::Done
    } else {
        Stamp::Nothing
    }
}

/// `Mode::Front`: the view `words` names, from a run of this thread, before the memo is asked. `None`: no
/// run holds it (the memo, then [`stamp`]).
pub(super) fn run_stamp(slot: u64, words: [u32; 3], heap: Option<usize>) -> Option<Stamp> {
    let (lean, mode) = view(words)?;
    if mode != Mode::Front {
        return None;
    }
    let keys = Keys::now()?;
    let since = super::stamp_index::epoch();
    let dev = lookup(&keys, lean.buf, lean.size)?;
    // What the tables' answers did besides answering (`resource::stamp_device_address`).
    lean.note_unordered();
    let size64 = u64::from(lean.size);
    crate::placement::note_stamp(false, size64);
    if keys.tiles_on {
        crate::phys::vram_tiles::maybe_request_promote(lean.buf, size64);
    }
    count(lean.counter(RUN_HIT));
    Some(finish(slot, words, heap, &lean, (lean.buf, dev, lean.size), since, None))
}

/// Stamps the view `words` names into `slot` from the tables (the memo missed), or `None` to leave it to the whole
/// stamp.
pub(super) fn stamp(slot: u64, words: [u32; 3], heap: Option<usize>) -> Option<Stamp> {
    let Some((lean, _)) = view(words) else {
        if words[2] >> 30 == 1 && mode() != Mode::Off {
            count(DECLINED);
        }
        return None;
    };
    let _t = crate::counters::time(crate::counters::Stage::StampCbv);
    let (buf, size) = (lean.buf, lean.size);
    let mut memo = Fill::begin(words);
    lean.note_unordered();
    let keys = Keys::now();
    let since = super::stamp_index::epoch();
    let size64 = u64::from(size);
    let (dev, len) = match keys.and_then(|k| lookup(&k, buf, size)) {
        Some(dev) => {
            crate::placement::note_stamp(false, size64);
            if keys.is_some_and(|k| k.tiles_on) {
                crate::phys::vram_tiles::maybe_request_promote(buf, size64);
            }
            memo.fixed(true);
            count(lean.counter(RUN_HIT));
            (dev, size)
        }
        None => {
            count(lean.counter(WHOLE));
            let addr = crate::resource::stamp_device_address(buf, size64);
            let dev = if addr == buf && stamp::live_vulkan() { 0 } else { addr };
            let len = super::stamp_room::stamped_len(Some(buf), dev, size);
            if len != size {
                memo.unclamped(size);
            }
            if let (Some(k), true) = (keys, len == size) {
                build(k, buf, size, dev, lean.placed.is_some());
            }
            (dev, len)
        }
    };
    memo.buffer(Some(buf), len, dev);
    Some(finish(slot, words, heap, &lean, (buf, dev, len), since, Some(memo)))
}

#[cfg(test)]
#[path = "stamp_cbv_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "stamp_cbv_bench.rs"]
mod bench;

#[cfg(test)]
#[path = "stamp_cbv_placed_tests.rs"]
mod placed_tests;

#[cfg(test)]
#[path = "stamp_cbv_placed_bench.rs"]
mod placed_bench;
