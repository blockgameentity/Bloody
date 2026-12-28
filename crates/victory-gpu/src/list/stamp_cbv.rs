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

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::resource::title_stamp::census;

use super::stamp::{self, Stamp};
use super::stamp_cas;
use super::stamp_cbv_placed as placed;
use super::stamp_memo::{self, Fill};

mod runs;
pub(super) use runs::{KeysOut, ScanGuard, invalidate_scan_keys, memo_hit, note_whole_placed};
use runs::{DECLINED, Keys, PLACED, RUNS, RUNS_HERE, RUN_BUILT, RUN_HIT, Run, WHOLE, count, scan_keys_and_epoch};
#[cfg(test)]
use runs::{FLUSH_AT, SCAN_CACHE, SCAN_EMPTY, SCAN_OUTSIDE, SCAN_VALID, TALLIES, TALLY, TOTALS, Tally, lookup};
#[cfg(test)]
pub(super) use runs::{clear, totals};
mod low;
mod low_blood;
pub(super) use low::{Rest, low_pass, stamp_fast_enabled};
#[cfg(test)]
pub(super) use low::TEST_STAMP_FAST;
mod cover;
pub(super) use cover::{fast_skip_tagged, scan_fast_keys, scan_fast_valid};
use cover::{build, lookup_tagged, update_run_published};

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

#[cfg_attr(test, allow(dead_code))]
#[inline]
fn decode_mode(cache: &AtomicU8, env: &str) -> Mode {
    match cache.load(Relaxed) {
        1 => Mode::Off,
        2 => Mode::Memo,
        3 => Mode::Front,
        _ => {
            let m = mode_of(std::env::var(env).ok().as_deref());
            cache.store(
                match m {
                    Mode::Off => 1,
                    Mode::Memo => 2,
                    Mode::Front => 3,
                },
                Relaxed,
            );
            m
        }
    }
}

#[inline]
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
#[inline]
fn mode_from_env() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    decode_mode(&MODE, "VICTORY_CBV_FAST")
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
#[inline]
fn placed_mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_PLACED.with(Cell::get) {
        return m;
    }
    #[cfg(test)]
    return Mode::Off;
    #[cfg(not(test))]
    {
        static MODE: AtomicU8 = AtomicU8::new(0);
        decode_mode(&MODE, "VICTORY_PLACED_FAST")
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dxr_host_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = crate::dxr_host::enabled();
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[inline]
fn component_mapping_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = victory_vulkan::component_mapping::enabled();
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

const KEY_TILES_ON: u8 = 1;
const KEY_LIVE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LeanKind {
    Constant = 0,
    PlacedSrv = 1,
    PlacedUav = 2,
}

/// What a lean stamp needs of the view a record names (32 bytes; no 56-byte `ResourceDesc`).
#[derive(Clone, Copy)]
pub(super) struct Lean {
    buf: u64,
    /// A placed buffer view's own address (the heap owner note, its table cache key).
    owner: u64,
    size: u32,
    /// Word 6 of the slot: a constant view's stride, a buffer view's element stride.
    word6: u32,
    shape_id: u32,
    kind: LeanKind,
    volatile: bool,
}

impl Lean {
    #[inline]
    fn is_placed(&self) -> bool {
        self.kind != LeanKind::Constant
    }

    #[inline]
    fn class(&self) -> census::Class {
        if self.is_placed() { census::Class::Buffers } else { census::Class::Constants }
    }

    #[inline]
    fn counter(&self, i: usize) -> usize {
        if self.is_placed() { PLACED + i } else { i }
    }

    /// What the whole stamp does for a buffer UAV before it asks the tables: tells the tile map the range is written.
    #[inline]
    fn note_unordered(&self) {
        if self.kind == LeanKind::PlacedUav {
            let _phase = super::stamp_stall::table_phase(super::stamp_stall::Phase::Written, self.buf);
            let len = u64::from(self.size).max(1);
            crate::phys::vram_tiles_wait::note_view(self.buf, len);
            crate::phys::vram_tiles::written::note_range(self.buf, len);
        }
    }
}

/// The view `words` names, when the lean path takes it at all, and the mode that governs it.
#[inline]
fn view(words: [u32; 3]) -> Option<(Lean, Mode)> {
    #[cfg(target_arch = "x86_64")]
    if dxr_host_enabled() {
        return None;
    }
    match words[2] >> 30 {
        1 => {
            let mode = mode();
            if mode == Mode::Off {
                return None;
            }
            let (buf, size) = crate::descriptor::constant_view(words)?;
            (buf >= 0x10000).then(|| {
                (
                    Lean {
                        buf,
                        owner: 0,
                        size,
                        word6: super::stamp_view::cbv_stride(),
                        shape_id: 0,
                        kind: LeanKind::Constant,
                        volatile: false,
                    },
                    mode,
                )
            })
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
            let shape = placed::lookup(id)?;
            // A mapped SRV swizzle is counted by the whole stamp's `resolved_shape`.
            if !shape.unordered && component_mapping_enabled() {
                return None;
            }
            let buf = addr.wrapping_add(shape.off);
            let kind = if shape.unordered { LeanKind::PlacedUav } else { LeanKind::PlacedSrv };
            (buf >= 0x10000).then(|| {
                (
                    Lean {
                        buf,
                        owner: addr,
                        size: shape.size,
                        word6: shape.word6,
                        shape_id: id,
                        kind,
                        volatile: shape.volatile,
                    },
                    mode,
                )
            })
        }
        _ => None,
    }
}

/// What a stamp writes and answers once the view's device address and length are known: the whole stamp's tail.
fn finish(
    slot: u64,
    words: [u32; 3],
    heap: Option<usize>,
    lean: &Lean,
    at: (u64, u64, u32),
    addr_word: u64,
    since: u64,
    memo: Option<Fill>,
) -> Stamp {
    let (buf, dev, len) = at;
    let word6 = lean.word6;
    let is_srv = lean.kind == LeanKind::PlacedSrv;
    // The table cache's keys of a buffer SRV: its address and the owner of the image it is not (as the whole stamp).
    if is_srv && super::table_shared::recording() {
        let owner = lean.owner as usize;
        super::table_shared::note_texture(owner, lean.volatile);
        let owner_key = placed::with_desc(lean.shape_id, |desc| crate::hazard::placed_owner(lean.owner, desc));
        if let Some(key) = owner_key
            && key != owner
        {
            super::table_shared::note_texture(key, lean.volatile);
        }
    }
    let retry_binding = stamp::missing_buffer(buf, dev, len, 0);
    // The title may have rewritten the slot meanwhile (as the whole stamp checks).
    if crate::descriptor::record_at(slot) != Some(words) {
        return Stamp::Nothing;
    }
    // As the memo hit and the batch scan: only a slot of the heap is ever stamped again (`heap_roots::retry` drops the rest).
    if is_srv && super::heap_transient::indexed(slot) {
        super::heap_owners::note(slot, lean.owner);
    }
    if !stamp::write_words(slot, addr_word, len, word6) {
        stamp::REFUSED_UNSEALED.fetch_add(1, Relaxed);
        return Stamp::Nothing;
    }
    if let Some(memo) = memo
        && !retry_binding
    {
        memo.keep(word6, 0, is_srv.then_some(lean.owner));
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

/// `Mode::Front`: tries a run hit and returns the parsed `Lean` on miss so `stamp_slot_inner`
/// never calls `view(words)` (or `placed::lookup`) twice for the same slot.
#[inline]
pub(super) fn run_stamp_or_parse(
    slot: u64,
    words: [u32; 3],
    heap: Option<usize>,
) -> Result<Stamp, Option<Lean>> {
    let Some((lean, mode)) = view(words) else {
        return Err(None);
    };
    if mode != Mode::Front {
        return Err(Some(lean));
    }
    let Some((keys, since)) = scan_keys_and_epoch() else {
        return Err(Some(lean));
    };
    let fast_on = crate::resource::title_stamp::fast_enabled();
    let cur_win = if fast_on { crate::resource::title_stamp::windows_gen() } else { 0 };
    let Some((dev, cached_tag)) = lookup_tagged(&keys, lean.buf, lean.size, cur_win, fast_on) else {
        return Err(Some(lean));
    };
    // What the tables' answers did besides answering (`resource::stamp_device_address`).
    lean.note_unordered();
    let size64 = u64::from(lean.size);
    crate::placement::note_stamp(false, size64);
    if keys.tiles_on() {
        crate::phys::vram_tiles::maybe_request_promote(lean.buf, size64);
    }
    census::note(lean.class(), lean.buf, dev, size64);
    let addr_word = if let Some(tag) = cached_tag {
        crate::resource::title_stamp::add_run_tagged(1);
        tag
    } else if fast_on {
        if let Some((tag, pub_lo, pub_hi, wg)) = crate::resource::title_stamp::word_published(lean.buf, dev, size64) {
            update_run_published(&keys, lean.buf, lean.size, pub_lo, pub_hi, wg);
            tag
        } else {
            dev
        }
    } else {
        dev
    };
    count(lean.counter(RUN_HIT));
    Ok(finish(slot, words, heap, &lean, (lean.buf, dev, lean.size), addr_word, since, None))
}

/// `Mode::Front`: the view `words` names, from a run of this thread, before the memo is asked. `None`: no
/// run holds it (the memo, then [`stamp`]).
#[cfg(test)]
pub(super) fn run_stamp(slot: u64, words: [u32; 3], heap: Option<usize>) -> Option<Stamp> {
    run_stamp_or_parse(slot, words, heap).ok()
}

/// Stamps an already-parsed lean view (or records `DECLINED` when `parsed` is `None`).
pub(super) fn stamp_parsed(
    slot: u64,
    words: [u32; 3],
    heap: Option<usize>,
    parsed: Option<Lean>,
) -> Option<Stamp> {
    let Some(lean) = parsed else {
        if words[2] >> 30 == 1 && mode() != Mode::Off {
            count(DECLINED);
        }
        return None;
    };
    let _phase = super::stamp_stall::table_phase(super::stamp_stall::Phase::Lean, slot);
    let _t = crate::counters::time(crate::counters::Stage::StampCbv);
    let (buf, size) = (lean.buf, lean.size);
    let mut memo = Fill::begin(words);
    lean.note_unordered();
    let (keys, since) = match scan_keys_and_epoch() {
        Some((k, since)) => (Some(k), since),
        None => (None, super::stamp_index::epoch()),
    };
    let fast_on = crate::resource::title_stamp::fast_enabled();
    let cur_win = if fast_on { crate::resource::title_stamp::windows_gen() } else { 0 };
    let size64 = u64::from(size);
    let (dev, len, addr_word) = match keys.and_then(|k| lookup_tagged(&k, buf, size, cur_win, fast_on)) {
        Some((dev, cached_tag)) => {
            crate::placement::note_stamp(false, size64);
            if keys.is_some_and(Keys::tiles_on) {
                crate::phys::vram_tiles::maybe_request_promote(buf, size64);
            }
            census::note(lean.class(), buf, dev, size64);
            let addr_word = if let Some(tag) = cached_tag {
                crate::resource::title_stamp::add_run_tagged(1);
                tag
            } else if fast_on {
                if let Some((tag, pub_lo, pub_hi, wg)) = crate::resource::title_stamp::word_published(buf, dev, size64) {
                    if let Some(k) = keys {
                        update_run_published(&k, buf, size, pub_lo, pub_hi, wg);
                    }
                    tag
                } else {
                    dev
                }
            } else {
                dev
            };
            memo.fixed(true);
            count(lean.counter(RUN_HIT));
            (dev, size, addr_word)
        }
        None => {
            count(lean.counter(WHOLE));
            let addr = crate::resource::stamp_device_address(buf, size64);
            let dev = if addr == buf && stamp::live_vulkan() { 0 } else { addr };
            census::note(lean.class(), buf, dev, size64);
            let len = super::stamp_room::stamped_len(Some(buf), dev, size);
            if len != size {
                memo.unclamped(size);
            }
            let (addr_word, published) = if fast_on && len == size && dev != 0 {
                match crate::resource::title_stamp::word_published(buf, dev, u64::from(len)) {
                    Some((tag, lo, hi, wg)) => (tag, Some((lo, hi, wg))),
                    None => (dev, None),
                }
            } else {
                (dev, None)
            };
            let keys_ok = if let (Some(k), true) = (keys, len == size) {
                build(k, buf, size, dev, lean.is_placed(), published)
            } else {
                false
            };
            if !(keys_ok && super::stamp_index::epoch() == since) {
                invalidate_scan_keys();
            }
            (dev, len, addr_word)
        }
    };
    memo.buffer(Some(buf), len, dev);
    Some(finish(slot, words, heap, &lean, (buf, dev, len), addr_word, since, Some(memo)))
}

/// Stamps the view `words` names into `slot` from the tables (the memo missed), or `None` to leave it to the whole
/// stamp.
#[cfg(test)]
pub(super) fn stamp(slot: u64, words: [u32; 3], heap: Option<usize>) -> Option<Stamp> {
    stamp_parsed(slot, words, heap, view(words).map(|(lean, _)| lean))
}

/// Whether the record is a placed view of a texture (its slot word is 0 while the image is still being made).
pub(super) fn placed_texture(words: [u32; 3]) -> bool {
    crate::descriptor::placed_record(words).is_some_and(|(id, at)| at != 0 && placed::lookup(id).is_none())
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
