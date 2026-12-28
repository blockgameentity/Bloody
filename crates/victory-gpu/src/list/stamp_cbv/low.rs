//! The views of a root table that lie in the title's low arena, stamped by arithmetic before the memo is asked
//! (`VICTORY_LOW_STAMP`, on by default, `=0` = off, runtime: no shader changes and no warm).
//!
//! In w361 ~99 % of the buffer and constant views that are really stamped name an address under 4 GiB, and that whole
//! arena is one import made in the first second ([`crate::resource::low_arena`]): the device address is the title
//! address plus a constant. The old way probes the memo for each of them (it is never there: a run answers before the
//! memo is filled), lists the slot as slow, and stamps it on its own. Here one walk over the table does them all, and the
//! batch scan is left with the slots between the first and the last other view, or with nothing.
//!
//! What is written, noted and marked is what the run hit of [`super::run_stamp_or_parse`] writes, notes and marks, but
//! for one thing: no tile promotion is asked for (`vram_tiles::maybe_request_promote`): a low tile would end the constant.
//!
//! **When a range is taken out after tables were stamped** (shadow, tile, retire, remap): the rule that was there.
//! Whoever changes a device address reports the range (`stamp_index::retired`), a mark of ours in it makes every cached
//! table stale (`take_unindexed` -> `bump_generation`), and the next bind stamps them again, now with the new pieces.
//! A change *during* the walk: the marks are set before the epoch and the table keys are read again, so either the
//! change finds the marks, or the walk finds the change and hands every slot to the old way.

use super::*;
use crate::resource::low_arena::{self, Pieces};

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests: called between the walk and its last check (a change that lands during a walk).
    pub(in crate::list) static TEST_RACE: Cell<Option<fn()>> = const { Cell::new(None) };
    /// Tests: `Some(on)` overrides `VICTORY_LOW_KEYS_FAST` on this thread.
    pub(in crate::list) static TEST_KEYS_FAST: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests: `Some(on)` overrides `VICTORY_STAMP_FAST` on this thread.
    pub(in crate::list) static TEST_STAMP_FAST: Cell<Option<bool>> = const { Cell::new(None) };
}

/// `VICTORY_STAMP_FAST=1` (default **off**; runtime, no warm): combines three low-overhead
/// table-stamp wins:
/// 1. Single-pass `stamp_cas::write_low_slot` (`cmpxchg16b` tail + batched `wrote_stamp_many`).
/// 2. Batched `table_shared::note_texture_keys` (one TLS borrow per table instead of per slot).
/// 3. Skip `low_pass`-completed slots directly inside `ahead::table_skip` and
///    `scan_batch_record_fast_skip_raw`, plus per-walk 4 KiB page dedup of `note_unindexed`.
#[inline]
pub(in crate::list) fn stamp_fast_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_STAMP_FAST.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("VICTORY_STAMP_FAST")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::LowStamp) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_LOW_STAMP").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// `VICTORY_LOW_KEYS_FAST` (default on; `=0` restores; runtime, no warm): a buffer SRV's table key is told with the shape the walk already
/// has, and the description is read for an alias only when the GPU may have written its address.
#[inline]
fn keys_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_KEYS_FAST.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_LOW_KEYS_FAST").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

const TABLES: usize = 0;
const WHOLE_TABLES: usize = 1;
const STAMPED: usize = 2;
const WRITTEN: usize = 3;
const LEFT: usize = 4;
const NO_HEAD: usize = 5;
const MOVED: usize = 6;
const LOOKED_UP: usize = 7;
const N: usize = 8;
/// `tables` walked, `whole_tables` nothing was left of, slots `stamped` here (`written`: their words differed), slots
/// `left` to the old way, `no_head`: tables whose first four slots do not prove a table, `moved`: a change landed during
/// the walk, `looked_up`: the pieces were read again because a generation moved.
const NAMES: [&str; N] = ["tables", "whole_tables", "stamped", "written", "left", "no_head", "moved", "looked_up"];
static TOTALS: [crate::sharded::Sharded; N] = [const { crate::sharded::Sharded::new() }; N];

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("low_stamp.{name}"), v.get()));
    }
}

struct Here {
    pieces: Pieces,
    keys: Option<Keys>,
    tally: [u32; N],
    /// Tables since the tally was added to the totals.
    pending: u32,
}

impl Here {
    fn count(&mut self) {
        self.pending += 1;
        if self.pending >= 256 {
            self.flush();
        }
    }

    #[cold]
    fn flush(&mut self) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
        self.pending = 0;
        for (total, n) in TOTALS.iter().zip(&mut self.tally) {
            total.add(u64::from(std::mem::take(n)));
        }
    }
}

thread_local! {
    static HERE: RefCell<Here> =
        const { RefCell::new(Here { pieces: Pieces::NONE, keys: None, tally: [0; N], pending: 0 }) };
}

/// Forgets this thread's pieces (tests).
#[cfg(test)]
pub(in crate::list) fn clear_low() {
    HERE.with(|h| h.borrow_mut().keys = None);
}

/// The counters so far, this thread's included (tests).
#[cfg(test)]
pub(in crate::list) fn low_totals() -> [u64; N] {
    HERE.with(|h| h.borrow_mut().flush());
    std::array::from_fn(|i| TOTALS[i].get())
}

/// What the walk leaves of a table.
pub(in crate::list) struct Rest {
    done: [u64; 4],
    /// Slots `first..end` hold every slot that is left (`first >= end`: none is).
    pub(in crate::list) first: usize,
    pub(in crate::list) end: usize,
    /// As `Scanned::len`: up to and including the slot that ended the table.
    pub(in crate::list) len: usize,
    pub(in crate::list) zeros: u64,
    pub(in crate::list) foreign: bool,
}

impl Rest {
    #[inline]
    pub(super) fn from_raw(done: [u64; 4], first: usize, end: usize, len: usize, zeros: u64, foreign: bool) -> Self {
        Self { done, first, end, len, zeros, foreign }
    }

    #[inline]
    pub(in crate::list) fn done(&self, slot: usize) -> bool {
        self.done[slot >> 6] >> (slot & 63) & 1 != 0
    }

    #[inline]
    pub(in crate::list) fn done_bits(&self) -> &[u64; 4] {
        &self.done
    }

    #[inline]
    fn leave(&mut self, slot: usize) {
        self.first = self.first.min(slot);
        self.end = slot + 1;
    }
}

/// Stamps the low views of the `max_slots` (at most 256) readable slots at `table`. `None`: nothing was done, the table
/// is the old way's (the switch, no low import, or its head does not prove that it is a table).
#[inline]
pub(in crate::list) fn low_pass(table: u64, max_slots: usize) -> Option<Rest> {
    if !enabled() || max_slots == 0 || max_slots > 256 {
        return None;
    }
    walk(table, max_slots)
}

/// Bytes `0..12` of slot `i`.
#[inline(always)]
fn words_of(table: u64, i: usize) -> [u32; 3] {
    // SAFETY: the callers' `i < max_slots`, and `max_slots` slots are readable (`max_slots_at`).
    unsafe { ((table + i as u64 * 32) as *const [u32; 3]).read_unaligned() }
}

fn walk(table: u64, max_slots: usize) -> Option<Rest> {
    #[cfg(target_arch = "x86_64")]
    if dxr_host_enabled() {
        return None;
    }
    if crate::resource::title_stamp::fast_enabled() {
        return None;
    }
    let (constants, placed_on) = (mode() == Mode::Front, placed_mode() == Mode::Front);
    // The scan's rule for "this is a table", as far as the words alone answer it.
    let head = (0..max_slots.min(4)).any(|i| {
        let w = words_of(table, i);
        w[0] == TAG && matches!(w[2] >> 30, 1 | 2)
    });
    HERE.with(|cell| {
        let here = &mut *cell.borrow_mut();
        if !head {
            here.tally[NO_HEAD] += 1;
            here.count();
            return None;
        }
        let since = super::super::stamp_index::epoch();
        let keys = Keys::now()?;
        if here.keys != Some(keys) {
            let pieces = low_arena::pieces();
            here.keys = None;
            if Keys::now() != Some(keys) {
                return None;
            }
            here.tally[LOOKED_UP] += 1;
            here.pieces = pieces;
            here.keys = Some(keys);
        }
        if here.pieces.len == 0 {
            return None;
        }
        let swizzled = component_mapping_enabled();
        let recording = super::super::table_shared::recording();
        let keys_fast = recording && keys_fast();
        let stamp_fast = stamp_fast_enabled();
        let free = super::super::heap_transient::all_unindexed(table, max_slots as u64);
        if let Some(res) = super::low_blood::try_walk(
            table,
            max_slots,
            &here.pieces,
            constants,
            placed_on,
            swizzled,
            recording,
            free,
        ) {
            return match res {
                Err(()) => {
                    here.tally[NO_HEAD] += 1;
                    here.count();
                    None
                }
                Ok((mut rest, stamped, written, left, bytes)) => {
                    #[cfg(test)]
                    if let Some(race) = TEST_RACE.with(Cell::take) {
                        race();
                    }
                    here.tally[TABLES] += 1;
                    if stamped != 0 {
                        if super::super::stamp_index::epoch() != since || Keys::now() != Some(keys) {
                            here.tally[MOVED] += 1;
                            here.count();
                            rest.done = [0; 4];
                            (rest.first, rest.end) = (0, rest.len - usize::from(rest.foreign));
                            return Some(rest);
                        }
                        crate::placement::note_stamps(u64::from(stamped), bytes);
                        here.tally[STAMPED] += stamped;
                        here.tally[WRITTEN] += written;
                    }
                    here.tally[LEFT] += left;
                    here.tally[WHOLE_TABLES] += u32::from(left == 0);
                    here.count();
                    Some(rest)
                }
            };
        }
        let mut rest = Rest { done: [0; 4], first: max_slots, end: 0, len: max_slots, zeros: 0, foreign: false };
        let (mut stamped, mut written, mut left, mut bytes) = (0u32, 0u32, 0u32, 0u64);
        let (mut wrote_events, mut wrote_bytes, mut wrote_at) = (0u64, 0u64, 0u64);
        let mut last_unidx_page = u64::MAX;
        let mut tex_keys = [(0usize, false); 16];
        let mut tex_keys_len = 0usize;
        for i in 0..max_slots {
            let slot = table + i as u64 * 32;
            let words = words_of(table, i);
            if words[0] != TAG {
                if words == [0; 3] {
                    rest.zeros += 1;
                    continue;
                }
                rest.len = i + 1;
                rest.foreign = true;
                break;
            }
            let lean = match words[2] >> 30 {
                1 if constants => crate::descriptor::constant_view(words)
                    .map(|(buf, size)| (buf, size, crate::list::stamp_view::cbv_stride(), LeanKind::Constant, false)),
                2 if placed_on => placed_low(words, swizzled),
                _ => None,
            };
            let at = lean.and_then(|(buf, size, word6, kind, volatile)| {
                Some((buf, size, word6, kind, volatile, here.pieces.device(buf, size)?))
            });
            let Some((buf, size, word6, kind, volatile, dev)) = at.filter(|_| free || !super::super::heap_transient::indexed(slot)) else {
                rest.leave(i);
                left += 1;
                continue;
            };
            match kind {
                LeanKind::PlacedUav => {
                    crate::phys::vram_tiles_wait::note_view(buf, u64::from(size));
                    crate::phys::vram_tiles::written::note_range(buf, u64::from(size));
                }
                LeanKind::PlacedSrv if stamp_fast && keys_fast => {
                    collect_keys_known(words, volatile, &mut tex_keys, &mut tex_keys_len);
                }
                LeanKind::PlacedSrv if keys_fast => note_keys_known(words, volatile),
                LeanKind::PlacedSrv if recording => note_keys(words),
                _ => {}
            }
            if stamp_fast {
                match stamp_cas::write_low_slot(slot, words, dev, size, word6) {
                    stamp_cas::LowWrite::Held => {
                        if words_of(table, i) != words {
                            rest.leave(i);
                            left += 1;
                            continue;
                        }
                    }
                    stamp_cas::LowWrite::Written(wb) => {
                        wrote_at = slot + 12;
                        wrote_events += 1;
                        wrote_bytes += wb;
                        written += 1;
                    }
                    stamp_cas::LowWrite::Unsealed => {
                        stamp::REFUSED_UNSEALED.fetch_add(1, Relaxed);
                        written += 1;
                    }
                    stamp_cas::LowWrite::Changed => {
                        rest.leave(i);
                        left += 1;
                        continue;
                    }
                }
                let page = buf >> 12;
                if page != last_unidx_page {
                    stamp_memo::note_unindexed(buf);
                    last_unidx_page = page;
                }
            } else {
                if !stamp_cas::holds(slot, dev, size, word6) {
                    // The title may have put another record there meanwhile, whose seal the write below would accept.
                    if words_of(table, i) != words {
                        rest.leave(i);
                        left += 1;
                        continue;
                    }
                    if !stamp::write_changed(slot, dev, size, word6) {
                        stamp::REFUSED_UNSEALED.fetch_add(1, Relaxed);
                    }
                    written += 1;
                } else if words_of(table, i) != words {
                    rest.leave(i);
                    left += 1;
                    continue;
                }
                stamp_memo::note_unindexed_range(buf, 1, 0);
            }
            census::note(if kind == LeanKind::Constant { census::Class::Constants } else { census::Class::Buffers }, buf, dev, u64::from(size));
            rest.done[i >> 6] |= 1 << (i & 63);
            stamped += 1;
            bytes += u64::from(size);
        }
        if tex_keys_len != 0 {
            super::super::table_shared::note_texture_keys(&tex_keys[..tex_keys_len]);
        }
        if wrote_events != 0 {
            crate::counters::memory::wrote_stamp_many(wrote_at, wrote_events, wrote_bytes);
        }
        #[cfg(test)]
        if let Some(race) = TEST_RACE.with(Cell::take) {
            race();
        }
        here.tally[TABLES] += 1;
        if stamped != 0 {
            if super::super::stamp_index::epoch() != since || Keys::now() != Some(keys) {
                // The marks are set, so a change from here on finds them; the one that landed is read by the old way.
                here.tally[MOVED] += 1;
                here.count();
                rest.done = [0; 4];
                (rest.first, rest.end) = (0, rest.len - usize::from(rest.foreign));
                return Some(rest);
            }
            crate::placement::note_stamps(u64::from(stamped), bytes);
            here.tally[STAMPED] += stamped;
            here.tally[WRITTEN] += written;
        }
        here.tally[LEFT] += left;
        here.tally[WHOLE_TABLES] += u32::from(left == 0);
        here.count();
        Some(rest)
    })
}

const TAG: u32 = 0x4549_5676;

/// The placed buffer view `words` names: address, size, word 6, which of the two it is and whether it is volatile.
#[inline(always)]
fn placed_low(words: [u32; 3], swizzled: bool) -> Option<(u64, u32, u32, LeanKind, bool)> {
    let (id, addr) = crate::descriptor::placed_record(words)?;
    // A high view is left without its shape being looked up (an offset is inside one resource).
    if addr == 0 || addr >> 32 != 0 {
        return None;
    }
    let shape = placed::lookup(id)?;
    if !shape.unordered && swizzled {
        return None;
    }
    let kind = if shape.unordered { LeanKind::PlacedUav } else { LeanKind::PlacedSrv };
    Some((addr.wrapping_add(shape.off), shape.size, shape.word6, kind, shape.volatile))
}

/// Buffers `note_keys_known` entries for one table-wide `table_shared::note_texture_keys` flush.
#[inline]
fn collect_keys_known(words: [u32; 3], volatile: bool, buf: &mut [(usize, bool); 16], len: &mut usize) {
    let Some((id, addr)) = crate::descriptor::placed_record(words) else { return };
    let owner = addr as usize;
    let push_key = |k: usize, buf: &mut [(usize, bool); 16], len: &mut usize| {
        if buf[..*len].iter().any(|&(seen, _)| seen == k) {
            return;
        }
        if *len == buf.len() {
            super::super::table_shared::note_texture_keys(&buf[..*len]);
            *len = 0;
        }
        buf[*len] = (k, volatile);
        *len += 1;
    };
    push_key(owner, buf, len);
    if crate::hazard::maybe_written(addr)
        && let Some(key) = placed::with_desc(id, |desc| crate::hazard::placed_owner(addr, desc))
        && key != owner
    {
        push_key(key, buf, len);
    }
}

/// [`note_keys`] for a record whose shape was just looked up. `placed_owner` answers `addr` itself for an address the GPU
/// did not write, so the description is read only for the others.
fn note_keys_known(words: [u32; 3], volatile: bool) {
    let Some((id, addr)) = crate::descriptor::placed_record(words) else { return };
    let owner = addr as usize;
    super::super::table_shared::note_texture(owner, volatile);
    if crate::hazard::maybe_written(addr)
        && let Some(key) = placed::with_desc(id, |desc| crate::hazard::placed_owner(addr, desc))
        && key != owner
    {
        super::super::table_shared::note_texture(key, volatile);
    }
}

/// The table cache's keys of a buffer SRV ([`super::finish`]).
fn note_keys(words: [u32; 3]) {
    let Some((id, addr)) = crate::descriptor::placed_record(words) else { return };
    let Some(volatile) = placed::lookup(id).map(|s| s.volatile) else { return };
    let owner = addr as usize;
    super::super::table_shared::note_texture(owner, volatile);
    if let Some(key) = placed::with_desc(id, |desc| crate::hazard::placed_owner(addr, desc))
        && key != owner
    {
        super::super::table_shared::note_texture(key, volatile);
    }
}

#[cfg(test)]
#[path = "../stamp_low_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../stamp_low_bench.rs"]
mod bench;
