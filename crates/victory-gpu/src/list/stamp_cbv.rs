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

/// What a run's answers hold under: all of it unchanged since the run was found.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Keys {
    /// Mirror table generation plus the import retire generation (`stamp_memo::gens_now`).
    gens: u64,
    imports: u64,
    tiles_gen: u64,
    /// Bit 0: `tiles_on`, bit 1: `live`.
    flags: u8,
}

impl Keys {
    #[inline]
    fn tiles_on(self) -> bool {
        self.flags & KEY_TILES_ON != 0
    }

    /// `None` while a tile map is being published or a coherence observer wants every stamp (the old path).
    #[inline]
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
        let mut flags = 0;
        if tiles_on {
            flags |= KEY_TILES_ON;
            if crate::phys::vram_tiles::live() {
                flags |= KEY_LIVE;
            }
        }
        Some(Keys { gens: stamp_memo::gens_now(), imports, tiles_gen, flags })
    }
}

const SCAN_OUTSIDE: u8 = 0;
const SCAN_EMPTY: u8 = 1;
const SCAN_VALID: u8 = 2;

const EMPTY_KEYS: Keys = Keys { gens: 0, imports: 0, tiles_gen: 0, flags: 0 };

struct ScanCache {
    state: Cell<u8>,
    since: Cell<u64>,
    keys: Cell<Keys>,
}

impl ScanCache {
    const fn new() -> Self {
        Self { state: Cell::new(SCAN_OUTSIDE), since: Cell::new(0), keys: Cell::new(EMPTY_KEYS) }
    }
}

thread_local! {
    static SCAN_CACHE: ScanCache = const { ScanCache::new() };
}

/// Scopes a cached `(since, Keys)` snapshot for the duration of a single root-table scan.
/// Avoids copying 48-byte `Keys` on enter/drop in the common non-nested case.
pub(super) struct ScanGuard {
    prev_state: u8,
    prev_since: u64,
    prev_keys: Keys,
}

impl ScanGuard {
    #[inline]
    pub(super) fn enter() -> Self {
        SCAN_CACHE.with(|c| {
            let prev_state = c.state.get();
            c.state.set(SCAN_EMPTY);
            if prev_state == SCAN_VALID {
                Self { prev_state, prev_since: c.since.get(), prev_keys: c.keys.get() }
            } else {
                Self { prev_state, prev_since: 0, prev_keys: EMPTY_KEYS }
            }
        })
    }
}

impl Drop for ScanGuard {
    #[inline]
    fn drop(&mut self) {
        let prev_state = self.prev_state;
        let prev_since = self.prev_since;
        let prev_keys = self.prev_keys;
        SCAN_CACHE.with(|c| {
            if prev_state == SCAN_VALID {
                c.since.set(prev_since);
                c.keys.set(prev_keys);
            }
            c.state.set(prev_state);
        });
    }
}

/// Invalidates the cached table-scan `(since, Keys)` after a slow path that may mutate imports,
/// mirrors, or tile state.
#[inline]
pub(super) fn invalidate_scan_keys() {
    SCAN_CACHE.with(|c| {
        if c.state.get() == SCAN_VALID {
            c.state.set(SCAN_EMPTY);
        }
    });
}

#[inline]
fn scan_keys_and_epoch() -> Option<(Keys, u64)> {
    SCAN_CACHE.with(|c| match c.state.get() {
        SCAN_VALID => Some((c.keys.get(), c.since.get())),
        SCAN_EMPTY => {
            let since = super::stamp_index::epoch();
            let k = Keys::now()?;
            c.keys.set(k);
            c.since.set(since);
            c.state.set(SCAN_VALID);
            Some((k, since))
        }
        _ => {
            let since = super::stamp_index::epoch();
            let k = Keys::now()?;
            Some((k, since))
        }
    })
}

/// Title addresses `lo..hi` map to `device + (address - lo)` and have `hi - address` bytes of room, under `keys`.
/// When `pub_lo < pub_hi` and `win_gen == title_stamp::windows_gen()`, granules `pub_lo..pub_hi` are already
/// published into `title_pages` and free of device-local windows.
#[derive(Clone, Copy)]
pub(super) struct KeysOut(Keys);

#[derive(Clone, Copy)]
struct Run {
    lo: u64,
    hi: u64,
    device: u64,
    pub_lo: u64,
    pub_hi: u64,
    win_gen: u64,
    keys: Keys,
}

const EMPTY_RUN: Run = Run {
    lo: 0,
    hi: 0,
    device: 0,
    pub_lo: 0,
    pub_hi: 0,
    win_gen: 0,
    keys: Keys { gens: 0, imports: 0, tiles_gen: 0, flags: 0 },
};
const RUNS: usize = 8;
const TALLIES: usize = 13;
const FLUSH_AT: u32 = 512;

struct RunCache {
    runs: [Run; RUNS],
    len: usize,
}

impl RunCache {
    const fn new() -> Self {
        Self { runs: [EMPTY_RUN; RUNS], len: 0 }
    }
}

struct Tally {
    counts: [Cell<u32>; TALLIES],
}

impl Tally {
    const fn new() -> Self {
        Self { counts: [const { Cell::new(0) }; TALLIES] }
    }

    #[cfg(test)]
    fn flush_to(&mut self, totals: &[crate::sharded::Sharded; TALLIES]) {
        for (i, c) in self.counts.iter().enumerate() {
            let n = c.get();
            if n != 0 {
                totals[i].add(u64::from(n));
                c.set(0);
            }
        }
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        let mut any = false;
        for (i, c) in self.counts.iter().enumerate() {
            let n = c.get();
            if n != 0 {
                if !any {
                    register_counters();
                    any = true;
                }
                TOTALS[i].add(u64::from(n));
                c.set(0);
            }
        }
    }
}

thread_local! {
    static RUNS_HERE: RefCell<RunCache> = const { RefCell::new(RunCache::new()) };
    static TALLY: Tally = const { Tally::new() };
}

/// Forgets this thread's runs (tests).
#[cfg(test)]
pub(super) fn clear() {
    RUNS_HERE.with(|r| *r.borrow_mut() = RunCache::new());
}

static TOTALS: [crate::sharded::Sharded; TALLIES] = [const { crate::sharded::Sharded::new() }; TALLIES];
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
        out.push((format!("cbv_fast.{name}"), v.get()));
    }
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[cold]
fn flush_tally(i: usize, n: u32) {
    register_counters();
    TOTALS[i].add(u64::from(n));
}

/// Counted in this thread and flushed into the sharded counter every `FLUSH_AT` or on thread exit.
#[inline]
fn count(i: usize) {
    let _ = TALLY.try_with(|t| {
        let n = t.counts[i].get() + 1;
        if n < FLUSH_AT {
            t.counts[i].set(n);
            return;
        }
        t.counts[i].set(0);
        flush_tally(i, n);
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
    TALLY.with(|t| std::array::from_fn(|i| TOTALS[i].get() + u64::from(t.counts[i].get())))
}

/// The device address of `buf` when a run of this thread holds `buf..buf + size` under `keys`.
#[inline]
fn lookup(keys: &Keys, buf: u64, size: u32) -> Option<u64> {
    lookup_tagged(keys, buf, size, 0, false).map(|(dev, _)| dev)
}

/// Like [`lookup`], also returning the tagged title address when `fast_on` and the run's published
/// granule span already covers `buf..buf + size` at `win_gen`.
#[inline]
fn lookup_tagged(keys: &Keys, buf: u64, size: u32, win_gen: u64, fast_on: bool) -> Option<(u64, Option<u64>)> {
    let end = buf.checked_add(u64::from(size.max(1)))?;
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        if len == 0 {
            return None;
        }
        let r0 = &c.runs[0];
        if r0.lo <= buf && end <= r0.hi && r0.keys == *keys {
            let dev = r0.device + (buf - r0.lo);
            let tag = (fast_on && r0.pub_lo <= buf && end <= r0.pub_hi && r0.win_gen == win_gen)
                .then_some(victory_shader::emit::TITLE_ADDR_TAG | (buf - victory_shader::emit::TITLE_WINDOW_BASE));
            return Some((dev, tag));
        }
        for i in 1..len {
            let r = &c.runs[i];
            if r.lo <= buf && end <= r.hi && r.keys == *keys {
                let dev = r.device + (buf - r.lo);
                let tag = (fast_on && r.pub_lo <= buf && end <= r.pub_hi && r.win_gen == win_gen)
                    .then_some(victory_shader::emit::TITLE_ADDR_TAG | (buf - victory_shader::emit::TITLE_WINDOW_BASE));
                c.runs.swap(0, i);
                return Some((dev, tag));
            }
        }
        None
    })
}

/// Extends (or replaces) the published granule span on the active run covering `buf..buf + size` after
/// `title_stamp::word_published` succeeded.
fn update_run_published(keys: &Keys, buf: u64, size: u32, pub_lo: u64, pub_hi: u64, win_gen: u64) {
    let Some(end) = buf.checked_add(u64::from(size.max(1))) else { return };
    if Keys::now() != Some(*keys) || crate::resource::title_stamp::windows_gen() != win_gen {
        return;
    }
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        for r in &mut c.runs[..len] {
            if r.lo <= buf && end <= r.hi && r.keys == *keys {
                let clo = pub_lo.max(r.lo);
                let chi = pub_hi.min(r.hi);
                if clo >= chi {
                    return;
                }
                if r.win_gen == win_gen && r.pub_lo < r.pub_hi {
                    if clo <= r.pub_hi && chi >= r.pub_lo {
                        r.pub_lo = r.pub_lo.min(clo);
                        r.pub_hi = r.pub_hi.max(chi);
                    } else {
                        r.pub_lo = clo;
                        r.pub_hi = chi;
                    }
                } else {
                    r.pub_lo = clo;
                    r.pub_hi = chi;
                    r.win_gen = win_gen;
                }
                return;
            }
        }
    });
}

/// Snapshot `(keys, since, win_gen)` for `table_cache`'s Stage 2b fast-skip loop.
#[inline]
pub(super) fn scan_fast_keys() -> Option<(KeysOut, u64, u64)> {
    let (keys, since) = scan_keys_and_epoch()?;
    let win_gen = crate::resource::title_stamp::windows_gen();
    Some((KeysOut(keys), since, win_gen))
}

/// Returns `false` if imports, mirrors, tiles, or device-local windows changed since [`scan_fast_keys`].
#[inline]
pub(super) fn scan_fast_valid(keys: KeysOut, since: u64, win_gen: u64) -> bool {
    super::stamp_index::epoch() == since
        && Keys::now() == Some(keys.0)
        && crate::resource::title_stamp::windows_gen() == win_gen
}

/// Whether `title..title + size` lies inside a published, window-free granule span of a run under `keys`.
#[inline]
fn run_covers_tagged(keys: &Keys, title: u64, size: u32, win_gen: u64) -> bool {
    let Some(end) = title.checked_add(u64::from(size.max(1))) else { return false };
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        if len == 0 {
            return false;
        }
        let r0 = &c.runs[0];
        if r0.pub_lo <= title && end <= r0.pub_hi && r0.win_gen == win_gen && r0.keys == *keys {
            return true;
        }
        for i in 1..len {
            let r = &c.runs[i];
            if r.pub_lo <= title && end <= r.pub_hi && r.win_gen == win_gen && r.keys == *keys {
                c.runs.swap(0, i);
                return true;
            }
        }
        false
    })
}

/// Stage 2b (`VICTORY_TITLE_ADDR_FAST=1`): returns `true` if the sealed, already-tagged root-table slot
/// at `slot_addr` is covered by a current published `stamp_cbv::Run`, skipping memo, CAS, and `stamp_index`.
#[inline]
pub(super) fn fast_skip_tagged(slot_addr: u64, words: [u32; 3], keys: KeysOut, win_gen: u64) -> bool {
    use std::sync::atomic::{AtomicU32, Ordering::Acquire};
    use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_SPAN_BITS, TITLE_WINDOW_BASE};
    let kind = words[2] >> 30;
    let tiles_on = keys.0.tiles_on();
    if kind == 0 && tiles_on {
        return false;
    }
    if super::heap_transient::indexed(slot_addr) {
        return false;
    }
    // SAFETY: `slot_addr..slot_addr + 32` is readable (`max_slots_at`); read `+12..+32` together.
    let tail = unsafe { ((slot_addr + 12) as *const [u32; 5]).read_unaligned() };
    if (tail[2] & 0x8000_0000) == 0 || tail[4] != super::stamp::seal_of(words[1], words[2]) {
        return false;
    }
    // Re-check generation word after tail load (matching `stamp_cas::holds` ordering).
    // SAFETY: `slot_addr + 8` is 4-byte aligned inside the readable 32-byte slot.
    let w8_now = if (slot_addr + 8).is_multiple_of(4) {
        unsafe { AtomicU32::from_ptr((slot_addr + 8) as *mut u32).load(Acquire) }
    } else {
        unsafe { ((slot_addr + 8) as *const u32).read_unaligned() }
    };
    if w8_now != words[2] {
        return false;
    }
    let size = tail[0];
    let w16 = u64::from(tail[1]) | (u64::from(tail[2]) << 32);
    let off = w16 & !TITLE_ADDR_TAG;
    if off >> TITLE_SPAN_BITS != 0 {
        return false;
    }
    let title = TITLE_WINDOW_BASE + off;
    if !run_covers_tagged(&keys.0, title, size, win_gen) {
        return false;
    }
    match kind {
        1 => {
            if crate::descriptor::constant_view(words) != Some((title, size))
                || tail[3] != super::stamp_view::cbv_stride()
            {
                return false;
            }
        }
        2 => {
            let recording = super::table_shared::recording();
            if recording || tiles_on {
                let Some((id, addr)) = crate::descriptor::placed_record(words) else { return false };
                if addr == 0 {
                    return false;
                }
                let Some(shape) = placed::lookup(id) else { return false };
                if addr.wrapping_add(shape.off) != title || shape.size != size || tail[3] != shape.word6 {
                    return false;
                }
                if shape.unordered {
                    if tiles_on {
                        let _phase = super::stamp_stall::table_phase(super::stamp_stall::Phase::Written, title);
                        let len = u64::from(size).max(1);
                        crate::phys::vram_tiles_wait::note_view(title, len);
                        crate::phys::vram_tiles::written::note_range(title, len);
                    }
                } else if recording {
                    let owner = addr as usize;
                    super::table_shared::note_texture(owner, shape.volatile);
                    let owner_key = placed::with_desc(id, |desc| crate::hazard::placed_owner(addr, desc));
                    if let Some(key) = owner_key
                        && key != owner
                    {
                        super::table_shared::note_texture(key, shape.volatile);
                    }
                }
            }
        }
        _ => {}
    }
    // Keep `UNINDEXED` accurate for `table_shared` invalidation on import retire (1 Acquire load in steady state).
    super::stamp_memo::note_unindexed_range(title, 1, 0);
    true
}

/// Starts a run from the answers the tables just gave for `buf..buf + size` (`dev`), when `keys` still hold.
/// Returns `true` if `Keys::now() == Some(keys)` was verified.
fn build(keys: Keys, buf: u64, size: u32, dev: u64, placed: bool, published: Option<(u64, u64, u64)>) -> bool {
    if dev == 0 || dev == buf || size == 0 {
        return false;
    }
    let Some(span) = crate::resource::host_span(buf, u64::from(size)) else { return false };
    if span.device + (buf - span.start) != dev {
        return false;
    }
    let Some(room_end) = crate::resource::device_room_end(buf, dev) else { return false };
    let hi = span.end.min(room_end);
    if hi <= buf || Keys::now() != Some(keys) {
        return false;
    }
    let (pub_lo, pub_hi, win_gen) = match published {
        Some((lo, p_hi, wg)) if crate::resource::title_stamp::windows_gen() == wg => {
            let clo = lo.max(span.start);
            let chi = p_hi.min(hi);
            if clo < chi { (clo, chi, wg) } else { (0, 0, 0) }
        }
        _ => (0, 0, 0),
    };
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let entry = Run { lo: span.start, hi, device: span.device, pub_lo, pub_hi, win_gen, keys };
        let len = c.len;
        if let Some(at) = (0..len).find(|&i| c.runs[i].lo == span.start) {
            let prev = c.runs[at];
            let mut merged = entry;
            if pub_lo < pub_hi && prev.keys == keys && prev.win_gen == win_gen && prev.pub_lo < prev.pub_hi
                && pub_lo <= prev.pub_hi && pub_hi >= prev.pub_lo
            {
                merged.pub_lo = prev.pub_lo.min(pub_lo);
                merged.pub_hi = prev.pub_hi.max(pub_hi);
            }
            c.runs[at] = merged;
            if at > 0 {
                c.runs.swap(0, at);
            }
        } else if len < RUNS {
            c.runs[len] = entry;
            if len > 0 {
                c.runs.swap(0, len);
            }
            c.len = len + 1;
        } else {
            // Prefer replacing a stale run from an older key generation; otherwise evict the tail.
            let victim = (0..RUNS).rev().find(|&i| c.runs[i].keys != keys).unwrap_or(RUNS - 1);
            c.runs[victim] = entry;
            c.runs[..=victim].rotate_right(1);
        }
    });
    count(if placed { PLACED + RUN_BUILT } else { RUN_BUILT });
    true
}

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
