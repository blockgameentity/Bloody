//! What a tile's demotion or snapshot waits for (`VICTORY_VRAM_TILES_WAIT_EXACT`).
//!
//! A readback of a tile's VRAM must see every GPU write issued before it. `Mover::wait_gpu` made that
//! sure by waiting for the newest submission of *both* lanes, so a tile read on the title's submitting
//! thread (or the fault service) stalled until the whole GPU had drained (w92: `t.timeline_wait.devmem-svc`
//! 16,360 waits, 33.3 s). A reader needs no wait here: the sparse window orders rebinds and unbinds after
//! the submissions that can still read a page (`vram_sparse::register_order`, `unbind_mark`). Only
//! writers matter, and only those that can name *this* tile.
//!
//! Modes (`VICTORY_VRAM_TILES_WAIT_EXACT`):
//! - `0`: the old full wait.
//! - `1` (default, **sound**): a submission issued before the tile was made (`TileState::born`, the
//!   newest issued value of each lane at that moment) cannot hold the tile's sparse address, so a lane
//!   with nothing issued since is not waited for.
//! - `2` (opt-in): additionally waits only for the in-flight submissions whose *declared* writes overlap
//!   the tile (per-use ranges recorded by the lists, `record_list`; carried to the value by
//!   [`carry`] and [`on_issued`]). An undeclared writer is missed, so this is an assumption about the
//!   write declarations (compute roots, copy destinations, indirect arguments, deferred writes), not a
//!   proof; a tile overlapped by a UAV *view* anywhere (`note_view`, persistent through heaps) and
//!   any submission with no declaration (`Writes::Opaque`) fall back to mode 1 / the newest value.
//! - `check`: plans like `2`, counts what it would have saved, and still waits for everything.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;

#[path = "vram_tiles_wait_fast.rs"]
mod fast_hub;

/// Timeline values per lane: `[graphics, compute]`.
pub(crate) type Lanes = [u64; 2];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Bound,
    Ledger,
    Check,
}

/// Whether `VICTORY_FAULT_FAST_V2` is active (default off; `1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn fast_v2_enabled() -> bool {
    #[cfg(test)]
    match FAST_V2_FORCE.load(Relaxed) { 1 => return true, 2 => return false, _ => {} }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Acquire) { 2 => true, 1 => false, _ => init_fast_v2(&ON) }
}

/// Test hook for `VICTORY_FAULT_FAST_V2`: 0 = env decides, 1 = forced on, 2 = forced off.
#[cfg(test)]
pub(crate) static FAST_V2_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub(crate) fn parse_switch(v: Option<&str>) -> bool {
    matches!(v.map(str::trim).map(str::to_ascii_lowercase).as_deref(), Some("1" | "on" | "true"))
}

#[cold]
fn init_fast_v2(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = parse_switch(std::env::var("VICTORY_FAULT_FAST_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Release);
    on
}

#[inline]
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match MODE.load(Relaxed) {
        1 => Mode::Off,
        2 => Mode::Bound,
        3 => Mode::Ledger,
        4 => Mode::Check,
        _ => init_mode(&MODE),
    }
}

#[cold]
fn init_mode(slot: &std::sync::atomic::AtomicU8) -> Mode {
    let m = mode_for_with(
        std::env::var("VICTORY_VRAM_TILES_WAIT_EXACT").ok().as_deref(),
        fast_v2_enabled(),
    );
    let code = match m {
        Mode::Off => 1,
        Mode::Bound => 2,
        Mode::Ledger => 3,
        Mode::Check => 4,
    };
    slot.store(code, Relaxed);
    m
}

fn mode_for_with(v: Option<&str>, fast_v2: bool) -> Mode {
    match v {
        Some("0" | "off") => Mode::Off,
        Some("2") => Mode::Ledger,
        Some("check") => Mode::Check,
        _ if fast_v2 => Mode::Ledger,
        _ => Mode::Bound,
    }
}

#[cfg(test)]
fn mode_for(v: Option<&str>) -> Mode {
    mode_for_with(v, false)
}

/// Clamps per-lane timeline targets to `0` when the GPU has already completed them.
#[inline]
pub(crate) fn clamp_completed(target: Lanes, completed: Lanes) -> Lanes {
    [0, 1].map(|l| if target[l] > completed[l] { target[l] } else { 0 })
}

/// Whether lists must report their writes and submissions carry them.
#[inline]
pub(crate) fn ledger_on() -> bool {
    matches!(mode(), Mode::Ledger | Mode::Check)
}

/// The writes of one submission: ranges of title addresses (sorted, merged), or unknown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Writes {
    Opaque,
    Ranges(Vec<(u64, u64)>),
}

impl Writes {
    pub(crate) fn of(mut ranges: Vec<(u64, u64)>) -> Writes {
        ranges.retain(|r| r.1 != 0);
        ranges.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (s, l) in ranges {
            match out.last_mut() {
                Some(last) if s <= last.0 + last.1 => last.1 = last.1.max(s + l - last.0),
                _ => out.push((s, l)),
            }
        }
        Writes::Ranges(out)
    }

    /// Whether a write may land in `va .. va + GRANULE`.
    fn hits(&self, va: u64) -> bool {
        match self {
            Writes::Opaque => true,
            Writes::Ranges(r) => {
                let end = va + GRANULE;
                let i = r.partition_point(|&(s, l)| s + l <= va);
                r.get(i).is_some_and(|&(s, _)| s < end)
            }
        }
    }

    pub(super) fn hits_any(&self, vas: &[u64]) -> bool {
        match self {
            Writes::Opaque => true,
            Writes::Ranges(r) if r.is_empty() => false,
            Writes::Ranges(_) => vas.iter().any(|&va| self.hits(va)),
        }
    }
}

struct Batch {
    lane: usize,
    value: u64,
    writes: Writes,
}

/// Most UAV-view ranges kept before every tile counts as viewed.
const VIEWS_MOST: usize = 32_768;

/// The in-flight submissions with their declared writes, and the ranges any UAV view named.
#[derive(Default)]
pub(crate) struct Ledger {
    batches: VecDeque<Batch>,
    pruned: fast_hub::PrunedRing,
    views: BTreeMap<u64, u64>,
    all_views: bool,
}

/// What a tile needs: the newest value of each lane that may have written it.
pub(crate) struct Target {
    pub lanes: Lanes,
    /// Planned from declared writes (mode 2); else only the `born` bound.
    pub tracked: bool,
}

impl Ledger {
    pub(crate) fn on_issued(&mut self, lane: usize, value: u64, writes: Writes) {
        self.batches.push_back(Batch { lane, value, writes });
    }

    /// Submissions the GPU finished are no writers in flight any more.
    /// Finished non-empty range batches move into [`fast_hub::PrunedRing`] so `written_since`
    /// keeps exact range precision after completion advances past `since_issued`.
    pub(crate) fn prune(&mut self, completed: Lanes) {
        let mut i = 0;
        while i < self.batches.len() {
            if self.batches[i].value <= completed[self.batches[i].lane] {
                if let Some(b) = self.batches.remove(i) {
                    self.pruned.push(b.lane, b.value, b.writes);
                }
            } else {
                i += 1;
            }
        }
        self.pruned.mark_pruned(completed);
    }

    pub(crate) fn note_view(&mut self, start: u64, len: u64) {
        if len == 0 || self.all_views {
            return;
        }
        let (mut s, mut e) = fast_hub::align_view_range(start, len, GRANULE);
        // Merge with whatever it touches.
        let touching: smallvec::SmallVec<[u64; 8]> =
            self.views.range(..=e).rev().take_while(|&(_, &ve)| ve >= s).map(|(&vs, _)| vs).collect();
        for vs in touching {
            let ve = self.views.remove(&vs).unwrap_or(vs);
            s = s.min(vs);
            e = e.max(ve);
        }
        self.views.insert(s, e);
        if self.views.len() > VIEWS_MOST {
            self.all_views = true;
            self.views.clear();
            fast_hub::VIEWS_OVERFLOWED.store(1, Relaxed);
        }
    }

    fn viewed(&self, va: u64) -> bool {
        self.all_views
            || self.views.range(..va + GRANULE).next_back().is_some_and(|(_, &e)| e > va)
    }

    /// The wait one tile (its alias granules `vas`) needs, never later than `issued` and never for
    /// a value at or before `born` or `completed` (when `clamp_done` is set, also clamps `bound`).
    pub(crate) fn target_with_clamp(
        &self,
        ledger: bool,
        clamp_done: bool,
        born: Lanes,
        vas: &[u64],
        issued: Lanes,
        completed: Lanes,
    ) -> Target {
        let raw_bound = [0, 1].map(|l| if issued[l] > born[l] { issued[l] } else { 0 });
        let bound = if clamp_done { clamp_completed(raw_bound, completed) } else { raw_bound };
        if !ledger || vas.is_empty() || vas.iter().any(|&va| self.viewed(va)) {
            return Target { lanes: bound, tracked: false };
        }
        let mut lanes = [0u64; 2];
        for b in &self.batches {
            let l = b.lane;
            if b.value <= born[l] || b.value <= completed[l] || b.value > issued[l] || b.value <= lanes[l] {
                continue;
            }
            if vas.iter().any(|&va| b.writes.hits(va)) {
                lanes[l] = b.value;
            }
        }
        Target { lanes, tracked: true }
    }

    /// Backwards-compatible wrapper used by existing unit tests.
    #[cfg(test)]
    pub(crate) fn target(&self, ledger: bool, born: Lanes, vas: &[u64], issued: Lanes, completed: Lanes) -> Target {
        self.target_with_clamp(ledger, false, born, vas, issued, completed)
    }

    /// Returns `true` if any submission issued strictly after `since_issued` may have written `vas`.
    /// Uses [`fast_hub::PrunedRing`] so pruned unrelated batches do not force false staleness.
    pub(crate) fn written_since(&self, vas: &[u64], since_issued: Lanes, completed: Lanes) -> bool {
        fast_hub::WRITTEN_SINCE_CALLS.fetch_add(1, Relaxed);
        if vas.is_empty() || vas.iter().any(|&va| self.viewed(va)) {
            fast_hub::WRITTEN_SINCE_VIEWED.fetch_add(1, Relaxed);
            return true;
        }
        if self.pruned.may_have_written(vas, since_issued, completed) {
            return true;
        }
        if self.batches.iter().any(|b| b.value > since_issued[b.lane] && b.writes.hits_any(vas)) {
            fast_hub::WRITTEN_SINCE_BATCH_HIT.fetch_add(1, Relaxed);
            return true;
        }
        fast_hub::WRITTEN_SINCE_CLEAN.fetch_add(1, Relaxed);
        false
    }
}

static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Ledger) -> R) -> R {
    f(LEDGER.lock().get_or_insert_with(Ledger::default))
}

/// Declared writes of a list so far (`Opaque` once it declared more than [`LIST_MOST`] ranges).
const LIST_MOST: usize = 1 << 15;

#[derive(Default)]
struct ListWrites {
    ranges: Vec<(u64, u64)>,
    opaque: bool,
}

static LISTS: Mutex<Option<FxHashMap<usize, ListWrites>>> = Mutex::new(None);
static LISTS_NONEMPTY: AtomicBool = AtomicBool::new(false);

/// A list recorded writes to these title ranges (a dispatch's UAVs, a copy destination, indirect
/// arguments, a deferred write). Kept until the list resets: a bundle submitted twice carries them twice.
pub(crate) fn record_list(list: usize, ranges: &[(u64, u64)]) {
    if !ledger_on() || ranges.is_empty() || ranges.iter().all(|r| r.1 == 0) {
        return;
    }
    let mut g = LISTS.lock();
    let w = g.get_or_insert_with(FxHashMap::default).entry(list).or_default();
    LISTS_NONEMPTY.store(true, Release);
    if w.opaque {
        return;
    }
    for &r in ranges {
        if r.1 != 0 && w.ranges.last() != Some(&r) {
            w.ranges.push(r);
        }
    }
    if w.ranges.len() > LIST_MOST {
        w.ranges = Vec::new();
        w.opaque = true;
    }
}

/// The list was reset: its declarations go with the recording.
pub(crate) fn forget_list(list: usize) {
    if ledger_on()
        && LISTS_NONEMPTY.load(Acquire)
        && let Some(m) = LISTS.lock().as_mut()
    {
        m.remove(&list);
        if m.is_empty() {
            LISTS_NONEMPTY.store(false, Release);
        }
    }
}

/// The writes of a submission of `lists`, at its call. `None` when the ledger is off.
pub(crate) fn of_lists(lists: impl Iterator<Item = usize>) -> Option<Writes> {
    if !ledger_on() {
        return None;
    }
    if !LISTS_NONEMPTY.load(Acquire) {
        return Some(Writes::Ranges(Vec::new()));
    }
    let mut all = Vec::new();
    let g = LISTS.lock();
    if let Some(m) = g.as_ref() {
        for l in lists {
            if let Some(w) = m.get(&l) {
                if w.opaque {
                    return Some(Writes::Opaque);
                }
                all.extend_from_slice(&w.ranges);
            }
        }
    }
    Some(Writes::of(all))
}

/// A UAV view over title memory exists (persistent: any later submission may write through it).
pub(crate) fn note_view(start: u64, len: u64) {
    if ledger_on() {
        with(|l| l.note_view(start, len));
    }
}

thread_local! {
    static CARRY: RefCell<Option<Writes>> = const { RefCell::new(None) };
}

/// Around one submission's execution: what it writes, for [`on_issued`] on this thread. `None` clears.
pub(crate) fn carry(w: Option<Writes>) {
    if ledger_on() {
        CARRY.with(|c| *c.borrow_mut() = w);
    }
}

/// A ring submission got `value` on a lane (called before the lane's issued value moves).
pub(crate) fn on_issued(compute: bool, value: u64) {
    if !ledger_on() {
        return;
    }
    let writes = CARRY.with(|c| c.borrow().clone()).unwrap_or(Writes::Opaque);
    with(|l| l.on_issued(usize::from(compute), value, writes));
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static UNTRACKED: AtomicU64 = AtomicU64::new(0);
static CUT: AtomicU64 = AtomicU64::new(0);
static NOTHING: AtomicU64 = AtomicU64::new(0);
static DRAINED: AtomicU64 = AtomicU64::new(0);
static LAG_FULL: AtomicU64 = AtomicU64::new(0);
static LAG_EXACT: AtomicU64 = AtomicU64::new(0);

static FAST_V2_READONLY_SNAPSHOT_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAST_V2_READONLY_DEMOTE_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAST_V2_COMPLETED_SKIPS: AtomicU64 = AtomicU64::new(0);
static FAST_V2_EXACT_LEDGER_WAITS: AtomicU64 = AtomicU64::new(0);
static FAST_V2_EXACT_SAVED: AtomicU64 = AtomicU64::new(0);
static FAST_V2_STALE_AVOIDED: AtomicU64 = AtomicU64::new(0);
static FAST_V2_UNLOCKED_RETRIES: AtomicU64 = AtomicU64::new(0);
static FAST_V2_GATED_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[inline] pub(crate) fn note_readonly_snapshot_skip() { FAST_V2_READONLY_SNAPSHOT_SKIPS.fetch_add(1, Relaxed); }
#[inline] pub(crate) fn note_readonly_demote_skip() { FAST_V2_READONLY_DEMOTE_SKIPS.fetch_add(1, Relaxed); }
#[inline] pub(crate) fn note_completed_skip() { FAST_V2_COMPLETED_SKIPS.fetch_add(1, Relaxed); }
#[inline] pub(crate) fn note_stale_avoided() { FAST_V2_STALE_AVOIDED.fetch_add(1, Relaxed); }
#[inline] pub(crate) fn note_unlocked_retry() { FAST_V2_UNLOCKED_RETRIES.fetch_add(1, Relaxed); }
#[inline] pub(crate) fn note_gated_fallback() { FAST_V2_GATED_FALLBACKS.fetch_add(1, Relaxed); }

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("calls", &CALLS),
        ("untracked", &UNTRACKED),
        ("cut", &CUT),
        ("nothing_to_wait", &NOTHING),
        ("already_complete", &DRAINED),
        ("lag_full", &LAG_FULL),
        ("lag_exact", &LAG_EXACT),
        ("fault_wait_timeouts", &fast_hub::FAULT_WAIT_TIMEOUTS),
    ] {
        out.push((format!("tiles_wait.{n}"), v.load(Relaxed)));
    }
    out.push(("fault_fast_v2.on".into(), u64::from(fast_v2_enabled())));
    for (n, v) in [
        ("readonly_snapshot_skips", &FAST_V2_READONLY_SNAPSHOT_SKIPS),
        ("readonly_demote_skips", &FAST_V2_READONLY_DEMOTE_SKIPS),
        ("completed_skips", &FAST_V2_COMPLETED_SKIPS),
        ("exact_ledger_waits", &FAST_V2_EXACT_LEDGER_WAITS),
        ("exact_wait_saved", &FAST_V2_EXACT_SAVED),
        ("stale_avoided", &FAST_V2_STALE_AVOIDED),
        ("unlocked_retries", &FAST_V2_UNLOCKED_RETRIES),
        ("gated_fallbacks", &FAST_V2_GATED_FALLBACKS),
    ] {
        out.push((format!("fault_fast_v2.{n}"), v.load(Relaxed)));
    }
    let (entries, overflow) = LEDGER.lock().as_ref().map_or((0, 0), |l| (l.views.len() as u64, u64::from(l.all_views)));
    out.push(("tiles_wait.views_entries".into(), entries));
    out.push(("tiles_wait.views_all_overflow".into(), overflow));
    fast_hub::push_counts(out);
}

/// One tile of a wait: its `born` mark and its alias granules.
pub(crate) struct Tile<'a> {
    pub born: Lanes,
    pub vas: &'a [u64],
}

/// The wait for `tiles` (their newest possible writers, per lane the maximum).
pub(crate) fn plan(tiles: &[Tile<'_>], issued: Lanes, completed: Lanes, mode: Mode) -> (Lanes, bool) {
    plan_with_clamp(tiles, issued, completed, mode, fast_v2_enabled())
}

pub(crate) fn plan_with_clamp(
    tiles: &[Tile<'_>],
    issued: Lanes,
    completed: Lanes,
    mode: Mode,
    clamp_done: bool,
) -> (Lanes, bool) {
    let ledger = matches!(mode, Mode::Ledger | Mode::Check);
    let mut lanes = [0u64; 2];
    let mut all_tracked = true;
    let mut guard = LEDGER.lock();
    let led = guard.get_or_insert_with(Ledger::default);
    if ledger {
        led.prune(completed);
    }
    for t in tiles {
        let tg = led.target_with_clamp(ledger, clamp_done, t.born, t.vas, issued, completed);
        all_tracked &= tg.tracked;
        for l in 0..2 {
            lanes[l] = lanes[l].max(tg.lanes[l]);
        }
    }
    (lanes, all_tracked)
}

/// Computes the exact pending GPU timeline target `[gfx, cmp]` for `tiles` right now.
/// `[0, 0]` means zero GPU wait is needed (either never written or already completed).
pub(crate) fn target_for_tiles(tiles: &[Tile<'_>]) -> (Lanes, bool) {
    let m = mode();
    if m == Mode::Off || tiles.is_empty() {
        return ([0, 0], false);
    }
    let issued = crate::devmem::issued();
    let completed = completed_now();
    plan(tiles, issued, completed, m)
}

/// Sound check whether any submission issued after `since_issued` may have written `vas`.
pub(crate) fn written_since(vas: &[u64], since_issued: Lanes) -> bool {
    if !fast_v2_enabled() || !ledger_on() {
        return true;
    }
    let issued = crate::devmem::issued();
    if issued == since_issued {
        return false;
    }
    let completed = completed_now();
    let mut guard = LEDGER.lock();
    let led = guard.get_or_insert_with(Ledger::default);
    led.prune(completed);
    led.written_since(vas, since_issued, completed)
}

fn lag(t: Lanes, completed: Lanes) -> u64 {
    (0..2).map(|l| t[l].saturating_sub(completed[l])).sum()
}

/// Soundly checks whether the tiles waited for by the most recent `wait_tiles` call on this thread
/// have NOT been written by any submission issued since that wait (`Some(true)` = provably clean).
pub(crate) fn last_wait_not_written_since() -> Option<bool> {
    if !fast_v2_enabled() || !ledger_on() {
        return None;
    }
    let (issued_at, vas) = fast_hub::take_last_wait_snapshot()?;
    Some(!written_since(&vas, issued_at))
}

/// Wakes any `vram_tiles_wait` waiters parked on `lane` once the GPU reaches `value`.
#[allow(dead_code)]
pub(crate) fn notify_completed(lane: usize, value: u64) {
    fast_hub::notify_completed(lane, value);
}

fn completed_now() -> Lanes {
    fast_hub::completed_now()
}

fn wait_lanes(t: Lanes) {
    fast_hub::wait_lanes(t);
}

/// Waits until the GPU has finished every submission that may have written one of `tiles`.
pub(crate) fn wait_tiles(tiles: &[Tile<'_>]) {
    use victory_devmem::vram::Mover as _;
    let mode = mode();
    if mode == Mode::Off || tiles.is_empty() {
        fast_hub::clear_last_wait();
        super::vram_host::Mover.wait_gpu();
        return;
    }
    let issued = crate::devmem::issued();
    let completed = completed_now();
    let (lanes, tracked) = plan(tiles, issued, completed, mode);
    CALLS.fetch_add(1, Relaxed);
    LAG_FULL.fetch_add(lag(issued, completed), Relaxed);
    LAG_EXACT.fetch_add(lag(lanes, completed), Relaxed);
    UNTRACKED.fetch_add(u64::from(!tracked), Relaxed);
    if lag(issued, completed) == 0 {
        DRAINED.fetch_add(1, Relaxed);
        if fast_v2_enabled() {
            FAST_V2_COMPLETED_SKIPS.fetch_add(1, Relaxed);
        }
    } else if lag(lanes, completed) == 0 {
        NOTHING.fetch_add(1, Relaxed);
        if fast_v2_enabled() {
            FAST_V2_COMPLETED_SKIPS.fetch_add(1, Relaxed);
        }
    } else if tracked && fast_v2_enabled() {
        FAST_V2_EXACT_LEDGER_WAITS.fetch_add(1, Relaxed);
    }
    if (0..2).any(|l| lanes[l] < issued[l]) {
        CUT.fetch_add(1, Relaxed);
        if fast_v2_enabled() {
            FAST_V2_EXACT_SAVED.fetch_add(1, Relaxed);
        }
    }
    wait_lanes(if mode == Mode::Check { issued } else { lanes });
    if mode != Mode::Check && fast_v2_enabled() {
        fast_hub::record_last_wait(issued, tracked, tiles);
    } else {
        fast_hub::clear_last_wait();
    }
}

#[cfg(test)]
#[path = "vram_tiles_wait_tests.rs"]
mod tests;
