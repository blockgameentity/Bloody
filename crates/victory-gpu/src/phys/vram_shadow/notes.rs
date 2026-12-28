//! What dispatches write: the candidates' hits.

use super::*;

#[derive(Default)]
pub(super) struct Cands {
    /// `(start, len)` -> hits, first sighting, frame of the last hit (`hits_by_frame`), whether an unripe one was logged.
    pub(super) seen: HashMap<(u64, u64), Cand>,
    /// Large ranges an edge write sent home (`cands::went_home`): taken even by a full table.
    pub(super) home: std::collections::HashSet<(u64, u64)>,
    /// How many of `seen` are large (`cands_large.rs`).
    pub(super) large: usize,
}

pub(super) struct Cand {
    pub(super) hits: u32,
    pub(super) first: std::time::Instant,
    pub(super) last: std::time::Instant,
    pub(super) frame: u64,
    pub(super) said: bool,
    /// Proposed by a program of `wide.rs` as a small one.
    pub(super) wide: bool,
    /// Its tables were asked for (`cands::watch_due`).
    pub(super) asked: bool,
    /// Large, and sighted while the table had no room for it: it needs more hits (`cands_large.rs`).
    pub(super) late: bool,
    /// Ripe, and waits only for its lists to be looked at (`large_move.rs`).
    pub(super) due: bool,
}

impl Cand {
    pub(super) fn new(wide: bool) -> Cand {
        let now = std::time::Instant::now();
        Cand { hits: 0, first: now, last: now, frame: u64::MAX - 1, said: false, wide, asked: false, late: false, due: false }
    }

    /// A sighting in `frame` (`u64::MAX` = by thread: every first sighting of a thread counts). Another thread's
    /// sighting in the same frame is the same hit.
    pub(super) fn hit(&mut self, frame: u64) {
        if frame == u64::MAX || self.frame != frame {
            self.hits += 1;
            self.last = std::time::Instant::now();
            self.frame = frame;
        }
    }
}

pub(super) static CANDS: LazyLock<Mutex<Cands>> = LazyLock::new(Default::default);

thread_local! {
    /// `(start, len)` -> the frame this thread last noted it in.
    pub(super) static SEEN: std::cell::RefCell<rustc_hash::FxHashMap<(u64, u64), u64>> = std::cell::RefCell::new(Default::default());
    /// Lists whose last call here found every range known (`note_repeat`), and how often `SEEN` was cleared.
    static REPEAT: super::super::note_repeat::Repeat = const { super::super::note_repeat::Repeat::new() };
    pub(super) static SEEN_CLEARS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether a candidate's hits are distinct *frames* (default; `VICTORY_VRAM_SHADOW_HITS=thread` = distinct recording
/// threads, the old count). A kernel recorded by one job thread every frame (`CS_Primary_GatherCopy`'s 6 MiB UAV) was
/// seen by one thread only, so it never reached `_MIN_HITS` 2.
pub(super) fn hits_by_frame() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("VICTORY_VRAM_SHADOW_HITS").is_ok_and(|v| v == "thread"))
}

/// Cached immutable range-filtering config read once per dispatch (`note_dispatch` / `note_ranges`).
#[derive(Clone, Copy)]
pub(in crate::phys) struct RangeCfg {
    pub(in crate::phys) hits_by_frame: bool,
    pub(in crate::phys) min_bytes: u64,
    pub(in crate::phys) max_bytes: u64,
    pub(in crate::phys) small_enabled: bool,
    pub(in crate::phys) small_only: bool,
    pub(in crate::phys) small_min: u64,
    pub(in crate::phys) small_max: u64,
    /// The longest small range of any program of `wide.rs` (0: no such program).
    pub(in crate::phys) wide_max: u64,
    pub(in crate::phys) medium_enabled: bool,
    pub(in crate::phys) small_kernels_empty: bool,
    /// Ranges under `min_bytes` of any program are looked at (`steady.rs`).
    pub(in crate::phys) steady: bool,
}

impl RangeCfg {
    #[inline]
    pub(super) fn is_small_or_medium(&self, len: u64) -> bool {
        (self.small_enabled && len >= self.small_min && len <= self.small_max.max(self.wide_max) && len < self.min_bytes) || self.is_medium(len)
    }

    #[inline]
    pub(super) fn is_medium(&self, len: u64) -> bool {
        self.medium_enabled && len > self.small_max && len < self.min_bytes && len >= MIN_PAGES * 4096
    }

    #[inline]
    pub(super) fn is_candidate_len(&self, len: u64) -> bool {
        len <= self.max_bytes && (self.steady && len >= 4 || self.is_small_or_medium(len) || (len >= self.min_bytes && !self.small_only))
    }

    #[inline]
    pub(super) fn kernel_filter_matters(&self, ranges: &[(u64, u64)]) -> bool {
        !self.small_kernels_empty && ranges.iter().any(|&(_, len)| self.is_small_or_medium(len) || self.steady && len >= 4 && len < self.min_bytes)
    }
}

pub(in crate::phys) fn range_cfg() -> &'static RangeCfg {
    static CFG: OnceLock<RangeCfg> = OnceLock::new();
    CFG.get_or_init(|| {
        let small_enabled = small_enabled();
        let small_kernels_empty = small_kernels().is_empty();
        RangeCfg {
            hits_by_frame: hits_by_frame(),
            min_bytes: min_bytes(),
            max_bytes: max_bytes(),
            small_enabled,
            small_only: small_only(),
            small_min: small_min(),
            small_max: small_max(),
            wide_max: if small_enabled { wide::cap() } else { 0 },
            medium_enabled: small_enabled && !small_kernels_empty && raybin::var("VICTORY_VRAM_SHADOW_MEDIUM").is_none_or(|v| v != "0"),
            small_kernels_empty,
            steady: steady::enabled(),
        }
    })
}

/// Combined dispatch hook for `taint::notes` (caller already checked `enabled()`).
pub(crate) fn note_dispatch(list: usize, ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    // The pre-skinning output ring takes no tiles; a shadow only unless `VICTORY_SKIN_RING_HOST=host` (`vram_tiles_ring.rs`).
    crate::skin_alloc::keep_ring_host(list);
    note_dispatch_after_ring(list, ranges);
}

/// Like [`note_dispatch`] when the caller already ran `skin_alloc::keep_ring_host(list)` once
/// for the dispatch's write lists (`VICTORY_ROOT_DISPATCH_FAST=1`).
pub(crate) fn note_dispatch_after_ring(list: usize, ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    if quiet::enabled() {
        quiet::through(list, ranges, |program| note_dispatch_now(list, ranges, Some(program)));
    } else {
        note_dispatch_now(list, ranges, None);
    }
}

/// [`note_dispatch`] for a caller that keeps the answer itself (`taint::note_group`): how long "it does nothing" holds.
pub(crate) fn note_dispatch_quiet(list: usize, ranges: &[(u64, u64)]) -> quiet::Quiet {
    if ranges.is_empty() {
        return quiet::Quiet::Always;
    }
    crate::skin_alloc::keep_ring_host(list);
    note_dispatch_now(list, ranges, None)
}

/// The note itself, and how long its answer holds when it did nothing (`quiet.rs`).
/// `program` is `Some(bound)` when [`quiet::through`] already read the list's bound shader, or `None` to look it up lazily.
pub(super) fn note_dispatch_now(list: usize, ranges: &[(u64, u64)], program: Option<Option<&std::sync::Arc<str>>>) -> quiet::Quiet {
    use crate::phys::vram_tiles::written::ring;
    let mut quiet = quiet::Quiet::Always;
    let kept: smallvec::SmallVec<[(u64, u64); 8]>;
    let mut ranges = ranges;
    if !ring::empty() {
        for &(s, l) in ranges {
            if ring::overlaps(s, l) && !serves(s, l) {
                ring::note_unshadowed();
                quiet = quiet::Quiet::No;
            }
        }
        if ranges.iter().any(|&(s, l)| ring::kept_from_shadows(s, l)) {
            kept = ranges.iter().copied().filter(|&(s, l)| !ring::kept_from_shadows(s, l)).collect();
            ranges = &kept[..];
        }
    }
    let cfg = range_cfg();
    if !scratch::note_with(list, ranges, cfg.min_bytes, cfg.max_bytes, program) {
        quiet = quiet::Quiet::No;
    }
    quiet.min(note_ranges_with(list, ranges, cfg, program))
}

/// `ranges` were written in `frame`: into the steady book, once a thread and frame (what a read-back program writes, always).
/// Whether nothing was left to enter.
fn note_steady(ranges: &mut smallvec::SmallVec<[(u64, u64); 8]>, frame: u64, read_back: bool) -> bool {
    const MARK: u64 = 1 << 63;
    if !read_back {
        SEEN.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() > 1 << 14 {
                s.clear();
                SEEN_CLEARS.with(|c| c.set(c.get() + 1));
            }
            ranges.retain(|r| s.insert((r.0, r.1 | MARK), frame) != Some(frame));
        });
    }
    if ranges.is_empty() {
        return true;
    }
    life::start_worker();
    steady::note(ranges, frame, read_back);
    false
}

pub(super) fn note_ranges_with(list: usize, ranges: &[(u64, u64)], cfg: &RangeCfg, program: Option<Option<&std::sync::Arc<str>>>) -> quiet::Quiet {
    if ranges.is_empty() || !ranges.iter().any(|&(s, l)| s >= 0x10000 && cfg.is_candidate_len(l)) {
        return quiet::Quiet::Always;
    }
    // Whether the program is on the list of small and of medium ranges, and whether the CPU reads what it writes.
    let mut kernel: Option<Kernel> = None;
    let frame = if cfg.hits_by_frame { crate::frame::current() } else { u64::MAX };
    // A list this thread already noted in this frame, every range of it known: nothing to do (`VICTORY_NOTE_REPEAT`; the
    // kernel filter reads the list's shader, which the list of ranges does not say).
    let repeat = (super::super::note_repeat::enabled() && !cfg.kernel_filter_matters(ranges)).then(|| {
        (super::super::note_repeat::Repeat::key(ranges), frame.wrapping_add(SEEN_CLEARS.with(std::cell::Cell::get) << 40))
    });
    if let Some((key, epoch)) = repeat
        && REPEAT.with(|r| r.seen(key, epoch))
    {
        return quiet::Quiet::Frame;
    }
    let mut pure = true;
    let mut fresh_buf: smallvec::SmallVec<[(u64, u64, bool); 8]> = smallvec::SmallVec::new();
    let mut steady_buf: smallvec::SmallVec<[(u64, u64); 8]> = smallvec::SmallVec::new();
    let mut any_cand = false;
    // A read-back program's range that is not settled: each frame's note counts (`read_back.rs`).
    let mut counting = false;
    for &(start, len) in ranges {
        if start < 0x10000 || len > cfg.max_bytes {
            continue;
        }
        let listed = cfg.is_small_or_medium(len);
        let mut wide = false;
        if listed || cfg.steady && len >= 4 && len < cfg.min_bytes {
            if (len <= cfg.small_max.max(cfg.wide_max) && counters::enabled() || cfg.steady) && serves(start, len) {
                continue;
            }
            let of = *kernel.get_or_insert_with(|| kernel_kind(list, program));
            if of.read_back && len <= cfg.wide_max {
                counting |= wide::note_read_back(start, len, frame);
            }
            if cands::on() && serves(start, len) {
                continue;
            }
            let made = if listed { cfg.admits(&of, len) } else { None };
            wide = made == Some(Made::Wide);
            if made.is_none() || wide && wide::refused(start, len) {
                if cfg.steady {
                    steady_buf.push((start, len));
                }
                continue;
            }
        } else if len < cfg.min_bytes || cfg.small_only || cands::on() && serves(start, len) {
            continue;
        }
        any_cand = true;
        fresh_buf.push((start, len, wide));
    }
    if any_cand {
        SEEN.with(|s| {
            let mut s = s.borrow_mut();
            for &(start, len, wide) in &fresh_buf {
                if s.len() > 1 << 14 {
                    s.clear();
                    SEEN_CLEARS.with(|c| c.set(c.get() + 1));
                }
                let fresh = match s.entry((start, len)) {
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        if *e.get() == frame {
                            false
                        } else {
                            e.insert(frame);
                            true
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(frame);
                        true
                    }
                };
                if !fresh || cands_large::skips(start, len) {
                    continue;
                }
                pure = false;
                life::start_worker();
                let mut c = CANDS.lock();
                if !c.takes((start, len)) {
                    continue;
                }
                let mut first = false;
                let e = c.enter((start, len), || {
                    first = true;
                    Cand::new(wide)
                });
                e.hit(frame);
                e.wide |= wide;
                let due = cands::watch_due(first, e);
                drop(c);
                let small = wide || len <= cfg.small_max;
                let watched = if small { !standing::in_arena(start, len) } else { counters::watches_medium(len) };
                if due && watched && cands::watch_starts(start, len, wide) {
                    counters::sighted(start, len, delay_ms());
                }
            }
        });
    }
    // With no candidate among them nothing here asked the frame.
    let mut quiet = if !pure {
        quiet::Quiet::No
    } else if any_cand || counting || !steady_buf.is_empty() {
        quiet::Quiet::Frame
    } else {
        quiet::Quiet::Always
    };
    if !steady_buf.is_empty() && frame != u64::MAX && !note_steady(&mut steady_buf, frame, kernel.is_some_and(|k| k.read_back)) {
        quiet = quiet::Quiet::No;
    }
    if pure
        && let Some((key, _)) = repeat
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(super::super::note_repeat::fields));
        let epoch = frame.wrapping_add(SEEN_CLEARS.with(std::cell::Cell::get) << 40);
        REPEAT.with(|r| r.remember(key, epoch));
    }
    quiet
}

/// Tests: this thread's `SEEN` was full and is cleared.
#[cfg(test)]
pub(super) fn test_clear_seen() {
    SEEN.with(|s| s.borrow_mut().clear());
    SEEN_CLEARS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(super) fn kernel_filter_matters(ranges: &[(u64, u64)]) -> bool {
    range_cfg().kernel_filter_matters(ranges)
}

/// `[start, start + len)` is a candidate, seen in `frame` (`named.rs`).
pub(super) fn propose(start: u64, len: u64, frame: u64) {
    let mut c = CANDS.lock();
    if !c.takes((start, len)) {
        return;
    }
    c.enter((start, len), || Cand::new(false)).hit(frame);
}

/// `[start, start + len)`, which [`ripe`] just handed out, is handed out again next tick.
pub(super) fn keep(start: u64, len: u64) {
    let mut c = CANDS.lock();
    let e = c.enter((start, len), || Cand::new(false));
    (e.due, e.late) = (true, false);
}

/// [`keep`] for any range: one that was handed out as a wide one stays one.
pub(super) fn keep_as(start: u64, len: u64, wide: bool) {
    keep(start, len);
    if let Some(e) = CANDS.lock().seen.get_mut(&(start, len)) {
        e.wide |= wide;
    }
}

/// The candidates ripe for a shadow now, and whether as a wide one, removed from the list. One that has waited long without the hits is
/// said once (`verdict::unripe`): the answer to "why was no shadow tried".
pub(super) fn ripe() -> Vec<(u64, u64, bool)> {
    let mut c = CANDS.lock();
    let (hits, delay, max) = (min_hits(), std::time::Duration::from_millis(delay_ms()), max_bytes());
    // The skinning ring (and fast-tracked page-aligned pool buffers under `VICTORY_POOL_VRAM_PROMOTE=1`)
    // skip the age delay: every frame before their shadow is a frame of PCIe writes.
    let ring = crate::phys::vram_tiles::written::ring::fast_track;
    let out: Vec<(u64, u64, bool)> = c
        .seen
        .iter()
        .filter(|(k, e)| {
            if e.due {
                return true;
            }
            if e.hits < e.need(hits) {
                return false;
            }
            let pool_fast = crate::phys::pool_promote::fast_track(k.0, k.1, max);
            pool_fast || ring(k.0, k.1) || e.first.elapsed() >= delay
        })
        .map(|(k, e)| (k.0, k.1, e.wide))
        .collect();
    for k in &out {
        let late = c.seen.remove(&(k.0, k.1)).is_some_and(|e| e.late);
        cands_large::moved(late);
    }
    for (k, e) in c.seen.iter_mut().filter(|(_, e)| !e.said && !e.due && e.hits < hits && e.first.elapsed() >= verdict::unripe_after()) {
        e.said = true;
        verdict::unripe(k.0, k.1, e.hits);
    }
    c.expire(hits, verdict::unripe_after());
    c.settle_large(hits, verdict::unripe_after());
    out
}
