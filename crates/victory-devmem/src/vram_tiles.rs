//! Pure `(backing, page_idx)` 64 KiB tile registry for `VICTORY_VRAM_TILES=1`.
//!
//! Unlike 256 MiB backing-keyed chunks, every 64 KiB physical page is tracked independently and
//! bound into the sparse window at *all* of its live virtual alias pages (`va_page`). Every
//! view contiguous in title VA becomes contiguous in GPU BDA (`window_base + (va - origin)`)
//! with zero seams and zero memory duplication across aliases.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use victory_blood::range_scan::EytzRanges;

use crate::GRANULE;

/// Minimum span count at which a `TileMap` builds a branchless Blood Eytzinger index.
const BLOOD_EYTZ_MIN_SPANS: usize = 16;

/// `VICTORY_BLOOD_TILE_SCAN` (default on; `=0` uses `slice::partition_point`).
#[inline]
pub(super) fn blood_tile_scan_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_BLOOD_TILE_SCAN").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[inline]
pub(super) fn build_eytz(spans: &[(u64, u64)]) -> Option<Arc<EytzRanges>> {
    if spans.len() >= BLOOD_EYTZ_MIN_SPANS && blood_tile_scan_enabled() {
        Some(Arc::new(EytzRanges::from_sorted_spans(spans)))
    } else {
        None
    }
}

/// One physical 64 KiB page: `(backing_id, page_idx)` where `page_idx = backing_offset / GRANULE`.
pub type PageKey = (u64, u64);

static NEXT_PN_GEN: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_prot_none_gen() -> u64 {
    NEXT_PN_GEN.fetch_add(1, Relaxed)
}

pub(super) fn empty_spans() -> Arc<Vec<(u64, u64)>> {
    static EMPTY: OnceLock<Arc<Vec<(u64, u64)>>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::new(Vec::new())))
}

/// Book entry for a live 64 KiB VRAM tile.
pub struct TileEntry<T> {
    pub tile: T,
    /// All live virtual page bases (`va & !(GRANULE - 1)`) showing this physical page.
    pub aliases: BTreeSet<u64>,
    /// Whether views are currently `PROT_NONE` (`false` = `PROT_READ` for GPU-RO / snapshotted tiles).
    pub prot_none: bool,
    /// `true` while host pages are protected but upload/sparse-bind has not finished yet.
    pub pending: bool,
    /// Times a new pool alias put a readable tile back to `PROT_NONE`; a snapshot
    /// started before the last one must not make the tile readable again.
    pub rearms: u32,
    pub last_use: u64,
}

/// Immutable, lock-free snapshot of active protected virtual spans and window geometry.
#[derive(Clone, Debug, Default)]
pub struct TileMap {
    /// Sorted, disjoint, merged intervals `[lo, hi)` of ready (uploaded + bound) tile pages.
    pub spans: Arc<Vec<(u64, u64)>>,
    /// Sorted, disjoint, merged intervals `[lo, hi)` of pending (protected, not yet bound) pages.
    pub pending_spans: Arc<Vec<(u64, u64)>>,
    /// Sorted, disjoint, merged intervals `[lo, hi)` of `PROT_NONE` tiles (ready and pending).
    pub prot_none_spans: Arc<Vec<(u64, u64)>>,
    /// Host-bound pages (`TileRegistry::bind_host_va`): reachable on the device, not tiles.
    pub host_spans: Arc<Vec<(u64, u64)>>,
    /// `spans` joined with `host_spans` (empty when there are none: `spans` is the reach then).
    pub reach_spans: Arc<Vec<(u64, u64)>>,
    /// Branchless Blood Eytzinger index for `spans` (built only when `spans.len() >= 16`).
    pub(super) spans_eytz: Option<Arc<EytzRanges>>,
    /// Branchless Blood Eytzinger index for `pending_spans`.
    pub(super) pending_eytz: Option<Arc<EytzRanges>>,
    /// Branchless Blood Eytzinger index for `prot_none_spans`.
    pub(super) prot_none_eytz: Option<Arc<EytzRanges>>,
    /// Source `prot_none_spans` `Arc` that `prot_none_eytz` was built from.
    /// Keeps `prot_none_eytz()` sound even if callers replace or `Arc::make_mut` the `pub` field.
    pub(super) prot_none_eytz_src: Option<Arc<Vec<(u64, u64)>>>,
    /// Branchless Blood Eytzinger index for `reach_spans`.
    pub(super) reach_eytz: Option<Arc<EytzRanges>>,
    /// Monotonic generation bumped only when `prot_none_spans` changes (or on a full snapshot).
    pub prot_none_gen: u64,
    pub window_base: u64,
    pub window_origin: u64,
    pub window_size: u64,
}

impl PartialEq for TileMap {
    fn eq(&self, other: &Self) -> bool {
        self.spans == other.spans
            && self.pending_spans == other.pending_spans
            && self.prot_none_spans == other.prot_none_spans
            && self.host_spans == other.host_spans
            && self.reach_spans == other.reach_spans
            && self.window_base == other.window_base
            && self.window_origin == other.window_origin
            && self.window_size == other.window_size
    }
}

impl Eq for TileMap {}

fn push_span(spans: &mut Vec<(u64, u64)>, va: u64) {
    let end = va.saturating_add(GRANULE);
    match spans.last_mut() {
        Some((_, last_end)) if *last_end == va => *last_end = end,
        _ => spans.push((va, end)),
    }
}

#[cfg(test)] #[inline]
fn spans_overlap(spans: &[(u64, u64)], start: u64, len: u64) -> bool {
    spans_overlap_with(spans, None, start, len)
}

#[inline]
fn spans_overlap_with(spans: &[(u64, u64)], eytz: Option<&EytzRanges>, start: u64, len: u64) -> bool {
    if spans.is_empty() || len == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else { return false };
    let (first_lo, first_hi) = spans[0];
    if end <= first_lo {
        return false;
    }
    if start < first_hi {
        return true;
    }
    let n = spans.len();
    if n == 1 {
        return false;
    }
    let (last_lo, last_hi) = spans[n - 1];
    if start >= last_hi {
        return false;
    }
    if end > last_lo {
        return true;
    }
    if n == 2 {
        return false;
    }
    if let Some(e) = eytz {
        return e.overlaps_one(start, end);
    }
    let mid = &spans[1..n - 1];
    let idx = mid.partition_point(|&(_, hi)| hi <= start);
    mid.get(idx).is_some_and(|&(lo, _)| lo < end)
}

#[cfg(test)] #[inline]
fn span_in(spans: &[(u64, u64)], va: u64) -> Option<(u64, u64)> {
    span_in_with(spans, None, va)
}

#[inline]
fn span_in_with(spans: &[(u64, u64)], eytz: Option<&EytzRanges>, va: u64) -> Option<(u64, u64)> {
    if spans.is_empty() {
        return None;
    }
    let (first_lo, first_hi) = spans[0];
    if va < first_hi {
        return (va >= first_lo).then_some((first_lo, first_hi));
    }
    let n = spans.len();
    if n == 1 {
        return None;
    }
    let (last_lo, last_hi) = spans[n - 1];
    if va >= last_lo {
        return (va < last_hi).then_some((last_lo, last_hi));
    }
    if n == 2 {
        return None;
    }
    if let Some(e) = eytz {
        return e.span_one(va);
    }
    let mid = &spans[1..n - 1];
    let idx = mid.partition_point(|&(lo, _)| lo <= va);
    let &(lo, hi) = idx.checked_sub(1).and_then(|i| mid.get(i))?;
    if va < hi { Some((lo, hi)) } else { None }
}

#[inline]
fn spans_strictly_sorted(spans: &[(u64, u64)]) -> bool {
    spans.iter().all(|&(lo, hi)| lo < hi) && spans.windows(2).all(|w| w[0].1 < w[1].0)
}

impl TileMap {
    pub fn build(
        va_pages: impl Iterator<Item = (u64, bool)>,
        window_base: u64,
        window_origin: u64,
        window_size: u64,
    ) -> Self {
        let mut spans: Vec<(u64, u64)> = Vec::new();
        let mut prot_none_spans: Vec<(u64, u64)> = Vec::new();
        for (va, prot_none) in va_pages {
            push_span(&mut spans, va);
            if prot_none { push_span(&mut prot_none_spans, va); }
        }
        let spans_eytz = build_eytz(&spans);
        let prot_none_eytz = spans_strictly_sorted(&prot_none_spans)
            .then(|| build_eytz(&prot_none_spans))
            .flatten();
        let prot_none_spans = if prot_none_spans.is_empty() { empty_spans() } else { Arc::new(prot_none_spans) };
        let prot_none_eytz_src = prot_none_eytz.as_ref().map(|_| Arc::clone(&prot_none_spans));
        Self {
            spans: if spans.is_empty() { empty_spans() } else { Arc::new(spans) },
            pending_spans: empty_spans(),
            prot_none_spans,
            host_spans: empty_spans(),
            reach_spans: empty_spans(),
            spans_eytz,
            pending_eytz: None,
            prot_none_eytz,
            prot_none_eytz_src,
            reach_eytz: None,
            prot_none_gen: next_prot_none_gen(),
            window_base,
            window_origin,
            window_size,
        }
    }

    /// Shared Blood Eytzinger index for `prot_none_spans`, iff it was built from this exact
    /// `Arc` of strictly sorted, disjoint spans (`Arc::ptr_eq` and equal length).
    #[inline]
    pub fn prot_none_eytz(&self) -> Option<Arc<EytzRanges>> {
        let eytz = self.prot_none_eytz.as_ref()?;
        let src = self.prot_none_eytz_src.as_ref()?;
        (Arc::ptr_eq(src, &self.prot_none_spans) && eytz.len() == self.prot_none_spans.len())
            .then(|| Arc::clone(eytz))
    }

    /// If `va` starts inside a ready tile span covered by the sparse window, returns the
    /// remaining contiguous byte span `(lo..hi)` from `va` to the end of the coalesced run.
    #[inline]
    pub fn span_at(&self, va: u64) -> Option<(u64, u64)> {
        if self.host_spans.is_empty() {
            span_in_with(&self.spans, self.spans_eytz.as_deref(), va)
        } else {
            span_in_with(&self.reach_spans, self.reach_eytz.as_deref(), va)
        }
    }

    /// Window BDA for `va` when `va` falls inside a ready tile span and the sparse window.
    #[inline]
    pub fn device_address(&self, va: u64) -> Option<u64> {
        let off = va.checked_sub(self.window_origin)?;
        if off >= self.window_size {
            return None;
        }
        let _ = self.span_at(va)?;
        Some(self.window_base.wrapping_add(off))
    }

    /// Contiguous readable span length from `va` to the end of the tile run (clamped to window).
    #[inline]
    pub fn device_room(&self, va: u64) -> Option<u64> {
        let off = va.checked_sub(self.window_origin)?;
        if off >= self.window_size {
            return None;
        }
        let (_, hi) = self.span_at(va)?;
        let win_end = self.window_origin.saturating_add(self.window_size);
        let end = hi.min(win_end);
        (va < end).then_some(end - va)
    }

    /// Single-lookup contiguous tile span `(lo, end, base_device)` covering `[va, va + want)`.
    #[inline]
    pub fn device_span(&self, va: u64, want: u64) -> Option<(u64, u64, u64)> {
        let off = va.checked_sub(self.window_origin)?;
        if off >= self.window_size {
            return None;
        }
        let (lo, hi) = self.span_at(va)?;
        let win_end = self.window_origin.saturating_add(self.window_size);
        let start = lo.max(self.window_origin);
        let end = hi.min(win_end);
        (va >= start && va < end && end - va >= want)
            .then(|| (start, end, self.window_base.wrapping_add(start - self.window_origin)))
    }

    /// Whether `[start, end)` overlaps any tile-backed virtual page (ready or pending).
    #[inline]
    pub fn owns_any(&self, start: u64, len: u64) -> bool {
        spans_overlap_with(&self.spans, self.spans_eytz.as_deref(), start, len)
            || (!self.pending_spans.is_empty()
                && spans_overlap_with(&self.pending_spans, self.pending_eytz.as_deref(), start, len))
    }

    /// Whether `[start, end)` overlaps any ready (uploaded + bound) tile page.
    #[inline]
    pub fn owns_ready(&self, start: u64, len: u64) -> bool {
        spans_overlap_with(&self.spans, self.spans_eytz.as_deref(), start, len)
    }

    /// Whether `[start, end)` overlaps any `PROT_NONE` tile page.
    #[inline]
    pub fn owns_prot_none(&self, start: u64, len: u64) -> bool {
        spans_overlap_with(&self.prot_none_spans, self.prot_none_eytz.as_deref(), start, len)
    }

    /// Clamps readable probe `[start, end)` so it never crosses into a `PROT_NONE` tile page.
    /// `PROT_READ` tiles allow direct CPU reads without trapping and stay readable here.
    #[inline]
    pub fn readable_end(&self, start: u64, end: u64) -> u64 {
        if start >= end || self.prot_none_spans.is_empty() {
            return end;
        }
        let pn = self.prot_none_spans.as_slice();
        if end <= pn[0].0 || start >= pn[pn.len() - 1].1 {
            return end;
        }
        if let Some(eytz) = self.prot_none_eytz.as_deref() {
            return eytz.cap_one(start, end);
        }
        let idx = pn.partition_point(|&(_, hi)| hi <= start);
        match pn.get(idx) {
            Some(&(lo, _)) if lo < end => lo.max(start),
            _ => end,
        }
    }

    /// Min/max bounds of active `PROT_NONE` tile spans, or `(u64::MAX, 0)` when empty.
    #[inline]
    pub fn prot_none_bounds(&self) -> (u64, u64) {
        match (self.prot_none_spans.first(), self.prot_none_spans.last()) {
            (Some(&(lo, _)), Some(&(_, hi))) => (lo, hi),
            _ => (u64::MAX, 0),
        }
    }

    /// Zero-allocation O(log N) lookup of the uncovered sub-interval of `[lo, hi)` containing
    /// `address`, excluding both ready and pending (already mprotected) tile spans.
    #[inline]
    pub fn gap_for(&self, address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
        let (lo, hi) = gap_in_spans(&self.spans, address, lo, hi)?;
        if self.pending_spans.is_empty() {
            return Some((lo, hi));
        }
        gap_in_spans(&self.pending_spans, address, lo, hi)
    }
}

fn gap_in_spans(spans: &[(u64, u64)], address: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    if hi <= lo || address < lo || address >= hi {
        return None;
    }
    let idx = spans.partition_point(|&(_, s_hi)| s_hi <= address);
    let prev_hi = idx.checked_sub(1).map_or(lo, |i| spans[i].1);
    let gap_lo = lo.max(prev_hi);
    let gap_hi = match spans.get(idx) {
        Some(&(s_lo, _)) if s_lo <= address => return None,
        Some(&(s_lo, _)) => hi.min(s_lo),
        None => hi,
    };
    (address >= gap_lo && address < gap_hi).then_some((gap_lo, gap_hi))
}

/// Mutable registry of promoted 64 KiB `(backing, page_idx)` VRAM tiles and their VA aliases.
pub struct TileRegistry<T> {
    tiles: BTreeMap<PageKey, TileEntry<T>>,
    va_to_page: BTreeMap<u64, PageKey>,
    /// The `va_to_page` pages whose owning tile is `prot_none`, kept beside it so `snapshot_map`
    /// walks ordered sets instead of looking up the tile of every alias under the registry lock.
    pn_vas: BTreeSet<u64>,
    /// The `va_to_page` pages whose owning tile is still pending upload/bind (empty outside batches).
    pending_vas: BTreeSet<u64>,
    host_pages: BTreeSet<PageKey>,
    /// VA page -> physical page for pages bound to host memory (`vram_tiles_hostbound.rs`).
    host_bound: BTreeMap<u64, PageKey>,
    host_cooldowns: BTreeMap<PageKey, (u64, u32)>,
    /// Pages a CPU touch demoted, not collateral of a mixed view (`vram_tiles_light.rs`: `is_cpu_hostile`).
    /// The value is the frame the cooldown of that touch ends (`vram_tiles_backoff.rs`: `is_struck_at`).
    cpu_struck: BTreeMap<PageKey, u64>,
    /// Demotions no CPU write caused, `(cooldown end, strikes)` (`vram_tiles_backoff.rs`: `demote_page_soft`).
    soft_strikes: BTreeMap<PageKey, (u64, u32)>,
    view_rejected: BTreeSet<PageKey>,
    seam_keys: BTreeSet<PageKey>, // seam pages: never cooling or banned (`vram_tiles_light.rs`)
    quarantine: quarantine::Book, // mixed-view quarantine records (`vram_tiles_quarantine.rs`)
    next_cooldown_frame: u64,
    /// Tiles a CPU snapshot flipped to `PROT_READ` since the last rearm (see `vram_tiles_light.rs`).
    exposed: BTreeSet<PageKey>,
    /// `prot_none` flips since the last publish, while only those changed (`snapshot_map_light`).
    pn_log: std::cell::RefCell<light::Log>,
    light_ok: std::cell::Cell<bool>,
    excluded_vas: BTreeSet<u64>,
    freed_vas: BTreeSet<u64>,
    lost_vas: BTreeSet<u64>,
    tiles_dirty: bool,
    excluded_dirty: bool,
    /// Lock-free mirror of the tile keys and exclusions (`vram_tiles_filter.rs`).
    filters: Option<&'static LiveFilters>,
    /// Lock-free grants of host views over tiles (`vram_tiles_hostview.rs`).
    host_views: Option<&'static HostViews>,
    pub tick: u64,
    pub placed_tiles: u64,
    pub cpu_demotions: u32,
}

impl<T> Default for TileRegistry<T> {
    fn default() -> Self {
        Self {
            tiles: BTreeMap::new(), va_to_page: BTreeMap::new(), pn_vas: BTreeSet::new(),
            pending_vas: BTreeSet::new(), host_pages: BTreeSet::new(), host_bound: BTreeMap::new(),
            host_cooldowns: BTreeMap::new(), cpu_struck: BTreeMap::new(), soft_strikes: BTreeMap::new(), view_rejected: BTreeSet::new(), seam_keys: BTreeSet::new(), quarantine: quarantine::Book::new(),
            next_cooldown_frame: u64::MAX, exposed: BTreeSet::new(),
            pn_log: std::cell::RefCell::default(), light_ok: std::cell::Cell::new(false),
            excluded_vas: BTreeSet::new(), freed_vas: BTreeSet::new(), lost_vas: BTreeSet::new(),
            tiles_dirty: false, excluded_dirty: false, filters: None, host_views: None,
            tick: 0, placed_tiles: 0, cpu_demotions: 0,
        }
    }
}

impl<T> TileRegistry<T> {
    pub fn len(&self) -> usize { self.tiles.len() }
    pub fn is_empty(&self) -> bool { self.tiles.is_empty() }
    pub fn protected_granules(&self) -> usize { self.va_to_page.len() }
    pub fn is_host(&self, key: PageKey) -> bool { self.host_pages.contains(&key) }
    pub fn mark_host(&mut self, key: PageKey) { self.host_pages.insert(key); }

    pub fn is_host_or_cooling(&self, key: PageKey, now_frame: u64) -> bool {
        !self.seam_keys.contains(&key)
            && (self.host_pages.contains(&key)
                || self.host_cooldowns.get(&key).is_some_and(|&(until, _)| now_frame < until))
    }

    pub fn has_rejected_views(&self) -> bool { !self.view_rejected.is_empty() }

    /// An alias may have disappeared before the remap notification arrives.
    /// Its old backing is then unknown. Only temporary view rejections expire.
    pub fn clear_rejected_views(&mut self) { self.view_rejected.clear(); }
    pub fn is_view_rejected(&self, key: PageKey) -> bool { self.view_rejected.contains(&key) }
    pub fn mark_view_rejected(&mut self, key: PageKey) { self.view_rejected.insert(key); }

    pub fn clear_view_rejected_in(&mut self, backing: u64, start_page: u64, end_page: u64) -> bool {
        if self.view_rejected.is_empty() || start_page >= end_page { return false; }
        let gone: Vec<PageKey> = self.view_rejected.range((backing, start_page)..(backing, end_page)).copied().collect();
        let any = !gone.is_empty();
        for k in gone { self.view_rejected.remove(&k); }
        any
    }

    pub fn is_va_excluded(&self, va_page: u64) -> bool {
        self.excluded_vas.contains(&(va_page & !(GRANULE - 1)))
    }

    /// Excludes all 64 KiB pages overlapping `[start, start + len)` from promotion and returns any
    /// live tile keys currently mapped into that VA range (deduplicated).
    pub fn exclude_va_range(&mut self, start: u64, len: u64) -> Vec<PageKey> {
        if len == 0 {
            return Vec::new();
        }
        let lo = start & !(GRANULE - 1);
        let hi = start
            .saturating_add(len.min(64 << 20))
            .saturating_add(GRANULE - 1)
            & !(GRANULE - 1);
        let mut live = BTreeSet::new();
        let mut va = lo;
        while va < hi {
            if self.excluded_vas.insert(va) {
                self.excluded_dirty = true;
                if let Some(f) = self.filters { f.set_excluded(va); }
            }
            if let Some(&key) = self.va_to_page.get(&va) {
                live.insert(key);
            }
            va = match va.checked_add(GRANULE) {
                Some(next) => next,
                None => break,
            };
        }
        live.into_iter().collect()
    }

    /// Returns deduplicated live tile keys mapped into `[start, start + len)` without excluding VAs.
    pub fn live_keys_in_va_range(&self, start: u64, len: u64) -> Vec<PageKey> {
        if len == 0 || self.va_to_page.is_empty() {
            return Vec::new();
        }
        let lo = start & !(GRANULE - 1);
        let hi = start
            .saturating_add(len.min(64 << 20))
            .saturating_add(GRANULE - 1)
            & !(GRANULE - 1);
        if lo >= hi {
            return Vec::new();
        }
        let mut live = BTreeSet::new();
        for (_, &key) in self.va_to_page.range(lo..hi) {
            live.insert(key);
        }
        live.into_iter().collect()
    }

    /// Unique `prot_none` tile keys overlapping VA range `[start, start + len)`.
    pub fn prot_none_keys_in(&self, start: u64, len: u64) -> Vec<PageKey> {
        if len == 0 {
            return Vec::new();
        }
        let lo = start & !(GRANULE - 1);
        let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
        let mut keys = BTreeSet::new();
        for (_, &key) in self.va_to_page.range(lo..hi) {
            if self.tiles.get(&key).is_some_and(|e| e.prot_none) {
                keys.insert(key);
            }
        }
        keys.into_iter().collect()
    }

    pub fn was_freed(&self, addr: u64) -> bool {
        let va_page = addr & !(GRANULE - 1);
        self.freed_vas.contains(&va_page)
    }

    pub fn is_lost(&self, addr: u64) -> bool {
        let va_page = addr & !(GRANULE - 1);
        self.lost_vas.contains(&va_page)
    }

    /// Whether any live tile of `backing` has a page index in `[start_page, end_page)`.
    pub fn has_tiles_in(&self, backing: u64, start_page: u64, end_page: u64) -> bool {
        start_page < end_page
            && self.tiles.range((backing, start_page)..(backing, end_page)).next().is_some()
    }

    /// Live `(va_page, key)` aliases with a page base in `[lo, hi)`.
    pub fn views_in(&self, lo: u64, hi: u64) -> Vec<(u64, PageKey)> {
        if lo >= hi {
            return Vec::new();
        }
        self.va_to_page.range(lo..hi).map(|(&va, &key)| (va, key)).collect()
    }

    pub fn owner(&self, addr: u64) -> Option<PageKey> {
        let va_page = addr & !(GRANULE - 1);
        self.va_to_page.get(&va_page).copied()
    }

    pub fn get(&self, key: PageKey) -> Option<&TileEntry<T>> {
        self.tiles.get(&key)
    }

    pub fn get_mut(&mut self, key: PageKey) -> Option<&mut TileEntry<T>> {
        self.tiles.get_mut(&key)
    }

    /// Updates `prot_none` for `key`, returning `true` if it existed and changed.
    pub fn set_prot_none(&mut self, key: PageKey, prot_none: bool) -> bool {
        if let Some(e) = self.tiles.get_mut(&key)
            && e.prot_none != prot_none
        {
            e.prot_none = prot_none;
            for &va in &e.aliases {
                if self.va_to_page.get(&va) == Some(&key) {
                    if prot_none { self.pn_vas.insert(va); } else { self.pn_vas.remove(&va); }
                    if self.light_ok.get() { self.pn_log.borrow_mut().note(va, Some((e.pending, prot_none)), light::PN); }
                }
            }
            return true;
        }
        false
    }

    /// Updates `pending` for `key`, returning `true` if it existed and changed.
    pub fn set_pending(&mut self, key: PageKey, pending: bool) -> bool {
        if let Some(e) = self.tiles.get_mut(&key)
            && e.pending != pending
        {
            let light = light::gate(&self.light_ok);
            e.pending = pending;
            for &va in &e.aliases {
                if self.va_to_page.get(&va) == Some(&key) {
                    if pending { self.pending_vas.insert(va); } else { self.pending_vas.remove(&va); }
                    if light { self.pn_log.borrow_mut().note(va, Some((pending, e.prot_none)), light::SPANS); }
                }
            }
            return true;
        }
        false
    }

    /// Inserts a newly promoted tile for `key` and binds all initial `alias_vas` (64 KiB page bases).
    pub fn insert_tile(&mut self, key: PageKey, tile: T, alias_vas: &[u64], prot_none: bool) -> Vec<u64> {
        let light = light::gate(&self.light_ok);
        let mut aliases = BTreeSet::new();
        for &raw_va in alias_vas {
            let va_page = raw_va & !(GRANULE - 1);
            aliases.insert(va_page);
            self.freed_vas.remove(&va_page);
            self.lost_vas.remove(&va_page);
            self.host_view_of_new_tile(va_page);
            self.va_to_page.insert(va_page, key);
            self.pending_vas.remove(&va_page);
            if prot_none { self.pn_vas.insert(va_page); } else { self.pn_vas.remove(&va_page); }
            if light { self.pn_log.borrow_mut().note(va_page, Some((false, prot_none)), light::SPANS | light::PN); }
        }
        let added: Vec<u64> = aliases.iter().copied().collect();
        let tick = self.tick;
        let entry = TileEntry { tile, aliases, prot_none, pending: false, rearms: 0, last_use: tick };
        if self.tiles.insert(key, entry).is_none() && let Some(f) = self.filters {
            f.add_tile(key);
        }
        self.tiles_dirty = true;
        self.placed_tiles = self.tiles.len() as u64;
        added
    }

    /// Adds a virtual alias page to an existing live tile, returning `true` if newly added.
    pub fn add_alias(&mut self, key: PageKey, va_page: u64) -> bool {
        let va_page = va_page & !(GRANULE - 1);
        let Some(entry) = self.tiles.get_mut(&key) else {
            return false;
        };
        if !entry.aliases.insert(va_page) {
            return false;
        }
        let light = light::gate(&self.light_ok);
        self.freed_vas.remove(&va_page);
        self.lost_vas.remove(&va_page);
        self.va_to_page.insert(va_page, key);
        if entry.pending { self.pending_vas.insert(va_page); } else { self.pending_vas.remove(&va_page); }
        if entry.prot_none { self.pn_vas.insert(va_page); } else { self.pn_vas.remove(&va_page); }
        if light { self.pn_log.borrow_mut().note(va_page, Some((entry.pending, entry.prot_none)), light::SPANS | light::PN); }
        self.host_view_of_new_alias(key, va_page);
        true
    }

    /// Drops virtual aliases inside `[start, end)` when the title remaps/unmaps virtual memory.
    /// The underlying physical tile stays alive so a subsequent remap of the same backing page reuses it.
    pub fn drop_views_in(&mut self, start: u64, end: u64) -> Vec<u64> {
        let lo = start & !(GRANULE - 1);
        let hi = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
        if lo >= hi {
            return Vec::new();
        }
        if !self.excluded_vas.is_empty() {
            let stale: Vec<u64> = self.excluded_vas.range(lo..hi).copied().collect();
            if !stale.is_empty() {
                self.excluded_dirty = true;
                for va in stale {
                    self.excluded_vas.remove(&va);
                    if let Some(f) = self.filters { f.clear_excluded(va); }
                }
            }
        }
        let gone: Vec<(u64, PageKey)> = self
            .va_to_page
            .range(lo..hi)
            .map(|(&va, &key)| (va, key))
            .collect();
        let light = light::gate(&self.light_ok);
        let mut out = Vec::with_capacity(gone.len());
        for (va, key) in gone {
            self.va_to_page.remove(&va);
            self.pn_vas.remove(&va);
            self.pending_vas.remove(&va);
            if light { self.pn_log.borrow_mut().note(va, None, light::SPANS | light::PN); }
            if let Some(entry) = self.tiles.get_mut(&key) {
                entry.aliases.remove(&va);
            }
            self.freed_vas.insert(va);
            out.push(va);
        }
        out
    }

    /// Demotes `key` out of the live tile registry, returning its entry and all live alias VAs.
    pub fn demote_page(
        &mut self, key: PageKey, mark_host: bool, lost: bool,
    ) -> Option<(TileEntry<T>, Vec<u64>)> {
        let entry = self.tiles.remove(&key)?;
        if let Some(f) = self.filters { f.remove_tile(key); }
        self.tiles_dirty = true;
        let light = self.light_ok.get() && light::demote_enabled() && (!entry.pending || light::insert_enabled());
        self.light_ok.set(light);
        self.exposed.remove(&key);
        let aliases: Vec<u64> = entry.aliases.iter().copied().collect();
        for &va in &aliases {
            if self.va_to_page.get(&va) == Some(&key) {
                self.va_to_page.remove(&va);
                self.pn_vas.remove(&va);
                self.pending_vas.remove(&va);
                if light { self.pn_log.borrow_mut().note(va, None, light::SPANS | light::PN); }
            }
            if lost {
                self.lost_vas.insert(va);
            } else {
                self.freed_vas.insert(va);
            }
        }
        if mark_host {
            self.host_pages.insert(key);
            self.cpu_demotions = self.cpu_demotions.saturating_add(1);
        }
        self.placed_tiles = self.tiles.len() as u64;
        Some((entry, aliases))
    }

    /// Demotes `key` with exponential cooldown backoff instead of an immediate permanent host ban.
    /// Strikes `1..=max_strikes` cool off for `base_frames << (strike - 1)` frames; exceeding
    /// `max_strikes` marks the page permanently host-only (`host_pages`).
    pub fn demote_page_cooldown(
        &mut self,
        key: PageKey,
        now_frame: u64,
        base_frames: u64,
        max_strikes: u32,
        lost: bool,
    ) -> Option<(TileEntry<T>, Vec<u64>)> {
        let strike = self.host_cooldowns.get(&key).map_or(1, |&(_, s)| s.saturating_add(1));
        if strike > max_strikes {
            self.host_cooldowns.remove(&key);
            return self.demote_page(key, true, lost);
        }
        let out = self.demote_page(key, false, lost)?;
        let shift = (strike - 1).min(16);
        let delay = base_frames.saturating_mul(1u64 << shift);
        let until = now_frame.saturating_add(delay);
        self.host_cooldowns.insert(key, (until, strike));
        self.next_cooldown_frame = self.next_cooldown_frame.min(until);
        self.cpu_demotions = self.cpu_demotions.saturating_add(1);
        Some(out)
    }

    /// Returns `true` if any cooldown deadline expired at `now_frame`, advancing `next_cooldown_frame`
    /// to the earliest future deadline (`u64::MAX` when none remain pending).
    pub fn has_expired_cooldown(&mut self, now_frame: u64) -> bool {
        if now_frame < self.next_cooldown_frame {
            return false;
        }
        let mut any_expired = false;
        let mut next = u64::MAX;
        for &(until, _) in self.host_cooldowns.values() {
            if now_frame >= until {
                any_expired = true;
            } else {
                next = next.min(until);
            }
        }
        self.next_cooldown_frame = next;
        if any_expired { self.host_cooldowns.retain(|_, &mut (until, strike)| strike != 0 || now_frame < until); } // a hold with no strike (`hold_pages`) has nothing to remember once it ended
        any_expired
    }

    /// Returns all keys in `backing` overlapping byte range `[offset, offset + len)`.
    pub fn overlapping(&self, backing: u64, offset: u64, len: u64) -> Vec<(PageKey, u64, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let start_page = offset / GRANULE;
        let end_byte = offset.saturating_add(len);
        let end_page = end_byte.saturating_sub(1) / GRANULE;
        let mut hits = Vec::new();
        for (&key, _) in self.tiles.range((backing, start_page)..=(backing, end_page)) {
            let page_start = key.1 * GRANULE;
            let page_end = page_start + GRANULE;
            let lo = offset.max(page_start);
            let hi = end_byte.min(page_end);
            if lo < hi {
                hits.push((key, lo - page_start, hi - lo));
            }
        }
        hits
    }
}

#[path = "vram_tiles_filter.rs"]
mod filter;
pub use filter::LiveFilters;
#[path = "vram_tiles_hostview.rs"]
mod hostview;
pub use hostview::HostViews;
#[path = "vram_tiles_light.rs"]
mod light;
#[path = "vram_tiles_lru.rs"]
mod lru;
#[path = "vram_tiles_hostbound.rs"]
mod hostbound;
#[path = "vram_tiles_quarantine.rs"]
mod quarantine;
#[path = "vram_tiles_backoff.rs"]
mod backoff;
pub use backoff::Backoff;

#[cfg(test)]
#[path = "vram_tiles_tests.rs"]
mod tests;

#[cfg(test)]
mod bounds_tests {
    use super::*;

    fn naive_overlap(spans: &[(u64, u64)], start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else { return false };
        if len == 0 {
            return false;
        }
        spans.iter().any(|&(lo, hi)| lo < end && start < hi)
    }

    fn naive_span_in(spans: &[(u64, u64)], va: u64) -> Option<(u64, u64)> {
        spans.iter().copied().find(|&(lo, hi)| va >= lo && va < hi)
    }

    fn naive_readable_end(spans: &[(u64, u64)], start: u64, end: u64) -> u64 {
        if start >= end {
            return end;
        }
        match spans.iter().copied().find(|&(_, hi)| hi > start) {
            Some((lo, _)) if lo < end => lo.max(start),
            _ => end,
        }
    }

    #[test]
    fn fast_span_lookups_match_naive_across_sizes_and_edges() {
        let p = GRANULE;
        for &count in &[0usize, 1, 2, 3, 5, 16, 32, 64] {
            let mut spans = Vec::new();
            let mut base = 0x10_0000_0000u64;
            for i in 0..count {
                let len = (1 + (i % 3) as u64) * p;
                spans.push((base, base + len));
                base += len + (1 + (i % 2) as u64) * p;
            }
            let win_origin = 0x10_0000_0000u64 + p;
            let win_size = base.saturating_sub(win_origin).saturating_sub(p);
            let spans_eytz = build_eytz(&spans);
            let prot_none_spans = Arc::new(spans.clone());
            let prot_none_eytz_src = spans_eytz.as_ref().map(|_| Arc::clone(&prot_none_spans));
            let map = TileMap {
                spans: Arc::new(spans.clone()),
                spans_eytz: spans_eytz.clone(),
                pending_spans: empty_spans(),
                pending_eytz: None,
                prot_none_spans,
                prot_none_eytz: spans_eytz,
                prot_none_eytz_src,
                host_spans: empty_spans(),
                reach_spans: empty_spans(),
                reach_eytz: None,
                prot_none_gen: 1,
                window_base: 0x5e_0000_0000,
                window_origin: win_origin,
                window_size: win_size,
            };

            let mut pts = vec![0u64, 1, p, 0x10_0000_0000 - p, 0x10_0000_0000 - 1, base, base + p, u64::MAX - 1, u64::MAX];
            for &(lo, hi) in &spans {
                pts.extend([lo - 1, lo, lo + 1, (lo + hi) / 2, hi - 1, hi, hi + 1]);
            }
            let lens = [0u64, 1, 16, p - 1, p, p + 1, 4 * p, 64 * p, u64::MAX];
            for &s in &pts {
                assert_eq!(span_in(&spans, s), naive_span_in(&spans, s), "count={count} s={s:#x}");
                assert_eq!(map.span_at(s), naive_span_in(&spans, s));
                let naive_room = naive_span_in(&spans, s).and_then(|(_, hi)| {
                    let win_end = win_origin.saturating_add(win_size);
                    let end = hi.min(win_end);
                    (s >= win_origin && s < end).then_some(end - s)
                });
                assert_eq!(map.device_room(s), naive_room, "count={count} s={s:#x}");
                let naive_addr = naive_span_in(&spans, s).and_then(|_| {
                    let off = s.checked_sub(win_origin)?;
                    (off < win_size).then(|| 0x5e_0000_0000u64.wrapping_add(off))
                });
                assert_eq!(map.device_address(s), naive_addr, "count={count} s={s:#x}");
                for &l in &lens {
                    assert_eq!(spans_overlap(&spans, s, l), naive_overlap(&spans, s, l), "count={count} s={s:#x} l={l:#x}");
                    assert_eq!(map.owns_any(s, l), naive_overlap(&spans, s, l));
                    let end = s.saturating_add(l);
                    assert_eq!(map.readable_end(s, end), naive_readable_end(&spans, s, end));
                }
            }
        }
    }
}
