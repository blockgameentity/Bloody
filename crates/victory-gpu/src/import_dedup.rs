//! Single-flight coordinator for concurrent host/physical memory imports.
//!
//! Eliminates duplicate `vkAllocateMemory(ImportMemoryHostPointerInfoEXT)` and
//! `mmap` storms when multiple threads (`list`, `tex-make`, `async_make`,
//! `heap-scan`, `gpu_detile`) simultaneously fault on addresses in the same
//! 64 MiB VMA or 256 MiB physical chunk.
//!
//! Behind `VICTORY_IMPORT_BATCH=1` (accepts `1|on|true`, default OFF, runtime,
//! no shader cache key change):
//! * `acquire_range` prefers a **covering** in-flight import over an arbitrary
//!   partial overlap, eliminating wasted multi-hop join waits;
//! * exposes `import.batch.dedup_*` counters for live A/B verification;
//! * provides [`coalesce_ranges`] and [`BatchRangeFlight`] (sorted interval
//!   table with `prefix_max_hi` for O(log N) overlap queries).

use rustc_hash::FxHashMap as HashMap;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// Joiners that gave up on a leader.
static JOIN_EXPIRED: AtomicU64 = AtomicU64::new(0);
static DEDUP_EXACT_JOINS: AtomicU64 = AtomicU64::new(0);
static DEDUP_COVERING_JOINS: AtomicU64 = AtomicU64::new(0);
static DEDUP_PARTIAL_JOINS: AtomicU64 = AtomicU64::new(0);
static DEDUP_JOIN_WAITS: AtomicU64 = AtomicU64::new(0);
static DEDUP_JOIN_WAIT_US: AtomicU64 = AtomicU64::new(0);
static DEDUP_JOIN_MAX_US: AtomicU64 = AtomicU64::new(0);
static DEDUP_JOIN_HITS: AtomicU64 = AtomicU64::new(0);

/// Parses a boolean runtime switch accepting `1|on|true` (trimmed, ASCII case-insensitive).
pub(crate) fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// Whether `VICTORY_IMPORT_BATCH` is active (default OFF; `1|on|true`, no shader key change).
pub(crate) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_on(std::env::var("VICTORY_IMPORT_BATCH").ok().as_deref());
        if on {
            crate::counters::register_provider(batch_dedup_fields);
            tracing::info!("victory-gpu: VICTORY_IMPORT_BATCH=1 active (batched prefault + covering-first import dedup)");
        }
        on
    })
}

fn batch_dedup_fields(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("exact_joins", &DEDUP_EXACT_JOINS),
        ("covering_joins", &DEDUP_COVERING_JOINS),
        ("partial_joins", &DEDUP_PARTIAL_JOINS),
        ("join_waits", &DEDUP_JOIN_WAITS),
        ("join_wait_us", &DEDUP_JOIN_WAIT_US),
        ("join_max_us", &DEDUP_JOIN_MAX_US),
        ("join_hits", &DEDUP_JOIN_HITS),
        ("join_expired", &JOIN_EXPIRED),
    ] {
        out.push((format!("import.batch.dedup_{name}"), val.load(Ordering::Relaxed)));
    }
}

/// How many joins ran past [`join_bound`] so far.
pub(crate) fn join_expired() -> u64 {
    JOIN_EXPIRED.load(Ordering::Relaxed)
}

/// How long a joiner waits for the leader of an import (default 100 ms: a 256 MiB
/// import is ~52 ms); `VICTORY_IMPORT_JOIN_MS=0` = unbounded (the old behaviour).
fn join_bound() -> Option<Duration> {
    static MS: OnceLock<u64> = OnceLock::new();
    match *MS.get_or_init(|| std::env::var("VICTORY_IMPORT_JOIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(100)) {
        0 => None,
        ms => Some(Duration::from_millis(ms)),
    }
}

/// Kind of in-flight range match chosen for a joiner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JoinKind {
    Exact,
    Covering,
    Partial,
}

struct Slot<V> {
    state: Mutex<Option<Option<V>>>,
    done: Condvar,
}

impl<V: Clone> Slot<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
            done: Condvar::new(),
        }
    }

    /// Waits for the leader up to [`join_bound`]; past it the answer is `None`
    /// (every caller treats a joined `None` as "not served here", and tries
    /// again or falls back), so a leader stuck in the driver never parks a
    /// title thread. `VICTORY_IMPORT_JOIN_MS=0` waits without bound.
    fn wait(&self, track: bool) -> Option<V> {
        let mut guard = self.state.lock();
        if let Some(ref res) = *guard {
            if track {
                DEDUP_JOIN_HITS.fetch_add(1, Ordering::Relaxed);
            }
            return res.clone();
        }
        let began = track.then(Instant::now);
        let bound = join_bound();
        let deadline = bound.map(|b| Instant::now() + b);
        let mut _crit = None;
        loop {
            if let Some(ref res) = *guard {
                if let Some(t) = began {
                    let us = t.elapsed().as_micros() as u64;
                    DEDUP_JOIN_WAITS.fetch_add(1, Ordering::Relaxed);
                    DEDUP_JOIN_WAIT_US.fetch_add(us, Ordering::Relaxed);
                    DEDUP_JOIN_MAX_US.fetch_max(us, Ordering::Relaxed);
                    if res.is_some() {
                        DEDUP_JOIN_HITS.fetch_add(1, Ordering::Relaxed);
                    }
                }
                return res.clone();
            }
            _crit.get_or_insert_with(|| crate::critspan::WAIT_IMPORT_JOIN.span());
            match deadline {
                None => self.done.wait(&mut guard),
                Some(d) => {
                    if self.done.wait_until(&mut guard, d).timed_out() && guard.is_none() {
                        if let Some(t) = began {
                            let us = t.elapsed().as_micros() as u64;
                            DEDUP_JOIN_WAITS.fetch_add(1, Ordering::Relaxed);
                            DEDUP_JOIN_WAIT_US.fetch_add(us, Ordering::Relaxed);
                            DEDUP_JOIN_MAX_US.fetch_max(us, Ordering::Relaxed);
                        }
                        let n = JOIN_EXPIRED.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            tracing::warn!(n, bound_ms = bound.map_or(0, |b| b.as_millis() as u64), "an import leader was still at it past the join bound: the joiner goes on without it");
                        }
                        return None;
                    }
                }
            }
        }
    }

    fn complete(&self, value: Option<V>) {
        let mut guard = self.state.lock();
        *guard = Some(value);
        self.done.notify_all();
    }
}

/// Active in-flight single-flight map keyed by `K`.
pub(crate) struct SingleFlight<K: Copy + Eq + Hash, V: Clone> {
    active: Mutex<HashMap<K, Arc<Slot<V>>>>,
}

pub(crate) enum Flight<'a, K: Copy + Eq + Hash, V: Clone> {
    Leader(LeaderGuard<'a, K, V>),
    Joined(Option<V>),
}

pub(crate) struct LeaderGuard<'a, K: Copy + Eq + Hash, V: Clone> {
    owner: &'a SingleFlight<K, V>,
    key: K,
    slot: Arc<Slot<V>>,
    completed: bool,
}

impl<'a, K: Copy + Eq + Hash, V: Clone> LeaderGuard<'a, K, V> {
    pub(crate) fn finish(mut self, value: Option<V>) {
        self.owner.active.lock().remove(&self.key);
        self.slot.complete(value);
        self.completed = true;
    }
}

impl<K: Copy + Eq + Hash, V: Clone> Drop for LeaderGuard<'_, K, V> {
    fn drop(&mut self) {
        if !self.completed {
            self.owner.active.lock().remove(&self.key);
            self.slot.complete(None);
        }
    }
}

impl<K: Copy + Eq + Hash, V: Clone> SingleFlight<K, V> {
    pub(crate) fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::default()),
        }
    }

    /// Claims leadership for `key`, or waits for an existing in-flight leader
    /// with the exact same `key`.
    pub(crate) fn acquire_key(&self, key: K) -> Flight<'_, K, V> {
        let batch = batch_enabled();
        let existing = {
            let mut map = self.active.lock();
            if let Some(slot) = map.get(&key) {
                Ok(Arc::clone(slot))
            } else {
                let slot = Arc::new(Slot::new());
                map.insert(key, Arc::clone(&slot));
                Err(slot)
            }
        };
        match existing {
            Ok(slot) => {
                if batch {
                    DEDUP_EXACT_JOINS.fetch_add(1, Ordering::Relaxed);
                }
                Flight::Joined(slot.wait(batch))
            }
            Err(slot) => Flight::Leader(LeaderGuard {
                owner: self,
                key,
                slot,
                completed: false,
            }),
        }
    }
}

/// Selects the best active overlapping slot: exact > covering > largest overlap.
fn find_best_overlap<V: Clone>(
    map: &HashMap<(u64, u64), Arc<Slot<V>>>,
    address: u64,
    key: (u64, u64),
) -> Option<(JoinKind, Arc<Slot<V>>)> {
    if let Some(slot) = map.get(&key) {
        return Some((JoinKind::Exact, Arc::clone(slot)));
    }
    if map.is_empty() {
        return None;
    }
    let (req_lo, req_len) = key;
    let req_hi = req_lo.saturating_add(req_len);
    let mut best_partial: Option<(u64, Arc<Slot<V>>)> = None;
    for (&(b, s), slot) in map.iter() {
        let b_hi = b.saturating_add(s);
        let covers_addr = address >= b && address < b_hi;
        let overlaps = req_lo < b_hi && req_hi > b;
        if !covers_addr && !overlaps {
            continue;
        }
        if b <= req_lo && req_hi <= b_hi && covers_addr {
            return Some((JoinKind::Covering, Arc::clone(slot)));
        }
        let ov_lo = b.max(req_lo);
        let ov_hi = b_hi.min(req_hi);
        let ov_len = ov_hi.saturating_sub(ov_lo);
        if best_partial.as_ref().is_none_or(|(best, _)| ov_len > *best) {
            best_partial = Some((ov_len, Arc::clone(slot)));
        }
    }
    best_partial.map(|(_, slot)| (JoinKind::Partial, slot))
}

impl<V: Clone> SingleFlight<(u64, u64), V> {
    /// Claims leadership for `(base, span)`, or joins any active in-flight
    /// range `(b, s)` overlapping `[base .. base + span)` or covering `address`.
    pub(crate) fn acquire_range(&self, address: u64, key: (u64, u64)) -> Flight<'_, (u64, u64), V> {
        let batch = batch_enabled();
        self.acquire_range_inner(address, key, batch)
    }

    fn acquire_range_inner(&self, address: u64, key: (u64, u64), covering_first: bool) -> Flight<'_, (u64, u64), V> {
        let (req_lo, req_len) = key;
        let req_hi = req_lo.saturating_add(req_len);
        let existing = {
            let mut map = self.active.lock();
            if covering_first {
                match find_best_overlap(&map, address, key) {
                    Some((kind, slot)) => Ok((kind, slot)),
                    None => {
                        let slot = Arc::new(Slot::new());
                        map.insert(key, Arc::clone(&slot));
                        Err(slot)
                    }
                }
            } else if let Some(slot) = map.get(&key) {
                Ok((JoinKind::Exact, Arc::clone(slot)))
            } else if let Some((_, slot)) = map.iter().find(|&((b, s), _)| {
                let b_hi = b.saturating_add(*s);
                (address >= *b && address < b_hi) || (req_lo < b_hi && req_hi > *b)
            }) {
                Ok((JoinKind::Partial, Arc::clone(slot)))
            } else {
                let slot = Arc::new(Slot::new());
                map.insert(key, Arc::clone(&slot));
                Err(slot)
            }
        };
        match existing {
            Ok((kind, slot)) => {
                if covering_first {
                    match kind {
                        JoinKind::Exact => {
                            DEDUP_EXACT_JOINS.fetch_add(1, Ordering::Relaxed);
                        }
                        JoinKind::Covering => {
                            DEDUP_COVERING_JOINS.fetch_add(1, Ordering::Relaxed);
                        }
                        JoinKind::Partial => {
                            DEDUP_PARTIAL_JOINS.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Flight::Joined(slot.wait(covering_first))
            }
            Err(slot) => Flight::Leader(LeaderGuard {
                owner: self,
                key,
                slot,
                completed: false,
            }),
        }
    }
}

/// Coalesces sorted/unsorted `[base, base + len)` ranges separated by at most
/// `max_gap` bytes into merged ranges of at most `max_span` bytes.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn coalesce_ranges(ranges: &[(u64, u64)], max_gap: u64, max_span: u64) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(_, len)| len > 0)
        .map(|(base, len)| (base, base.saturating_add(len)))
        .collect();
    if sorted.is_empty() {
        return Vec::new();
    }
    sorted.sort_unstable_by_key(|&(lo, hi)| (lo, hi));
    let mut out = Vec::with_capacity(sorted.len());
    let (mut cur_lo, mut cur_hi) = sorted[0];
    for &(lo, hi) in &sorted[1..] {
        let merged_hi = cur_hi.max(hi);
        let gap_ok = lo <= cur_hi.saturating_add(max_gap);
        let span_ok = merged_hi.saturating_sub(cur_lo) <= max_span;
        if gap_ok && span_ok {
            cur_hi = merged_hi;
        } else {
            out.push((cur_lo, cur_hi - cur_lo));
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    out.push((cur_lo, cur_hi - cur_lo));
    out
}

/// Sorted interval entry for [`BatchRangeFlight`].
struct RangeEntry<V> {
    lo: u64,
    hi: u64,
    prefix_max_hi: u64,
    slot: Arc<Slot<V>>,
}

/// O(log N) sorted single-flight interval coordinator with prefix-max pruning
/// and covering-first join selection.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BatchRangeFlight<V: Clone> {
    entries: Mutex<Vec<RangeEntry<V>>>,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BatchLeaderGuard<'a, V: Clone> {
    owner: &'a BatchRangeFlight<V>,
    lo: u64,
    hi: u64,
    slot: Arc<Slot<V>>,
    completed: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum BatchFlight<'a, V: Clone> {
    Leader(BatchLeaderGuard<'a, V>),
    Joined(JoinKind, Option<V>),
}

#[cfg_attr(not(test), allow(dead_code))]
impl<V: Clone> BatchLeaderGuard<'_, V> {
    pub(crate) fn finish(mut self, value: Option<V>) {
        self.owner.remove(self.lo, self.hi, &self.slot);
        self.slot.complete(value);
        self.completed = true;
    }
}

impl<V: Clone> Drop for BatchLeaderGuard<'_, V> {
    fn drop(&mut self) {
        if !self.completed {
            self.owner.remove(self.lo, self.hi, &self.slot);
            self.slot.complete(None);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl<V: Clone> BatchRangeFlight<V> {
    pub(crate) fn new() -> Self {
        Self { entries: Mutex::new(Vec::new()) }
    }

    fn recompute_prefix(entries: &mut [RangeEntry<V>], from: usize) {
        let mut max_hi = if from > 0 { entries[from - 1].prefix_max_hi } else { 0 };
        for e in &mut entries[from..] {
            max_hi = max_hi.max(e.hi);
            e.prefix_max_hi = max_hi;
        }
    }

    fn remove(&self, lo: u64, hi: u64, slot: &Arc<Slot<V>>) {
        let mut entries = self.entries.lock();
        if let Some(idx) = entries
            .iter()
            .position(|e| e.lo == lo && e.hi == hi && Arc::ptr_eq(&e.slot, slot))
        {
            entries.remove(idx);
            Self::recompute_prefix(&mut entries, idx);
        }
    }

    /// Queries the best matching active interval in O(log N + k), or inserts a new leader slot.
    pub(crate) fn acquire_range(&self, address: u64, key: (u64, u64)) -> BatchFlight<'_, V> {
        let (req_lo, req_len) = key;
        let req_hi = req_lo.saturating_add(req_len);
        let q_lo = req_lo.min(address);
        let q_hi = req_hi.max(address.saturating_add(1));
        let found = {
            let mut entries = self.entries.lock();
            let hi_idx = entries.partition_point(|e| e.lo < q_hi);
            let mut best_cover: Option<Arc<Slot<V>>> = None;
            let mut best_partial: Option<(u64, Arc<Slot<V>>)> = None;
            let mut exact: Option<Arc<Slot<V>>> = None;
            let mut i = hi_idx;
            while i > 0 {
                i -= 1;
                let e = &entries[i];
                if e.prefix_max_hi <= q_lo {
                    break;
                }
                let covers_addr = address >= e.lo && address < e.hi;
                let overlaps = req_lo < e.hi && req_hi > e.lo;
                if !covers_addr && !overlaps {
                    continue;
                }
                if e.lo == req_lo && e.hi == req_hi {
                    exact = Some(Arc::clone(&e.slot));
                    break;
                }
                if e.lo <= req_lo && req_hi <= e.hi && covers_addr && best_cover.is_none() {
                    best_cover = Some(Arc::clone(&e.slot));
                    continue;
                }
                let ov_len = e.hi.min(req_hi).saturating_sub(e.lo.max(req_lo));
                if best_partial.as_ref().is_none_or(|(best, _)| ov_len > *best) {
                    best_partial = Some((ov_len, Arc::clone(&e.slot)));
                }
            }
            if let Some(slot) = exact {
                Ok((JoinKind::Exact, slot))
            } else if let Some(slot) = best_cover {
                Ok((JoinKind::Covering, slot))
            } else if let Some((_, slot)) = best_partial {
                Ok((JoinKind::Partial, slot))
            } else {
                let slot = Arc::new(Slot::new());
                let ins = entries.partition_point(|e| (e.lo, e.hi) <= (req_lo, req_hi));
                entries.insert(
                    ins,
                    RangeEntry {
                        lo: req_lo,
                        hi: req_hi,
                        prefix_max_hi: req_hi,
                        slot: Arc::clone(&slot),
                    },
                );
                Self::recompute_prefix(&mut entries, ins);
                Err(slot)
            }
        };
        match found {
            Ok((kind, slot)) => BatchFlight::Joined(kind, slot.wait(false)),
            Err(slot) => BatchFlight::Leader(BatchLeaderGuard {
                owner: self,
                lo: req_lo,
                hi: req_hi,
                slot,
                completed: false,
            }),
        }
    }
}

#[cfg(test)]
#[path = "import_dedup_tests.rs"]
mod tests;
