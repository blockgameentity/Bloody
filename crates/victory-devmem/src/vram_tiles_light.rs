//! Published snapshots of a [`TileRegistry`]: the full rebuild, and the cheap one for a registry whose
//! only change since the last publish is `PROT_NONE` <-> `PROT_READ` flips of whole tiles (a CPU
//! snapshot of a GPU-written tile, or its rearm). Plus the set of tiles a snapshot exposed.
//!
//! A flip does not move a span or an alias, so the ready/pending spans of the previous map stay valid;
//! only `prot_none_spans` change, by the pages the flips logged. Any structural change (insert, alias,
//! drop, pending) switches the log off until the next full [`TileRegistry::snapshot_map`]. A *demotion* of a ready tile
//! (2026-12-20, `VICTORY_VRAM_TILES_LIGHT_DEMOTE`, default on) only removes its alias pages: the log keeps them and the
//! light map clears them from the ready and `PROT_NONE` spans (w208: 16k full publishes of ~0.6 ms under the registry lock
//! against 483 light ones, most after a fault demotion).

use std::sync::{Arc, OnceLock};

use super::{PageKey, TileMap, TileRegistry, empty_spans, hostbound, next_prot_none_gen, push_span};
use crate::GRANULE;

/// A page's state in the map: `None` = absent, else `(pending, prot_none)`.
pub(super) type Page = Option<(bool, bool)>;
/// Which span lists a logged change can touch: ready + pending membership, and the `PROT_NONE` spans.
pub(super) const SPANS: u8 = 1;
pub(super) const PN: u8 = 2;

/// What changed since the last full snapshot while only [`TileRegistry::snapshot_map_light`]-safe changes happened:
/// per touched page, the state the registry's maps gave it after the change (the last entry of a page wins).
#[derive(Default)]
pub(super) struct Log {
    pages: Vec<(u64, Page, u8)>,
}

impl Log {
    pub(super) fn note(&mut self, va: u64, page: Page, what: u8) {
        self.pages.push((va, page, what));
    }
}

/// Whether tile creation, alias adds, pending transitions, view drops and demotions of pending tiles keep the registry
/// light-publishable (`VICTORY_VRAM_TILES_LIGHT_INSERT`, default on, `=0` = each of them forces the next publish to rebuild
/// the whole map, the behaviour before 2026-12-20; w215 made 9.9k batches of 4 tiles, three full rebuilds each under `REG`).
pub(super) fn insert_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_LIGHT_INSERT").map_or(true, |v| v.trim() != "0"))
}

/// `light_ok` after a creation, alias add, pending change or view drop: still on only while those are light-publishable
/// (`VICTORY_VRAM_TILES_LIGHT_INSERT`); `true` = the change is to be logged.
pub(super) fn gate(light_ok: &std::cell::Cell<bool>) -> bool {
    let on = light_ok.get() && insert_enabled();
    light_ok.set(on);
    on
}

/// Whether a demotion keeps the registry light-publishable (`VICTORY_VRAM_TILES_LIGHT_DEMOTE`, default on, `=0` = a demotion
/// forces the next publish to rebuild the whole map, the behaviour before 2026-12-20).
pub(super) fn demote_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_LIGHT_DEMOTE").map_or(true, |v| v.trim() != "0"))
}

/// Whether `snapshot_map_light` uses the zero-trap Blood `span_flips` kernel (`VICTORY_BLOOD_SPAN_FLIPS=0` = Rust).
fn blood_span_flips_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BLOOD_SPAN_FLIPS").map_or(true, |v| v.trim() != "0"))
}

/// Applies strictly sorted `(va, on)` flips (`on`: 0/1) to `prev`, returning `(new_arc, changed)`.
fn update_spans(prev: &Arc<Vec<(u64, u64)>>, va: &[u64], on: &[u8]) -> (Arc<Vec<(u64, u64)>>, bool) {
    if va.is_empty() { return (Arc::clone(prev), false); }
    if blood_span_flips_enabled() {
        match victory_blood::span_flips::probe_changed_spans(prev, va, on) {
            Some(false) => return (Arc::clone(prev), false),
            Some(true) => if let Some((v, chg)) = victory_blood::span_flips::apply_tracked_vec(prev, va, on, GRANULE) {
                return if chg { (if v.is_empty() { empty_spans() } else { Arc::new(v) }, true) } else { (Arc::clone(prev), false) };
            },
            None => {}
        }
    }
    let flips: Vec<(u64, bool)> = va.iter().copied().zip(on.iter().map(|&b| b != 0)).collect();
    let (v, changed) = apply_flips_tracked(prev, &flips);
    if changed { (if v.is_empty() { empty_spans() } else { Arc::new(v) }, true) } else { (Arc::clone(prev), false) }
}

impl<T> TileRegistry<T> {
    /// Remembers a tile a CPU snapshot made readable (see [`Self::take_exposed`]).
    pub fn mark_exposed(&mut self, key: PageKey) {
        self.exposed.insert(key);
    }

    /// Puts keys back that a rearm could not process.
    pub fn restore_exposed(&mut self, keys: impl IntoIterator<Item = PageKey>) {
        self.exposed.extend(keys);
    }

    /// The exposed tiles, emptying the set (a demoted tile leaves it by itself).
    pub fn take_exposed(&mut self) -> Vec<PageKey> {
        std::mem::take(&mut self.exposed).into_iter().collect()
    }

    pub fn exposed_len(&self) -> usize {
        self.exposed.len()
    }

    /// Marks `key` a seam page (`vram_tiles_seam.rs`): kept as a VRAM tile whatever the CPU does. It leaves the
    /// host ban and the cooldown book and is not put back there while marked (`true` = newly marked).
    pub fn mark_seam(&mut self, key: PageKey) -> bool {
        self.host_pages.remove(&key);
        self.host_cooldowns.remove(&key);
        self.seam_keys.insert(key)
    }
    pub fn unmark_seam(&mut self, key: PageKey) -> bool { self.seam_keys.remove(&key) }
    pub fn is_seam(&self, key: PageKey) -> bool { self.seam_keys.contains(&key) }
    pub fn seam_keys(&self) -> Vec<PageKey> { self.seam_keys.iter().copied().collect() }

    /// A CPU touch demoted `key` (the fault path); see [`Self::is_cpu_hostile`].
    pub fn mark_cpu_struck(&mut self, key: PageKey) {
        if self.cpu_struck.len() > 1 << 20 {
            self.cpu_struck.clear();
        }
        let until = self.host_cooldowns.get(&key).map_or(0, |&(until, _)| until);
        self.cpu_struck.insert(key, until);
    }

    /// Whether the CPU is the reason `key` is off the tiles at `now_frame`: host-banned, or cooling after a
    /// fault strike. A page cooling only as collateral of a mixed view (`demote_page_hold`, the escalating
    /// `MixedCooldown`) is not: a shadow screen that counted those refused every view the tiles had just
    /// demoted (w134: `CpuWritten { granules: 24, hostile: 24 }`).
    pub fn is_cpu_hostile(&self, key: PageKey, now_frame: u64) -> bool {
        !self.seam_keys.contains(&key)
            && (self.host_pages.contains(&key)
                || (self.cpu_struck.contains_key(&key) && self.host_cooldowns.get(&key).is_some_and(|&(until, _)| now_frame < until)))
    }

    /// When `key`'s cooldown ends (`None`: not cooling).
    pub fn cooldown_until(&self, key: PageKey) -> Option<u64> {
        self.host_cooldowns.get(&key).map(|&(until, _)| until)
    }

    /// Demotes `key` as collateral of a mixed view: it cools until `until` (never shorter than a
    /// cooldown it already has) and its strike count is left alone. An escalating strike here made a
    /// tile that was only in the way of another page's cooldown cool 30 << n frames, which in turn
    /// made every view over it mixed (see [`Self::demote_page_cooldown`], `MixedCooldown`).
    pub fn demote_page_hold(&mut self, key: PageKey, until: u64) -> Option<(super::TileEntry<T>, Vec<u64>)> {
        let out = self.demote_page(key, false, false)?;
        let (old_until, strike) = self.host_cooldowns.get(&key).copied().unwrap_or((0, 0));
        let until = until.max(old_until);
        self.yield_seam(key, until);
        self.host_cooldowns.insert(key, (until, strike));
        self.next_cooldown_frame = self.next_cooldown_frame.min(until);
        Some(out)
    }

    /// Keeps the pages `keys` out of tiles until `until`: the neighbours of a page the CPU just wrote
    /// (hot-first promotion's quarantine, `vram_tiles_hot_quarantine.rs`). The pages are not tiles, so
    /// nothing is read back: each gets a cooldown (never shorter than one it already has) and its strike
    /// count is left alone, so the next real fault is strike 1 + whatever it had. Live tiles, seam pages
    /// and pages banned for good are skipped. Entries that hold no strike are swept once they expire
    /// (see [`Self::has_expired_cooldown`]). Returns how many pages were newly held or held longer.
    pub fn hold_pages(&mut self, keys: &[PageKey], until: u64) -> usize {
        let mut held = 0;
        for &key in keys {
            if self.tiles.contains_key(&key) || self.seam_keys.contains(&key) || self.host_pages.contains(&key) {
                continue;
            }
            let (old_until, strike) = self.host_cooldowns.get(&key).copied().unwrap_or((0, 0));
            if until > old_until {
                self.host_cooldowns.insert(key, (until, strike));
                held += 1;
            }
        }
        if held != 0 {
            self.next_cooldown_frame = self.next_cooldown_frame.min(until);
        }
        held
    }

    /// [`Self::snapshot_map`] the slow way (a tile lookup per alias): the reference in tests.
    #[cfg(test)]
    pub(crate) fn snapshot_map_reference(&self, window_base: u64, window_origin: u64, window_size: u64) -> TileMap {
        let (mut spans, mut pending_spans, mut prot_none_spans) = (Vec::new(), Vec::new(), Vec::new());
        for (&va, &key) in &self.va_to_page {
            let (pending, prot_none) = self.tiles.get(&key).map_or((false, false), |e| (e.pending, e.prot_none));
            push_span(if pending { &mut pending_spans } else { &mut spans }, va);
            if prot_none { push_span(&mut prot_none_spans, va); }
        }
        let spans_eytz = super::build_eytz(&spans);
        let pending_eytz = super::build_eytz(&pending_spans);
        let prot_none_spans = if prot_none_spans.is_empty() { empty_spans() } else { Arc::new(prot_none_spans) };
        let prot_none_eytz = super::build_eytz(&prot_none_spans);
        let prot_none_eytz_src = prot_none_eytz.as_ref().map(|_| Arc::clone(&prot_none_spans));
        TileMap {
            spans: if spans.is_empty() { empty_spans() } else { Arc::new(spans) },
            pending_spans: if pending_spans.is_empty() { empty_spans() } else { Arc::new(pending_spans) },
            prot_none_spans,
            host_spans: empty_spans(),
            reach_spans: empty_spans(),
            spans_eytz,
            pending_eytz,
            prot_none_eytz,
            prot_none_eytz_src,
            reach_eytz: None,
            prot_none_gen: 0,
            window_base,
            window_origin,
            window_size,
        }
        .with_host(self.host_spans())
    }

    pub fn snapshot_map(&self, window_base: u64, window_origin: u64, window_size: u64) -> TileMap {
        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(self.va_to_page.len() / 4);
        let mut pending_spans: Vec<(u64, u64)> = Vec::new();
        if self.pending_vas.is_empty() {
            for &va in self.va_to_page.keys() { push_span(&mut spans, va); }
        } else {
            for &va in self.va_to_page.keys() {
                push_span(if self.pending_vas.contains(&va) { &mut pending_spans } else { &mut spans }, va);
            }
        }
        let mut prot_none_spans: Vec<(u64, u64)> = Vec::new();
        for &va in &self.pn_vas { push_span(&mut prot_none_spans, va); }
        // From here on the log records every flip until the next structural change.
        self.light_ok.set(true);
        *self.pn_log.borrow_mut() = Log::default();
        let spans_eytz = super::build_eytz(&spans);
        let pending_eytz = super::build_eytz(&pending_spans);
        let prot_none_spans = if prot_none_spans.is_empty() { empty_spans() } else { Arc::new(prot_none_spans) };
        let prot_none_eytz = super::build_eytz(&prot_none_spans);
        let prot_none_eytz_src = prot_none_eytz.as_ref().map(|_| Arc::clone(&prot_none_spans));
        TileMap {
            spans: if spans.is_empty() { empty_spans() } else { Arc::new(spans) },
            pending_spans: if pending_spans.is_empty() { empty_spans() } else { Arc::new(pending_spans) },
            prot_none_spans,
            host_spans: empty_spans(),
            reach_spans: empty_spans(),
            spans_eytz,
            pending_eytz,
            prot_none_eytz,
            prot_none_eytz_src,
            reach_eytz: None,
            prot_none_gen: next_prot_none_gen(),
            window_base,
            window_origin,
            window_size,
        }
        .with_host(self.host_spans())
    }

    /// The map after only `prot_none` flips since `prev` was built from this registry by
    /// [`Self::snapshot_map`] / this method (the caller publishes under the registry lock, so `prev`
    /// is the last map). `None` when anything else changed: take a full snapshot.
    pub fn snapshot_map_light(&self, prev: &TileMap) -> Option<TileMap> {
        if !self.light_ok.get() {
            return None;
        }
        let Log { mut pages } = std::mem::take(&mut *self.pn_log.borrow_mut());
        if pages.is_empty() {
            return Some(prev.clone());
        }
        // The final state of every touched page (a stable sort keeps the order of one page's entries).
        pages.sort_by_key(|p| p.0);
        let (mut rva, mut ron, mut pva, mut pon, mut nva, mut non) = (Vec::<u64>::new(), Vec::<u8>::new(), Vec::<u64>::new(), Vec::<u8>::new(), Vec::<u64>::new(), Vec::<u8>::new());
        let mut i = 0;
        while i < pages.len() {
            let va = pages[i].0;
            let (mut page, mut what) = (None, 0u8);
            while i < pages.len() && pages[i].0 == va {
                (page, what) = (pages[i].1, what | pages[i].2);
                i += 1;
            }
            if what & SPANS != 0 {
                rva.push(va);
                ron.push(u8::from(matches!(page, Some((false, _)))));
                pva.push(va);
                pon.push(u8::from(matches!(page, Some((true, _)))));
            }
            if what & PN != 0 {
                nva.push(va);
                non.push(u8::from(matches!(page, Some((_, true)))));
            }
        }
        let (spans, _) = update_spans(&prev.spans, &rva, &ron);
        let (pending_spans, _) = update_spans(&prev.pending_spans, &pva, &pon);
        let (prot_none_spans, pn_changed) = update_spans(&prev.prot_none_spans, &nva, &non);
        let prot_none_gen = if pn_changed { next_prot_none_gen() } else { prev.prot_none_gen };
        let host_spans = Arc::clone(&prev.host_spans);
        // The reach joins `spans` with the host-bound pages: only a real span change can move it.
        let reach_spans = if Arc::ptr_eq(&spans, &prev.spans) {
            Arc::clone(&prev.reach_spans)
        } else if host_spans.is_empty() {
            empty_spans()
        } else {
            hostbound::union_arc(&spans, &host_spans)
        };
        let spans_eytz = if Arc::ptr_eq(&spans, &prev.spans) {
            prev.spans_eytz.clone()
        } else {
            super::build_eytz(&spans)
        };
        let pending_eytz = if Arc::ptr_eq(&pending_spans, &prev.pending_spans) {
            prev.pending_eytz.clone()
        } else {
            super::build_eytz(&pending_spans)
        };
        let (prot_none_eytz, prot_none_eytz_src) = if Arc::ptr_eq(&prot_none_spans, &prev.prot_none_spans) {
            (prev.prot_none_eytz.clone(), prev.prot_none_eytz_src.clone())
        } else {
            let eytz = super::build_eytz(&prot_none_spans);
            let src = eytz.as_ref().map(|_| Arc::clone(&prot_none_spans));
            (eytz, src)
        };
        let reach_eytz = if Arc::ptr_eq(&reach_spans, &prev.reach_spans) {
            prev.reach_eytz.clone()
        } else {
            super::build_eytz(&reach_spans)
        };
        Some(TileMap {
            spans,
            pending_spans,
            prot_none_spans,
            host_spans,
            reach_spans,
            spans_eytz,
            pending_eytz,
            prot_none_eytz,
            prot_none_eytz_src,
            reach_eytz,
            prot_none_gen,
            window_base: prev.window_base,
            window_origin: prev.window_origin,
            window_size: prev.window_size,
        })
    }
}

/// Flips up to this many go through [`apply_few_tracked`] (a copy and a few edits, no rebuild pass over every span).
const FEW_FLIPS: usize = 32;

/// [`apply_flips_tracked`] for a few flips: clones the spans (one memcpy) and edits them in place, one binary search per page.
fn apply_few_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    let mut out = spans.to_vec();
    let mut changed = false;
    for &(va, on) in flips {
        let i = out.partition_point(|s| s.1 <= va);
        let inside = out.get(i).is_some_and(|s| s.0 <= va);
        if on && !inside {
            changed = true;
            let joins_prev = i > 0 && out[i - 1].1 == va;
            let joins_next = out.get(i).is_some_and(|s| s.0 == va + GRANULE);
            match (joins_prev, joins_next) {
                (true, true) => { out[i - 1].1 = out[i].1; out.remove(i); },
                (true, false) => out[i - 1].1 = va + GRANULE,
                (false, true) => out[i].0 = va,
                (false, false) => out.insert(i, (va, va + GRANULE)),
            }
        } else if !on && inside {
            changed = true;
            let (lo, hi) = out[i];
            match (lo == va, hi == va + GRANULE) {
                (true, true) => { out.remove(i); },
                (true, false) => out[i].0 = va + GRANULE,
                (false, true) => out[i].1 = va,
                (false, false) => { out[i].1 = va; out.insert(i + 1, (va + GRANULE, hi)); },
            }
        }
    }
    (out, changed)
}

/// [`apply_flips`], also reporting whether the resulting spans differ from `spans`.
fn apply_flips_tracked(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> (Vec<(u64, u64)>, bool) {
    if flips.is_empty() {
        return (spans.to_vec(), false);
    }
    if flips.len() <= FEW_FLIPS {
        return apply_few_tracked(spans, flips);
    }
    let out = apply_flips(spans, flips);
    let changed = out.as_slice() != spans;
    (out, changed)
}

/// `spans` (sorted, disjoint, merged `[lo, hi)`) with every page of `flips` set (`true`) or cleared
/// (`false`); one linear pass over the spans and the flips.
fn apply_flips(spans: &[(u64, u64)], flips: &[(u64, bool)]) -> Vec<(u64, u64)> {
    if flips.is_empty() {
        return spans.to_vec();
    }
    if flips.len() <= FEW_FLIPS {
        return apply_few_tracked(spans, flips).0;
    }
    let cleared: Vec<u64> = flips.iter().filter(|&&(_, on)| !on).map(|&(va, _)| va).collect();
    // Clear: split every span around the cleared pages inside it.
    let mut kept: Vec<(u64, u64)> = Vec::with_capacity(spans.len() + cleared.len());
    let mut at = 0;
    for &(lo, hi) in spans {
        at += cleared[at..].partition_point(|&va| va < lo);
        let mut start = lo;
        while let Some(&va) = cleared.get(at).filter(|&&va| va < hi) {
            if va > start {
                kept.push((start, va));
            }
            start = va + GRANULE;
            at += 1;
        }
        if start < hi {
            kept.push((start, hi));
        }
    }
    // Set: merge the two sorted interval lists.
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(kept.len() + flips.len() - cleared.len());
    let mut sets = flips.iter().filter(|&&(_, on)| on).map(|&(va, _)| (va, va + GRANULE)).peekable();
    let mut kept = kept.into_iter().peekable();
    loop {
        let next = match (kept.peek(), sets.peek()) {
            (Some(&k), Some(&s)) => if k.0 <= s.0 { kept.next() } else { sets.next() },
            (Some(_), None) => kept.next(),
            (None, Some(_)) => sets.next(),
            (None, None) => break,
        };
        let (lo, hi) = next.expect("peeked");
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const P: u64 = GRANULE;

    fn map_of(reg: &TileRegistry<u32>) -> TileMap {
        reg.snapshot_map(1 << 40, 0, 512 << 30)
    }

    /// Deterministic xorshift, so a failure replays.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn apply_flips_matches_a_page_set_model() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2000 {
            let n = 1 + rng.next() % 40;
            let mut model: std::collections::BTreeSet<u64> = (0..n).map(|_| (rng.next() % 64) * P).collect();
            let mut spans = Vec::new();
            for &va in &model { push_span(&mut spans, va); }
            let mut flip_map = BTreeMap::new();
            for _ in 0..rng.next() % 60 {
                flip_map.insert((rng.next() % 72) * P, rng.next() & 1 == 0);
            }
            let flips: Vec<(u64, bool)> = flip_map.into_iter().collect();
            for &(va, on) in &flips {
                if on { model.insert(va); } else { model.remove(&va); }
            }
            let mut want = Vec::new();
            for &va in &model { push_span(&mut want, va); }
            assert_eq!(apply_flips(&spans, &flips), want, "spans {spans:?} flips {flips:?}");
        }
    }

    #[test]
    fn light_snapshot_equals_a_full_one_after_random_flips() {
        let mut rng = Rng(0xdead_beef_cafe_f00d);
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..24u64 {
            reg.insert_tile((1, i), i as u32, &[(0x100 + i) * P, (0x300 + i * 3) * P], rng.next() & 1 == 0);
        }
        let mut prev = map_of(&reg);
        for _ in 0..400 {
            for _ in 0..1 + rng.next() % 6 {
                let key = (1, rng.next() % 24);
                reg.set_prot_none(key, rng.next() & 1 == 0);
            }
            let light = reg.snapshot_map_light(&prev).expect("only flips happened");
            assert_eq!(light, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
            prev = light;
        }
    }

    /// Random flips and demotions (with host-bound pages in the reach): the light map is the full one every time.
    #[test]
    fn light_snapshot_equals_a_full_one_after_random_demotions() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..40u64 {
            reg.insert_tile((1, i), i as u32, &[(0x100 + i) * P, (0x300 + i * 3) * P, (0x301 + i * 3) * P], rng.next() & 1 == 0);
        }
        assert!(reg.bind_host_va(0x2ff * P, (2, 0)));
        let mut prev = map_of(&reg);
        let (mut light_n, mut full_n) = (0, 0);
        for _ in 0..600 {
            for _ in 0..1 + rng.next() % 5 {
                let key = (1, rng.next() % 40);
                match rng.next() % 4 {
                    0 => { reg.demote_page(key, false, false); },
                    1 => { reg.demote_page_cooldown(key, 0, 30, 3, false); },
                    2 => { reg.demote_page_hold(key, 100); },
                    _ => { reg.set_prot_none(key, rng.next() & 1 == 0); },
                }
            }
            let want = reg.snapshot_map_reference(1 << 40, 0, 512 << 30);
            match reg.snapshot_map_light(&prev) {
                Some(light) => { light_n += 1; assert_eq!(light, want); prev = light; }
                None => { full_n += 1; prev = map_of(&reg); assert_eq!(prev, want); }
            }
            if reg.len() < 8 {
                for i in 0..40u64 {
                    if reg.get((1, i)).is_none() { reg.insert_tile((1, i), i as u32, &[(0x100 + i) * P, (0x300 + i * 3) * P], false); }
                }
                prev = map_of(&reg);
            }
        }
        assert!(light_n > 200, "light {light_n} full {full_n}");
    }

    #[test]
    fn a_host_binding_forces_a_full_snapshot_but_creation_does_not() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 0), 0, &[0x100 * P], true);
        reg.insert_tile((1, 1), 1, &[0x101 * P], false);
        let prev = map_of(&reg);
        assert!(reg.snapshot_map_light(&prev).is_some(), "nothing changed: the light map is the old one");
        reg.set_prot_none((1, 1), true);
        reg.add_alias((1, 0), 0x200 * P);
        assert_eq!(reg.snapshot_map_light(&prev), Some(reg.snapshot_map_reference(1 << 40, 0, 512 << 30)), "an alias add is light");
        let full = map_of(&reg);
        reg.set_prot_none((1, 0), false);
        assert_eq!(reg.snapshot_map_light(&full), Some(reg.snapshot_map_reference(1 << 40, 0, 512 << 30)));
        reg.demote_page((1, 0), false, false);
        assert_eq!(reg.snapshot_map_light(&full), Some(reg.snapshot_map_reference(1 << 40, 0, 512 << 30)), "a demotion only removes pages");
        let full = map_of(&reg);
        reg.set_pending((1, 1), true);
        assert_eq!(reg.snapshot_map_light(&full), Some(reg.snapshot_map_reference(1 << 40, 0, 512 << 30)), "pending is light");
        let full = map_of(&reg);
        assert!(reg.bind_host_va(0x300 * P, (2, 0)));
        assert!(reg.snapshot_map_light(&full).is_none(), "a host-bound page moves the reach: full rebuild");
    }

    /// The batch life of a tile (insert pending + protect flips, bind, ready) and every other mutation, in random order,
    /// with several operations between two publishes: the light map is the full one every time, and light dominates.
    #[test]
    fn light_snapshot_equals_a_full_one_after_random_creation_and_removal() {
        let mut rng = Rng(0x0bad_cafe_f00d_1234);
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        let mut prev = map_of(&reg);
        let (mut light_n, mut full_n) = (0, 0);
        for step in 0..3000u32 {
            for _ in 0..1 + rng.next() % 6 {
                let key = (1 + rng.next() % 2, rng.next() % 48);
                let va = (0x100 + rng.next() % 160) * P;
                match rng.next() % 11 {
                    0 | 1 => {
                        if reg.get(key).is_none() {
                            let mut vas = vec![va, (0x100 + rng.next() % 160) * P];
                            if rng.next() & 1 == 0 { vas.push((0x100 + rng.next() % 160) * P); }
                            reg.insert_tile(key, step, &vas, rng.next() & 1 == 0);
                            if rng.next() % 3 != 0 { reg.set_pending(key, true); }
                        }
                    }
                    2 => { reg.add_alias(key, va); }
                    3 | 4 => { reg.set_pending(key, rng.next() & 1 == 0); }
                    5 => { reg.set_prot_none(key, rng.next() & 1 == 0); }
                    6 => { reg.drop_views_in(va, va + rng.next() % 5 * P); }
                    7 => { reg.demote_page(key, false, rng.next() & 1 == 0); }
                    8 => { reg.demote_page_cooldown(key, u64::from(step), 2, 3, false); }
                    9 => { reg.demote_page_hold(key, 100); }
                    _ => {
                        if rng.next() % 40 == 0 { reg.bind_host_va((0x400 + rng.next() % 16) * P, (9, rng.next() % 4)); }
                        if rng.next() % 40 == 0 { reg.take_host_bound_in(0x400 * P, 0x410 * P); }
                    }
                }
            }
            let want = reg.snapshot_map_reference(1 << 40, 0, 512 << 30);
            match reg.snapshot_map_light(&prev) {
                Some(light) => { light_n += 1; assert_eq!(light, want, "step {step}"); prev = light; }
                None => { full_n += 1; prev = map_of(&reg); assert_eq!(prev, want, "step {step}"); }
            }
        }
        assert!(light_n > 2000 && full_n < 200, "light {light_n} full {full_n}");
    }

    #[test]
    fn exposed_keys_are_taken_once_and_leave_with_their_tile() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..3 {
            reg.insert_tile((1, i), 0, &[(0x100 + i) * P], false);
            reg.mark_exposed((1, i));
        }
        reg.mark_exposed((1, 1));
        assert_eq!(reg.exposed_len(), 3);
        reg.demote_page((1, 1), false, false);
        assert_eq!(reg.take_exposed(), [(1, 0), (1, 2)]);
        assert_eq!(reg.exposed_len(), 0);
        reg.restore_exposed([(1, 2)]);
        assert_eq!(reg.take_exposed(), [(1, 2)]);
    }

    /// Cooling that spreads: view A is mixed by a faulted page (cooling until 100); its tile T is
    /// demoted; view B over T is then mixed because T cools; and so on. Escalating strikes make each
    /// round cool longer than the last; a hold tied to the cause never goes past it.
    #[test]
    fn collateral_hold_does_not_escalate_but_collateral_cooldown_does() {
        let mut escalating: TileRegistry<u32> = TileRegistry::default();
        let mut held: TileRegistry<u32> = TileRegistry::default();
        for reg in [&mut escalating, &mut held] {
            reg.insert_tile((1, 0), 0, &[P], false);
        }
        let cause_until = 100;
        let mut last_escalating = 0;
        for round in 0..6u64 {
            let now = 1000 * round;
            escalating.insert_tile((1, 0), 0, &[P], false);
            escalating.demote_page_cooldown((1, 0), now, 30, u32::MAX, false).unwrap();
            let until = escalating.cooldown_until((1, 0)).unwrap();
            assert!(until - now >= last_escalating, "round {round}");
            last_escalating = until - now;
            held.insert_tile((1, 0), 0, &[P], false);
            held.demote_page_hold((1, 0), cause_until).unwrap();
            assert_eq!(held.cooldown_until((1, 0)), Some(cause_until), "round {round}");
        }
        assert!(last_escalating >= 30 << 5, "the old policy doubles every round: {last_escalating}");
        assert!(!held.is_host((1, 0)), "a hold never bans a page for good");
    }

    #[test]
    fn only_a_struck_page_is_cpu_hostile_collateral_cooling_is_not() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..3 {
            reg.insert_tile((1, i), 0, &[(i + 1) * P], false);
        }
        // 0: a CPU fault strike; 1: collateral hold; 2: collateral escalating cooldown (strike 1, but not the CPU).
        reg.demote_page_cooldown((1, 0), 10, 30, 3, false).unwrap();
        reg.mark_cpu_struck((1, 0));
        reg.demote_page_hold((1, 1), 90).unwrap();
        reg.demote_page_cooldown((1, 2), 10, 30, u32::MAX, false).unwrap();
        for k in 0..3 {
            assert!(reg.is_host_or_cooling((1, k), 20), "all three cool");
        }
        assert!(reg.is_cpu_hostile((1, 0), 20));
        assert!(!reg.is_cpu_hostile((1, 1), 20));
        assert!(!reg.is_cpu_hostile((1, 2), 20));
        assert!(!reg.is_cpu_hostile((1, 0), 40), "a strike ends with its cooldown");
        reg.mark_host((1, 1));
        assert!(reg.is_cpu_hostile((1, 1), 1000), "a host ban is the CPU for good");
    }

    #[test]
    fn hold_keeps_a_longer_existing_cooldown_and_the_strike_count() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 0), 0, &[P], false);
        reg.demote_page_cooldown((1, 0), 10, 30, 3, false).unwrap(); // strike 1, until 40
        reg.insert_tile((1, 0), 0, &[P], false);
        reg.demote_page_hold((1, 0), 25).unwrap();
        assert_eq!(reg.cooldown_until((1, 0)), Some(40));
        reg.insert_tile((1, 0), 0, &[P], false);
        reg.demote_page_hold((1, 0), 90).unwrap();
        assert_eq!(reg.cooldown_until((1, 0)), Some(90));
        // The next real fault is strike 2 (60 frames), not strike 3.
        reg.insert_tile((1, 0), 0, &[P], false);
        reg.demote_page_cooldown((1, 0), 100, 30, 3, false).unwrap();
        assert_eq!(reg.cooldown_until((1, 0)), Some(160));
    }

    #[test]
    fn a_page_hold_keeps_neighbours_out_of_tiles_without_striking_them() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 1), 0, &[P], false); // a live tile: left alone
        reg.mark_seam((1, 2));
        reg.mark_host((1, 3)); // banned for good: nothing to add
        reg.demote_page_cooldown((1, 4), 10, 30, 3, false); // not a tile: no entry, no strike
        reg.insert_tile((1, 5), 0, &[2 * P], false);
        reg.demote_page_cooldown((1, 5), 10, 30, 3, false).unwrap(); // strike 1, until 40
        let keys: Vec<_> = (0..8).map(|p| (1, p)).collect();
        assert_eq!(reg.hold_pages(&keys, 500), 5, "pages 0, 4, 5, 6, 7");
        for p in [0, 4, 5, 6, 7] {
            assert!(reg.is_host_or_cooling((1, p), 499) && !reg.is_host_or_cooling((1, p), 500), "page {p}");
        }
        assert!(!reg.is_host_or_cooling((1, 1), 100) && !reg.is_host_or_cooling((1, 2), 100), "a tile and a seam page stay");
        assert!(reg.is_host((1, 3)));
        // Never shorter than what a page has, and the strike survives: the next fault is strike 2 (60 frames).
        assert_eq!(reg.hold_pages(&keys, 100), 0);
        assert_eq!(reg.cooldown_until((1, 5)), Some(500));
        reg.insert_tile((1, 5), 0, &[2 * P], false);
        reg.demote_page_cooldown((1, 5), 600, 30, 3, false).unwrap();
        assert_eq!(reg.cooldown_until((1, 5)), Some(660));
    }

    #[test]
    fn expired_holds_without_a_strike_are_forgotten_and_the_rest_stay() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.hold_pages(&[(1, 0), (1, 1)], 50);
        reg.insert_tile((1, 1), 0, &[P], false);
        reg.demote_page_cooldown((1, 1), 10, 30, 3, false).unwrap(); // strike 1, until 40 (the hold said 50 first)
        assert_eq!(reg.cooldown_until((1, 1)), Some(40));
        reg.hold_pages(&[(1, 1)], 50);
        assert!(!reg.has_expired_cooldown(49));
        assert!(reg.has_expired_cooldown(50));
        assert_eq!(reg.cooldown_until((1, 0)), None, "the strike-free hold is gone");
        assert!(reg.cooldown_until((1, 1)).is_some(), "the striked page keeps its count");
    }

    #[test]
    fn light_snapshot_shares_unchanged_spans_and_keeps_prot_none_gen() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        reg.insert_tile((1, 0), 0, &[0x100 * P], true);
        reg.insert_tile((1, 1), 1, &[0x101 * P], false);
        assert!(reg.bind_host_va(0x102 * P, (2, 0)));
        let m0 = map_of(&reg);
        let gen0 = m0.prot_none_gen;
        assert_ne!(gen0, 0);

        // No mutations at all: every Arc is shared and prot_none_gen stays put.
        let m_noop = reg.snapshot_map_light(&m0).expect("light");
        assert_eq!(m_noop, m0);
        assert_eq!(m_noop.prot_none_gen, gen0);
        assert!(Arc::ptr_eq(&m_noop.spans, &m0.spans));
        assert!(Arc::ptr_eq(&m_noop.pending_spans, &m0.pending_spans));
        assert!(Arc::ptr_eq(&m_noop.prot_none_spans, &m0.prot_none_spans));
        assert!(Arc::ptr_eq(&m_noop.host_spans, &m0.host_spans));
        assert!(Arc::ptr_eq(&m_noop.reach_spans, &m0.reach_spans));

        // Flip pending on a tile: spans/pending change, prot_none_spans and host_spans do not.
        reg.set_pending((1, 0), true);
        let m1 = reg.snapshot_map_light(&m0).expect("light");
        assert_eq!(m1, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_eq!(m1.prot_none_gen, gen0);
        assert!(!Arc::ptr_eq(&m1.spans, &m0.spans));
        assert!(!Arc::ptr_eq(&m1.pending_spans, &m0.pending_spans));
        assert!(Arc::ptr_eq(&m1.prot_none_spans, &m0.prot_none_spans));
        assert!(Arc::ptr_eq(&m1.host_spans, &m0.host_spans));
        assert!(!Arc::ptr_eq(&m1.reach_spans, &m0.reach_spans));

        // Insert, alias, and demote PROT_READ tiles: prot_none_gen MUST NOT bump.
        reg.insert_tile((1, 2), 2, &[0x104 * P], false);
        let m2 = reg.snapshot_map_light(&m1).expect("light");
        assert_eq!(m2, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_eq!(m2.prot_none_gen, gen0);
        assert!(Arc::ptr_eq(&m2.pending_spans, &m1.pending_spans));
        assert!(Arc::ptr_eq(&m2.prot_none_spans, &m1.prot_none_spans));

        reg.add_alias((1, 2), 0x105 * P);
        let m3 = reg.snapshot_map_light(&m2).expect("light");
        assert_eq!(m3, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_eq!(m3.prot_none_gen, gen0);
        assert!(Arc::ptr_eq(&m3.prot_none_spans, &m2.prot_none_spans));

        reg.demote_page((1, 2), false, false);
        let m4 = reg.snapshot_map_light(&m3).expect("light");
        assert_eq!(m4, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_eq!(m4.prot_none_gen, gen0);
        assert!(Arc::ptr_eq(&m4.prot_none_spans, &m3.prot_none_spans));

        // Flip prot_none on (1, 1): ready/pending/host/reach stay Arc-shared, prot_none_gen bumps.
        reg.set_prot_none((1, 1), true);
        let m5 = reg.snapshot_map_light(&m4).expect("light");
        assert_eq!(m5, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_ne!(m5.prot_none_gen, gen0);
        let gen5 = m5.prot_none_gen;
        assert!(Arc::ptr_eq(&m5.spans, &m4.spans));
        assert!(Arc::ptr_eq(&m5.pending_spans, &m4.pending_spans));
        assert!(!Arc::ptr_eq(&m5.prot_none_spans, &m4.prot_none_spans));
        assert!(Arc::ptr_eq(&m5.host_spans, &m4.host_spans));
        assert!(Arc::ptr_eq(&m5.reach_spans, &m4.reach_spans));

        // Flip (1, 1) true -> false -> true inside one cycle: spans unchanged, prot_none_gen stays put.
        reg.set_prot_none((1, 1), false);
        reg.set_prot_none((1, 1), true);
        let m6 = reg.snapshot_map_light(&m5).expect("light");
        assert_eq!(m6, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_eq!(m6.prot_none_gen, gen5);
        assert!(Arc::ptr_eq(&m6.prot_none_spans, &m5.prot_none_spans));

        // Demoting a PROT_NONE tile bumps prot_none_gen.
        reg.demote_page((1, 1), false, false);
        let m7 = reg.snapshot_map_light(&m6).expect("light");
        assert_eq!(m7, reg.snapshot_map_reference(1 << 40, 0, 512 << 30));
        assert_ne!(m7.prot_none_gen, gen5);
        assert!(!Arc::ptr_eq(&m7.prot_none_spans, &m6.prot_none_spans));
    }

    #[test]
    fn apply_flips_tracked_reports_real_changes_only() {
        let base: Vec<(u64, u64)> = (0..64u64).step_by(2).map(|i| (i * P, (i + 1) * P)).collect();
        // Small no-op flip (<= FEW_FLIPS).
        let (out, changed) = apply_flips_tracked(&base, &[(0, true), (P, false), (2 * P, true)]);
        assert!(!changed);
        assert_eq!(out, base);
        // Large no-op flip (> FEW_FLIPS).
        let many_noop: Vec<(u64, bool)> = (0..64u64).map(|i| (i * P, i % 2 == 0)).collect();
        let (out, changed) = apply_flips_tracked(&base, &many_noop);
        assert!(!changed);
        assert_eq!(out, base);
        // Large real flip (> FEW_FLIPS).
        let mut many_change = many_noop;
        many_change[1].1 = true;
        let (out, changed) = apply_flips_tracked(&base, &many_change);
        assert!(changed);
        assert_eq!(out, apply_flips(&base, &many_change));
    }

    #[test]
    fn prot_none_eytz_getter_tracks_spans_arc_and_light_updates() {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        for i in 0..15u64 {
            reg.insert_tile((1, i), i as u32, &[(0x200 + i * 2) * P], true);
        }
        let m15 = map_of(&reg);
        assert!(m15.prot_none_eytz().is_none(), "below BLOOD_EYTZ_MIN_SPANS");

        reg.insert_tile((1, 15), 15, &[(0x200 + 30) * P], true);
        let m16 = map_of(&reg);
        if !super::super::blood_tile_scan_enabled() {
            assert!(m16.prot_none_eytz().is_none());
            return;
        }
        let e16 = m16.prot_none_eytz().expect("16 disjoint spans build eytz");
        assert_eq!(e16.len(), 16);

        // No-op light snapshot keeps exact same Arc<EytzRanges>.
        let m_noop = reg.snapshot_map_light(&m16).expect("light");
        let e_noop = m_noop.prot_none_eytz().expect("shared across noop");
        assert!(Arc::ptr_eq(&e_noop, &e16));

        // Non-prot_none tile insert keeps exact same Arc<EytzRanges>.
        reg.insert_tile((2, 0), 100, &[0x400 * P], false);
        let m_ro = reg.snapshot_map_light(&m_noop).expect("light");
        let e_ro = m_ro.prot_none_eytz().expect("shared across RO insert");
        assert!(Arc::ptr_eq(&e_ro, &e16));

        // Replacing pub prot_none_spans Arc (even with same len) invalidates getter.
        let mut m_replaced = m16.clone();
        let other: Vec<(u64, u64)> = (0..16u64).map(|i| ((0x800 + i * 2) * P, (0x801 + i * 2) * P)).collect();
        m_replaced.prot_none_spans = Arc::new(other);
        assert!(m_replaced.prot_none_eytz().is_none());

        // Arc::make_mut copies on write because prot_none_eytz_src retains an Arc ref.
        let mut m_mut = m16.clone();
        let orig_ptr = Arc::as_ptr(&m_mut.prot_none_spans);
        Arc::make_mut(&mut m_mut.prot_none_spans)[0] = (0x900 * P, 0x901 * P);
        assert_ne!(Arc::as_ptr(&m_mut.prot_none_spans), orig_ptr);
        assert!(m_mut.prot_none_eytz().is_none());
        assert!(m16.prot_none_eytz().is_some(), "original map remains valid");

        // Flipping one prot_none page off drops to 15 spans -> None.
        reg.set_prot_none((1, 0), false);
        let m_drop = reg.snapshot_map_light(&m_ro).expect("light");
        assert!(m_drop.prot_none_eytz().is_none());
    }
}
