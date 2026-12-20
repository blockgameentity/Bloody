//! Texture-maker hygiene for `vram_tiles`: what a texture make may cost the tile book.
//!
//! **Why (w122, probe on = `VICTORY_HOLE_PROBE=1` vs off).** The cheaper promotion promotes 3x the tiles
//! (71.6k vs 22.1k, 4.7 GB uploaded vs 1.3 GB), and the texture maker pays for every one of them that lies
//! under a texture it is about to read: `t.texture` p99 5.2 -> 15.7 ms, `frame texture` 21 -> 151 ms/frame,
//! `frame gpu_detile` 88 ms/frame, `dur.gpu_detile_source` 6.9 -> 18.7 s and `dur.placed_prelude` 5.6 -> 18.9 s
//! over the window. Both are the maker's two tile-book calls, not the detile arithmetic (`t.detile` is
//! 2 us p50 on both sides):
//!
//! * `texture_source::keep_out_of_tiles` -> [`exclude`]: every first make of a texture range takes `REG`
//!   (and bumps the skip epoch) to add its pages to the excluded set, even when no tile overlaps it;
//! * `gpu_detile::resolve_gpu_source` -> `demote_overlapping`: a tile under the source is demoted with
//!   `MixedCooldown` (30 frames, no strike limit), publishes the whole span map again (`publish_full` 55.5k vs
//!   8.5k: 65k alias pages in a `BTreeMap` per call, under `REG`) and retires the heap-root stamps.
//!
//! `REG` is the promoter's too: `phase.reg_wait_us` 20.4 s vs 2.5 s, `reg_held_us` 25.5 s vs 6.7 s, so each of
//! those calls queues behind a 0.6 ms (max 34 ms) promoter scope, and the promoter behind them. The
//! counters cannot separate the two callers' shares of the wait, so each has its own switch:
//!
//! * `VICTORY_TEX_EXCLUDE_DEFER=1` (default off): an exclusion whose range no published or pending tile
//!   overlaps is written to a leaf list ([`Pending`], no `REG`, no skip-epoch bump: an exclusion can only
//!   add negative promotion answers) and applied by the promoter at the start of its next drain
//!   ([`apply_pending`]: the same `sync::exclude_host_range`, so a tile promoted in the meantime is
//!   demoted then). A range a tile overlaps, or a full list, takes the old synchronous path.
//! * `VICTORY_TEX_TILE_STRIKES=<n>` (default off, `0`/unset = the old `MixedCooldown`, never banned): a tile
//!   the texture maker demotes cools 30, 60, .. frames per strike and, past `n` strikes, is host-banned like
//!   a tile the title keeps faulting on. A page that keeps being a texture source is texture memory:
//!   promoting it again only to demote it at the next make is the churn. Banned pages show up as
//!   `placement ... banned` (they read like `cooling` today), so the PCIe cost of the ban is already paid.
//!
//! Counters: `vram_tiles.tex.{excl_deferred, excl_sync, excl_applied, excl_live_demoted, excl_overflow,
//! demote_calls, demote_tiles}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use super::demote::{DemotePolicy, demote_keys_batch};
use super::{MAX_ENSURE_SPAN, PUBLISHED, REG, coherent, fast, sync};

/// Deferred exclusions kept at most; past it a call takes the synchronous path.
const PENDING_CAP: usize = 4096;
/// Frames the first texture-source cooldown lasts (doubling per strike): `MixedCooldown`'s own.
pub(super) const COOLDOWN_BASE: u64 = 30;

static EXCL_DEFERRED: AtomicU64 = AtomicU64::new(0);
static EXCL_SYNC: AtomicU64 = AtomicU64::new(0);
static EXCL_APPLIED: AtomicU64 = AtomicU64::new(0);
static EXCL_LIVE_DEMOTED: AtomicU64 = AtomicU64::new(0);
static EXCL_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static DEMOTE_CALLS: AtomicU64 = AtomicU64::new(0);
static DEMOTE_TILES: AtomicU64 = AtomicU64::new(0);

fn defer_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_EXCLUDE_DEFER").is_ok_and(|v| v.trim() == "1"))
}

/// `VICTORY_TEX_TILE_STRIKES`: `Some(n)` with `n >= 1`, else off.
fn parse_strikes(v: Option<&str>) -> Option<u32> {
    v.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&n| n >= 1)
}

fn strikes() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| parse_strikes(std::env::var("VICTORY_TEX_TILE_STRIKES").ok().as_deref()))
}

/// Page-aligned `[lo, hi)` ranges awaiting exclusion, merged where they touch.
#[derive(Default)]
struct Pending {
    ranges: Vec<(u64, u64)>,
}

impl Pending {
    /// Records `[start, start + len)`; `false` = the list is full (the caller goes synchronous).
    fn push(&mut self, start: u64, len: u64, cap: usize) -> bool {
        let lo = start & !(GRANULE - 1);
        let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
        if hi <= lo {
            return true;
        }
        // Most calls repeat or extend the last range (a texture pool is walked in order).
        if let Some(last) = self.ranges.iter_mut().rev().take(8).find(|r| lo <= r.1 && hi >= r.0) {
            last.0 = last.0.min(lo);
            last.1 = last.1.max(hi);
            return true;
        }
        if self.ranges.len() >= cap {
            return false;
        }
        self.ranges.push((lo, hi));
        true
    }

    fn take(&mut self) -> Vec<(u64, u64)> {
        let mut r = std::mem::take(&mut self.ranges);
        r.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(r.len());
        for (lo, hi) in r {
            match merged.last_mut() {
                Some(m) if lo <= m.1 => m.1 = m.1.max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        merged
    }
}

static PENDING: Mutex<Pending> = Mutex::new(Pending { ranges: Vec::new() });
static PENDING_N: AtomicUsize = AtomicUsize::new(0);

/// `sync::exclude_host_range` for `[start, start + len)` (at most 64 MiB), deferred when it can be.
pub(super) fn exclude(start: u64, len: u64) {
    if defer_on() && !PUBLISHED.load().owns_any(start, len) {
        let mut p = PENDING.lock();
        if p.push(start, len, PENDING_CAP) {
            PENDING_N.store(p.ranges.len(), Relaxed);
            EXCL_DEFERRED.fetch_add(1, Relaxed);
            return;
        }
        EXCL_OVERFLOW.fetch_add(1, Relaxed);
    }
    EXCL_SYNC.fetch_add(1, Relaxed);
    sync::exclude_host_range(start, len);
}

/// Applies the deferred exclusions; the promoter calls it before each drain (so before it picks tiles).
pub(super) fn apply_pending() {
    if PENDING_N.load(Relaxed) == 0 {
        return;
    }
    let ranges = {
        let mut p = PENDING.lock();
        PENDING_N.store(0, Relaxed);
        p.take()
    };
    for (lo, hi) in ranges {
        let mut at = lo;
        while at < hi {
            let bytes = (hi - at).min(64 << 20);
            let before = super::DEMOTED.load(Relaxed);
            sync::exclude_host_range(at, bytes);
            EXCL_LIVE_DEMOTED.fetch_add(super::DEMOTED.load(Relaxed).saturating_sub(before), Relaxed);
            EXCL_APPLIED.fetch_add(1, Relaxed);
            at += bytes;
        }
    }
}

/// `vram_tiles::demote_overlapping` for a texture's GPU source: with `VICTORY_TEX_TILE_STRIKES` a tile
/// under it cools per strike and is host-banned past the limit instead of cooling forever.
pub(crate) fn demote_for_texture(start: u64, len: u64) -> usize {
    let _tag = super::reglock::tag(super::reglock::Site::Demote);
    let Some(strikes) = strikes() else { return super::demote_overlapping(start, len) };
    if !super::enabled() || len == 0 {
        return 0;
    }
    DEMOTE_CALLS.fetch_add(1, Relaxed);
    let span = len.min(MAX_ENSURE_SPAN);
    coherent::note_forced_host(start, span);
    let (mut at, end, mut done) = (start, start.saturating_add(span), 0);
    while at < end {
        let bytes = (end - at).min(64 << 20);
        if fast::fast_enabled() {
            fast::bump_skip_epoch();
        }
        let keys = REG.lock().live_keys_in_va_range(at, bytes);
        let policy = if fast::fast_enabled() { DemotePolicy::TextureCooldown(strikes) } else { DemotePolicy::NoBan };
        done += demote_keys_batch(&keys, policy);
        at += bytes;
    }
    DEMOTE_TILES.fetch_add(done as u64, Relaxed);
    done
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("excl_deferred", &EXCL_DEFERRED),
        ("excl_sync", &EXCL_SYNC),
        ("excl_applied", &EXCL_APPLIED),
        ("excl_live_demoted", &EXCL_LIVE_DEMOTED),
        ("excl_overflow", &EXCL_OVERFLOW),
        ("demote_calls", &DEMOTE_CALLS),
        ("demote_tiles", &DEMOTE_TILES),
    ] {
        out.push((format!("vram_tiles.tex.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_devmem::vram_tiles::TileRegistry;

    const G: u64 = GRANULE;

    #[test]
    fn the_strike_switch_reads_a_positive_number_only() {
        assert_eq!(parse_strikes(None), None);
        assert_eq!(parse_strikes(Some("0")), None);
        assert_eq!(parse_strikes(Some("off")), None);
        assert_eq!(parse_strikes(Some(" 2 ")), Some(2));
    }

    #[test]
    fn pending_ranges_page_align_merge_and_end_at_the_cap() {
        let mut p = Pending::default();
        // 0x1_8000 .. 0x2_8000 covers pages 1 and 2 (and a repeat of it changes nothing).
        assert!(p.push(G + 0x8000, G, 8));
        assert!(p.push(G + 0x8000, G, 8));
        assert_eq!(p.ranges, vec![(G, 3 * G)]);
        // A range that touches the last one extends it; a distant one is its own.
        assert!(p.push(3 * G, 2 * G, 8));
        assert!(p.push(100 * G, 1, 8));
        assert_eq!(p.take(), vec![(G, 5 * G), (100 * G, 101 * G)]);
        // Empty ranges are accepted and recorded as nothing.
        assert!(p.push(7 * G, 0, 8));
        assert!(p.take().is_empty());
        // Full: a new distant range is refused, one that merges still fits.
        let mut p = Pending::default();
        assert!(p.push(10 * G, G, 2) && p.push(20 * G, G, 2));
        assert!(!p.push(30 * G, G, 2));
        assert!(p.push(11 * G, G, 2));
        assert_eq!(p.take(), vec![(10 * G, 12 * G), (20 * G, 21 * G)]);
    }

    #[test]
    fn take_merges_ranges_that_only_became_adjacent_through_a_later_push() {
        let mut p = Pending::default();
        // Nine singles (more than the 8 the merge looks back over), then one that spans the gap.
        for i in 0..9u64 {
            assert!(p.push((10 + 2 * i) * G, G, 64));
        }
        assert!(p.push(10 * G, 19 * G, 64));
        let got = p.take();
        assert_eq!(got, vec![(10 * G, 29 * G)]);
    }

    /// A page the texture maker keeps demoting cools twice, then is host-banned for good: the
    /// policy `DemotePolicy::TextureCooldown(2)` is `demote_page_cooldown(.., 30, 2, ..)`.
    #[test]
    fn a_texture_source_page_is_banned_after_its_strikes() {
        let mut reg: TileRegistry<u8> = TileRegistry::default();
        let key = (7, 3);
        let va = 0x2000_0000u64;
        for strike in 1..=3u64 {
            reg.insert_tile(key, 0, &[va], false);
            let _ = reg.demote_page_cooldown(key, 100 * strike, COOLDOWN_BASE, 2, false).expect("live");
            if strike < 3 {
                let now = 100 * strike;
                assert!(reg.is_host_or_cooling(key, now + COOLDOWN_BASE - 1), "cooling for the first strike's base (doubling after)");
            }
            assert_eq!(reg.is_host(key), strike == 3, "banned only past the strike limit (strike {strike})");
        }
        assert!(reg.is_host_or_cooling(key, 0), "a banned page never promotes again");
    }
}
