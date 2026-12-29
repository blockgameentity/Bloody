//! `VICTORY_COOLING_SLIM_V2` (default OFF; `1|on|true`, trimmed ASCII case-insensitive, cached
//! `AtomicU8`, no shader cache key change): eliminates collateral `cooling` domino holds, shortens
//! recovery for provably unchanged quarantined pages via backing-file content probes, and prevents
//! tiny pool buffers from starving giant pool buffers during shadow promotion.
//!
//! ## Live evidence (`r200-w7-rt-safe`)
//! 1. **`host.cooling` (`128.4 MB/f` R, `34.5 MB/f` W):**
//!    - `collateral_bytes = 566.2 MB` (2,005 views = **82.8%** of cooling view bytes) vs
//!      `cpu_bytes = 117.4 MB` (206 views, **100%** `edge_only` and `few_hard`).
//!    - `page.quarantine_bytes = 807.3 MB` (**98.1%** of cooling page bytes) vs `cpu_bytes = 13.5 MB`
//!      (60x amplification). `lease.joined_pages = 12,373` (810.9 MiB across 615 joined views).
//!    - `keep_whole` logs show 30 MiB domino chains (`0x731c250000` -> 5 views spanning
//!      `0x731a670000..0x731c250000`) locked together by `join()` + connected-component `settle_groups`.
//!    - `cooling.probe`: **553 / 648 (85.3%)** quarantined pages were unchanged; `cpu_written = 20/32`
//!      (62.5% real CPU writers, so CPU-struck pages keep strict strike bans!).
//!    - `quarantine.relapse_expired = 87` / `expired = 8,864` (0.98% relapse).
//!    - `backoff.probations = 616`, `probation_seconds = 20`, `probation_bans = 1` (96.8% one-time).
//!      `FIRST_PROBATION = 120` is intentionally preserved (shrinking it to 48 spiked CPU faults 5.1x
//!      in `r200-w6-rt-all-v2`).
//! 2. **`host.pool` (`93.5 MB/f` W, `57.1 MB/f` R):**
//!    - All 14 hot pool buffers got `created|Ok(())` within 2.5 s (`12:23:43.379..12:23:45.018`),
//!      with zero `host.pool` log lines after `12:23:44`.
//!    - One 24 MiB buffer (`0x7073840000+25165824`) burned `53.23 GB` (`87.8 MB/f`, **94%** of all
//!      pool writes) while waiting behind 38 smaller priority pool buffers because `batch::in_turn()`
//!      sorted smallest-first with `VICTORY_PCIE_SLIM_V3` off.
//!
//! Telemetry: `vram_tiles.cooling_slim_v2.*`.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

/// Maximum hold extension (frames) for a purely `Cause::Collateral` view or non-root lease view
/// without a live struck cooldown of its own.
pub(crate) const COLLATERAL_CAP_FRAMES: u64 = 48;
/// Maximum hold cap (frames) for transient `Cause::Until` mixed-view quarantines (permanent banned
/// views still start at `LONG_HOLD = 600` and are never capped here).
pub(crate) const UNTIL_MAX_FRAMES: u64 = 256;
/// Maximum extra frames a `Cause::Until` quarantine may extend past a finite `cause_hold`.
pub(crate) const EXTRA_HOLD_CAP: u64 = 32;
/// Fine-grid ceiling in `backoff::next_on`: holds below this round to 16 frames instead of 64.
pub(crate) const FINE_BELOW_FRAMES: u64 = 1024;
/// Maximum pages joined into one fallback demotion (root views); collateral views never join.
pub(crate) const MAX_JOIN_PAGES: usize = 128;
/// Pool-buffer size threshold for front-of-batch priority when `pcie_slim_v3` is off.
/// Catches all 9 hot >= 15.94 MiB pool buffers (including 24 MiB `0x7073840000` and 48 MiB
/// `0x705f8f0000`) ahead of tiny 160 B..11 MiB pool buffers.
pub(crate) const GIANT_POOL_BYTES: u64 = 12 << 20;

/// Content-probe bounds: 64 pages/tick = at most 4 MiB/s of memfd `pread` (zero page faults).
const PROBE_SLOTS: usize = 512;
const PROBE_BATCH: usize = 64;
/// Minimum frames between two unchanged content probes before releasing a non-struck quarantine.
pub(crate) const PROBE_MIN_GAP_FRAMES: u64 = 16;
/// Sub-page granularity (4 KiB) -> 16 sub-pages per 64 KiB granule.
pub(crate) const SUBPAGE_BYTES: usize = 4096;
const SUBPAGES: usize = (GRANULE as usize) / SUBPAGE_BYTES;
const EDGE_SUBPAGE_MASK: u16 = 1 | (1 << (SUBPAGES - 1));

static C_COLLATERAL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_COLLATERAL_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_UNTIL_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_UNTIL_FRAMES_SAVED: AtomicU64 = AtomicU64::new(0);
static C_JOIN_COLLATERAL_BLOCKED: AtomicU64 = AtomicU64::new(0);
static C_JOIN_PAGES_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_DIRECT_SETTLES: AtomicU64 = AtomicU64::new(0);
static C_LEASE_EXT_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_SAMPLED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_UNCHANGED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_CHANGED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_RELEASED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_BYTES_READ: AtomicU64 = AtomicU64::new(0);
static C_PROBE_US: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_EDGE_ONLY: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_SINGLE: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_MULTI: AtomicU64 = AtomicU64::new(0);
static C_POOL_GIANT_PRIO: AtomicU64 = AtomicU64::new(0);
static C_POOL_SMALL_DEFERRED: AtomicU64 = AtomicU64::new(0);
static C_POOL_CREATED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(val));
}

pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_enabled(std::env::var("VICTORY_COOLING_SLIM_V2").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_COOLING_SLIM_V2` is active (default OFF; `1|on|true`, cached `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// Caps a `Cause::Collateral` hold to `now + COLLATERAL_CAP_FRAMES`. Never increases `until`.
#[inline]
pub(crate) fn cap_collateral_with(on: bool, until: u64, now: u64) -> (u64, u64) {
    if !on {
        return (until, 0);
    }
    let capped = until.min(now.saturating_add(COLLATERAL_CAP_FRAMES));
    (capped, until.saturating_sub(capped))
}

#[inline]
pub(crate) fn cap_collateral(until: u64, now: u64) -> u64 {
    let (capped, saved) = cap_collateral_with(enabled(), until, now);
    if saved != 0 {
        C_COLLATERAL_CAPPED.fetch_add(1, Relaxed);
        C_COLLATERAL_FRAMES_SAVED.fetch_add(saved, Relaxed);
    }
    capped
}

/// Caps a finite `Cause::Until` quarantine hold to `cause_hold + EXTRA_HOLD_CAP` (16-frame grid),
/// never shortening below `cause_hold`.
#[inline]
pub(crate) fn cap_until_with(on: bool, planned: u64, cause_hold: u64) -> (u64, u64) {
    if !on {
        return (planned, 0);
    }
    let cap = cause_hold
        .saturating_add(EXTRA_HOLD_CAP)
        .checked_next_multiple_of(16)
        .unwrap_or(u64::MAX);
    let capped = planned.min(cap).max(cause_hold);
    (capped, planned.saturating_sub(capped))
}

#[inline]
pub(crate) fn cap_until(planned: u64, cause_hold: u64) -> u64 {
    let (capped, saved) = cap_until_with(enabled(), planned, cause_hold);
    if saved != 0 {
        C_UNTIL_CAPPED.fetch_add(1, Relaxed);
        C_UNTIL_FRAMES_SAVED.fetch_add(saved, Relaxed);
    }
    capped
}

/// Effective `mixedq` max hold for transient `Cause::Until` views (permanent views are untouched).
#[inline]
pub(crate) fn until_max_frames(default_max: u64) -> u64 {
    if enabled() { default_max.min(UNTIL_MAX_FRAMES) } else { default_max }
}

/// Effective `FINE_BELOW` threshold in `backoff::next_on`.
#[inline]
pub(crate) fn fine_below(default_below: u64) -> u64 {
    if enabled() { default_below.max(FINE_BELOW_FRAMES) } else { default_below }
}

/// Maximum pages a fallback demotion may transitively join from overlapping views.
/// Returns `0` for `Cause::Collateral` (breaks domino chains) and [`MAX_JOIN_PAGES`] for roots.
#[inline]
pub(crate) fn join_page_limit_for(on: bool, join_on: bool, root: bool) -> usize {
    if !join_on {
        return 0;
    }
    if !on {
        return usize::MAX;
    }
    if root { MAX_JOIN_PAGES } else { 0 }
}

#[inline]
pub(crate) fn note_join_collateral_blocked() {
    C_JOIN_COLLATERAL_BLOCKED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_join_capped() {
    C_JOIN_PAGES_CAPPED.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_direct_settle() {
    C_DIRECT_SETTLES.fetch_add(1, Relaxed);
}

#[inline]
pub(crate) fn note_lease_ext_capped() {
    C_LEASE_EXT_CAPPED.fetch_add(1, Relaxed);
}

/// Pool priority filter when `pcie_slim_v3` is off: if any queued priority buffer is >=
/// [`GIANT_POOL_BYTES`], only giant buffers report priority so 24–48 MiB giants move in Batch #1.
#[inline]
pub(crate) fn giant_priority_filter(on: bool, v3_on: bool, has_giant: bool, len: u64) -> bool {
    if !on || v3_on || !has_giant {
        return true;
    }
    len >= GIANT_POOL_BYTES
}

#[inline]
pub(crate) fn note_pool_priority_decision(is_giant: bool, deferred: bool) {
    if deferred {
        C_POOL_SMALL_DEFERRED.fetch_add(1, Relaxed);
    } else if is_giant {
        C_POOL_GIANT_PRIO.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn note_pool_created() {
    C_POOL_CREATED.fetch_add(1, Relaxed);
}

/// Per-sub-page hash fingerprint for a 64 KiB granule (16 × 4 KiB sub-pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubpageDigest {
    pub(crate) full: u64,
    pub(crate) subs: [u64; SUBPAGES],
}

impl SubpageDigest {
    pub(crate) fn of_page(page: &[u8]) -> Self {
        debug_assert_eq!(page.len(), GRANULE as usize);
        let full = xxhash_rust::xxh3::xxh3_64(page);
        let mut subs = [0u64; SUBPAGES];
        for (i, slot) in subs.iter_mut().enumerate() {
            let lo = i * SUBPAGE_BYTES;
            *slot = xxhash_rust::xxh3::xxh3_64(&page[lo..lo + SUBPAGE_BYTES]);
        }
        Self { full, subs }
    }

    /// Returns a 16-bit mask of which 4 KiB sub-pages changed between `self` and `other`.
    pub(crate) fn diff_mask(&self, other: &Self) -> u16 {
        if self.full == other.full {
            return 0;
        }
        let mut mask = 0u16;
        for i in 0..SUBPAGES {
            if self.subs[i] != other.subs[i] {
                mask |= 1 << i;
            }
        }
        mask
    }
}

/// State tracked for one content-probed quarantine page.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbeEntry {
    pub(crate) va: u64,
    pub(crate) digest: SubpageDigest,
    pub(crate) first_frame: u64,
    pub(crate) last_frame: u64,
    pub(crate) changed: bool,
    pub(crate) dirty_mask: u16,
}

/// Outcome of observing a probed page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeVerdict {
    /// Need another observation after `PROBE_MIN_GAP_FRAMES`.
    Pending,
    /// Bytes changed (mask of dirty 4 KiB sub-pages); never release early.
    Changed(u16),
    /// Bytes stayed identical across >= `PROBE_MIN_GAP_FRAMES`; safe to release quarantine.
    Release,
}

/// Bounded map of active content probes.
#[derive(Default)]
pub(crate) struct ProbeBook {
    pub(crate) entries: FxHashMap<PageKey, ProbeEntry>,
}

impl ProbeBook {
    pub(crate) fn observe(&mut self, key: PageKey, va: u64, digest: SubpageDigest, now: u64) -> ProbeVerdict {
        if let Some(e) = self.entries.get_mut(&key) {
            e.va = va;
            let mask = e.digest.diff_mask(&digest);
            e.digest = digest;
            e.last_frame = now;
            if mask != 0 {
                e.changed = true;
                e.dirty_mask |= mask;
                return ProbeVerdict::Changed(mask);
            }
            if !e.changed && now.saturating_sub(e.first_frame) >= PROBE_MIN_GAP_FRAMES {
                return ProbeVerdict::Release;
            }
            return ProbeVerdict::Pending;
        }
        if self.entries.len() >= PROBE_SLOTS {
            let stale = now.saturating_sub(256);
            self.entries.retain(|_, e| e.last_frame >= stale);
            if self.entries.len() >= PROBE_SLOTS {
                return ProbeVerdict::Pending;
            }
        }
        self.entries.insert(
            key,
            ProbeEntry { va, digest, first_frame: now, last_frame: now, changed: false, dirty_mask: 0 },
        );
        ProbeVerdict::Pending
    }

    pub(crate) fn drop_keys(&mut self, keys: &[PageKey]) {
        for k in keys {
            self.entries.remove(k);
        }
    }
}

static PROBE_BOOK: Mutex<Option<ProbeBook>> = Mutex::new(None);

fn record_dirty_mask(mask: u16) {
    let bits = mask.count_ones();
    if mask != 0 && (mask & !EDGE_SUBPAGE_MASK) == 0 {
        C_SUBPAGE_EDGE_ONLY.fetch_add(1, Relaxed);
    } else if bits == 1 {
        C_SUBPAGE_SINGLE.fetch_add(1, Relaxed);
    } else if bits > 1 {
        C_SUBPAGE_MULTI.fetch_add(1, Relaxed);
    }
}

/// Reads a 64 KiB page directly from its backing file descriptor (never touches title mapping).
#[cfg(unix)]
fn read_backing_page(va: u64, buf: &mut [u8]) -> Option<SubpageDigest> {
    let run = crate::phys::run_at(va).filter(|r| r.fd >= 0 && r.va <= va && r.va + r.len >= va + GRANULE)?;
    // SAFETY: `buf` is writable for `buf.len()`; `run.keep` keeps `run.fd` open.
    let n = unsafe {
        libc::pread(run.fd, buf.as_mut_ptr().cast(), buf.len(), (run.offset + (va - run.va)) as libc::off_t)
    };
    if n != buf.len() as isize {
        return None;
    }
    C_PROBE_BYTES_READ.fetch_add(buf.len() as u64, Relaxed);
    Some(SubpageDigest::of_page(buf))
}

#[cfg(not(unix))]
fn read_backing_page(_va: u64, _buf: &mut [u8]) -> Option<SubpageDigest> {
    None
}

/// Pure eligibility predicate for early quarantine release on a content probe:
/// NEVER releases permanently banned (`is_host`) or CPU-struck (`is_struck_at`) pages, and never
/// touches live tiles (`is_live`).
#[inline]
pub(crate) fn may_probe_release<T>(reg: &TileRegistry<T>, key: PageKey, now: u64) -> bool {
    reg.is_quarantined(key, now) && !reg.is_host(key) && !reg.is_struck_at(key, now) && reg.get(key).is_none()
}

/// Runs one bounded content-probe batch outside `REG` and releases provably unchanged,
/// non-banned, non-struck quarantined pages so collateral views return to VRAM promptly.
/// Returns `true` if at least one page's quarantine was released.
pub(crate) fn probe_and_release(
    now: u64,
    held_vas: &[u64],
    key_at: impl Fn(u64) -> Option<PageKey>,
    filter_eligible: impl Fn(&[(PageKey, u64)]) -> Vec<(PageKey, u64)>,
    release_pages: impl Fn(&[PageKey]) -> u64,
) -> bool {
    if !enabled() {
        return false;
    }
    probe_and_release_with(now, held_vas, key_at, filter_eligible, read_backing_page, release_pages)
}

pub(crate) fn probe_and_release_with(
    now: u64,
    held_vas: &[u64],
    key_at: impl Fn(u64) -> Option<PageKey>,
    filter_eligible: impl Fn(&[(PageKey, u64)]) -> Vec<(PageKey, u64)>,
    mut read_page: impl FnMut(u64, &mut [u8]) -> Option<SubpageDigest>,
    release_pages: impl Fn(&[PageKey]) -> u64,
) -> bool {
    let t0 = Instant::now();
    // 1. Collect up to PROBE_BATCH candidates (existing tracked pages first, then fresh held VAs).
    let mut candidates: Vec<(PageKey, u64)> = {
        let book = PROBE_BOOK.lock();
        book.as_ref()
            .map(|b| {
                b.entries
                    .iter()
                    .filter(|(_, e)| !e.changed && now.saturating_sub(e.last_frame) >= PROBE_MIN_GAP_FRAMES / 2)
                    .take(PROBE_BATCH)
                    .map(|(&k, e)| (k, e.va))
                    .collect()
            })
            .unwrap_or_default()
    };
    if candidates.len() < PROBE_BATCH {
        for &va in held_vas {
            if candidates.len() >= PROBE_BATCH {
                break;
            }
            if let Some(key) = key_at(va)
                && !candidates.iter().any(|&(k, _)| k == key)
            {
                candidates.push((key, va));
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }
    // 2. Filter under a short REG lock (never held across pread/hashing).
    let eligible = filter_eligible(&candidates);
    if eligible.is_empty() {
        return false;
    }
    // 3. Read backing memfd & hash with zero locks held.
    let mut buf = vec![0u8; GRANULE as usize];
    let mut probed: Vec<(PageKey, u64, SubpageDigest)> = Vec::with_capacity(eligible.len());
    for (key, va) in eligible {
        if let Some(d) = read_page(va, &mut buf) {
            probed.push((key, va, d));
        }
    }
    if probed.is_empty() {
        return false;
    }
    // 4. Update probe book and collect unchanged release candidates.
    let mut release: Vec<PageKey> = Vec::new();
    let mut drop_done: Vec<PageKey> = Vec::new();
    {
        let mut guard = PROBE_BOOK.lock();
        let book = guard.get_or_insert_with(ProbeBook::default);
        for (key, va, digest) in probed {
            C_PROBE_SAMPLED.fetch_add(1, Relaxed);
            match book.observe(key, va, digest, now) {
                ProbeVerdict::Pending => {}
                ProbeVerdict::Changed(mask) => {
                    C_PROBE_CHANGED.fetch_add(1, Relaxed);
                    record_dirty_mask(mask);
                }
                ProbeVerdict::Release => {
                    C_PROBE_UNCHANGED.fetch_add(1, Relaxed);
                    release.push(key);
                    drop_done.push(key);
                }
            }
        }
        if !drop_done.is_empty() {
            book.drop_keys(&drop_done);
        }
    }
    // 5. Release only pages still eligible under a short REG lock (`shorten_quarantine` preserves
    //    any underlying CPU cooldown and strike count).
    let released = if release.is_empty() { 0 } else { release_pages(&release) };
    if released != 0 {
        C_PROBE_RELEASED.fetch_add(released, Relaxed);
    }
    C_PROBE_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    released != 0
}

pub(crate) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("collateral_capped", C_COLLATERAL_CAPPED.load(Relaxed)),
        ("collateral_frames_saved", C_COLLATERAL_FRAMES_SAVED.load(Relaxed)),
        ("until_capped", C_UNTIL_CAPPED.load(Relaxed)),
        ("until_frames_saved", C_UNTIL_FRAMES_SAVED.load(Relaxed)),
        ("join_collateral_blocked", C_JOIN_COLLATERAL_BLOCKED.load(Relaxed)),
        ("join_pages_capped", C_JOIN_PAGES_CAPPED.load(Relaxed)),
        ("direct_settles", C_DIRECT_SETTLES.load(Relaxed)),
        ("lease_ext_capped", C_LEASE_EXT_CAPPED.load(Relaxed)),
        ("probe_sampled", C_PROBE_SAMPLED.load(Relaxed)),
        ("probe_unchanged", C_PROBE_UNCHANGED.load(Relaxed)),
        ("probe_changed", C_PROBE_CHANGED.load(Relaxed)),
        ("probe_released", C_PROBE_RELEASED.load(Relaxed)),
        ("probe_bytes_read", C_PROBE_BYTES_READ.load(Relaxed)),
        ("probe_us", C_PROBE_US.load(Relaxed)),
        ("subpage_edge_only", C_SUBPAGE_EDGE_ONLY.load(Relaxed)),
        ("subpage_single", C_SUBPAGE_SINGLE.load(Relaxed)),
        ("subpage_multi", C_SUBPAGE_MULTI.load(Relaxed)),
        ("pool_giant_prioritized", C_POOL_GIANT_PRIO.load(Relaxed)),
        ("pool_small_deferred", C_POOL_SMALL_DEFERRED.load(Relaxed)),
        ("pool_created", C_POOL_CREATED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.cooling_slim_v2.{name}"), v));
    }
}

#[cfg(test)]
#[path = "cooling_slim_v2_tests.rs"]
mod tests;
