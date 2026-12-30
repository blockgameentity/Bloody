//! High-throughput, lock-free-I/O sub-page content probe for `VICTORY_COOLING_SLIM_V2`.
//!
//! ## Live evidence (`r200-w8-shaders-14`)
//! - `vram_tiles.cooling.page.quarantine_bytes = 729.94 MB` (**11,138 pages = 97.9%**) vs
//!   `page.cpu_bytes = 16.06 MB` (245 pages).
//! - Ground-truth `vram_tiles.cooling.probe`: **366 / 435 (84.1%)** quarantined pages were unchanged.
//! - Previous probe settings (`PROBE_SLOTS=512`, `PROBE_BATCH=64`, no cursor, permanent `changed`
//!   slots for 256 frames) only sampled **1,758** pages and released **520 (4.7%)**, while spending
//!   just **28 ms total** across 60 s (`0.47 ms/tick`), with **203 `changed` pages** pinning 40% of
//!   the book.
//!
//! Fixes:
//! - Larger bounded book (`PROBE_SLOTS=2048`, ~320 KiB) and batch (`PROBE_BATCH=256`, <=16 MiB/s
//!   of zero-fault memfd `pread`).
//! - Reserves up to half the batch (`PROBE_FRESH_RESERVE=128`) for newly-sampled pages from a
//!   rotating cursor over `held_vas`, while re-checking ready pending pages in the same tick so
//!   every tick simultaneously retires one clean cohort and starts another.
//! - Never releases a CPU-struck (`is_struck_at`), permanently banned (`is_host`), live (`get`),
//!   or byte-changed (`e.changed`) page. Evicts oldest `changed` entries only under slot pressure
//!   after pruning stale entries, freeing slots for clean quarantined pages.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::{PageKey, TileRegistry};

/// Bounded active content-probe table (4,096 × ~160 B ≈ 640 KiB, fits all 3,633 active pages
/// seen in `r200-w11-rt-warm`).
pub(crate) const PROBE_SLOTS: usize = 4096;
/// Pages read per tick (512 × 64 KiB = 32 MiB/s max of memfd `pread`, zero page faults).
pub(crate) const PROBE_BATCH: usize = 512;
/// Maximum ready pending pages verified first in one batch so the rest feeds fresh pages.
const PROBE_VERIFY_CAP: usize = 256;
/// Minimum frames between two unchanged content probes before releasing a non-struck quarantine.
pub(crate) const PROBE_MIN_GAP_FRAMES: u64 = 16;
/// Minimum frames before re-checking an unchanged pending entry.
const PROBE_RECHECK_GAP_FRAMES: u64 = PROBE_MIN_GAP_FRAMES / 2;
/// Stale entry age (frames) for pruning untouched entries when the book fills.
const PROBE_STALE_FRAMES: u64 = 64;
/// Earlier eviction age (frames) for `changed` entries under slot pressure.
const PROBE_CHANGED_EVICT_FRAMES: u64 = 32;
/// Sub-page granularity (4 KiB) -> 16 sub-pages per 64 KiB granule.
pub(crate) const SUBPAGE_BYTES: usize = 4096;
const SUBPAGES: usize = (GRANULE as usize) / SUBPAGE_BYTES;
pub(crate) const EDGE_SUBPAGE_MASK: u16 = 1 | (1 << (SUBPAGES - 1));

static C_PROBE_SAMPLED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_UNCHANGED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_CHANGED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_CHANGED_EVICTED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_INELIGIBLE_DROPPED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_RELEASED: AtomicU64 = AtomicU64::new(0);
static C_PROBE_BYTES_READ: AtomicU64 = AtomicU64::new(0);
static C_PROBE_US: AtomicU64 = AtomicU64::new(0);
static C_PROBE_CURSOR_WRAPS: AtomicU64 = AtomicU64::new(0);
static C_PROBE_BATCH_FULL: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_EDGE_ONLY: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_SINGLE: AtomicU64 = AtomicU64::new(0);
static C_SUBPAGE_MULTI: AtomicU64 = AtomicU64::new(0);

static PROBE_CURSOR: AtomicUsize = AtomicUsize::new(0);
pub(crate) static PROBE_BOOK: Mutex<Option<ProbeBook>> = Mutex::new(None);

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
            self.evict_under_pressure(now);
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

    /// Prunes stale entries first, then aged `changed` entries so dirty pages never starve clean ones.
    pub(crate) fn evict_under_pressure(&mut self, now: u64) -> u64 {
        let stale = now.saturating_sub(PROBE_STALE_FRAMES);
        let before = self.entries.len();
        self.entries.retain(|_, e| e.last_frame >= stale);
        let mut evicted_changed = 0u64;
        if self.entries.len() >= PROBE_SLOTS {
            let changed_cutoff = now.saturating_sub(PROBE_CHANGED_EVICT_FRAMES);
            let before_c = self.entries.len();
            self.entries.retain(|_, e| !(e.changed && e.last_frame <= changed_cutoff));
            evicted_changed = (before_c - self.entries.len()) as u64;
        }
        if self.entries.len() >= PROBE_SLOTS {
            let before_c = self.entries.len();
            self.entries.retain(|_, e| !e.changed);
            evicted_changed += (before_c - self.entries.len()) as u64;
        }
        if evicted_changed != 0 {
            C_PROBE_CHANGED_EVICTED.fetch_add(evicted_changed, Relaxed);
        }
        (before - self.entries.len()) as u64
    }

    pub(crate) fn changed_count(&self) -> u64 {
        self.entries.values().filter(|e| e.changed).count() as u64
    }

    pub(crate) fn drop_keys(&mut self, keys: &[PageKey]) {
        for k in keys {
            self.entries.remove(k);
        }
    }
}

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

/// Picks up to `batch` candidates: ready unchanged entries first (capped at `verify_cap` so
/// fresh pages always enter the pipeline), then untracked `held_vas` starting from `cursor`.
pub(crate) fn select_candidates(
    book: Option<&ProbeBook>,
    now: u64,
    held_vas: &[u64],
    cursor: usize,
    batch: usize,
    verify_cap: usize,
    key_at: &impl Fn(u64) -> Option<PageKey>,
) -> (Vec<(PageKey, u64)>, usize, bool) {
    let mut candidates: Vec<(PageKey, u64)> = Vec::with_capacity(batch);
    if let Some(b) = book {
        // Prefer entries that already completed PROBE_MIN_GAP_FRAMES so clean pages release ASAP.
        for (&k, e) in &b.entries {
            if candidates.len() >= verify_cap {
                break;
            }
            if !e.changed && now.saturating_sub(e.first_frame) >= PROBE_MIN_GAP_FRAMES {
                candidates.push((k, e.va));
            }
        }
        if candidates.len() < verify_cap {
            for (&k, e) in &b.entries {
                if candidates.len() >= verify_cap {
                    break;
                }
                if !e.changed
                    && now.saturating_sub(e.first_frame) < PROBE_MIN_GAP_FRAMES
                    && now.saturating_sub(e.last_frame) >= PROBE_RECHECK_GAP_FRAMES
                {
                    candidates.push((k, e.va));
                }
            }
        }
    }
    let mut wrapped = false;
    let mut next_cursor = 0usize;
    if !held_vas.is_empty() && candidates.len() < batch {
        let len = held_vas.len();
        let start = cursor % len;
        let mut idx = start;
        let mut visited = 0usize;
        while visited < len && candidates.len() < batch {
            let va = held_vas[idx];
            idx += 1;
            if idx == len {
                idx = 0;
                wrapped = true;
            }
            visited += 1;
            if let Some(key) = key_at(va) {
                let known = book.is_some_and(|b| b.entries.contains_key(&key));
                if !known && !candidates.iter().any(|&(k, _)| k == key) {
                    candidates.push((key, va));
                }
            }
        }
        next_cursor = idx;
    }
    // If fresh `held_vas` did not fill the batch, drain additional ready unchanged entries
    // instead of leaving batch budget unused.
    if let Some(b) = book
        && candidates.len() < batch
    {
        for (&k, e) in &b.entries {
            if candidates.len() >= batch {
                break;
            }
            if !e.changed
                && now.saturating_sub(e.first_frame) >= PROBE_MIN_GAP_FRAMES
                && !candidates.iter().any(|&(ck, _)| ck == k)
            {
                candidates.push((k, e.va));
            }
        }
    }
    (candidates, next_cursor, wrapped)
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
    if !super::enabled() {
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
    // 1. Collect up to PROBE_BATCH candidates (ready pending pages + rotating fresh held_vas).
    let (candidates, next_cursor, wrapped) = {
        let cursor = PROBE_CURSOR.load(Relaxed);
        let book = PROBE_BOOK.lock();
        select_candidates(book.as_ref(), now, held_vas, cursor, PROBE_BATCH, PROBE_VERIFY_CAP, &key_at)
    };
    if !held_vas.is_empty() {
        PROBE_CURSOR.store(next_cursor, Relaxed);
        if wrapped {
            C_PROBE_CURSOR_WRAPS.fetch_add(1, Relaxed);
        }
    }
    if candidates.len() >= PROBE_BATCH {
        C_PROBE_BATCH_FULL.fetch_add(1, Relaxed);
    }
    if candidates.is_empty() {
        return false;
    }
    // 2. Filter under a short REG lock (never held across pread/hashing).
    // Immediately drop ineligible entries from PROBE_BOOK so promoted, expired, banned, or
    // CPU-struck pages never stay pinned and starve live quarantined pages in `select_candidates`.
    let eligible = filter_eligible(&candidates);
    if eligible.len() < candidates.len() {
        let keep: rustc_hash::FxHashSet<PageKey> = eligible.iter().map(|&(k, _)| k).collect();
        let stale: Vec<PageKey> = candidates.iter().map(|&(k, _)| k).filter(|k| !keep.contains(k)).collect();
        if !stale.is_empty() {
            let n = stale.len() as u64;
            if let Some(book) = PROBE_BOOK.lock().as_mut() {
                book.drop_keys(&stale);
            }
            C_PROBE_INELIGIBLE_DROPPED.fetch_add(n, Relaxed);
        }
    }
    if eligible.is_empty() {
        return false;
    }
    // 3. Read backing memfd & hash with zero locks held.
    let mut buf = vec![0u8; GRANULE as usize];
    let mut probed: Vec<(PageKey, u64, SubpageDigest)> = Vec::with_capacity(eligible.len());
    let mut unreadable: Vec<PageKey> = Vec::new();
    for (key, va) in eligible {
        if let Some(d) = read_page(va, &mut buf) {
            probed.push((key, va, d));
        } else {
            unreadable.push(key);
        }
    }
    if !unreadable.is_empty() {
        let n = unreadable.len() as u64;
        if let Some(book) = PROBE_BOOK.lock().as_mut() {
            book.drop_keys(&unreadable);
        }
        C_PROBE_INELIGIBLE_DROPPED.fetch_add(n, Relaxed);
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

pub(crate) fn probe_counts(out: &mut Vec<(String, u64)>) {
    let changed_pinned = PROBE_BOOK.lock().as_ref().map_or(0, ProbeBook::changed_count);
    let released = C_PROBE_RELEASED.load(Relaxed);
    for (name, v) in [
        ("probe_sampled", C_PROBE_SAMPLED.load(Relaxed)),
        ("probe_unchanged", C_PROBE_UNCHANGED.load(Relaxed)),
        ("probe_changed", C_PROBE_CHANGED.load(Relaxed)),
        ("probe_changed_pinned", changed_pinned),
        ("probe_changed_evicted", C_PROBE_CHANGED_EVICTED.load(Relaxed)),
        ("probe_ineligible_dropped", C_PROBE_INELIGIBLE_DROPPED.load(Relaxed)),
        ("probe_released", released),
        ("probe_released_bytes", released.saturating_mul(GRANULE)),
        ("probe_bytes_read", C_PROBE_BYTES_READ.load(Relaxed)),
        ("probe_us", C_PROBE_US.load(Relaxed)),
        ("probe_cursor_wraps", C_PROBE_CURSOR_WRAPS.load(Relaxed)),
        ("probe_batch_full", C_PROBE_BATCH_FULL.load(Relaxed)),
        ("subpage_edge_only", C_SUBPAGE_EDGE_ONLY.load(Relaxed)),
        ("subpage_single", C_SUBPAGE_SINGLE.load(Relaxed)),
        ("subpage_multi", C_SUBPAGE_MULTI.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.cooling_slim_v2.{name}"), v));
    }
}
