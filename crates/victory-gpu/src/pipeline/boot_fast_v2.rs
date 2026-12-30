//! Fast boot helpers behind default-OFF `VICTORY_BOOT_FAST_V2=1`
//! (`1|on|true`, trimmed ASCII case-insensitive; no shader cache key change).
//!
//! Root causes addressed (measured on `r200-w6-rt-5` / `mmap-census-1-1.txt`):
//! 1. `linked/parts.rs`, `compute.rs`, and `store_prefetch.rs` called
//!    `victory_core::arena::trim()` / `trim_soon()` unconditionally even on
//!    binary-store hits (`pipeline_binary.hits=3282, misses=0`), triggering
//!    `__vm_munmap` / `mmap_lock` stalls on `vk-drv-pf` and `pipeline-cs-*`
//!    (260.5 ms of `__vm_munmap` waits in a single 156 ms census episode).
//! 2. `compute.rs::make` hardcoded `cached=false` on the non-`giant_probe` path
//!    even when `store_backed == true`, causing all 753 binary-store compute hits
//!    to report as cache misses in `report.txt`.
//! 3. `store_prefetch` pulled one ungrouped entry at a time across 7 workers
//!    even though `recent-pipelines.txt`'s 1,818 graphics entries share only
//!    651 unique pre-raster parts and 890 unique pixel parts (up to 60x skew on
//!    `pre_raster` and 24x skew on `pixel`), causing cross-worker part lock
//!    contention. Two-phase scheduling seeds unique `pre_raster` parts in Phase 1
//!    and groups remaining entries by `pixel` hash into disjoint work-stealing
//!    batches in Phase 2, keeping `bakes_first` strictly in Phase 0.
//! 4. `BinaryStore::warm_index` existed in `victory-pipeline` but was never
//!    called at startup, so missing-key lookups still hit filesystem `open()`.
//!
//! Note on `recent_book` vs `hot-pipelines.txt`:
//! Measured on `r200-w6-rt-5`, 100% of bound graphics (`1304/1304`), 100% of
//! unique graphics shaders (`1204/1204`), and 100% of bound compute (`1063/1063`)
//! were already in `recent-pipelines.txt` (`1818` gfx, `1085` cs), whereas
//! `hot-pipelines.txt` holds `5867` gfx entries (4,049+ cold entries not bound
//! in that run). Default `VICTORY_BOOT_FAST_V2=1` therefore keeps `recent_book`
//! as Tier 0 without bloating boot PSS with unused cold entries, while
//! `VICTORY_BOOT_FAST_V2_PREFETCH_HOT=1` (or `VICTORY_STORE_PREFETCH_SCOPE=hot`)
//! appends deduplicated core-first `hot-pipelines.txt` entries up to the cap.

use std::ops::Range;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};

use super::super::hot_pipelines::{Entry, parse_text};
use super::plan::CORE_HOT_GRAPHICS;

/// Default batch size for Phase 1 unique-pre-raster seeding workers.
pub(crate) const PHASE1_BATCH: usize = 2;
/// Default batch size for Phase 0 bake entries (kept small for fast parallel finish).
pub(crate) const PHASE0_BATCH: usize = 1;
/// SPIR-V size threshold above which genuine cold compiles run synchronous `arena::trim()`.
pub(crate) const COLD_FULL_TRIM_SPIRV_BYTES: usize = 64 * 1024;

#[inline]
fn cached_bool(cell: &'static AtomicU8, parse: fn(Option<&str>) -> bool, env: &'static str) -> bool {
    match cell.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_cached_bool(cell, parse, env),
    }
}

#[cold]
fn init_cached_bool(cell: &AtomicU8, parse: fn(Option<&str>) -> bool, env: &str) -> bool {
    let raw = std::env::var(env).ok();
    let on = parse(raw.as_deref());
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Parses a default-OFF boolean env var (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn enabled_from(raw: Option<&str>) -> bool {
    let Some(v) = raw.map(str::trim) else {
        return false;
    };
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// Whether `VICTORY_BOOT_FAST_V2` is active (default OFF; cached `AtomicU8`).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    cached_bool(&ON, enabled_from, "VICTORY_BOOT_FAST_V2")
}

/// Effective fast-boot gate: true when either `VICTORY_BOOT_FAST_V2` or
/// `VICTORY_BOOT_FAST_V3` is enabled.
#[inline]
pub(crate) fn enabled_effective() -> bool {
    v3::effective_v2(enabled(), v3::enabled())
}

/// Whether `VICTORY_BOOT_FAST_V2_PREFETCH_HOT` appends deduped `hot-pipelines.txt`
/// entries beyond `recent_book` (default OFF; cached `AtomicU8`).
#[inline]
pub(crate) fn prefetch_hot_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    cached_bool(&ON, enabled_from, "VICTORY_BOOT_FAST_V2_PREFETCH_HOT")
}

/// Optional cap override (`VICTORY_BOOT_FAST_V2_PREFETCH_MAX=<n>`) for hot-book backfill.
pub(crate) fn prefetch_max_from(raw: Option<&str>, fallback: usize) -> usize {
    match raw.map(str::trim) {
        None | Some("") => fallback,
        Some(v) => v.parse::<usize>().unwrap_or(fallback),
    }
}

pub(crate) fn prefetch_max(fallback: usize) -> usize {
    prefetch_max_from(std::env::var("VICTORY_BOOT_FAST_V2_PREFETCH_MAX").ok().as_deref(), fallback)
}

/// Whether `BinaryStore::warm_index` should run once at startup.
#[inline]
pub(crate) fn should_warm_index_for(boot_fast_v2: bool, load_fast: bool) -> bool {
    boot_fast_v2 || load_fast
}

/// Decision of what heap trim action to take after a pipeline part/compute create.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrimAction {
    SkipStoreHit,
    ColdFull,
    ColdSoon,
}

#[inline]
pub(crate) fn trim_action_for(boot_fast_v2: bool, spirv_bytes: usize, store_backed: bool) -> TrimAction {
    if boot_fast_v2 && store_backed {
        TrimAction::SkipStoreHit
    } else if spirv_bytes > COLD_FULL_TRIM_SPIRV_BYTES {
        TrimAction::ColdFull
    } else {
        TrimAction::ColdSoon
    }
}

/// Decision of what heap trim action to take at the end of `store_prefetch`.
#[inline]
pub(crate) fn prefetch_final_trim_needed(boot_fast_v2: bool, imported: u64, scanned: bool) -> bool {
    if boot_fast_v2 { scanned } else { imported > 0 || scanned }
}

// Diagnostic counters exported under `boot_fast_v2.*`.
static TRIM_SKIPPED_STORE_HITS: AtomicU64 = AtomicU64::new(0);
static TRIM_SKIPPED_PREFETCH: AtomicU64 = AtomicU64::new(0);
static TRIM_COLD_FULL: AtomicU64 = AtomicU64::new(0);
static TRIM_COLD_SOON: AtomicU64 = AtomicU64::new(0);
static COMPUTE_STORE_HITS: AtomicU64 = AtomicU64::new(0);
static COMPUTE_COLD_COMPILES: AtomicU64 = AtomicU64::new(0);
static WARM_INDEX_FILES: AtomicU64 = AtomicU64::new(0);
static WARM_INDEX_MS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_HOT_ADDED: AtomicU64 = AtomicU64::new(0);
static PREFETCH_PHASE0_BAKES: AtomicU64 = AtomicU64::new(0);
static PREFETCH_PHASE1_UNIQUE_PRE: AtomicU64 = AtomicU64::new(0);
static PREFETCH_PHASE2_BATCHED: AtomicU64 = AtomicU64::new(0);
static PREFETCH_BATCHES: AtomicU64 = AtomicU64::new(0);
static PREFETCH_UNIQUE_PARTS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_PART_DUPS_AVOIDED: AtomicU64 = AtomicU64::new(0);

/// Skips `arena::trim()` / `trim_soon()` on binary-store hits when `VICTORY_BOOT_FAST_V2=1`,
/// keeping trimming strictly for genuine cold driver compiles.
#[inline]
pub(crate) fn trim_after_pipeline(spirv_bytes: usize, store_backed: bool) {
    match trim_action_for(enabled_effective(), spirv_bytes, store_backed) {
        TrimAction::SkipStoreHit => {
            TRIM_SKIPPED_STORE_HITS.fetch_add(1, Relaxed);
        }
        TrimAction::ColdFull => {
            TRIM_COLD_FULL.fetch_add(1, Relaxed);
            victory_core::arena::trim();
        }
        TrimAction::ColdSoon => {
            TRIM_COLD_SOON.fetch_add(1, Relaxed);
            victory_core::arena::trim_soon();
        }
    }
}

/// Skips `arena::trim_soon()` on a confirmed cache / binary-store hit when `VICTORY_BOOT_FAST_V2=1`.
#[inline]
pub(crate) fn trim_after_cache_hit() {
    if enabled_effective() {
        TRIM_SKIPPED_STORE_HITS.fetch_add(1, Relaxed);
    } else {
        victory_core::arena::trim_soon();
    }
}

/// Final `store_prefetch` heap trim: under `VICTORY_BOOT_FAST_V2=1`, only trims when
/// `shaders.rpf` was scanned (temporary decompression buffers allocated), not on pure store hits.
pub(crate) fn trim_after_prefetch_done(imported: u64, scanned: bool) {
    if prefetch_final_trim_needed(enabled_effective(), imported, scanned) {
        victory_core::arena::trim();
    } else if imported > 0 {
        TRIM_SKIPPED_PREFETCH.fetch_add(1, Relaxed);
    }
}

/// Records whether a created compute pipeline was served from the binary store.
#[inline]
pub(crate) fn record_compute_outcome(store_backed: bool) {
    if store_backed {
        COMPUTE_STORE_HITS.fetch_add(1, Relaxed);
    } else {
        COMPUTE_COLD_COMPILES.fetch_add(1, Relaxed);
    }
}

/// Warms the active `BinaryStore` exact-key shard index once at startup when
/// `VICTORY_PIPELINE_LOAD_FAST=1` or `VICTORY_BOOT_FAST_V2=1`.
pub(crate) fn maybe_warm_index(device: &victory_vulkan::device::Device, threads: usize) {
    static WARMED: std::sync::Once = std::sync::Once::new();
    if !should_warm_index_for(enabled_effective(), victory_pipeline::load_fast_enabled()) {
        return;
    }
    WARMED.call_once(|| {
        let began = Instant::now();
        let workers = threads.clamp(2, 8);
        let files = victory_vulkan::pipeline_binary::warm_index(device, workers);
        let ms = began.elapsed().as_millis() as u64;
        WARM_INDEX_FILES.store(files as u64, Relaxed);
        WARM_INDEX_MS.store(ms, Relaxed);
        tracing::info!(files, workers, ms, "boot_fast_v2: warmed binary store index");
    });
}

/// Records hot-book backfill count into `boot_fast_v2.prefetch_hot_added`.
pub(crate) fn note_hot_added(added: usize) {
    PREFETCH_HOT_ADDED.fetch_add(added as u64, Relaxed);
}

/// Appends deduplicated graphics entries from `hot_text` beyond what `entries` already holds,
/// core hot prefix (`< CORE_HOT_GRAPHICS`) first, up to `max` total entries.
pub(crate) fn append_hot_deduped(
    entries: &mut Vec<Entry>,
    hot_text: &str,
    max: usize,
    can_prefetch: impl Fn(&Entry) -> bool,
) -> usize {
    if entries.len() >= max || hot_text.is_empty() {
        return 0;
    }
    let mut seen: FxHashSet<String> = entries.iter().map(Entry::format).collect();
    let mut core = Vec::new();
    let mut rest = Vec::new();
    let mut gfx_rank = 0usize;
    for entry in parse_text(hot_text) {
        if !matches!(entry, Entry::Graphics { .. }) {
            continue;
        }
        let rank = gfx_rank;
        gfx_rank += 1;
        if !can_prefetch(&entry) {
            continue;
        }
        let token = entry.format();
        if !seen.insert(token) {
            continue;
        }
        if rank < CORE_HOT_GRAPHICS {
            core.push(entry);
        } else {
            rest.push(entry);
        }
    }
    let room = max.saturating_sub(entries.len());
    let before = entries.len();
    for entry in core.into_iter().chain(rest).take(room) {
        entries.push(entry);
    }
    entries.len() - before
}

/// Extracts `(pre_raster_key, pixel_key)` shader hashes for a graphics entry.
fn entry_part_keys(entry: &Entry) -> (Option<&str>, Option<&str>) {
    let Entry::Graphics { shaders, .. } = entry else {
        return (None, None);
    };
    let mut pre = None;
    let mut pix = None;
    for (stage, hash) in shaders {
        match stage.as_str() {
            "vertex" | "mesh" => pre = Some(hash.as_str()),
            "pixel" => pix = Some(hash.as_str()),
            _ => {}
        }
    }
    (pre, pix)
}

/// Two-phase, part-deduped work-stealing schedule over `entries`.
///
/// - **Phase 0**: `0..bakes` strictly first (small batches so bakes finish immediately).
/// - **Phase 1**: first entry for each unseen `pre_raster` hash (zero concurrent
///   `pre_raster` part-lock collisions across workers), in priority order.
/// - **Phase 2**: remaining entries grouped by `pixel` hash into disjoint batches
///   (zero concurrent `FRAGMENT` part-lock collisions across workers), ordered by
///   each group's earliest original priority index.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PrefetchSchedule {
    pub order: Vec<usize>,
    pub phase0_end: usize,
    pub phase1_end: usize,
    pub batches: Vec<Range<usize>>,
    pub unique_parts: usize,
    pub part_dups_avoided: usize,
}

pub(crate) fn build_schedule(entries: &[Entry], bakes: usize) -> PrefetchSchedule {
    let n = entries.len();
    let bakes_end = bakes.min(n);
    let mut order = Vec::with_capacity(n);
    let mut batches = Vec::new();
    let mut seen_pre: FxHashSet<&str> = FxHashSet::default();
    let mut seen_pix: FxHashSet<&str> = FxHashSet::default();

    // Phase 0: bake entries strictly first, kept in original order.
    for (idx, entry) in entries[..bakes_end].iter().enumerate() {
        let (pre, pix) = entry_part_keys(entry);
        if let Some(h) = pre {
            seen_pre.insert(h);
        }
        if let Some(h) = pix {
            seen_pix.insert(h);
        }
        order.push(idx);
    }
    push_fixed_batches(&mut batches, 0..bakes_end, PHASE0_BATCH);
    let phase0_end = order.len();

    // Phase 1: first entry per unseen pre-raster hash (or unseen single-stage pixel).
    let mut phase2_groups: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
    let mut phase2_ungrouped: Vec<usize> = Vec::new();
    let mut part_dups_avoided = 0usize;

    for (idx, entry) in entries.iter().enumerate().skip(bakes_end) {
        let (pre, pix) = entry_part_keys(entry);
        let new_pre = pre.is_some_and(|h| seen_pre.insert(h));
        let new_pix_only = pre.is_none() && pix.is_some_and(|h| seen_pix.insert(h));
        if new_pre || new_pix_only {
            if let Some(h) = pix {
                seen_pix.insert(h);
            }
            order.push(idx);
        } else {
            part_dups_avoided += 1;
            if let Some(h) = pix {
                seen_pix.insert(h);
                phase2_groups.entry(h).or_default().push(idx);
            } else {
                phase2_ungrouped.push(idx);
            }
        }
    }
    let phase1_end = order.len();
    push_fixed_batches(&mut batches, phase0_end..phase1_end, PHASE1_BATCH);

    // Phase 2: remaining entries grouped by pixel hash, ordered by earliest original index.
    let mut groups: Vec<(usize, Vec<usize>)> = phase2_groups
        .into_values()
        .map(|g| (g[0], g))
        .collect();
    if !phase2_ungrouped.is_empty() {
        for idx in phase2_ungrouped {
            groups.push((idx, vec![idx]));
        }
    }
    groups.sort_unstable_by_key(|(min_idx, _)| *min_idx);
    for (_, group) in groups {
        let start = order.len();
        order.extend(group);
        let end = order.len();
        if start < end {
            batches.push(start..end);
        }
    }

    PrefetchSchedule {
        order,
        phase0_end,
        phase1_end,
        batches,
        unique_parts: seen_pre.len() + seen_pix.len(),
        part_dups_avoided,
    }
}

fn push_fixed_batches(out: &mut Vec<Range<usize>>, range: Range<usize>, step: usize) {
    let step = step.max(1);
    let mut start = range.start;
    while start < range.end {
        let end = (start + step).min(range.end);
        out.push(start..end);
        start = end;
    }
}

/// Records schedule diagnostics into `boot_fast_v2.*` counters.
pub(crate) fn note_schedule(sched: &PrefetchSchedule) {
    PREFETCH_PHASE0_BAKES.store(sched.phase0_end as u64, Relaxed);
    PREFETCH_PHASE1_UNIQUE_PRE.store((sched.phase1_end - sched.phase0_end) as u64, Relaxed);
    PREFETCH_PHASE2_BATCHED.store((sched.order.len() - sched.phase1_end) as u64, Relaxed);
    PREFETCH_BATCHES.store(sched.batches.len() as u64, Relaxed);
    PREFETCH_UNIQUE_PARTS.store(sched.unique_parts as u64, Relaxed);
    PREFETCH_PART_DUPS_AVOIDED.store(sched.part_dups_avoided as u64, Relaxed);
}

/// Appends `boot_fast_v2.*` counters to the counter snapshot.
pub(crate) fn append_counters(out: &mut Vec<(String, u64)>) {
    out.push(("boot_fast_v2.enabled".to_owned(), u64::from(enabled())));
    for (name, cell) in [
        ("trim_skipped_store_hits", &TRIM_SKIPPED_STORE_HITS),
        ("trim_skipped_prefetch", &TRIM_SKIPPED_PREFETCH),
        ("trim_cold_full", &TRIM_COLD_FULL),
        ("trim_cold_soon", &TRIM_COLD_SOON),
        ("compute_store_hits", &COMPUTE_STORE_HITS),
        ("compute_cold_compiles", &COMPUTE_COLD_COMPILES),
        ("warm_index_files", &WARM_INDEX_FILES),
        ("warm_index_ms", &WARM_INDEX_MS),
        ("prefetch_hot_added", &PREFETCH_HOT_ADDED),
        ("prefetch_phase0_bakes", &PREFETCH_PHASE0_BAKES),
        ("prefetch_phase1_unique_pre", &PREFETCH_PHASE1_UNIQUE_PRE),
        ("prefetch_phase2_batched", &PREFETCH_PHASE2_BATCHED),
        ("prefetch_batches", &PREFETCH_BATCHES),
        ("prefetch_unique_parts", &PREFETCH_UNIQUE_PARTS),
        ("prefetch_part_dups_avoided", &PREFETCH_PART_DUPS_AVOIDED),
    ] {
        out.push((format!("boot_fast_v2.{name}"), cell.load(Relaxed)));
    }
    v3::append_counters(out);
}

#[path = "boot_fast_v3.rs"]
pub(crate) mod v3;

#[cfg(test)]
#[path = "boot_fast_v2_tests.rs"]
mod tests;
