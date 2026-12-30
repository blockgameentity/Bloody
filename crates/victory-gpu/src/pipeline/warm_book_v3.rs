//! Stage-aware SPIR-V cache index and `VICTORY_BOOT_FAST_V3=1` two-phase warm runner.
//!
//! Root cause fixed (observed on `r200-w11-rt-warm` and `r200-w10-vis-fixed`):
//! `fast_cache::is_cached` and `CachedIndex::scan_dir` only inspected
//! `fast_cache::spirv_cache_dir()`. When `stage_cache` post-pass overrides are active,
//! shaders live under per-stage directories (`stage_cache::final_dir_for_stage(stage)`)
//! while `spirv_cache_dir()` is empty. That caused:
//! 1. `warm_book` Phase A (`boot_fast_v3`) to queue all 2,958 cached shaders as
//!    "uncached" (`warm_uncached_queued=2958`, 4 workers reading `known-shaders.bin`
//!    for 2,135 ms only to hit cache 2,958/2,958 times in `precompile_container`).
//! 2. `store_prefetch` to report `0/262` cache hits (`MISS_STOP=256`, `imported=0`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use victory_shaders::fast_cache::stage_cache;
use victory_spirv_emit::Stage;

use super::fast::{
    FastCounters, hash16_buf, hash16_str, read_valid_dxbc, save_non_dxbc, should_skip_rt_large,
    refused_any, mark_refused_any,
};
use crate::pipeline::record::{Book, Recording};
use super::{WarmStatus, compute_eta_secs, publish_status, should_skip_large, should_skip_rt_shader};
use crate::pipeline::{async_make, bg_world, pc_graphics, warm_tally};
use crate::target::alias_census::mem_slim_v3::mem_seriesx_v4;

/// Cross-module bridge exposing `boot_fast_v3` sizing policies to `list/tex_lazy.rs`
/// without widening `pipeline.rs` visibility.
#[inline]
pub(crate) fn boot_fast_v3_enabled() -> bool {
    crate::pipeline::store_prefetch::boot_fast_v2::v3::enabled()
}

#[inline]
pub(crate) fn boot_world_now() -> bool {
    bg_world::world_now()
}

#[inline]
pub(crate) fn tex_make_workers_for(
    cpus: usize,
    nvidia: bool,
    boot_phase: bool,
    queue_depth: usize,
) -> usize {
    crate::pipeline::store_prefetch::boot_fast_v2::v3::tex_make_workers_for(
        cpus,
        nvidia,
        boot_phase,
        queue_depth,
    )
}

#[inline]
pub(crate) fn tex_make_batch_for(boot_phase: bool, queue_depth: usize) -> usize {
    crate::pipeline::store_prefetch::boot_fast_v2::v3::tex_make_batch_for(boot_phase, queue_depth)
}

#[inline]
pub(crate) fn tex_make_steady_batch_max() -> usize {
    crate::pipeline::store_prefetch::boot_fast_v2::v3::TEX_MAKE_STEADY_BATCH_MAX
}

/// Maps a `record::STAGES` byte index (`0=vs, 1=ps, 4=gs, 5=cs, 7=ms`) to [`Stage`],
/// matching `victory_shaders::stage_cache::hw_to_stage`.
#[inline]
pub(crate) fn stage_from_record_id(stage: u8) -> Stage {
    match stage {
        1 => Stage::Pixel,
        5 => Stage::Compute,
        4 | 7 => Stage::Mesh,
        _ => Stage::Vertex,
    }
}

/// Maps a stage name (`"vertex"`, `"pixel"`, `"compute"`, `"mesh"`, `"geometry"`)
/// to [`Stage`].
#[inline]
pub(crate) fn stage_from_name(name: &str) -> Stage {
    match name {
        "pixel" => Stage::Pixel,
        "compute" => Stage::Compute,
        "mesh" | "geometry" => Stage::Mesh,
        _ => Stage::Vertex,
    }
}

#[inline]
fn stage_slot(stage: Stage) -> usize {
    match stage {
        Stage::Vertex => 0,
        Stage::Pixel => 1,
        Stage::Compute => 2,
        Stage::Mesh => 3,
    }
}

/// Fast-path existence index over one `<cache>/<xx>/<hash16>.zst` directory.
/// When `shaders.pack` exists, `hashes` is `None` and lookups fall back to
/// `fast_cache::is_cached` (for the default dir) or a direct `.zst` stat.
pub(crate) struct CachedIndex {
    dir: PathBuf,
    is_default_dir: bool,
    hashes: Option<FxHashSet<[u8; 16]>>,
}

impl CachedIndex {
    /// Builds an in-memory set from `dir`'s `<xx>/<hash16>.zst` layout.
    /// Returns `None` if `dir` cannot be read or contains `shaders.pack`.
    pub(crate) fn scan_dir(dir: &Path) -> Option<Self> {
        if dir.join("shaders.pack").exists() {
            return None;
        }
        let prefixes = std::fs::read_dir(dir).ok()?;
        let mut hashes = FxHashSet::default();
        for prefix in prefixes.flatten() {
            if !prefix.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let Ok(files) = std::fs::read_dir(prefix.path()) else {
                continue;
            };
            for file in files.flatten() {
                let name = file.file_name();
                let Some(s) = name.to_str() else { continue };
                let Some(hex) = s.strip_suffix(".zst") else { continue };
                if let Ok(arr) = <[u8; 16]>::try_from(hex.as_bytes()) {
                    hashes.insert(arr);
                }
            }
        }
        Some(Self {
            dir: dir.to_path_buf(),
            is_default_dir: false,
            hashes: Some(hashes),
        })
    }

    fn for_dir(dir: PathBuf, is_default_dir: bool) -> Self {
        match Self::scan_dir(&dir) {
            Some(mut idx) => {
                idx.is_default_dir = is_default_dir;
                idx
            }
            None => Self {
                dir,
                is_default_dir,
                hashes: None,
            },
        }
    }

    #[inline]
    pub(crate) fn contains(&self, hex16: &[u8; 16]) -> bool {
        if let Some(set) = self.hashes.as_ref() {
            return set.contains(hex16);
        }
        let hex = hash16_str(hex16);
        if self.is_default_dir && victory_shaders::fast_cache::is_cached(hex) {
            return true;
        }
        let prefix = &hex[..2];
        self.dir.join(prefix).join(format!("{hex}.zst")).exists()
    }

    #[inline]
    pub(crate) fn insert(&mut self, hex16: [u8; 16]) {
        if let Some(set) = self.hashes.as_mut() {
            set.insert(hex16);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.hashes.as_ref().map_or(0, FxHashSet::len)
    }
}

/// Per-stage SPIR-V cache index that stays accurate whether `stage_cache` uses
/// per-stage post-pass override directories or the single default cache directory.
pub(crate) struct StageCachedIndex {
    /// Index into `slots` for `[Vertex, Pixel, Compute, Mesh]`.
    map: [usize; 4],
    slots: Vec<CachedIndex>,
}

impl StageCachedIndex {
    /// Scans the active cache directories for all four shader stages, deduplicating
    /// identical directories so shared directories are only scanned once.
    pub(crate) fn scan_active() -> Option<Self> {
        let default_dir = victory_shaders::fast_cache::spirv_cache_dir();
        let per_stage = stage_cache::enabled() && stage_cache::has_any_pass_override();
        let dirs: [Option<PathBuf>; 4] = if per_stage {
            [
                stage_cache::final_dir_for_stage(Stage::Vertex),
                stage_cache::final_dir_for_stage(Stage::Pixel),
                stage_cache::final_dir_for_stage(Stage::Compute),
                stage_cache::final_dir_for_stage(Stage::Mesh),
            ]
        } else {
            [
                default_dir.clone(),
                default_dir.clone(),
                default_dir.clone(),
                default_dir.clone(),
            ]
        };
        Self::from_dirs(dirs, default_dir.as_deref())
    }

    /// Builds a [`StageCachedIndex`] from explicit per-stage directories (unit-testable).
    pub(crate) fn from_dirs(dirs: [Option<PathBuf>; 4], default_dir: Option<&Path>) -> Option<Self> {
        let mut dir_to_slot: FxHashMap<PathBuf, usize> = FxHashMap::default();
        let mut slots: Vec<CachedIndex> = Vec::new();
        let mut map = [usize::MAX; 4];
        for (i, d) in dirs.into_iter().enumerate() {
            let Some(dir) = d else { continue };
            let idx = *dir_to_slot.entry(dir.clone()).or_insert_with(|| {
                let is_default = default_dir == Some(dir.as_path());
                let pos = slots.len();
                slots.push(CachedIndex::for_dir(dir, is_default));
                pos
            });
            map[i] = idx;
        }
        (!slots.is_empty()).then_some(Self { map, slots })
    }

    #[inline]
    pub(crate) fn contains_stage(&self, stage: Stage, hex16: &[u8; 16]) -> bool {
        let slot = self.map[stage_slot(stage)];
        slot != usize::MAX && self.slots[slot].contains(hex16)
    }

    #[inline]
    pub(crate) fn contains_record_stage(&self, stage: u8, hex16: &[u8; 16]) -> bool {
        self.contains_stage(stage_from_record_id(stage), hex16)
    }

    #[inline]
    pub(crate) fn contains_stage_name(&self, stage_name: &str, hex16: &str) -> bool {
        let Ok(arr) = <[u8; 16]>::try_from(hex16.as_bytes()) else {
            return false;
        };
        self.contains_stage(stage_from_name(stage_name), &arr)
    }

    #[inline]
    pub(crate) fn insert_record_stage(&mut self, stage: u8, hex16: [u8; 16]) {
        let slot = self.map[stage_slot(stage_from_record_id(stage))];
        if slot != usize::MAX {
            self.slots[slot].insert(hex16);
        }
    }

    #[cfg(test)]
    pub(crate) fn unique_dir_count(&self) -> usize {
        self.slots.len()
    }
}

/// Pure Phase-A partition helper: checks `cached_idx` per `(stage, hash)` and returns
/// `(done, cached, refused, uncached, skipped_non_dxbc, skipped_rt_large, skipped_large)`.
pub(crate) struct WarmV3Config {
    pub rt_max: usize,
    pub max_bytes: usize,
    pub skip_rt: bool,
    pub allow_world: bool,
}

/// `VICTORY_BOOT_FAST_V3=1` two-phase warm pass:
/// - Phase A: zero-sleep, single-thread scan across all records using
///   [`StageCachedIndex`] so stage-aware cached shaders never enter the
///   uncached queue and never stall on `graphics_busy()`.
/// - Phase B: parallel low-priority translation of only truly uncached DXBC
///   shaders across `1..=4` scoped workers using `5 ms` busy backoff.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_warm_v3(
    book_dir: &Path,
    book: &Book,
    entries: &[Recording],
    cached_idx: &mut Option<StageCachedIndex>,
    known_non_dxbc: &mut FxHashSet<[u8; 32]>,
    cfg: WarmV3Config,
    refused_set: &parking_lot::Mutex<FxHashSet<String>>,
    began: Instant,
) -> (usize, usize, usize, usize, bool) {
    use crate::pipeline::store_prefetch::boot_fast_v2::v3;

    let total = entries.len();
    let rt_enabled = pc_graphics::raytracing_enabled();
    let mut seen_shaders = FxHashSet::<[u8; 32]>::default();
    let mut uncached: Vec<(u8, [u8; 32], [u8; 16], String)> = Vec::new();
    let (mut done, mut cached, mut refused) = (0usize, 0usize, 0usize);
    let mut counts = FastCounters::default();
    let (mut skipped_rt, mut skipped_large) = (0usize, 0usize);
    let mut stopped_in_world = false;

    for rec in entries {
        if !cfg.allow_world && bg_world::world_now() {
            stopped_in_world = true;
            break;
        }
        if refused_any() && refused_set.lock().contains(&rec.key) {
            done += 1;
            continue;
        }
        let mut failed = false;
        for &(stage, ref hash) in &rec.shaders {
            if !seen_shaders.insert(*hash) {
                continue;
            }
            if known_non_dxbc.contains(hash) {
                counts.skipped_non_dxbc += 1;
                failed = true;
                break;
            }
            let hex_buf = hash16_buf(hash);
            let hex16 = hash16_str(&hex_buf);
            if should_skip_rt_shader(stage, hex16, rt_enabled, cfg.skip_rt) {
                skipped_rt += 1;
                continue;
            }
            let is_cached = match cached_idx.as_ref() {
                Some(idx) => idx.contains_record_stage(stage, &hex_buf),
                None => victory_shaders::fast_cache::is_cached(hex16),
            };
            if is_cached {
                warm_tally::note(true);
                cached += 1;
                continue;
            }
            let clen = book.container_len(hash);
            if clen.is_some_and(|len| should_skip_large(len, cfg.max_bytes)) {
                skipped_large += 1;
                continue;
            }
            if clen.is_some_and(|len| should_skip_rt_large(stage, hex16, len, cfg.rt_max)) {
                counts.skipped_rt_large += 1;
                continue;
            }
            uncached.push((stage, *hash, hex_buf, rec.key.clone()));
        }
        if failed {
            refused += 1;
        }
        done += 1;
    }
    drop(seen_shaders);

    let fast_pass_ms = began.elapsed().as_millis() as u64;
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = v3::warm_workers_for(cpus, uncached.len());
    v3::note_warm_pass(fast_pass_ms, uncached.len(), workers);
    publish_status(WarmStatus {
        active: !stopped_in_world && !uncached.is_empty(),
        done: done.saturating_sub(uncached.len()),
        total,
        refused,
        eta_secs: compute_eta_secs(done, total, began.elapsed()),
    });

    let translated = AtomicUsize::new(0);
    let cached_more = AtomicUsize::new(0);
    let refused_more = AtomicUsize::new(0);
    let stopped = AtomicBool::new(stopped_in_world);
    let state = parking_lot::Mutex::new((cached_idx, known_non_dxbc, false, 0usize, 0usize));

    if !stopped_in_world && workers > 0 {
        let next = AtomicUsize::new(0);
        let backoff = v3::warm_busy_backoff(true);
        std::thread::scope(|s| {
            for n in 0..workers {
                let (next, uncached, state, stopped) = (&next, &uncached, &state, &stopped);
                let (translated, cached_more, refused_more) = (&translated, &cached_more, &refused_more);
                let _ = std::thread::Builder::new()
                    .name(format!("warm-v3-{n}"))
                    .spawn_scoped(s, move || {
                        crate::host_os::idle_priority();
                        crate::host_os::lowest_priority();
                        let mut shader_file = book.open_shaders();
                        loop {
                            if stopped.load(Relaxed) || (!cfg.allow_world && bg_world::world_now()) {
                                stopped.store(true, Relaxed);
                                break;
                            }
                            let yield_began = Instant::now();
                            while async_make::graphics_busy() {
                                if !cfg.allow_world && bg_world::world_now() {
                                    stopped.store(true, Relaxed);
                                    v3::add_warm_busy_yield_ms(yield_began.elapsed().as_millis() as u64);
                                    drop(shader_file);
                                    mem_seriesx_v4::purge_worker_exit();
                                    return;
                                }
                                std::thread::sleep(backoff);
                            }
                            v3::add_warm_busy_yield_ms(yield_began.elapsed().as_millis() as u64);
                            let idx = next.fetch_add(1, Relaxed);
                            let Some(&(stage, hash, hex_buf, ref key)) = uncached.get(idx) else { break };
                            let bytes = match read_valid_dxbc(book, &mut shader_file, &hash, cfg.max_bytes) {
                                Ok(Some(b)) => b,
                                Ok(None) => {
                                    state.lock().4 += 1;
                                    continue;
                                }
                                Err(is_non_dxbc) => {
                                    let mut g = state.lock();
                                    if is_non_dxbc && g.1.insert(hash) {
                                        g.2 = true;
                                        g.3 += 1;
                                    }
                                    drop(g);
                                    mark_refused_any();
                                    refused_set.lock().insert(key.clone());
                                    refused_more.fetch_add(1, Relaxed);
                                    continue;
                                }
                            };
                            match victory_shaders::fast_cache::precompile_container(&bytes) {
                                Ok(hit) => {
                                    warm_tally::note(hit);
                                    if let Some(cidx) = state.lock().0.as_mut() {
                                        cidx.insert_record_stage(stage, hex_buf);
                                    }
                                    if hit {
                                        cached_more.fetch_add(1, Relaxed);
                                    } else {
                                        translated.fetch_add(1, Relaxed);
                                    }
                                }
                                Err(_) => {
                                    mark_refused_any();
                                    refused_set.lock().insert(key.clone());
                                    refused_more.fetch_add(1, Relaxed);
                                }
                            }
                            drop(bytes);
                            victory_core::arena::trim_thread_soon();
                        }
                        drop(shader_file);
                        mem_seriesx_v4::purge_worker_exit();
                    });
            }
        });
    }
    drop(uncached);

    let g = state.into_inner();
    if g.2 {
        save_non_dxbc(book_dir, g.1);
    }
    let total_translated = translated.load(Relaxed);
    let total_cached = cached + cached_more.load(Relaxed);
    let total_refused = refused + refused_more.load(Relaxed);
    let total_non_dxbc = counts.skipped_non_dxbc + g.3;
    let total_large = skipped_large + g.4;
    if skipped_rt > 0 {
        tracing::info!(skipped_rt, "warm book skipped RT-policy compute shaders (VICTORY_RAYTRACING=off)");
    }
    if total_non_dxbc > 0 {
        tracing::info!(skipped_non_dxbc = total_non_dxbc, "warm book fast-skipped non-DXBC blobs");
    }
    if counts.skipped_rt_large > 0 {
        tracing::info!(
            skipped_rt_large = counts.skipped_rt_large,
            rt_max_kib = cfg.rt_max / 1024,
            "warm book skipped large uncached RT-policy compute shaders during live fast warm"
        );
    }
    if total_large > 0 {
        tracing::info!(skipped_large = total_large, max_kib = cfg.max_bytes / 1024, "warm book skipped giant shader containers during live warm");
    }
    (done, total_translated, total_cached, total_refused, stopped.load(Relaxed))
}
