//! Fast boot-warm helpers behind default-OFF `VICTORY_BOOT_WARM_FAST=1`
//! (`1|on|true`, trimmed, case-insensitive; no shader cache key change).
//!
//! Root causes addressed (measured on `r200-native4k-3200` and `r200-reflex2-4k-v2`):
//! 1. With `VICTORY_RAYTRACING=on`, `warm_book` hit uncached `CS_RaytracingResolve_*`
//!    compute shaders at `rec=3972..3973` (`c1853da98daf22b3`, 68 KiB DXBC -> 1.43 MiB
//!    SPIR-V, 37.9 s CPU; `6551cedf6b66ab36`, 65 KiB DXBC -> 1.39 MiB SPIR-V, 39.1 s CPU),
//!    stalling `pipeline-warm-0` at 87-90% of a core past `done=3950/4407`.
//! 2. `known-shaders.bin` contains 876 non-DXBC blobs (745/4407 records); every boot
//!    issued `is_cached` stats, read the blobs, failed `Container::parse` in ~0.6 us,
//!    and emitted 608-743 bogus `"shader translation time ... ok=false"` log lines.
//! 3. Entries were processed in raw file order instead of lighting/mesh/gbuffer/compute
//!    first with RT-policy computes deferred to the very end.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use rustc_hash::FxHashSet;

use crate::pipeline::async_make::{GraphicsClass, classify_world_graphics};
use crate::pipeline::pc_graphics;
use crate::pipeline::record::{Book, Recording};

/// Default container-byte cap for uncached RT-policy compute shaders during live
/// `VICTORY_BOOT_WARM_FAST=1` warming. `CS_RaytracingResolve_*` DXBC containers of
/// 65-71 KiB expand ~21x to 1.4 MiB SPIR-V and take ~38-39 s each to translate on CPU.
pub(crate) const DEFAULT_FAST_RT_MAX_BYTES: usize = 32 * 1024;

/// Filename inside `pipeline-book/` storing 32-byte content hashes whose containers
/// lack the `DXBC` magic header. Content-hash-only: a non-DXBC blob can never become
/// valid DXBC under any translator version.
pub(crate) const NON_DXBC_FILE: &str = "warm-non-dxbc.bin";

/// Magic bytes at the start of every valid DXBC shader container.
pub(crate) const DXBC_MAGIC: &[u8; 4] = b"DXBC";

/// Parses `VICTORY_BOOT_WARM_FAST` (default OFF; accepts `1|on|true`).
pub(crate) fn enabled_from(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_BOOT_WARM_FAST` is active in this process.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_BOOT_WARM_FAST").ok();
        enabled_from(raw.as_deref())
    })
}

/// Maximum container size (bytes) for uncached RT-policy compute shaders during
/// live fast boot warm. Defaults to [`DEFAULT_FAST_RT_MAX_BYTES`] (32 KiB).
pub(crate) fn rt_max_bytes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = std::env::var("VICTORY_WARM_BOOK_FAST_RT_KIB").ok();
        rt_max_bytes_from(raw.as_deref())
    })
}

pub(crate) fn rt_max_bytes_from(raw: Option<&str>) -> usize {
    let kib = match raw.map(str::trim) {
        None | Some("") => DEFAULT_FAST_RT_MAX_BYTES / 1024,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_FAST_RT_MAX_BYTES / 1024),
    };
    kib.saturating_mul(1024)
}

/// Zero-allocation lowercase 16-hex formatting of the first 8 bytes of a 32-byte hash.
#[inline]
pub(crate) fn hash16_buf(hash: &[u8; 32]) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, &b) in hash[..8].iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

#[inline]
pub(crate) fn hash16_str(buf: &[u8; 16]) -> &str {
    // SAFETY: `hash16_buf` writes only ASCII lowercase hex digits.
    unsafe { std::str::from_utf8_unchecked(buf) }
}

/// Whether `bytes` begins with a valid `DXBC` container magic header.
#[inline]
pub(crate) fn has_dxbc_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == DXBC_MAGIC
}

/// Priority tier for fast boot warming (smaller runs first; stable sort preserves
/// first-use order within each tier):
/// - `0`: Lighting, composite, sky, TAA2 graphics
/// - `1`: Mesh / G-Buffer graphics (`MS_VS_TransformD`, `PS_DeferredTextured`, or mesh stage)
/// - `2`: Non-RT compute pipelines
/// - `3`: Other secondary graphics pipelines
/// - `4`: RT-policy compute pipelines (deferred last so they never stall world/lighting warm)
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum WarmTier {
    Lighting = 0,
    MeshGBuffer = 1,
    Compute = 2,
    SecondaryGraphics = 3,
    RtCompute = 4,
}

/// Classifies a single book recording using an optional shader name lookup closure.
pub(crate) fn classify_recording<'a>(
    rec: &Recording,
    name_of: impl Fn(&str) -> Option<&'a str>,
) -> WarmTier {
    let mut has_compute = false;
    let mut has_rt_compute = false;
    let mut has_mesh = false;
    let mut has_gbuffer = false;
    let mut has_lighting = false;

    for &(stage, ref hash) in &rec.shaders {
        let buf = hash16_buf(hash);
        let hex16 = hash16_str(&buf);
        let name = name_of(hex16);
        match stage {
            5 => {
                has_compute = true;
                if name.is_some_and(pc_graphics::is_skipped_when_rt_off) {
                    has_rt_compute = true;
                }
            }
            7 => {
                has_mesh = true;
                if let Some(n) = name {
                    match classify_world_graphics(n) {
                        GraphicsClass::Lighting(_) => has_lighting = true,
                        GraphicsClass::GBuffer => has_gbuffer = true,
                        GraphicsClass::Secondary => {}
                    }
                }
            }
            _ => {
                if let Some(n) = name {
                    match classify_world_graphics(n) {
                        GraphicsClass::Lighting(_) => has_lighting = true,
                        GraphicsClass::GBuffer => has_gbuffer = true,
                        GraphicsClass::Secondary => {}
                    }
                }
            }
        }
    }

    if has_lighting {
        WarmTier::Lighting
    } else if has_gbuffer || has_mesh {
        WarmTier::MeshGBuffer
    } else if has_rt_compute {
        WarmTier::RtCompute
    } else if has_compute {
        WarmTier::Compute
    } else {
        WarmTier::SecondaryGraphics
    }
}

/// Stably reorders `entries` by [`WarmTier`] so lighting/mesh/gbuffer/world-compute
/// warm first and RT-policy computes warm last.
pub(crate) fn prioritize_entries(entries: &mut [Recording]) {
    entries.sort_by_cached_key(|rec| classify_recording(rec, victory_shaders::names::short_ref));
}

/// Whether an uncached RT-policy compute shader should be skipped during live fast
/// warming because its DXBC container exceeds `rt_max` bytes (even with RT enabled).
#[inline]
pub(crate) fn should_skip_rt_large(
    stage: u8,
    hex16: &str,
    container_len: usize,
    rt_max: usize,
) -> bool {
    stage == 5
        && rt_max != 0
        && container_len > rt_max
        && victory_shaders::names::short_ref(hex16).is_some_and(pc_graphics::is_skipped_when_rt_off)
}

/// Tracks whether `REFUSED_KEYS` is non-empty so empty-set lookups skip the mutex.
pub(crate) static REFUSED_ANY: AtomicBool = AtomicBool::new(false);

#[inline]
pub(crate) fn mark_refused_any() {
    REFUSED_ANY.store(true, Ordering::Release);
}

#[inline]
pub(crate) fn refused_any() -> bool {
    REFUSED_ANY.load(Ordering::Acquire)
}

fn non_dxbc_path(book_dir: &Path) -> PathBuf {
    book_dir.join(NON_DXBC_FILE)
}

/// Loads persisted 32-byte non-DXBC shader hashes from `<book_dir>/warm-non-dxbc.bin`.
pub(crate) fn load_non_dxbc(book_dir: &Path) -> FxHashSet<[u8; 32]> {
    let Ok(bytes) = std::fs::read(non_dxbc_path(book_dir)) else {
        return FxHashSet::default();
    };
    let mut out = FxHashSet::with_capacity_and_hasher(bytes.len() / 32, Default::default());
    for chunk in bytes.chunks_exact(32) {
        if let Ok(arr) = <[u8; 32]>::try_from(chunk) {
            out.insert(arr);
        }
    }
    out
}

/// Atomically writes 32-byte non-DXBC shader hashes to `<book_dir>/warm-non-dxbc.bin`.
pub(crate) fn save_non_dxbc(book_dir: &Path, hashes: &FxHashSet<[u8; 32]>) {
    if hashes.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(hashes.len() * 32);
    for h in hashes {
        out.extend_from_slice(h);
    }
    let path = non_dxbc_path(book_dir);
    let tmp = book_dir.join(format!("{NON_DXBC_FILE}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &out).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// Fast-path existence index over `spirv_cache_dir()`: loads all cached `.zst`
/// prefixes once via `read_dir` when no `shaders.pack` exists, avoiding thousands of
/// per-shader `stat` syscalls during boot warming.
pub(crate) struct CachedIndex {
    hashes: FxHashSet<[u8; 16]>,
}

impl CachedIndex {
    /// Builds an in-memory set from `dir`'s `<xx>/<hash16>.zst` layout.
    /// Returns `None` if `dir` cannot be read or contains `shaders.pack` (in which
    /// case `fast_cache::is_cached` is already an O(log N) binary search in memory).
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
        Some(Self { hashes })
    }

    #[inline]
    pub(crate) fn contains(&self, hex16: &[u8; 16]) -> bool {
        self.hashes.contains(hex16)
    }

    #[inline]
    pub(crate) fn insert(&mut self, hex16: [u8; 16]) {
        self.hashes.insert(hex16);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.hashes.len()
    }
}

/// Counts summary metrics from a fast warm pass.
#[derive(Default)]
pub(crate) struct FastCounters {
    pub skipped_non_dxbc: usize,
    pub skipped_rt_large: usize,
    pub non_dxbc_dirty: bool,
}

/// Fast-checks `book` container magic for a single uncached shader: returns `Ok(bytes)`
/// for valid DXBC containers, `Err(false)` if missing/unreadable, or `Err(true)` if the
/// container lacks DXBC magic (caller should persist in `known_non_dxbc`).
pub(crate) fn read_valid_dxbc(
    book: &Book,
    shader_file: &mut Option<std::fs::File>,
    hash: &[u8; 32],
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, bool> {
    if book.container_len(hash).is_some_and(|len| max_bytes != 0 && len > max_bytes) {
        return Ok(None);
    }
    let bytes = match shader_file.as_mut() {
        Some(file) => book.read_container(file, hash),
        None => book.container(hash),
    };
    let Some(bytes) = bytes else {
        return Err(false);
    };
    if !has_dxbc_magic(&bytes) {
        return Err(true);
    }
    if max_bytes != 0 && bytes.len() > max_bytes {
        return Ok(None);
    }
    Ok(Some(bytes))
}

/// Formats a `usize` with ASCII comma thousands separators.
pub(super) fn format_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.bytes().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch as char);
    }
    out.chars().rev().collect()
}

/// Formats an ETA duration in seconds for the overlay warm status line.
pub(super) fn format_eta(secs: u64) -> String {
    if secs < 60 {
        return "< 1 min".to_owned();
    }
    let mins = (secs + 30) / 60;
    if mins < 60 {
        return format!("about {mins} min");
    }
    let hrs = mins / 60;
    let rem = mins % 60;
    if rem == 0 {
        format!("about {hrs} hr")
    } else {
        format!("about {hrs} hr {rem} min")
    }
}

/// Appends `buf` to `path` and clears it on success.
pub(super) fn append_file(path: &Path, buf: &mut Vec<u8>) {
    use std::io::Write as _;
    if buf.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        && f.write_all(buf).is_ok()
    {
        buf.clear();
    }
}

/// Parameters for [`run_warm_v3`].
pub(super) struct WarmV3Config {
    pub rt_max: usize,
    pub max_bytes: usize,
    pub skip_rt: bool,
    pub allow_world: bool,
}

/// `VICTORY_BOOT_FAST_V3=1` two-phase warm pass:
/// - Phase A: zero-sleep, single-thread scan across all records skipping
///   refused, non-DXBC, RT-policy, oversized, and already-cached shaders
///   without stalling on `graphics_busy()`.
/// - Phase B: parallel low-priority translation of only uncached DXBC shaders
///   across `1..=4` scoped workers using `5 ms` busy backoff.
pub(super) fn run_warm_v3(
    book_dir: &Path,
    book: &Book,
    entries: &[Recording],
    cached_idx: &mut Option<CachedIndex>,
    known_non_dxbc: &mut FxHashSet<[u8; 32]>,
    cfg: WarmV3Config,
    refused_set: &parking_lot::Mutex<FxHashSet<String>>,
    began: std::time::Instant,
) -> (usize, usize, usize, usize, bool) {
    use crate::pipeline::store_prefetch::boot_fast_v2::v3;
    use crate::pipeline::warm_tally;
    use crate::pipeline::{async_make, bg_world};
    use super::{WarmStatus, compute_eta_secs, publish_status, should_skip_large, should_skip_rt_shader};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::time::Instant;

    let total = entries.len();
    let rt_enabled = pc_graphics::raytracing_enabled();
    let mut seen_shaders = FxHashSet::<[u8; 32]>::default();
    let mut uncached: Vec<(u8, [u8; 32], [u8; 16], String)> = Vec::new();
    let (mut done, mut cached, mut refused) = (0usize, 0usize, 0usize);
    let (mut skipped_non_dxbc, mut skipped_rt, mut skipped_rt_large, mut skipped_large) = (0usize, 0usize, 0usize, 0usize);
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
                skipped_non_dxbc += 1;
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
                Some(idx) => idx.contains(&hex_buf),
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
                skipped_rt_large += 1;
                continue;
            }
            uncached.push((stage, *hash, hex_buf, rec.key.clone()));
        }
        if failed {
            refused += 1;
        }
        done += 1;
    }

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
                                    return;
                                }
                                std::thread::sleep(backoff);
                            }
                            v3::add_warm_busy_yield_ms(yield_began.elapsed().as_millis() as u64);
                            let idx = next.fetch_add(1, Relaxed);
                            let Some((_, hash, hex_buf, key)) = uncached.get(idx) else { break };
                            let bytes = match read_valid_dxbc(book, &mut shader_file, hash, cfg.max_bytes) {
                                Ok(Some(b)) => b,
                                Ok(None) => {
                                    state.lock().4 += 1;
                                    continue;
                                }
                                Err(is_non_dxbc) => {
                                    let mut g = state.lock();
                                    if is_non_dxbc && g.1.insert(*hash) {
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
                                        cidx.insert(*hex_buf);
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
                            victory_core::arena::trim_thread_soon();
                        }
                    });
            }
        });
    }

    let g = state.into_inner();
    if g.2 {
        save_non_dxbc(book_dir, g.1);
    }
    let total_translated = translated.load(Relaxed);
    let total_cached = cached + cached_more.load(Relaxed);
    let total_refused = refused + refused_more.load(Relaxed);
    let total_non_dxbc = skipped_non_dxbc + g.3;
    let total_large = skipped_large + g.4;
    if skipped_rt > 0 {
        tracing::info!(skipped_rt, "warm book skipped RT-policy compute shaders (VICTORY_RAYTRACING=off)");
    }
    if total_non_dxbc > 0 {
        tracing::info!(skipped_non_dxbc = total_non_dxbc, "warm book fast-skipped non-DXBC blobs");
    }
    if skipped_rt_large > 0 {
        tracing::info!(
            skipped_rt_large,
            rt_max_kib = cfg.rt_max / 1024,
            "warm book skipped large uncached RT-policy compute shaders during live fast warm"
        );
    }
    if total_large > 0 {
        tracing::info!(skipped_large = total_large, max_kib = cfg.max_bytes / 1024, "warm book skipped giant shader containers during live warm");
    }
    (done, total_translated, total_cached, total_refused, stopped.load(Relaxed))
}

#[cfg(test)]
#[path = "warm_book_fast_tests.rs"]
mod tests;
