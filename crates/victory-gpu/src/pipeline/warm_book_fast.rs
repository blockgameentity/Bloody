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

/// Re-exports for `warm_book_fast_tests.rs` and `warm_book.rs`.
pub(super) use super::v3::CachedIndex;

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

pub(in crate::pipeline) fn skip_rt_enabled_from(raw: Option<&str>) -> bool {
    !matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false"))
}

/// `VICTORY_WARM_BOOK_SKIP_RT` (default ON; `0`/`off`/`false` disables).
pub(in crate::pipeline) fn skip_rt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| skip_rt_enabled_from(std::env::var("VICTORY_WARM_BOOK_SKIP_RT").ok().as_deref()))
}

pub(in crate::pipeline) fn in_world_enabled_from(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true"))
}

/// `VICTORY_WARM_BOOK_IN_WORLD` (default OFF; `1`/`on`/`true` keeps warming during gameplay).
pub(in crate::pipeline) fn in_world_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| in_world_enabled_from(std::env::var("VICTORY_WARM_BOOK_IN_WORLD").ok().as_deref()))
}

const DEFAULT_MAX_CONTAINER_KIB: usize = 256;

pub(in crate::pipeline) fn max_container_bytes_from(raw: Option<&str>) -> usize {
    let kib = match raw.map(str::trim) {
        None | Some("") => DEFAULT_MAX_CONTAINER_KIB,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_MAX_CONTAINER_KIB),
    };
    kib.saturating_mul(1024)
}

/// `VICTORY_WARM_BOOK_MAX_CONTAINER_KIB` (default `256` KiB; `0` = no limit).
pub(in crate::pipeline) fn max_container_bytes() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| max_container_bytes_from(std::env::var("VICTORY_WARM_BOOK_MAX_CONTAINER_KIB").ok().as_deref()))
}

pub(in crate::pipeline) fn should_skip_rt_shader(stage: u8, hex16: &str, rt_enabled: bool, skip_rt: bool) -> bool {
    stage == 5
        && !rt_enabled
        && skip_rt
        && victory_shaders::names::name_of(hex16).is_some_and(|name| pc_graphics::is_skipped_when_rt_off(&name))
}

pub(in crate::pipeline) fn should_skip_large(len: usize, max_bytes: usize) -> bool {
    max_bytes != 0 && len > max_bytes
}

#[cfg(test)]
#[path = "warm_book_fast_tests.rs"]
mod tests;
