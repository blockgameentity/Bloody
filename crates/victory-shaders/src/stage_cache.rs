//! Two-stage incremental SPIR-V cache (`xxh3_128` base + per-stage post-emit opt keys).
//!
//! Splits on-disk caching at `victory_spirv_emit`'s `POST_PASS_BOUNDARY`:
//! - Base SPIR-V lives under `<cache>/spirv-base-<core16>-<base_switches16><wave><form>/<p>/<hash>.zst`.
//! - Each shader stage computes an effective `xxh3_128` key from `CORE_TRANSLATOR_HASH`, ONLY the
//!   enabled post-emit passes whose `stage_mask` covers that stage, and the non-pass switches.
//! - Default-OFF passes do not alter the default key when disabled (0 shaders recompiled);
//!   editing a `Stage::Compute`-only pass does not alter Pixel/Vertex/Mesh keys.
//! - When a final stage entry misses but the base entry hits, we run only
//!   `victory_spirv_emit::apply_post_passes(stage, &mut spirv)` and validate the result.
//!
//! Escape hatch: `VICTORY_SPIRV_STAGE_CACHE=0|off|false` restores single-stage legacy behavior.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use victory_core::hash::Hasher;
use victory_shader::native::HwStage;
use victory_spirv_emit::Stage;

#[path = "stage_cache_replay.rs"]
mod replay;

pub(crate) use replay::translate_or_cached_staged;
#[cfg(test)]
pub(crate) use replay::{
    apply_after_base_emit_with, has_interlock_ext, replay_from_base, replay_with_post_fn,
};

/// Full 32-hex `xxh3_128` hash of core translator sources (excluding registered post-emit passes).
pub const CORE_TRANSLATOR_HASH: &str = env!("VICTORY_CORE_TRANSLATOR_HASH");
/// 16-hex prefix of [`CORE_TRANSLATOR_HASH`] for directory names.
pub const CORE_TRANSLATOR_HASH16: &str = env!("VICTORY_CORE_TRANSLATOR_HASH16");

const STAGE_COMPUTE: u8 = 1;
const STAGE_PIXEL: u8 = 2;
const STAGE_VERTEX: u8 = 4;
const STAGE_MESH: u8 = 8;

/// Metadata and `xxh3_128` source hash for one registered post-emit pass (from `build.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostPass {
    pub id: &'static str,
    pub env_var: &'static str,
    pub default_on: bool,
    pub in_base_prefix: bool,
    pub stage_mask: u8,
    pub hash: &'static str,
}

/// Snapshot of two-stage cache counters (`stage_cache.*`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub base_hit: u64,
    pub base_miss: u64,
    pub post_only_ms: f64,
    pub saved_full_translates: u64,
    pub post_replay_rollbacks: u64,
}

static BASE_HIT: AtomicU64 = AtomicU64::new(0);
static BASE_MISS: AtomicU64 = AtomicU64::new(0);
static POST_ONLY_US: AtomicU64 = AtomicU64::new(0);
static SAVED_FULL: AtomicU64 = AtomicU64::new(0);
static POST_ROLLBACKS: AtomicU64 = AtomicU64::new(0);

pub fn stats() -> Stats {
    Stats {
        base_hit: BASE_HIT.load(Ordering::Relaxed),
        base_miss: BASE_MISS.load(Ordering::Relaxed),
        post_only_ms: POST_ONLY_US.load(Ordering::Relaxed) as f64 / 1000.0,
        saved_full_translates: SAVED_FULL.load(Ordering::Relaxed),
        post_replay_rollbacks: POST_ROLLBACKS.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_base_hit() {
    BASE_HIT.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_base_miss() {
    BASE_MISS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_post_only(elapsed: Duration) {
    POST_ONLY_US.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
}

pub(crate) fn record_saved_full_translate() {
    SAVED_FULL.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_post_replay_rollback() {
    POST_ROLLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Whether the two-stage base + post-opt cache is enabled (default ON; `0|off|false` disables).
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_SPIRV_STAGE_CACHE").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Parses `VICTORY_POST_PASS_HASHES` emitted by `build.rs`.
pub fn post_passes() -> &'static [PostPass] {
    static TABLE: OnceLock<Vec<PostPass>> = OnceLock::new();
    TABLE.get_or_init(|| parse_table(env!("VICTORY_POST_PASS_HASHES")))
}

fn parse_table(raw: &'static str) -> Vec<PostPass> {
    raw.split(';')
        .filter(|e| !e.is_empty())
        .map(|entry| {
            let mut it = entry.split('|');
            let id = it.next().expect("post pass id");
            let env_var = it.next().expect("post pass env_var");
            let default_on = it.next().expect("post pass default_on") == "1";
            let in_base_prefix = it.next().expect("post pass in_base_prefix") == "1";
            let stage_mask = u8::from_str_radix(it.next().expect("post pass mask"), 16).expect("hex mask");
            let hash = it.next().expect("post pass hash");
            PostPass { id, env_var, default_on, in_base_prefix, stage_mask, hash }
        })
        .collect()
}

pub fn stage_bit(stage: Stage) -> u8 {
    match stage {
        Stage::Compute => STAGE_COMPUTE,
        Stage::Pixel => STAGE_PIXEL,
        Stage::Vertex => STAGE_VERTEX,
        Stage::Mesh => STAGE_MESH,
    }
}

pub fn hw_to_stage(hw: HwStage) -> Stage {
    match hw {
        HwStage::Ps => Stage::Pixel,
        HwStage::Cs => Stage::Compute,
        HwStage::Ms | HwStage::Gs => Stage::Mesh,
        _ => Stage::Vertex,
    }
}

/// Whether `pass` is active under `get`, matching the emitter's `1|on|true` / `0|off|false` rules.
pub fn pass_enabled(pass: &PostPass, get: impl Fn(&str) -> Option<String>) -> bool {
    match get(pass.env_var) {
        Some(v) => {
            let t = v.trim();
            if pass.default_on {
                !matches!(t, "0" | "off" | "false" | "OFF" | "FALSE")
            } else {
                matches!(t, "1" | "on" | "true" | "ON" | "TRUE")
            }
        }
        None => pass.default_on,
    }
}

/// Whether `name` is controlled by one of the registered post-emit passes.
pub fn is_post_pass_var(name: &str) -> bool {
    post_passes().iter().any(|p| p.env_var == name)
}

/// Computed per-stage cache keys (`xxh3_128`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageKey {
    /// Full 32-hex `xxh3_128` hash of `core + active applicable passes + base switches`.
    pub effective_hash: String,
    /// 16-hex prefix of [`Self::effective_hash`].
    pub effective_hash16: String,
    /// 16-hex `xxh3_128` hash of `core + active applicable in_base_prefix passes + base switches`.
    pub base_switches16: String,
    /// True when every applicable pass for `stage` is in its default state.
    pub is_default_passes: bool,
    /// True when at least one pure-tail (`!in_base_prefix`) pass applicable to `stage` is active.
    pub any_tail_active: bool,
}

/// Computes the per-stage effective and base cache keys for an arbitrary pass table and env lookup.
pub fn stage_key_with(
    passes: &[PostPass],
    core_hash: &str,
    stage: Stage,
    get: impl Fn(&str) -> Option<String>,
) -> StageKey {
    let bit = stage_bit(stage);
    let mut base_h = Hasher::new();
    let mut eff_h = Hasher::new();
    base_h.update(b"victory-spirv-base\0");
    base_h.update(core_hash.as_bytes());
    base_h.update(&[0]);
    eff_h.update(b"victory-spirv-stage\0");
    eff_h.update(core_hash.as_bytes());
    eff_h.update(&[0]);

    let mut is_default_passes = true;
    let mut any_tail_active = false;
    for p in passes {
        if (p.stage_mask & bit) == 0 {
            continue;
        }
        let on = pass_enabled(p, &get);
        if on != p.default_on {
            is_default_passes = false;
        }
        if on {
            if !p.in_base_prefix {
                any_tail_active = true;
            }
            eff_h.update(p.id.as_bytes());
            eff_h.update(b"=");
            eff_h.update(p.hash.as_bytes());
            eff_h.update(&[0]);
            if p.in_base_prefix {
                base_h.update(p.id.as_bytes());
                base_h.update(b"=");
                base_h.update(p.hash.as_bytes());
                base_h.update(&[0]);
            }
        } else if p.default_on {
            eff_h.update(p.id.as_bytes());
            eff_h.update(b"=off\0");
            if p.in_base_prefix {
                base_h.update(p.id.as_bytes());
                base_h.update(b"=off\0");
            }
        }
    }

    for k in super::key_vars() {
        if passes.iter().any(|p| p.env_var == *k) {
            continue;
        }
        let Some(v) = victory_shader::bvh_miss::key_value(k, &get).filter(|v| !v.is_empty()) else {
            continue;
        };
        for h in [&mut base_h, &mut eff_h] {
            h.update(k.as_bytes());
            h.update(b"=");
            h.update(v.as_bytes());
            h.update(&[0]);
        }
    }

    let eff_hex = eff_h.finalize().to_hex();
    let base_hex = base_h.finalize().to_hex();
    StageKey {
        effective_hash16: eff_hex[..16].to_owned(),
        effective_hash: eff_hex,
        base_switches16: base_hex[..16].to_owned(),
        is_default_passes,
        any_tail_active,
    }
}

/// Computes the per-stage cache key using the build's embedded hashes and current env.
pub fn stage_key(stage: Stage) -> StageKey {
    stage_key_with(post_passes(), CORE_TRANSLATOR_HASH, stage, |k| std::env::var(k).ok())
}

/// Returns `true` if any registered post-emit pass differs from its default under the current env.
pub fn has_any_pass_override() -> bool {
    post_passes().iter().any(|p| pass_enabled(p, |k| std::env::var(k).ok()) != p.default_on)
}

/// Returns the ordered IDs of all active pure-tail passes applicable to `stage`.
pub(crate) fn active_tail_pass_ids(stage: Stage) -> Vec<&'static str> {
    let bit = stage_bit(stage);
    post_passes()
        .iter()
        .filter(|p| {
            !p.in_base_prefix
                && (p.stage_mask & bit) != 0
                && pass_enabled(p, |k| std::env::var(k).ok())
        })
        .map(|p| p.id)
        .collect()
}

/// Returns `true` if any pure-tail pass applicable to `stage` is currently enabled.
pub fn any_tail_pass_active(stage: Stage) -> bool {
    let bit = stage_bit(stage);
    post_passes()
        .iter()
        .any(|p| !p.in_base_prefix && (p.stage_mask & bit) != 0 && pass_enabled(p, |k| std::env::var(k).ok()))
}

/// Whether global post-base transforms (`vk_memory` / `spirv-opt`) block pure tail replay.
pub(crate) fn post_replay_blocked() -> bool {
    let vk_mem = victory_shader::spv_features::features()
        & victory_shader::spv_features::support::VULKAN_MEMORY_MODEL
        != 0;
    let opt = {
        let v = std::env::var("VICTORY_SPIRV_OPT").ok();
        let k = std::env::var("VICTORY_SPIRV_OPT_MIN_KIB").ok();
        victory_spirv_emit::opt::mode_of(v.as_deref(), k.as_deref())
            != victory_spirv_emit::opt::Mode::Off
    };
    vk_mem || opt
}

/// Fast DXBC/XDAT header peek returning the first shader's [`Stage`] without decoding GFX10.
pub fn peek_stage(container: &[u8]) -> Option<Stage> {
    let c = victory_shader::Container::parse(container).ok()?;
    let dxil = c
        .part(victory_shader::FourCC::DXIL)
        .or_else(|| c.part(victory_shader::FourCC::ACCC))?;
    let prog = victory_shader::native::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs
            )
        })?;
    Some(hw_to_stage(prog.stage))
}

fn wave_and_form() -> String {
    let wave = victory_shader::emit::host_max_wave();
    let mut s = if wave > 0 && wave < 64 { format!("-w{wave}") } else { String::new() };
    s.push_str(&super::form_suffix_pub());
    s
}

/// Non-post-pass probe suffix (so toggling a post-emit pass never shifts unaffected stages' suffix).
fn base_probe_suffix(get: impl Fn(&str) -> Option<String>) -> String {
    let mut h = Hasher::new();
    let mut any = false;
    for k in super::key_vars() {
        if is_post_pass_var(k) {
            continue;
        }
        let Some(v) = victory_shader::bvh_miss::key_value(k, &get).filter(|v| !v.is_empty()) else {
            continue;
        };
        any = true;
        h.update(k.as_bytes());
        h.update(b"=");
        h.update(v.as_bytes());
        h.update(&[0]);
    }
    if any { format!("-p{}", &h.finalize().to_hex()[..16]) } else { String::new() }
}

/// Subdir name for the base SPIR-V cache of `stage`.
pub fn base_subdir_with(passes: &[PostPass], core_hash: &str, stage: Stage, get: impl Fn(&str) -> Option<String>) -> String {
    let sk = stage_key_with(passes, core_hash, stage, get);
    let core16 = core_hash.get(..16).unwrap_or(core_hash);
    format!("spirv-base-{core16}-{}{}", sk.base_switches16, wave_and_form())
}

/// Subdir name for the final SPIR-V cache of `stage` (matches legacy default dir when passes are default).
pub fn final_subdir_with(
    passes: &[PostPass],
    core_hash: &str,
    default_hash16: &str,
    stage: Stage,
    get: impl Fn(&str) -> Option<String>,
) -> String {
    let sk = stage_key_with(passes, core_hash, stage, &get);
    let wf = wave_and_form();
    let probes = base_probe_suffix(get);
    if sk.is_default_passes {
        format!("spirv-{default_hash16}{wf}{probes}")
    } else {
        format!("spirv-{}{wf}{probes}", sk.effective_hash16)
    }
}

fn cache_root_dir_impl(subdir: &str, create: bool) -> Option<PathBuf> {
    if std::env::var_os("VICTORY_SPIRV_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    if super::unscoped_probe_active() {
        return None;
    }
    if let Some(custom) = std::env::var_os("VICTORY_SPIRV_CACHE_DIR").filter(|c| !c.is_empty()) {
        let dir = PathBuf::from(custom).join(subdir);
        if create {
            let _ = std::fs::create_dir_all(&dir);
        }
        return Some(dir);
    }
    let cfg = victory_core::Config::load().ok()?;
    let dir = cfg.cache_subdir(subdir).ok()?;
    if create {
        let _ = std::fs::create_dir_all(&dir);
    }
    Some(dir)
}

/// Base cache directory for `stage`, or `None` when caching is disabled or probed.
pub fn base_dir_for_stage(stage: Stage) -> Option<PathBuf> {
    let sub = base_subdir_with(post_passes(), CORE_TRANSLATOR_HASH, stage, |k| std::env::var(k).ok());
    cache_root_dir_impl(&sub, true)
}

fn final_dir_for_stage_mode(stage: Stage, create: bool) -> Option<PathBuf> {
    if !enabled() || !has_any_pass_override() {
        return super::spirv_cache_dir();
    }
    let sub = final_subdir_with(
        post_passes(),
        CORE_TRANSLATOR_HASH,
        super::TRANSLATOR_HASH,
        stage,
        |k| std::env::var(k).ok(),
    );
    cache_root_dir_impl(&sub, create)
}

/// Final stage-aware cache directory for `stage`.
/// When `stage_cache` is disabled or no post-pass override is active, returns
/// `fast_cache::spirv_cache_dir()` for full legacy parity. When another stage has
/// an override, unaffected stages still resolve to the un-shifted default dir.
pub fn final_dir_for_stage(stage: Stage) -> Option<PathBuf> {
    final_dir_for_stage_mode(stage, true)
}

/// Returns deduplicated active final cache directories across all four stages
/// without creating directories on disk (safe for read-only lookup paths).
pub fn all_active_stage_dirs() -> Vec<PathBuf> {
    if !enabled() || !has_any_pass_override() {
        return super::spirv_cache_dir().into_iter().collect();
    }
    let mut dirs = Vec::with_capacity(4);
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Compute, Stage::Mesh] {
        if let Some(d) = final_dir_for_stage_mode(stage, false)
            && !dirs.contains(&d)
        {
            dirs.push(d);
        }
    }
    dirs
}

/// Stage-aware existence check for a cached entry when the caller knows `stage`.
pub fn is_cached_for_stage(hash: &str, stage: Stage) -> bool {
    if super::probed_hash(hash) {
        return false;
    }
    final_dir_for_stage_mode(stage, false).is_some_and(|d| super::is_cached_in(&d, hash))
}

pub(crate) fn is_cached_any(hash: &str) -> bool {
    if super::probed_hash(hash) {
        return false;
    }
    if enabled() && has_any_pass_override() {
        return all_active_stage_dirs().iter().any(|d| super::is_cached_in(d, hash));
    }
    super::spirv_cache_dir().is_some_and(|d| super::is_cached_in(&d, hash))
}

pub(crate) fn entry_bytes_any(hash: &str) -> u64 {
    if super::probed_hash(hash) {
        return 0;
    }
    for dir in all_active_stage_dirs() {
        if let Ok(meta) = std::fs::metadata(super::entry_path_in(&dir, hash)) {
            return meta.len();
        }
    }
    0
}

pub(crate) fn load_any(hash: &str) -> Option<super::CachedSpirv> {
    if super::probed_hash(hash) {
        return None;
    }
    for dir in all_active_stage_dirs() {
        if let Some(entry) = super::load_in(&dir, hash) {
            return Some(entry);
        }
    }
    None
}

pub(crate) fn cached_hashes_in_dir(dir: &Path, out: &mut Vec<String>) {
    let entries = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|prefix| prefix.file_type().is_ok_and(|t| t.is_dir()))
        .flat_map(|prefix| {
            std::fs::read_dir(prefix.path())
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
        })
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()?
                .strip_suffix(".zst")
                .map(str::to_owned)
        });
    out.extend(entries);
}

/// Resolves the final cache directory for `container` (peeking stage only when overrides are active).
pub fn final_dir_for_container(container: &[u8]) -> Option<PathBuf> {
    if enabled()
        && has_any_pass_override()
        && let Some(stage) = peek_stage(container)
    {
        return final_dir_for_stage(stage);
    }
    super::spirv_cache_dir()
}
