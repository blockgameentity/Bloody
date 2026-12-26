//! Pipelines left out by a switch, and the draws dropped for it.

use super::*;

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(p: &Pipeline) -> Option<String> {
    skipped_among(&p.shaders)
}

/// Whether compute pipelines whose container is not in `shaders.rpf` (the exe's and
/// DLLs' own programs, 0acb18d1) are bound: `VICTORY_BINARY_SHADERS=1` opts in. Off by
/// default: with them bound, world loads crashed 55-80 s in on corrupted title data.
#[inline]
pub(crate) fn binary_shaders_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_binary_shaders_enabled(&ON),
    }
}

#[cold]
fn init_binary_shaders_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = binary_opt_in(|name| std::env::var(name).ok());
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_BINARY_SHADERS=1` or `VICTORY_BVH_BUILDER=1` (the builder's Windows name) opts in.
/// The translator reads the same rule (`victory_shader::bvh_miss`): with the builder off no BVH
/// is ours, so every node test is translated as a miss.
pub(super) fn binary_opt_in(get: impl Fn(&str) -> Option<String>) -> bool {
    victory_shader::bvh_miss::builder_on_in(get)
}

/// The first shader excluded by the player, rendering policy or `VICTORY_SKIP_PIPELINES`.
/// Every path that makes a bind from shaders (re-binds on a topology or
/// stride change, injection into a submitted list) asks this, so a skipped
/// pipeline cannot come back through one that kept only its shaders.
pub(crate) fn skipped_among(shaders: &[Arc<Shader>]) -> Option<String> {
    if let Some(hash) = crate::settled_movie::skipped_movie(shaders) {
        return Some(hash.to_owned());
    }
    if !binary_shaders_enabled() {
        if let Some(s) = shaders.iter().find(|s| s.stage == "compute" && victory_shaders::names::is_unnamed(s.hash())) {
            return Some(s.hash().to_string());
        }
    }
    if pc_graphics::is_rt_shader_skipped(shaders) {
        return shaders
            .iter()
            .find(|s| s.stage == "compute")
            .map(|s| s.hash().to_string());
    }
    static HAS_HASHES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let state = HAS_HASHES.load(std::sync::atomic::Ordering::Relaxed);
    if state == 1 {
        return None;
    }
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        let parsed = parse_skip_hashes(&value);
        HAS_HASHES.store(if parsed.is_empty() { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
        parsed
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.iter().any(|h| *h == shader.hash()))
        .map(|shader| shader.hash().to_string())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Why `this` is skipped by policy rather than still compiling: `None` when it
/// is not skipped (a null bind of it is a pending or refused compile).
pub(crate) fn skip_reason(this: This) -> Option<&'static str> {
    if this.is_null() {
        return None;
    }
    let shaders = &pipeline(this).shaders;
    if !binary_shaders_enabled()
        && shaders.iter().any(|s| s.stage == "compute" && victory_shaders::names::is_unnamed(s.hash()))
    {
        return Some("binary shaders off");
    }
    if pc_graphics::is_rt_shader_skipped(shaders) {
        return Some("ray tracing off");
    }
    if crate::settled_movie::skipped_movie(shaders).is_some() {
        return Some("movie decoding disabled by skip-all policy");
    }
    skipped_among(shaders).map(|_| "VICTORY_SKIP_PIPELINES")
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock();
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}
