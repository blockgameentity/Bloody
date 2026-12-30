//! Replay, validation, rollback, and diagnostics for the two-stage SPIR-V cache.
//!
//! When an optional pure-tail post-emit pass breaks `spirv-val` on a validated base
//! module (for example `probes_slim` leaving an undefined `OpImage` operand on
//! `280dbe2298c76016` / `6776381b4464461e`), we log the exact validation error and
//! active tail pass list, then roll back to the validated base module instead of
//! discarding it for a 10–70 s full re-translate (which can also degrade a
//! structured module into a much larger per-lane state machine).

use std::path::Path;

use victory_spirv_emit::Stage;

use super::{
    active_tail_pass_ids, any_tail_pass_active, base_dir_for_stage, final_dir_for_stage,
    has_any_pass_override, peek_stage, post_replay_blocked, record_base_hit, record_base_miss,
    record_post_only, record_post_replay_rollback, record_saved_full_translate,
};
use crate::fast_cache;

/// Returns `true` if a Pixel module declares `SPV_EXT_fragment_shader_interlock`.
pub(crate) fn has_interlock_ext(stage: Stage, spirv: &[u8]) -> bool {
    if stage != Stage::Pixel {
        return false;
    }
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    let needle = b"SPV_EXT_fragment_shader_interlock";
    let mut at = 20usize; // past 5-word SPIR-V header
    while at + 4 <= spirv.len() {
        let first = u32::from_le_bytes([spirv[at], spirv[at + 1], spirv[at + 2], spirv[at + 3]]);
        let (wc, op) = ((first >> 16) as usize, first & 0xffff);
        if wc == 0 || op == OP_MEMORY_MODEL || at + wc * 4 > spirv.len() {
            break;
        }
        if op == OP_EXTENSION {
            let payload = &spirv[at + 4..at + wc * 4];
            if payload.starts_with(needle) && payload.get(needle.len()) == Some(&0) {
                return true;
            }
        }
        at += wc * 4;
    }
    false
}

/// Populates `base_dir` from `final_dir` via hard link (zero extra disk bytes), falling back to write.
pub(crate) fn link_or_save(
    final_dir: &Path,
    base_dir: &Path,
    hash: &str,
    entry: &fast_cache::CachedSpirv,
) {
    let dst = fast_cache::entry_path_in(base_dir, hash);
    if dst.exists() {
        return;
    }
    if let Some(parent) = dst.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let src = fast_cache::entry_path_in(final_dir, hash);
    if src.exists() && std::fs::hard_link(&src, &dst).is_ok() {
        return;
    }
    fast_cache::save_in(base_dir, hash, entry);
}

fn validate_reason(spirv: &[u8]) -> Option<String> {
    victory_spirv_emit::validate::validate(spirv)
        .reason()
        .map(str::to_owned)
}

/// Attempts to satisfy `hash` from `base_dir` by running only
/// [`victory_spirv_emit::apply_post_passes`] and validating the output.
///
/// If a post-emit pass breaks validation on a valid non-interlock base entry,
/// logs the exact `spirv-val` reason plus the active tail pass IDs and rolls
/// back to the validated base module instead of paying a full re-translate.
pub(crate) fn replay_from_base(
    stage: Stage,
    hash: &str,
    base_dir: &Path,
    final_dir: &Path,
    blocked: bool,
) -> Option<fast_cache::CachedSpirv> {
    replay_with_post_fn(
        stage,
        hash,
        base_dir,
        final_dir,
        blocked,
        victory_spirv_emit::apply_post_passes,
        validate_reason,
    )
}

/// Testable core of [`replay_from_base`] with injectable post-pass and validator hooks.
pub(crate) fn replay_with_post_fn(
    stage: Stage,
    hash: &str,
    base_dir: &Path,
    final_dir: &Path,
    blocked: bool,
    apply_fn: impl FnOnce(Stage, &mut Vec<u8>),
    validate_fn: impl Fn(&[u8]) -> Option<String>,
) -> Option<fast_cache::CachedSpirv> {
    let Some(mut base_entry) = fast_cache::load_in(base_dir, hash) else {
        record_base_miss();
        return None;
    };
    record_base_hit();
    if blocked {
        return None;
    }
    let pre_post = base_entry.spirv.clone();
    let t0 = std::time::Instant::now();
    apply_fn(stage, &mut base_entry.spirv);
    let post_err = validate_fn(&base_entry.spirv);
    record_post_only(t0.elapsed());

    match post_err {
        None => {
            record_saved_full_translate();
            fast_cache::save_in(final_dir, hash, &base_entry);
            fast_cache::maybe_dump_spirv(hash, &base_entry.spirv);
            Some(base_entry)
        }
        Some(reason) => {
            if let Some(base_reason) = validate_fn(&pre_post) {
                tracing::warn!(
                    hash,
                    ?stage,
                    reason = %base_reason,
                    post_reason = %reason,
                    "base cache entry failed validation; falling back to full translate"
                );
                return None;
            }
            if has_interlock_ext(stage, &pre_post) {
                tracing::warn!(
                    hash,
                    ?stage,
                    %reason,
                    "post-pass replay failed on interlock module; falling back to full translate"
                );
                return None;
            }
            let active_passes = active_tail_pass_ids(stage);
            tracing::warn!(
                hash,
                ?stage,
                %reason,
                ?active_passes,
                base_bytes = pre_post.len(),
                post_bytes = base_entry.spirv.len(),
                "post-pass replay failed validation; rolling back to validated base module"
            );
            base_entry.spirv = pre_post;
            record_post_replay_rollback();
            record_saved_full_translate();
            fast_cache::save_in(final_dir, hash, &base_entry);
            fast_cache::maybe_dump_spirv(hash, &base_entry.spirv);
            Some(base_entry)
        }
    }
}

/// Applies pure-tail post-emit passes after a fresh validated `emit_base`.
/// If any tail pass breaks validation, logs the exact error and active passes
/// and keeps the validated pre-pass base module.
pub(crate) fn apply_after_base_emit(
    stage: Stage,
    hash: &str,
    final_dir: &Path,
    entry: &mut fast_cache::CachedSpirv,
) {
    apply_after_base_emit_with(
        stage,
        hash,
        final_dir,
        entry,
        victory_spirv_emit::apply_post_passes,
        validate_reason,
    );
}

/// Testable core of [`apply_after_base_emit`] with injectable post-pass and validator hooks.
pub(crate) fn apply_after_base_emit_with(
    stage: Stage,
    hash: &str,
    final_dir: &Path,
    entry: &mut fast_cache::CachedSpirv,
    apply_fn: impl FnOnce(Stage, &mut Vec<u8>),
    validate_fn: impl Fn(&[u8]) -> Option<String>,
) {
    let pre_post = entry.spirv.clone();
    let t0 = std::time::Instant::now();
    apply_fn(stage, &mut entry.spirv);
    let post_err = validate_fn(&entry.spirv);
    record_post_only(t0.elapsed());

    if let Some(reason) = post_err {
        let active_passes = active_tail_pass_ids(stage);
        tracing::warn!(
            hash,
            ?stage,
            %reason,
            ?active_passes,
            base_bytes = pre_post.len(),
            post_bytes = entry.spirv.len(),
            "tail pass broke validation after emit_base; keeping validated base module"
        );
        entry.spirv = pre_post;
        record_post_replay_rollback();
    }
    fast_cache::save_in(final_dir, hash, entry);
    fast_cache::maybe_dump_spirv(hash, &entry.spirv);
}

/// Attempts a two-stage lookup/translation for `container` when `stage_cache` is enabled.
/// Returns `Some(res)` when handled, or `None` to fall back to the legacy single-stage path.
pub(crate) fn translate_or_cached_staged(
    hash: &str,
    container: &[u8],
) -> Option<Result<(fast_cache::CachedSpirv, bool), victory_spirv_emit::Error>> {
    if !super::enabled() || fast_cache::probed_hash(hash) || fast_cache::unscoped_probe_active() {
        return None;
    }
    if std::env::var_os("VICTORY_SPIRV_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    let override_active = has_any_pass_override();
    let stage_opt = if override_active { peek_stage(container) } else { None };
    let final_dir = match stage_opt {
        Some(s) => final_dir_for_stage(s),
        None => fast_cache::spirv_cache_dir(),
    }?;
    if let Some(hit) = fast_cache::load_in(&final_dir, hash) {
        return Some(Ok((hit, true)));
    }
    let stage = stage_opt.or_else(|| peek_stage(container))?;
    let base_dir = base_dir_for_stage(stage)?;
    let blocked = post_replay_blocked();

    // Base cache hit: run only the pure tail post-emit passes and validate (rolling back on error).
    if let Some(replayed) = replay_from_base(stage, hash, &base_dir, &final_dir, blocked) {
        return Some(Ok((replayed, false)));
    }

    // Base miss with active pure-tail passes: emit and checkpoint base first, then apply tail passes.
    if any_tail_pass_active(stage) && !blocked {
        let began = std::time::Instant::now();
        let res = fast_cache::translate_guarded(&hash[..hash.len().min(16)], || {
            victory_spirv_emit::emit_base(container)
        });
        tracing::info!(
            hash,
            translate_ms = began.elapsed().as_secs_f64() * 1e3,
            spirv_bytes = res.as_ref().map_or(0, |b| b.translation.spirv.len()),
            ok = res.is_ok(),
            stage_cache = "base_emit",
            "shader translation time"
        );
        let base = match res {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if base.is_post_cacheable() {
            let mut entry = fast_cache::cached_from_translation(base.translation);
            fast_cache::save_in(&base_dir, hash, &entry);
            apply_after_base_emit(stage, hash, &final_dir, &mut entry);
            return Some(Ok((entry, false)));
        }
    }

    // Full translate path (no tail pass active, interlock/vk_memory/opt, or invalid cached base).
    let began = std::time::Instant::now();
    let res = fast_cache::translate_guarded(&hash[..hash.len().min(16)], || {
        victory_spirv_emit::translate(container)
    });
    tracing::info!(
        hash,
        translate_ms = began.elapsed().as_secs_f64() * 1e3,
        spirv_bytes = res.as_ref().map_or(0, |t| t.spirv.len()),
        ok = res.is_ok(),
        "shader translation time"
    );
    let t = match res {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };
    let entry = fast_cache::cached_from_translation(t);
    fast_cache::save_in(&final_dir, hash, &entry);
    if !any_tail_pass_active(stage) && !blocked && !has_interlock_ext(stage, &entry.spirv) {
        link_or_save(&final_dir, &base_dir, hash, &entry);
    }
    fast_cache::maybe_dump_spirv(hash, &entry.spirv);
    Some(Ok((entry, false)))
}
