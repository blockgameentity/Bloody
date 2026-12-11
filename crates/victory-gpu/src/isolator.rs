//! Zero-rebuild shader & render-pass isolator (`VICTORY_SKIP_SHADERS`,
//! `VICTORY_STOP_AFTER_PASS`).
//!
//! - `VICTORY_SKIP_SHADERS=<hash,...>`: skips draws/dispatches whose bound
//!   pipeline matches any comma-separated shader hash prefix or name substring.
//! - `VICTORY_STOP_AFTER_PASS=<N>`: skips draws/dispatches once the frame's
//!   render pass index exceeds `N` (`0`-based), preserving `BeginTarget`,
//!   `EndRendering`, clears, barriers, and pipeline/descriptor binds so Vulkan
//!   validation stays clean during O(log N) visual bisection.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use victory_vulkan::stream::{Command, Stream, handles};

static FRAME_PASS_IDX: AtomicUsize = AtomicUsize::new(0);

fn skip_patterns() -> &'static [String] {
    static PATS: OnceLock<Vec<String>> = OnceLock::new();
    PATS.get_or_init(|| {
        let Ok(raw) = std::env::var("VICTORY_SKIP_SHADERS") else {
            return Vec::new();
        };
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "0")
            .map(|s| {
                s.strip_prefix("0x")
                    .or_else(|| s.strip_prefix("0X"))
                    .unwrap_or(s)
                    .to_ascii_lowercase()
            })
            .collect()
    })
    .as_slice()
}

fn stop_after_pass() -> Option<usize> {
    static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let raw = std::env::var("VICTORY_STOP_AFTER_PASS").ok()?;
        raw.trim().parse::<usize>().ok()
    })
}

/// Returns `true` if either isolation switch is configured (one relaxed check).
pub(crate) fn active() -> bool {
    !skip_patterns().is_empty() || stop_after_pass().is_some()
}

/// Resets the per-frame render-pass counter on `Present`.
pub(crate) fn on_present() {
    if stop_after_pass().is_some() {
        FRAME_PASS_IDX.store(0, Relaxed);
    }
}

/// Checks whether a pipeline label (`"stage:hash(Name)+..."`) matches any
/// configured skip prefix/name.
pub(crate) fn label_matches(label: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    for token in label.split('+') {
        let body = token.split_once(':').map_or(token, |(_, rest)| rest);
        let (hash, name) = match body.split_once('(') {
            Some((h, n)) => (h, n.trim_end_matches(')')),
            None => (body, ""),
        };
        let hash_lo = hash.to_ascii_lowercase();
        let name_lo = name.to_ascii_lowercase();
        for pat in patterns {
            if hash_lo.starts_with(pat) || (!name_lo.is_empty() && name_lo.contains(pat)) {
                return true;
            }
        }
    }
    false
}

fn is_draw_or_dispatch(cmd: &Command) -> bool {
    matches!(
        cmd,
        Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DrawIndirect { .. }
            | Command::DrawIndirectCount { .. }
            | Command::DrawIndexedIndirect { .. }
            | Command::DrawIndexedIndirectCount { .. }
            | Command::DrawMeshTasks { .. }
            | Command::DrawMeshTasksIndirect { .. }
            | Command::DrawMeshTasksIndirectCount { .. }
            | Command::MultiDraw { .. }
            | Command::MultiDrawIndexed { .. }
            | Command::Dispatch { .. }
            | Command::DispatchIndirect { .. }
    )
}

/// Filters a batch of recorded streams with pure label lookup (`resolve_label`),
/// returning cloned streams with matching draws/dispatches omitted while keeping
/// render pass opens/closes, clears, barriers, and pipeline binds intact.
pub(crate) fn filter_streams_with(
    streams: &[Stream],
    patterns: &[String],
    pass_limit: Option<usize>,
    mut pass_idx: usize,
    mut resolve_label: impl FnMut(u64) -> Option<String>,
) -> (Vec<Stream>, usize) {
    let mut out = Vec::with_capacity(streams.len());
    for stream in streams {
        let mut filtered = Stream::new();
        let mut active_skip = false;
        let mut active_pass: Option<usize> = None;
        for cmd in stream.commands() {
            match cmd {
                Command::BeginTarget { .. } | Command::BeginRendering { .. } => {
                    active_pass = Some(pass_idx);
                    pass_idx += 1;
                }
                Command::EndRendering => {
                    active_pass = None;
                }
                Command::BindPipeline { pipeline, .. } => {
                    let raw = handles::pipeline_raw(*pipeline);
                    active_skip = resolve_label(raw)
                        .is_some_and(|label| label_matches(&label, patterns));
                }
                _ => {}
            }
            let over_pass_limit = pass_limit.is_some_and(|limit| match active_pass {
                Some(idx) => idx > limit,
                None => pass_idx > limit,
            });
            if (active_skip || over_pass_limit) && is_draw_or_dispatch(cmd) {
                continue;
            }
            filtered.push(cmd.clone());
        }
        out.push(filtered);
    }
    (out, pass_idx)
}

/// Filters `streams` using the configured environment switches and updates
/// the frame-wide pass index across submissions.
pub(crate) fn filter_streams(streams: &[Stream]) -> Vec<Stream> {
    let patterns = skip_patterns();
    let limit = stop_after_pass();
    let start_pass = FRAME_PASS_IDX.load(Relaxed);
    let (filtered, next_pass) =
        filter_streams_with(streams, patterns, limit, start_pass, crate::frame_dump::pipeline_label);
    if limit.is_some() {
        FRAME_PASS_IDX.store(next_pass, Relaxed);
    }
    filtered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_matches_hash_prefix_and_shader_name() {
        let _serial = crate::test_serial::lock();
        let label = "vertex:1234abcd5678ef90(VS_Gbuffer)+pixel:fedcba9876543210(PS_DeferredTextured)";
        assert!(label_matches(label, &["fedcba98".into()]));
        assert!(label_matches(label, &["deferredtextured".into()]));
        assert!(!label_matches(label, &["deadbeef".into()]));
    }

    #[test]
    fn filter_streams_skips_post_cutoff_draws_but_keeps_pass_lifecycle() {
        let _serial = crate::test_serial::lock();
        let mut s = Stream::new();
        let extent = victory_vulkan::stream::handles::extent(128, 128);
        s.push(Command::BeginRendering {
            color: Vec::new(),
            depth: None,
            extent,
            clears: Vec::new(),
        });
        s.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        s.push(Command::EndRendering);
        // Pass #1 (> limit 0): draw omitted, Begin/EndRendering preserved.
        s.push(Command::BeginRendering {
            color: Vec::new(),
            depth: None,
            extent,
            clears: Vec::new(),
        });
        s.push(Command::DrawIndexed {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        s.push(Command::EndRendering);

        let (out, next_pass) = filter_streams_with(&[s], &[], Some(0), 0, |_| None);
        assert_eq!(next_pass, 2);
        let cmds = out[0].commands();
        assert_eq!(cmds.len(), 5, "pass 0 draw kept, pass 1 draw skipped");
        assert!(matches!(cmds[1], Command::Draw { .. }));
        assert!(matches!(cmds[3], Command::BeginRendering { .. }));
        assert!(matches!(cmds[4], Command::EndRendering));
    }
}
