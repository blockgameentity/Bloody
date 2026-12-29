//! Why a title pipeline's bind became a bind of no pipeline.
//!
//! `Command::unbind` is what a bind this target could not make turns into, and
//! the recorder counts it ("a null host pipeline was bound", rate-limited with a running `n=`). That
//! line names neither the pipeline nor the reason; this does, once per distinct
//! pipeline and reason, with a running total per reason.
//!
//! The soak's blocker report reads the `unbound-top|` batches: every 10 s (and
//! at each power-of-two total) the most frequent distinct binds are logged with
//! a reason class, the age of their last null bind and their count.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::Shader;
use super::draw_state::State;

/// Totals per distinct `(site, reason, shaders)`, and per `(site, reason)`.
#[derive(Default)]
struct Seen {
    distinct: FxHashMap<u128, Entry>,
    by_reason: FxHashMap<(&'static str, &'static str), u64>,
    last_batch: Option<Instant>,
}

/// Zero-allocation 128-bit key for `(site, why, shaders)` on the null-bind path.
fn entry_key(site: &'static str, why: &'static str, shaders: &[Arc<Shader>]) -> u128 {
    let mut buf = [0u8; 512];
    let mut len = 0usize;
    let push = |buf: &mut [u8; 512], len: &mut usize, src: &[u8]| -> bool {
        let Some(end) = len.checked_add(src.len()) else { return false };
        if end > buf.len() {
            return false;
        }
        buf[*len..end].copy_from_slice(src);
        *len = end;
        true
    };
    let ok = push(&mut buf, &mut len, site.as_bytes())
        && push(&mut buf, &mut len, &[0])
        && push(&mut buf, &mut len, why.as_bytes())
        && push(&mut buf, &mut len, &[0])
        && shaders.iter().all(|s| {
            push(&mut buf, &mut len, s.stage.as_bytes())
                && push(&mut buf, &mut len, &[0])
                && push(&mut buf, &mut len, s.hash().as_bytes())
                && push(&mut buf, &mut len, &[0])
        });
    if ok {
        return xxhash_rust::xxh3::xxh3_128(&buf[..len]);
    }
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    h.update(site.as_bytes());
    h.update(&[0]);
    h.update(why.as_bytes());
    h.update(&[0]);
    for s in shaders {
        h.update(s.stage.as_bytes());
        h.update(&[0]);
        h.update(s.hash().as_bytes());
        h.update(&[0]);
    }
    h.digest128()
}

/// One distinct bind of no pipeline: how often, why, and when it last happened.
struct Entry {
    count: u64,
    code: &'static str,
    stages: String,
    last: Instant,
}

/// `movie_skip`, `pending` (a worker has it or will), `refused`, or `other`:
/// what a reader of the batch needs to tell intentional skips and "wait" from
/// "fix the translator".
fn code_of(why: &str) -> &'static str {
    if why == MOVIE {
        "movie_skip"
    } else if why.contains("still being made") || why.contains("compile not started") || why.contains("made now") {
        "pending"
    } else if why.contains("refused") {
        "refused"
    } else {
        "other"
    }
}

/// How often the top of the table is logged besides at powers of two.
const BATCH_EVERY: Duration = Duration::from_secs(10);
/// Entries per batch.
const BATCH_TOP: usize = 80;

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static MOVIE_SKIPS: AtomicU64 = AtomicU64::new(0);

const MOVIE: &str = "movie decoding disabled by skip-all policy";

/// The reason `shaders` have no bind in the state `draw`.
fn reason(site: &'static str, draw: &State, shaders: &[Arc<Shader>], skipped: bool) -> &'static str {
    if shaders.is_empty() {
        "the pipeline has no shader container"
    } else if crate::settled_movie::skipped_movie(shaders).is_some() {
        MOVIE
    } else if skipped || super::skipped_among(shaders).is_some() {
        "skipped by VICTORY_SKIP_PIPELINES"
    } else if draw.formats.is_none() {
        "no pass formats yet (bound before the first render target)"
    } else {
        // At `set_pipeline`, `draw.bind_topology` still holds the previous bind's topology class.
        super::vulkan::slot_state(draw, shaders, site == "pass_open")
    }
}

/// Records that a bind of `shaders` at `site` became a bind of no pipeline.
pub(crate) fn note(site: &'static str, draw: &State, shaders: &[Arc<Shader>], skipped: bool) {
    let why = reason(site, draw, shaders, skipped);
    note_reason(site, why, shaders);
}

fn note_reason(site: &'static str, why: &'static str, shaders: &[Arc<Shader>]) {
    let is_movie = why == MOVIE;
    // One bind is noted again when its pass opens: only the title's own call counts.
    if is_movie {
        MOVIE_SKIPS.fetch_add(1, Ordering::Relaxed);
        if site == "set_pipeline" {
            crate::work_books::movie_bind();
        }
        if matches!(site, "set_pipeline" | "pass_open") {
            victory_vulkan::command::null_bind::note_movie_skip();
        }
    }
    let key = entry_key(site, why, shaders);
    let total = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let now = Instant::now();
    let mut guard = SEEN.lock();
    let seen = guard.get_or_insert_with(Default::default);
    *seen.by_reason.entry((site, why)).or_default() += 1;
    let entry = seen.distinct.entry(key).or_insert_with(|| Entry {
        count: 0,
        code: code_of(why),
        stages: shaders
            .iter()
            .map(|s| format!("{}:{}", s.stage, s.hash()))
            .collect::<Vec<_>>()
            .join(","),
        last: now,
    });
    entry.count += 1;
    entry.last = now;
    let first = entry.count == 1;
    let distinct = seen.distinct.len();
    if first && distinct <= 200 {
        if is_movie {
            tracing::debug!(site, why, stages = ?shaders, distinct, "intentional movie-skip pipeline bind");
        } else {
            tracing::info!(site, why, stages = ?shaders, distinct, "a title pipeline binds as no pipeline");
        }
    }
    let due = seen.last_batch.is_none_or(|at| now.saturating_duration_since(at) >= BATCH_EVERY);
    if total.is_power_of_two() || due {
        let movie_skips = MOVIE_SKIPS.load(Ordering::Relaxed);
        tracing::info!(total, distinct, movie_skips, by_reason = ?seen.by_reason, "binds of no pipeline so far");
        seen.last_batch = Some(now);
        batch(seen, total);
    }
}

/// The most frequent distinct binds, one `unbound-top|` token per line
/// (`code|ms since its last null bind|count|stage:hash,...`).
fn batch(seen: &Seen, total: u64) {
    let mut top: Vec<&Entry> = seen.distinct.values().collect();
    top.sort_by_key(|e| std::cmp::Reverse(e.count));
    tracing::info!("unbound-top-batch|total={total}|distinct={}", seen.distinct.len());
    for e in top.into_iter().take(BATCH_TOP) {
        tracing::info!("unbound-top|{}|{}|{}|{}", e.code, e.last.elapsed().as_millis(), e.count, e.stages);
    }
}

/// Binds of no pipeline so far (the settled-frame gate).
pub(crate) fn total() -> u64 {
    TOTAL.load(Ordering::Relaxed)
}

/// Intentional movie-skip binds observed so far.
#[cfg(test)]
pub(crate) fn movie_skips() -> u64 {
    MOVIE_SKIPS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_key_distinguishes_fields_and_matches_streaming_over_512_bytes() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "0123456789abcdef");
        let ps1 = super::super::test_shader_with_hash("pixel", "aaaaaaaaaaaaaaaa");
        let ps2 = super::super::test_shader_with_hash("pixel", "bbbbbbbbbbbbbbbb");
        let k_base = entry_key("draw", "why-a", &[Arc::clone(&vs), Arc::clone(&ps1)]);
        assert_eq!(k_base, entry_key("draw", "why-a", &[Arc::clone(&vs), Arc::clone(&ps1)]));
        assert_ne!(k_base, entry_key("dispatch", "why-a", &[Arc::clone(&vs), Arc::clone(&ps1)]));
        assert_ne!(k_base, entry_key("draw", "why-b", &[Arc::clone(&vs), Arc::clone(&ps1)]));
        assert_ne!(k_base, entry_key("draw", "why-a", &[Arc::clone(&vs), Arc::clone(&ps2)]));
        assert_ne!(k_base, entry_key("draw", "why-a", &[Arc::clone(&ps1), Arc::clone(&vs)]));

        // Force > 512 bytes so the streaming Xxh3 fallback executes.
        let many: Vec<Arc<Shader>> = (0..32).map(|_| Arc::clone(&ps1)).collect();
        let streamed = entry_key("draw", "why-a", &many);
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        h.update(b"draw\0why-a\0");
        for s in &many {
            h.update(s.stage.as_bytes());
            h.update(&[0]);
            h.update(s.hash().as_bytes());
            h.update(&[0]);
        }
        assert_eq!(streamed, h.digest128());
    }

    #[test]
    fn reason_uses_topology_class_at_set_pipeline_and_bind_topology_at_pass_open() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "5a76f8003b09e199");
        let ps = super::super::test_shader_with_hash("pixel", "1d117889f45bddf1");
        let shaders = [vs, ps];
        let draw = State {
            formats: Some(Arc::new((Vec::new(), Some(130)))),
            // Current dynamic topology is 17 (strip/list class 17), while stale bind_topology is 4.
            topology: Some(17),
            bind_topology: Some(4),
            ..State::default()
        };
        let key_17 = super::super::vulkan::key_with_vertex(&shaders, &[], Some(130), 17, &draw);
        super::super::vulkan::test_seed_slot(key_17);
        assert_eq!(
            reason("set_pipeline", &draw, &shaders, false),
            "asked for, compile not started"
        );
        assert_eq!(
            reason("pass_open", &draw, &shaders, false),
            "never asked for under this pass's formats"
        );
    }

    #[test]
    fn code_of_separates_movie_skips_from_pending_refused_and_other() {
        assert_eq!(code_of(MOVIE), "movie_skip");
        assert_eq!(code_of("still being made on a worker (async compiling)"), "pending");
        assert_eq!(code_of("asked for, compile not started"), "pending");
        assert_eq!(code_of("made now"), "pending");
        assert_eq!(code_of("refused: translation failed"), "refused");
        assert_eq!(code_of("the pipeline has no shader container"), "other");
        assert_eq!(code_of("skipped by VICTORY_SKIP_PIPELINES"), "other");
    }

    #[test]
    fn note_movie_skip_tallies_separately_and_credits_null_bind() {
        let _serial = crate::test_serial::lock();
        let vs = super::super::test_shader_with_hash("vertex", "5a76f8003b09e199");
        let ps = super::super::test_shader_with_hash("pixel", "1d117889f45bddf1");
        let shaders = [vs, ps];
        let before_skips = movie_skips();
        let before_vk_skips = victory_vulkan::command::null_bind::movie_skip_count();
        let before_gfx = victory_vulkan::command::null_bind::counts()[0];
        note_reason("set_pipeline", MOVIE, &shaders);
        assert_eq!(movie_skips(), before_skips + 1);
        assert_eq!(victory_vulkan::command::null_bind::movie_skip_count(), before_vk_skips);
        assert_eq!(victory_vulkan::command::null_bind::counts()[0], before_gfx);
    }
}
