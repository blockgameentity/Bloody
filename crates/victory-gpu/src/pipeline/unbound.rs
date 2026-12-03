//! Why a title pipeline's bind became a bind of no pipeline.
//!
//! `Command::unbind` is what a bind this target could not make turns into, and
//! the recorder says so once per bind ("a null host pipeline was bound"). That
//! line names neither the pipeline nor the reason; this does, once per distinct
//! pipeline and reason, with a running total per reason.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use super::Shader;
use super::draw_state::State;

/// Totals per distinct `(site, reason, shaders)`, and per `(site, reason)`.
#[derive(Default)]
struct Seen {
    distinct: HashMap<String, u64>,
    by_reason: HashMap<(&'static str, &'static str), u64>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);
static TOTAL: AtomicU64 = AtomicU64::new(0);

/// The reason `shaders` have no bind in the state `draw`.
fn reason(draw: &State, shaders: &[Arc<Shader>], skipped: bool) -> &'static str {
    if shaders.is_empty() {
        "the pipeline has no shader container"
    } else if skipped || super::skipped_among(shaders).is_some() {
        "skipped by VICTORY_SKIP_PIPELINES"
    } else if draw.formats.is_none() {
        "no pass formats yet (bound before the first render target)"
    } else {
        "the host pipeline was refused or the recorder is not up"
    }
}

/// Records that a bind of `shaders` at `site` became a bind of no pipeline.
pub(crate) fn note(site: &'static str, draw: &State, shaders: &[Arc<Shader>], skipped: bool) {
    let why = reason(draw, shaders, skipped);
    let total = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let mut guard = SEEN.lock();
    let seen = guard.get_or_insert_with(Default::default);
    *seen.by_reason.entry((site, why)).or_default() += 1;
    let count = seen.distinct.entry(format!("{site} {why} {shaders:?}")).or_default();
    *count += 1;
    let first = *count == 1;
    let distinct = seen.distinct.len();
    if first && distinct <= 200 {
        tracing::info!(site, why, stages = ?shaders, distinct, "a title pipeline binds as no pipeline");
    }
    if total.is_power_of_two() {
        tracing::info!(total, distinct, by_reason = ?seen.by_reason, "binds of no pipeline so far");
    }
}
