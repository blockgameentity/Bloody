//! The console samplers (S#) a run learns of, handed to the Vulkan sampler
//! array of Set 1 (`VICTORY_SAMPLER_STATE=1`, Linux; `victory_vulkan::sampler_state`).
//!
//! Two sources: the sampler heap entries the title makes (`CreateSampler`,
//! words written into the heap slot, see `descriptor::create_sampler`), which
//! a shader reads at run time and names by hash, and the literal S# its
//! shaders build in SGPRs (`Shader::samplers`, found at translation), which
//! a shader names by a dense constant index. A source seen before the
//! descriptor sets exist waits here.

use super::vulkan::BOUND;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use victory_vulkan::pipeline::Bound;

type Entry = ([u32; 4], bool);

static PENDING: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static SEEN: Mutex<Option<FxHashSet<Entry>>> = Mutex::new(None);

/// Whether the switch is on.
pub(crate) fn enabled() -> bool {
    victory_vulkan::sampler_state::enabled()
}

fn learn_one(words: [u32; 4], literal: bool) {
    if !enabled() || !SEEN.lock().get_or_insert_with(Default::default).insert((words, literal)) {
        return;
    }
    match BOUND.get().and_then(|b| b.as_ref()) {
        Some(bound) => {
            flush(bound);
            bound.learn_sampler(words, literal);
        }
        None => PENDING.lock().push((words, literal)),
    }
}

/// Learns one S# the title put in its sampler heap (read at run time).
pub(crate) fn learn(words: [u32; 4]) {
    learn_one(words, false);
}

/// Learns the literal S# of a translated shader.
pub(crate) fn learn_all(words: &[[u32; 4]]) {
    for w in words {
        learn_one(*w, true);
    }
}

/// Hands what waited to `bound`.
pub(super) fn flush(bound: &Bound) {
    for (w, literal) in std::mem::take(&mut *PENDING.lock()) {
        bound.learn_sampler(w, literal);
    }
}

/// One line per 10 s tick (with the compile queue's): how many Vulkan
/// samplers the S# made, and how many hash buckets two S# wanted. Silent
/// with the switch off or before the descriptor sets exist.
pub(crate) fn log_stats() {
    if !enabled() {
        return;
    }
    let Some(bound) = BOUND.get().and_then(|b| b.as_ref()) else {
        return;
    };
    let (made, collisions) = bound.sampler_stats();
    let seen = SEEN.lock().as_ref().map_or(0, FxHashSet::len);
    tracing::info!(
        frame = crate::frame::current(),
        made,
        collisions,
        learned = seen,
        pending = PENDING.lock().len(),
        "sampler_stats"
    );
}
