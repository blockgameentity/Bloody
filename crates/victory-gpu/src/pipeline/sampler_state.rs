//! The console samplers (S#) a run learns of, handed to the Vulkan sampler
//! array of Set 1 (`VICTORY_SAMPLER_STATE=1`, Linux; `victory_vulkan::sampler_state`).
//!
//! Two sources: the sampler heap entries the title makes (`CreateSampler`,
//! words written into the heap slot, see `descriptor::create_sampler`), which
//! a shader reads at run time and names by hash, and the literal S# its
//! shaders build in SGPRs (read from SPIR-V specialization names), which
//! a shader names by a dense constant index. A source seen before the
//! descriptor sets exist waits here.

use std::sync::{Arc, LazyLock, Weak};
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use victory_vulkan::pipeline::Bound;

type Entry = ([u32; 4], bool);

#[derive(Default)]
struct Learned {
    seen: FxHashSet<Entry>,
    pending: Vec<Entry>,
    bound: Weak<Bound>,
}

static LEARNED: LazyLock<Mutex<Learned>> = LazyLock::new(Default::default);

/// Whether the switch is on.
pub(crate) fn enabled() -> bool {
    victory_vulkan::sampler_state::enabled()
}

fn learn_one(words: [u32; 4], literal: bool) {
    if !enabled() {
        return;
    }
    // A concurrent pipeline must not observe a word as seen until the descriptor
    // write is complete. Both can finish before either pipeline is submitted.
    let mut state = LEARNED.lock();
    if !state.seen.insert((words, literal)) {
        return;
    }
    if let Some(bound) = state.bound.upgrade() {
        bound.learn_sampler(words, literal);
    } else {
        state.pending.push((words, literal));
    }
}

/// Learns one S# the title put in its sampler heap (read at run time).
pub(crate) fn learn(words: [u32; 4]) {
    learn_one(words, false);
}

/// One log line for each S# a slot is given, the first [`LOGGED`] of them: the handles name the heap index
/// a program reads (16 bytes a slot, the lowest handle is the heap's start), the rest says what Vulkan
/// cannot give (a border colour of the title's own, type 3).
pub(crate) fn log_made(handle: u64, words: [u32; 4], desc: &victory_shader::sampler_state::Desc) {
    const LOGGED: usize = 512;
    static SEEN: LazyLock<Mutex<FxHashSet<(u64, [u32; 4])>>> = LazyLock::new(Default::default);
    let mut seen = SEEN.lock();
    if seen.len() >= LOGGED || !seen.insert((handle, words)) {
        return;
    }
    drop(seen);
    tracing::info!(
        handle = format_args!("{handle:#x}"),
        words = format_args!("{:08x} {:08x} {:08x} {:08x}", words[0], words[1], words[2], words[3]),
        anisotropy = desc.max_anisotropy,
        border_type = words[3] >> 30,
        border = ?desc.border,
        address = ?desc.address,
        "sampler made"
    );
}

/// Learns the literal S# of a translated shader.
pub(crate) fn learn_module(module: &victory_vulkan::device::ShaderModule) {
    for w in module.literal_samplers() {
        learn_one(*w, true);
    }
}

/// Hands what waited to `bound`.
pub(super) fn flush(bound: &Arc<Bound>) {
    // Called inside BOUND.get_or_init. Publish the destination under the same
    // lock as the drain so a concurrent sampler cannot miss both.
    let mut state = LEARNED.lock();
    state.bound = Arc::downgrade(bound);
    for (w, literal) in state.pending.drain(..) {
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
    let state = LEARNED.lock();
    let Some(bound) = state.bound.upgrade() else {
        return;
    };
    let (made, collisions) = bound.sampler_stats();
    let literals = state.seen.iter().filter(|(_, literal)| *literal).count();
    tracing::info!(
        frame = crate::frame::current(),
        made,
        collisions,
        learned = state.seen.len(),
        literals,
        pending = state.pending.len(),
        "sampler_stats"
    );
}
