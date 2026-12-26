//! `VICTORY_REUSE_CENSUS=1` (off by default): how often a dispatch's root walk and a compute bind repeat the one
//! before them on the same list. Counters only: nothing is reused, every hook does its work as before.
//!
//! - `walk.same_roots`: the root addresses of a dispatch are those of the list's dispatch before it;
//! - `walk.same_all`: and so is everything else the walk (`taint::walk`) reads: the record words of its tables, how
//!   far each is readable, the free counts of the entries its records name, and, where a root is no table, the root's
//!   kind and the mirror and import tables' generations. Only such a walk could be answered from the last one;
//! - `bind.compute.same`: a compute bind of the pipeline (and answer: ready, pending, skipped) the list has bound,
//!   with no reset, graphics bind or null bind between.
//!
//! **Sampled.** Each thread takes one event in ~1024 (a random step, so no pattern of the frame is met in phase),
//! remembers it, and compares it with the next event of the same list. An event with no next one within
//! [`PATIENCE`] events of the thread is `*.abandoned` (the last of its list, or the list went to another thread).
//! Every event but a list's last has a next one and every one but its first has one before it, so the rate over all
//! events is `same / (pairs + abandoned)`; `same / pairs` is the rate among events that have one before them.

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use rustc_hash::FxHasher;

use crate::pipeline::hook_switch::Switch;

static CENSUS: Switch = Switch::opt_in("VICTORY_REUSE_CENSUS");

/// Mean events between two samples of a thread. A walk's key is ~3 us (`bench_census`, four tables): at 128 that was
/// 41-60 ns a walk, ~0.1 ms a frame over all threads.
const EVERY: u64 = 1024;
/// Events of other lists a sample waits through for its list's next one.
const PATIENCE: u32 = 64;

/// One event in ~[`EVERY`] of a thread, and the next event of the same list.
struct Pairs<K> {
    /// Events to let pass before the next sample.
    skip: u32,
    patience: u32,
    held: Option<(usize, K)>,
    rng: u64,
}

/// What an event of a list was to the sampler.
#[derive(Debug, PartialEq, Eq)]
enum Met<K> {
    Nothing,
    /// The sampled event of this list and this one.
    Pair(K, K),
    Abandoned,
}

impl<K> Pairs<K> {
    const fn new() -> Self {
        Self { skip: 0, patience: 0, held: None, rng: 0x9e37_79b9_7f4a_7c15 }
    }

    fn rest(&mut self) {
        self.held = None;
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.skip = (self.rng % (2 * EVERY)) as u32;
    }

    /// An event of `list`; `key` is worked out only for a sampled one and the one it is compared with.
    #[inline]
    fn event(&mut self, list: usize, key: impl FnOnce() -> K) -> Met<K> {
        match &self.held {
            None if self.skip > 0 => {
                self.skip -= 1;
                Met::Nothing
            }
            None => {
                self.held = Some((list, key()));
                self.patience = PATIENCE;
                Met::Nothing
            }
            Some((of, _)) if *of == list => {
                let now = key();
                let before = self.held.take().map(|(_, k)| k);
                self.rest();
                before.map_or(Met::Nothing, |b| Met::Pair(b, now))
            }
            Some(_) if self.patience > 0 => {
                self.patience -= 1;
                Met::Nothing
            }
            Some(_) => {
                self.rest();
                Met::Abandoned
            }
        }
    }

    /// Something of `list` that no later event may be compared across; whether a sample was waiting.
    #[inline]
    fn cut(&mut self, list: usize) -> bool {
        let held = self.held.as_ref().is_some_and(|(of, _)| *of == list);
        if held {
            self.rest();
        }
        held
    }
}

static WALK_PAIRS: AtomicU64 = AtomicU64::new(0);
static WALK_SAME_ROOTS: AtomicU64 = AtomicU64::new(0);
static WALK_SAME_ALL: AtomicU64 = AtomicU64::new(0);
static WALK_ABANDONED: AtomicU64 = AtomicU64::new(0);
static BIND_PAIRS: AtomicU64 = AtomicU64::new(0);
static BIND_SAME: AtomicU64 = AtomicU64::new(0);
static BIND_ABANDONED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in [
        ("walk.pairs", &WALK_PAIRS),
        ("walk.same_roots", &WALK_SAME_ROOTS),
        ("walk.same_all", &WALK_SAME_ALL),
        ("walk.abandoned", &WALK_ABANDONED),
        ("bind.compute.pairs", &BIND_PAIRS),
        ("bind.compute.same", &BIND_SAME),
        ("bind.compute.abandoned", &BIND_ABANDONED),
    ] {
        out.push((name.to_owned(), n.load(Relaxed)));
    }
}

fn add(n: &AtomicU64, by: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    n.fetch_add(by, Relaxed);
}

/// A walk's roots, and everything it reads (both as hashes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkKey {
    roots: u64,
    all: u64,
}

/// Reads what `walk_params_into` reads for the compute roots `params`, by its rules.
fn walk_key(params: &[(u32, u64)]) -> WalkKey {
    use crate::taint::VIEW_TAG;
    let mut h = FxHasher::default();
    params.hash(&mut h);
    let roots = h.finish();
    for &(slot, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        // How far it is readable, as far as the walk looks: memory that grows past slot 256 changes no walk.
        let slots = crate::maps::readable_end(addr).map(|end| (end.saturating_sub(addr) / 32).min(256));
        slots.hash(&mut h);
        let Some(slots) = slots else { continue };
        // SAFETY (of every call): `i < slots`, so the slot is readable (`readable_end`).
        let words = |i: u64| unsafe { ((addr + i * 32) as *const [u32; 3]).read_unaligned() };
        let mut views = 0u32;
        let mut head = false;
        let mut record = |i: u64, w: [u32; 3]| {
            (i, w).hash(&mut h);
            if let Some(entry) = crate::descriptor::batch_memo::kind0_entry(&w) {
                crate::descriptor::entry_frees(entry).hash(&mut h);
            }
        };
        for i in 0..slots.min(16) {
            let w = words(i);
            if w[0] == VIEW_TAG {
                views += 1;
                head |= i < 4;
                record(i, w);
            }
        }
        if head && slots > 16 {
            let slots = crate::list::count_at(addr).map_or(slots, |n| slots.min(n));
            for i in 16..slots {
                let w = words(i);
                if w[0] == VIEW_TAG {
                    record(i, w);
                } else if w != [0; 3] {
                    break;
                }
            }
        }
        if views == 0 {
            // A raw root range: `device_span` and the root's kind answer, not the words.
            crate::list::root_kinds::is_uav(true, slot).hash(&mut h);
            crate::resource::tables_generation().hash(&mut h);
        }
    }
    WalkKey { roots, all: h.finish() }
}

thread_local! {
    static WALKS: RefCell<Pairs<WalkKey>> = const { RefCell::new(Pairs::new()) };
    static BINDS: RefCell<Pairs<BindKey>> = const { RefCell::new(Pairs::new()) };
}

/// The compute tables of `list` are about to be walked for a dispatch, from the root addresses `params`.
#[inline]
pub(crate) fn walk(list: usize, params: &[(u32, u64)]) {
    if CENSUS.on() {
        match WALKS.with_borrow_mut(|p| p.event(list, || walk_key(params))) {
            Met::Nothing => {}
            Met::Abandoned => add(&WALK_ABANDONED, 1),
            Met::Pair(before, now) => {
                add(&WALK_PAIRS, 1);
                add(&WALK_SAME_ROOTS, u64::from(before.roots == now.roots));
                add(&WALK_SAME_ALL, u64::from(before == now));
            }
        }
    }
}

/// The pipeline's facts (by address), the bind's answer, and the list's resets so far.
type BindKey = (usize, crate::taint::Bound, u32);

/// Resets by list: a list may be reset on another thread than the one that holds a sample of it.
static RESETS: [AtomicU32; 1024] = [const { AtomicU32::new(0) }; 1024];

fn resets(list: usize) -> &'static AtomicU32 {
    &RESETS[((list as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize]
}

/// `list` binds the compute pipeline of the facts at `facts`, with the answer `bound`.
#[inline]
pub(crate) fn compute_bind(list: usize, facts: usize, bound: crate::taint::Bound) {
    if CENSUS.on() {
        match BINDS.with_borrow_mut(|p| p.event(list, || (facts, bound, resets(list).load(Relaxed)))) {
            Met::Nothing => {}
            Met::Abandoned => add(&BIND_ABANDONED, 1),
            Met::Pair(before, now) => {
                add(&BIND_PAIRS, 1);
                add(&BIND_SAME, u64::from(before == now));
            }
        }
    }
}

/// `list` binds something else than a compute pipeline: the next compute bind of it is no repeat.
#[inline]
pub(crate) fn other_bind(list: usize) {
    if CENSUS.on() && BINDS.with_borrow_mut(|p| p.cut(list)) {
        add(&BIND_PAIRS, 1);
    }
}

/// `list` was reset.
#[inline]
pub(crate) fn reset(list: usize) {
    if CENSUS.on() {
        resets(list).fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
#[path = "reuse_census_tests.rs"]
pub(crate) mod tests;
