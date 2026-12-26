//! What the commands of each list may write into the title's descriptor heap, carried to the submission that runs them and kept
//! until that has completed.
//!
//! A *view* that allows writes says little: the title keeps one over its whole 174 MiB pool, in which its root tables, constants
//! and indirect arguments lie side by side (w353: that one view, marked when it was stamped, kept all 20 million tables in
//! place). So a view counts when a program that names its slot as unordered is recorded with it, and as what the program's
//! code does through it ([`How`]).
//!
//! Every program counts by its console resource list. One that indexes the resource heap for an unordered view, or has no
//! list, may write anywhere in the heap (`open`).
//!
//! # When a recorded write no longer matters
//!
//! - its submission has completed: the bytes are in the title's memory, and a copy made now has them;
//! - for a table: its fill, which writes all its slots, came in a later frame than the `ExecuteCommandLists` of the writer.
//!   D3D12 forbids the CPU to write what a running list may write, so the two do not overlap.
//!
//! # Single dwords
//!
//! `CS_*_BatchCull` writes indirect arguments and index lists through the pool's view, at offsets it reads from memory, so
//! no range of them is known. It does so with atomics and stores of one dword. A table slot is one of our records (tag, view
//! number, stamp), which such a store can break but not make: a title that did this to a table would draw garbage without the
//! copy too. `VICTORY_TABLE_MIRROR_DWORDS=1` (off) copies *tables* under such a writer, never constants. It is an argument about
//! what the title means, not a proof: a loop of single stores could copy a whole record over a table. The audit looks at the
//! tables copied on it (64 at a time).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::program::{How, Program};
use crate::record::QueueLane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Write {
    start: u64,
    end: u64,
    how: How,
}

/// The heap writes of a list or a submission.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Set(SmallVec<[Write; 4]>);

/// More ranges than this become one that covers them.
const MOST: usize = 256;

impl Set {
    fn add(&mut self, start: u64, len: u64, how: How) {
        let new = Write { start, end: start.saturating_add(len), how };
        if len == 0 || how == How::Never || self.0.iter().any(|w| w.start <= new.start && w.end >= new.end && w.how >= how) {
            return;
        }
        self.0.retain(|w| !(new.start <= w.start && new.end >= w.end && how >= w.how));
        self.0.push(new);
        if self.0.len() > MOST {
            let all = self.0.iter().copied().reduce(|a, b| Write { start: a.start.min(b.start), end: a.end.max(b.end), how: a.how.max(b.how) });
            self.0 = all.into_iter().collect();
        }
    }

    pub(crate) fn join(&mut self, other: &Set) {
        for w in &other.0 {
            self.add(w.start, w.end - w.start, w.how);
        }
    }
}

type Shaders = std::sync::Arc<[std::sync::Arc<crate::pipeline::Shader>]>;

#[derive(Default)]
struct List {
    /// The programs in force: graphics, compute. `None`: not told since the reset.
    bound: [Option<Shaders>; 2],
    set: Set,
}

const SHARDS: usize = 64;
static LISTS: [Mutex<Option<FxHashMap<usize, List>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

fn with_list<R>(list: usize, f: impl FnOnce(&mut List) -> R) -> R {
    let shard = (list >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
    f(LISTS[shard].lock().get_or_insert_default().entry(list).or_default())
}

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("table_mirror.issue.writes.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
            out.push(("table_mirror.issue.writes.pages".to_owned(), super::pages()));
        }
    };
}

// Uses of a view that reaches the heap, by what the program's code does with it: any, dwords, never (left out). exact: copies and
// values. root: a root address. open: programs that may write through any view. unbound: no program told. waited: running
// submissions with heap writes, summed over the calls.
tallies!(any, dwords, never, exact, root, open, unbound, waited);

fn count(c: &AtomicU64) {
    c.fetch_add(1, Relaxed);
}

/// `list` binds `pipeline`.
pub(crate) fn bound(list: usize, pipeline: crate::object::This) {
    if !super::on() {
        return;
    }
    let shaders = crate::pipeline::shaders_of(pipeline);
    let compute = crate::pipeline::compute::is_compute(&shaders);
    with_list(list, |l| l.bound[usize::from(compute)] = Some(shaders));
}

/// `list` is about to record a draw or a dispatch with the roots and the pipeline in force.
#[inline]
pub(crate) fn work(list: usize, compute: bool) {
    if super::on() {
        work_with(list, compute, crate::list::heap_roots::heap_bounds());
    }
}

fn work_with(list: usize, compute: bool, (lo, hi): (u64, u64)) {
    if lo >= hi {
        return;
    }
    let Some(shaders) = with_list(list, |l| l.bound[usize::from(compute)].clone()) else {
        count(&tally::unbound);
        return with_list(list, |l| l.set.add(lo, hi - lo, How::Any));
    };
    let mut roots = SmallVec::<[(u32, u64); 16]>::new();
    for s in shaders.iter() {
        let p = s.unordered.get_or_init(|| Program::of(s.container()));
        if p.writes_nothing() {
            continue;
        }
        if roots.is_empty() {
            crate::list::roots::parameters_into(list as crate::object::This, compute, &mut roots);
        }
        let mut out = SmallVec::<[(u64, u64, How); 4]>::new();
        gather(p, &roots, (lo, hi), crate::list::heap_roots::uav_ranges, |i| p.how(i, s.container()), |w, slot| {
            say(s.hash(), slot, w);
            out.push(w);
        });
        // A program left out by policy (ray tracing off) is never recorded for the GPU.
        if !out.is_empty() && !(compute && crate::taint::policy_skipped(list)) {
            with_list(list, |l| out.iter().for_each(|w| l.set.add(w.0, w.1, w.2)));
        }
    }
}

/// The writes of `p` that reach the heap `lo..hi`, as `(start, bytes, how)` and the table slot (`None`: no table).
fn gather(
    p: &Program,
    roots: &[(u32, u64)],
    (lo, hi): (u64, u64),
    ranges: impl Fn(u64) -> SmallVec<[(u64, u64); 2]>,
    how: impl Fn(usize) -> How,
    mut out: impl FnMut((u64, u64, How), Option<(u32, u32)>),
) {
    if p.open {
        count(&tally::open);
        out((lo, hi - lo, How::Any), None);
    }
    let root = |slot| roots.iter().find(|r| r.0 == slot).map(|r| r.1).filter(|&a| a >= 0x10000);
    for at in p.roots.iter().filter_map(|&r| root(r)).filter(|&at| at < hi) {
        // No descriptor bounds it: to the heap's end.
        count(&tally::root);
        out((at, hi - at, How::Any), None);
    }
    for (i, &(slot, n)) in p.tables.iter().enumerate() {
        let Some(at) = root(slot).map(|t| t + u64::from(n) * 32) else { continue };
        if crate::resource::readable_end(at).is_none_or(|end| end < at + 32) {
            continue;
        }
        for (start, len) in ranges(at) {
            if start >= hi || start.saturating_add(len) <= lo {
                continue;
            }
            let how = how(i);
            count(match how {
                How::Never => &tally::never,
                How::Dwords => &tally::dwords,
                How::Any => &tally::any,
            });
            out((start, len, how), Some((slot, n)));
        }
    }
}

/// The first 64 kinds of heap write, for the log: who, through which slot, where.
fn say(hash: &str, slot: Option<(u32, u32)>, (start, len, how): (u64, u64, How)) {
    static SAID: Mutex<Vec<(String, Option<(u32, u32)>, How)>> = Mutex::new(Vec::new());
    let mut said = SAID.lock();
    if said.len() < 64 && !said.iter().any(|s| s.0 == hash && s.1 == slot && s.2 == how) {
        said.push((hash.to_owned(), slot, how));
        let name = victory_shaders::names::label(hash);
        tracing::info!(program = %name, ?slot, start = format_args!("{start:#x}"), len, ?how, "heap write: a program is recorded with a view of the descriptor heap's memory it names as unordered");
    }
}

/// A command of `list` writes exactly this range.
pub(crate) fn wrote(list: usize, start: u64, len: u64) {
    if super::on() && start >= 0x10000 && crate::list::heap_roots::overlaps_heap(start, len) {
        count(&tally::exact);
        with_list(list, |l| l.set.add(start, len, How::Any));
    }
}

/// The list was reset, or made at an address another had.
pub(crate) fn forget(list: usize) {
    if super::on() {
        with_list(list, |l| *l = List::default());
    }
}

/// What a submission of `lists` may write, at its call.
pub(crate) fn of_lists(lists: impl Iterator<Item = usize>) -> Set {
    let mut out = Set::default();
    if super::on() {
        for list in lists {
            with_list(list, |l| out.join(&l.set));
        }
        out.0.shrink_to_fit();
    }
    out
}

/// A submission with heap writes that may still run.
struct Running {
    lane: QueueLane,
    value: u64,
    /// The frame it was issued in, or a later one.
    frame: u64,
    set: Set,
}

static RUNNING: Mutex<Vec<Running>> = Mutex::new(Vec::new());

/// The submission that may write `set` was made as `value` of `lane` (`None`: refused).
pub(crate) fn issued(lane: QueueLane, value: Option<u64>, set: Set) {
    if let Some(value) = value
        && !set.0.is_empty()
    {
        RUNNING.lock().push(Running { lane, value, frame: crate::frame::current(), set });
    }
}

/// Whether tables are copied under a writer of single dwords.
fn dwords_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TABLE_MIRROR_DWORDS").is_ok_and(|v| v.trim() == "1"))
}

/// What a GPU command may do to a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Hit {
    No,
    /// A table a program of single dwords can reach, copied by the switch.
    Dwords,
    Any,
}

/// Every heap write that may run between now and the reads of the submission about to be made.
#[derive(Default)]
pub(crate) struct Window {
    /// The frame of a running writer's issue; `None`: the submission's own.
    writes: SmallVec<[(Write, Option<u64>); 8]>,
    dwords: bool,
}

impl Window {
    /// For a submission that itself may write `own`.
    pub(crate) fn now(own: &Set) -> Self {
        let shared = crate::record::shared_if_open();
        let mut running = RUNNING.lock();
        let done = [QueueLane::Graphics, QueueLane::Compute].map(|l| shared.and_then(|s| s.completed_for(l)));
        tally::waited.fetch_add(running.len() as u64, Relaxed);
        Self::of(own, &mut running, |l| done[l.index()], dwords_on())
    }

    fn of(own: &Set, running: &mut Vec<Running>, done: impl Fn(QueueLane) -> Option<u64>, dwords: bool) -> Self {
        running.retain(|r| done(r.lane).is_none_or(|d| d < r.value));
        let mut writes: SmallVec<[(Write, Option<u64>); 8]> = own.0.iter().map(|w| (*w, None)).collect();
        for r in running.iter() {
            for w in &r.set.0 {
                // The same view by many submissions: the newest stands for all.
                match writes.iter_mut().find(|x| x.0 == *w) {
                    Some((_, Some(frame))) => *frame = r.frame.max(*frame),
                    Some((_, None)) => {}
                    None => writes.push((*w, Some(r.frame))),
                }
            }
        }
        Self { writes, dwords }
    }

    /// What may still be done to `start..start + len`. `filled`: the frame in which the title's fill wrote all of it, for a table.
    pub(crate) fn hit(&self, start: u64, len: u64, filled: Option<u64>) -> Hit {
        if super::may_write(start, len) { Hit::Any } else { self.recorded(start, len, filled) }
    }

    /// The same without the writes no list is known for.
    pub(crate) fn recorded(&self, start: u64, len: u64, filled: Option<u64>) -> Hit {
        let end = start.saturating_add(len);
        self.writes
            .iter()
            .filter(|(w, _)| w.start < end && start < w.end)
            .filter(|(_, issued)| !matches!((issued, filled), (Some(i), Some(f)) if f > *i))
            .map(|(w, _)| if w.how == How::Dwords && self.dwords && filled.is_some() { Hit::Dwords } else { Hit::Any })
            .max()
            .unwrap_or(Hit::No)
    }
}

/// The window of a submission that writes `own` (start, bytes, how) itself.
#[cfg(test)]
pub(crate) fn window(own: &[(u64, u64, How)], dwords: bool) -> Window {
    let mut set = Set::default();
    own.iter().for_each(|w| set.add(w.0, w.1, w.2));
    Window::of(&set, &mut Vec::new(), |_| None, dwords)
}

#[cfg(test)]
#[path = "uses_tests.rs"]
mod tests;
