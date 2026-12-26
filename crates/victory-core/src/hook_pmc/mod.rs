//! `VICTORY_HOOK_PMC=1` (`=<n>`: one span in n, default 64): what the CPU does inside our record hooks.
//!
//! A timer says a hook takes 570 ns a slot live and 40 in the bench, not why. This reads the hardware counters of the
//! title's recording threads at both ends of sampled spans: cache misses, page walks, clock, the SMT sibling, a starved
//! front end and time off the CPU each have a figure of their own (`events`).
//!
//! The spans are cut by the guards of the critical-path recorder (`critpath::record_hook`, `record_part`), whether or not
//! that recorder runs, and by the `table_stamp` stage timer. A sampled part does not hold the table stamps inside it: they are read too
//! and taken off. `title` is what runs between two hooks of a thread, dropped when the title waited or slept in it
//! (known only with `VICTORY_CRIT_PATH=1`); our hooks without a guard are in it.
//!
//! A thread opens its group at its first record hook, so worker threads that only stamp tables are never measured. A
//! sample during which the group did not count all the time (an E core) is dropped and counted in `lost`. Off, a guard
//! pays one relaxed load. Counters: `hook_pmc.<span>.<event>`, sums over the samples, the reading's own cost taken off.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use crate::critpath::event as ev;

pub mod events;
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
mod group;
#[cfg(not(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64")))]
#[path = "group_none.rs"]
mod group;

use events::{Delta, EVENTS, FIELDS, NAMES, REF, Reading, add, between, sub};
use group::{Group, Refused};

pub const SPANS: [&str; 6] = ["table_stamp", "root_argument.stamp", "execute_indirect.flush", "set_pipeline.key", "dispatch.hooks", "title"];
const TABLE_STAMP: usize = 0;
const TITLE: usize = 5;

/// The hook a measured part is in: `(hook family, part family)`, by span.
const PARTS: [(u16, u16); 4] = [
    (ev::FAM_OTHER_ROOT_ARGUMENT, ev::FAM_ROOT_STAMP),
    (ev::FAM_RECORD_INDIRECT, ev::FAM_INDIRECT_FLUSH),
    (ev::FAM_RECORD_PIPELINE, ev::FAM_PIPELINE_KEY),
    (ev::FAM_RECORD_DISPATCH, ev::FAM_DISPATCH_HOOKS),
];

/// Threads measured at once; each holds [`EVENTS`] descriptors.
const MAX_THREADS: u64 = 32;
const UNREAD: u32 = u32::MAX;

static EVERY: AtomicU32 = AtomicU32::new(UNREAD);
static THREADS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static RDPMC: AtomicU64 = AtomicU64::new(0);
static COST_NS: AtomicU64 = AtomicU64::new(0);
/// Events in every thread's group: the first thread finds how many count together (0 = not known yet).
static USED: AtomicU64 = AtomicU64::new(0);

struct Sums {
    samples: AtomicU64,
    lost: AtomicU64,
    /// Title stretches dropped for a wait.
    waited: AtomicU64,
    sum: [AtomicU64; FIELDS],
}

static SUMS: [Sums; SPANS.len()] =
    [const { Sums { samples: AtomicU64::new(0), lost: AtomicU64::new(0), waited: AtomicU64::new(0), sum: [const { AtomicU64::new(0) }; FIELDS] } }; SPANS.len()];

/// One relaxed load once decided.
#[inline]
pub fn on() -> bool {
    match EVERY.load(Relaxed) {
        0 => false,
        UNREAD => init(),
        _ => true,
    }
}

#[cold]
fn init() -> bool {
    let every = events::parse_every(std::env::var("VICTORY_HOOK_PMC").ok().as_deref());
    EVERY.store(every, Relaxed);
    every != 0
}

enum Source {
    Unopened,
    Refused,
    Group(Box<Group>),
    #[cfg(test)]
    Fake(tests::Fake),
}

impl Source {
    fn read(&self) -> Option<Reading> {
        match self {
            Source::Group(g) => g.read(),
            #[cfg(test)]
            Source::Fake(f) => f.read(),
            _ => None,
        }
    }

    fn cost(&self) -> Delta {
        match self {
            Source::Group(g) => g.cost,
            #[cfg(test)]
            Source::Fake(f) => f.cost,
            _ => [0; FIELDS],
        }
    }
}

/// The sampled hook that is open.
struct Open {
    span: usize,
    /// Nesting of the hook it belongs to.
    depth: u32,
    /// The last cut; `None`: the group was not counting there.
    mark: Option<Reading>,
    /// Table stamps since the last cut, their readings included.
    inner: Delta,
    /// The measured part so far.
    sum: Delta,
    cut: bool,
    lost: bool,
}

struct Local {
    source: Source,
    /// Hooks open on this thread.
    depth: u32,
    /// Spans left until the next sample.
    left: [u32; SPANS.len()],
    seed: u32,
    hook: Option<Open>,
    /// `(reading at its begin, whether to keep it)`.
    table: Option<(Option<Reading>, bool)>,
    title: Option<Option<Reading>>,
}

thread_local! {
    static LOCAL: RefCell<Local> = const { RefCell::new(Local {
        source: Source::Unopened, depth: 0, left: [1; SPANS.len()], seed: 0, hook: None, table: None, title: None,
    }) };
}

fn with(f: impl FnOnce(&mut Local)) {
    let _ = LOCAL.try_with(|l| {
        if let Ok(mut l) = l.try_borrow_mut() {
            f(&mut l);
        }
    });
}

fn keep(span: usize, d: Option<Delta>) {
    let s = &SUMS[span];
    let Some(d) = d else {
        s.lost.fetch_add(1, Relaxed);
        return;
    };
    s.samples.fetch_add(1, Relaxed);
    for (to, v) in s.sum.iter().zip(d) {
        to.fetch_add(v as u64, Relaxed);
    }
}

impl Local {
    /// Whether this span is a sample. The distance is random around N, or a pattern of the title's could lock to it.
    fn due(&mut self, span: usize) -> bool {
        self.left[span] = self.left[span].saturating_sub(1);
        if self.left[span] != 0 {
            return false;
        }
        let every = EVERY.load(Relaxed).max(1);
        if self.seed == 0 {
            self.seed = (&raw const *self as usize >> 4) as u32 | 1;
        }
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.left[span] = 1 + self.seed % (2 * every - 1);
        true
    }

    fn measured(&self) -> bool {
        !matches!(self.source, Source::Unopened | Source::Refused)
    }

    /// `from` until `to`, less the cost of one reading.
    fn delta(&self, from: Option<Reading>, to: Option<Reading>) -> Option<Delta> {
        let mut d = between(&from?, &to?)?;
        sub(&mut d, &self.source.cost());
        Some(d)
    }

    fn end_title(&mut self) {
        if let Some(from) = self.title.take() {
            let to = self.source.read();
            keep(TITLE, self.delta(from, to));
        }
    }

    #[cold]
    fn open_group(&mut self) {
        if THREADS.fetch_add(1, Relaxed) >= MAX_THREADS {
            THREADS.fetch_sub(1, Relaxed);
            self.source = Source::Refused;
            return;
        }
        let most = match USED.load(Relaxed) as usize {
            0 => EVENTS,
            n => n,
        };
        let refused = match Group::open(most, true) {
            // Fewer events than the other threads' would mix sums of different samples.
            Ok(g) if USED.compare_exchange(0, g.events() as u64, Relaxed, Relaxed).is_ok() || USED.load(Relaxed) == g.events() as u64 => {
                RDPMC.store(u64::from(g.uses_rdpmc()), Relaxed);
                COST_NS.store(g.cost[events::WALL].max(0) as u64, Relaxed);
                tracing::info!(events = g.events(), rdpmc = g.uses_rdpmc(), cost_ns = g.cost[events::WALL], "hook pmc: this thread's counters are open");
                self.source = Source::Group(Box::new(g));
                return;
            }
            Ok(g) => format!("only {} events count here", g.events()),
            Err(Refused::Later) => {
                THREADS.fetch_sub(1, Relaxed);
                self.left[TITLE] = 256;
                return;
            }
            Err(Refused::Never(why)) => why,
        };
        THREADS.fetch_sub(1, Relaxed);
        REFUSED.fetch_add(1, Relaxed);
        self.source = Source::Refused;
        tracing::warn!(why = %refused, "hook pmc: no counters on this thread");
    }

    fn begin_hook(&mut self, family: u16) {
        self.end_title();
        self.depth += 1;
        if matches!(self.source, Source::Unopened) {
            // An attempt on an E core is repeated after some hooks.
            self.left[TITLE] = self.left[TITLE].saturating_sub(1);
            if self.left[TITLE] == 0 {
                self.left[TITLE] = 1;
                self.open_group();
            }
            return;
        }
        if self.hook.is_none()
            && self.measured()
            && let Some(i) = PARTS.iter().position(|p| p.0 == family)
            && self.due(i + 1)
        {
            let mut open = Open { span: i + 1, depth: self.depth, mark: None, inner: [0; FIELDS], sum: [0; FIELDS], cut: false, lost: false };
            open.mark = self.source.read();
            self.hook = Some(open);
        }
    }

    fn end_hook(&mut self) {
        if let Some(open) = self.hook.take_if(|o| o.depth == self.depth)
            && open.cut
        {
            keep(open.span, (!open.lost).then_some(open.sum));
        }
        self.depth = self.depth.saturating_sub(1);
        if self.depth == 0 && self.measured() && self.due(TITLE) {
            self.title = Some(self.source.read());
        }
    }

    fn cut(&mut self, part: u16) {
        // Read first: what follows is ours.
        let now = self.source.read();
        let Some(mut open) = self.hook.take() else { return };
        if PARTS[open.span - 1].1 == part {
            open.cut = true;
            match self.delta(open.mark, now) {
                Some(d) => {
                    add(&mut open.sum, &d);
                    sub(&mut open.sum, &open.inner);
                }
                None => open.lost = true,
            }
        }
        self.hook = Some(open);
    }

    fn cut_done(&mut self) {
        if let Some(open) = &mut self.hook {
            open.inner = [0; FIELDS];
            open.mark = self.source.read();
        }
    }

    fn begin_table(&mut self) -> bool {
        self.end_title();
        if !self.measured() || self.table.is_some() {
            return false;
        }
        let due = self.due(TABLE_STAMP);
        if !due && self.hook.is_none() {
            return false;
        }
        self.table = Some((self.source.read(), due));
        true
    }

    fn end_table(&mut self) {
        let to = self.source.read();
        let Some((from, due)) = self.table.take() else { return };
        let d = self.delta(from, to);
        if due {
            keep(TABLE_STAMP, d);
        }
        if let Some(open) = &mut self.hook {
            match d {
                Some(d) => {
                    add(&mut open.inner, &d);
                    // Both readings fell into the part.
                    let cost = self.source.cost();
                    add(&mut open.inner, &cost);
                    add(&mut open.inner, &cost);
                }
                None => open.lost = true,
            }
        }
    }
}

/// A record hook begins; the answer goes to [`hook_end`].
#[inline]
pub fn hook_begin(family: u16) -> bool {
    on() && {
        with(|l| l.begin_hook(family));
        true
    }
}

pub fn hook_end() {
    with(Local::end_hook);
}

/// A part of the open hook ends. True when the hook is a sample: call [`part_done`] once the caller's own books are done.
#[inline]
pub fn part_end(part: u16) -> bool {
    on() && part_end_on(part)
}

fn part_end_on(part: u16) -> bool {
    let mut sampled = false;
    with(|l| {
        if l.hook.is_some() {
            l.cut(part);
            sampled = true;
        }
    });
    sampled
}

pub fn part_done() {
    with(Local::cut_done);
}

/// A table stamp begins; true: it is read, call [`table_end`].
#[inline]
pub fn table_begin() -> bool {
    on() && {
        let mut read = false;
        with(|l| read = l.begin_table());
        read
    }
}

pub fn table_end() {
    with(Local::end_table);
}

/// The title is about to wait: what ran since the last hook is not a stretch between two hooks.
#[inline]
pub fn title_waits() {
    if on() {
        with(|l| {
            if l.title.take().is_some() {
                SUMS[TITLE].waited.fetch_add(1, Relaxed);
            }
        });
    }
}

/// The counters, empty while the switch is off.
pub fn counts() -> Vec<(String, u64)> {
    if !on() {
        return Vec::new();
    }
    let events = USED.load(Relaxed) as usize;
    let mut out: Vec<(String, u64)> = [
        ("every", u64::from(EVERY.load(Relaxed))),
        ("threads", THREADS.load(Relaxed)),
        ("refused_threads", REFUSED.load(Relaxed)),
        ("events", events as u64),
        ("rdpmc", RDPMC.load(Relaxed)),
        ("read_cost_ns", COST_NS.load(Relaxed)),
    ]
    .map(|(n, v)| (format!("hook_pmc.{n}"), v))
    .into();
    for (span, s) in SPANS.iter().zip(&SUMS) {
        let mut put = |n: &str, v: u64| out.push((format!("hook_pmc.{span}.{n}"), v));
        put("samples", s.samples.load(Relaxed));
        put("lost", s.lost.load(Relaxed));
        if *span == SPANS[TITLE] {
            put("waited", s.waited.load(Relaxed));
        }
        if events == 0 {
            continue;
        }
        let sum = |i: usize| (s.sum[i].load(Relaxed) as i64).max(0) as u64;
        for (i, name) in NAMES.iter().enumerate().take(2 + events) {
            put(name, sum(i));
        }
        put("user_ns", (sum(REF) as f64 * 1e9 / group::tsc_hz().max(1) as f64) as u64);
    }
    out
}

#[cfg(test)]
mod tests;
