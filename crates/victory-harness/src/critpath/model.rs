//! A trace turned into what the walk asks of it: per thread, the waits in end order and the running time
//! cut into pieces that each say what the thread was doing.

use std::collections::HashMap;

use victory_core::critpath::event::{Kind, NO_THREAD, span_flags, value_flags, wait_flags};
use victory_core::critpath::file::Trace;

use super::spins::{SpinInfo, SpinStats, ValueWrite};

#[derive(Clone, Debug, PartialEq)]
pub enum WaitKind {
    /// Woken (or not seen woken) by a signal.
    Object,
    TimedOut,
    Sleep,
    /// Parked in the fault handler until a service thread answered (`wait_flags::FAULT`); the family names the answer.
    Fault(u16),
    /// The title polled a counter with `Sleep(0)` until it reached a target (`spins`).
    Spin,
}

#[derive(Clone, Debug)]
pub struct Wait {
    pub begin: u64,
    pub end: u64,
    pub site: u64,
    pub kind: WaitKind,
    pub signal_ns: u64,
    /// The waker's thread, as an index into [`Model::threads`].
    pub waker: Option<usize>,
    pub fence: bool,
    /// For a [`WaitKind::Spin`]: what it polled and who ended it.
    pub spin: Option<SpinInfo>,
}

/// A stretch of one thread's running time: inside one exact span (`exact`), or title code with some
/// apportioned hook time mixed in (`mix`: family and the share of the stretch it takes).
#[derive(Clone, Debug)]
pub struct Piece {
    pub t0: u64,
    pub t1: u64,
    pub exact: Option<u16>,
    /// The title call site (packed) of an exact HLE call, else 0.
    pub exact_x: u32,
    pub mix: Vec<Mix>,
    /// For an exact span that read the scheduler accounting: the share of its own running time (its own interval, less
    /// the spans nested in it and the waits inside it) the thread spent running on a core and runnable behind other
    /// threads; the rest of it was blocked. `None`: the span carries no accounting.
    pub sched: Option<(f64, f64)>,
}

/// One apportioned family inside a stretch: the share of the stretch its hook time takes, and (for an HLE import) the
/// call site and how many calls fall in a ns of the stretch.
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    pub family: u16,
    pub x: u32,
    pub share: f64,
    pub calls_per_ns: f64,
}

#[derive(Default)]
pub struct Th {
    pub name: String,
    pub role: String,
    pub waits: Vec<Wait>,
    pub pieces: Vec<Piece>,
    pub submits: usize,
    pub records: usize,
    /// The thread's cumulative scheduler readings `(time, CPU ns, runnable ns)`, sorted by time: the begin and end of
    /// every recorded wait and of every exact span that read the accounting.
    pub cp: Vec<(u64, u64, u64)>,
    /// What the kernel said the thread was blocked in (`Kind::Block`, the recorder's wchan sampler): `(begin, end, family)`, sorted.
    pub blocks: Vec<(u64, u64, u16)>,
}

pub struct Model {
    pub threads: Vec<Th>,
    pub families: HashMap<u16, String>,
    /// `(time, frame, thread)` of the title's presents, once per frame number.
    pub presents: Vec<(u64, u64, usize)>,
    pub lost: u64,
    pub events: usize,
    /// Names of the loaded images the trace registered (index = the call sites' image index; 0 is the title's).
    pub images: Vec<String>,
    pub spin_stats: SpinStats,
    /// Unix us at trace time 0 (to print a trace time as a log timestamp).
    pub origin_unix_us: u64,
}

struct SpanRec {
    begin: u64,
    end: u64,
    family: u16,
    apportion: Option<f64>,
    /// Calls an apportioned span sums, and the title call site of an HLE one.
    calls: u64,
    x: u32,
    /// `(cpu ns, runnable ns)` the span read from the scheduler, inclusive of the exact spans nested in it.
    sched: Option<(u64, u64)>,
}

impl Model {
    pub fn build(trace: &Trace) -> Model {
        let by_tid: HashMap<u16, usize> = trace.threads.iter().enumerate().map(|(i, t)| (t.tid, i)).collect();
        let families: HashMap<u16, String> = trace.families.iter().cloned().collect();
        let mut model = Model { threads: Vec::new(), families, presents: Vec::new(), lost: trace.lost(), events: trace.event_count(), images: trace.images.iter().map(|i| i.name.clone()).collect(), spin_stats: SpinStats::default(), origin_unix_us: trace.origin_unix_us };
        let mut writes: Vec<ValueWrite> = Vec::new();
        let mut blocks: Vec<(usize, u64, u64, u16)> = Vec::new();
        let is_family = |model: &Model, id: u16, name: &str| model.families.get(&id).is_some_and(|n| n == name);
        for t in &trace.threads {
            let mut th = Th { name: t.name.clone(), ..Th::default() };
            let mut spans: Vec<SpanRec> = Vec::new();
            for e in &t.events {
                match e.kind() {
                    Some(Kind::Wait) => {
                        let timed_out = e.flags & wait_flags::TIMEOUT != 0;
                        let waker = (e.x != NO_THREAD).then(|| by_tid.get(&(e.x as u16)).copied()).flatten().filter(|w| *w != by_tid.get(&t.tid).copied().unwrap_or(usize::MAX));
                        th.waits.push(Wait {
                            begin: e.a.min(e.t),
                            end: e.t,
                            site: e.d,
                            kind: if e.flags & wait_flags::FAULT != 0 {
                                WaitKind::Fault(e.b as u16)
                            } else if timed_out {
                                WaitKind::TimedOut
                            } else {
                                WaitKind::Object
                            },
                            signal_ns: e.c,
                            waker,
                            fence: e.flags & wait_flags::FENCE != 0,
                            spin: None,
                        });
                    }
                    Some(Kind::Sched) => {
                        th.cp.push((e.a.min(e.t), e.b, e.c));
                        th.cp.push((e.t, e.d, e.e));
                    }
                    Some(Kind::Sleep) => {
                        th.waits.push(Wait { begin: e.a.min(e.t), end: e.t, site: 0, kind: WaitKind::Sleep, signal_ns: 0, waker: None, fence: false, spin: None });
                    }
                    Some(Kind::Spin) => {
                        let spin = SpinInfo { addr: e.b, target: e.c, calls: e.d, ..SpinInfo::default() };
                        th.waits.push(Wait { begin: e.a.min(e.t), end: e.t, site: u64::from(e.x), kind: WaitKind::Spin, signal_ns: 0, waker: None, fence: false, spin: Some(spin) });
                    }
                    Some(Kind::ValueWrite) => {
                        writes.push(ValueWrite { t: e.t, addr: e.a, value: e.b, th: by_tid[&t.tid], gpu: e.flags & value_flags::GPU != 0 });
                    }
                    Some(Kind::Span) => {
                        let family = e.b as u16;
                        let apportion = (e.flags & span_flags::APPORTION != 0).then(|| {
                            let len = e.t.saturating_sub(e.a).max(1) as f64;
                            (e.d as f64 / len).clamp(0.0, 1.0)
                        });
                        let sched = (e.flags & span_flags::CPU != 0 && apportion.is_none()).then_some((e.e, e.f));
                        if sched.is_some() && e.flags & span_flags::CUM != 0 {
                            th.cp.push((e.a.min(e.t), e.c, e.d));
                            th.cp.push((e.t, e.c.saturating_add(e.e), e.d.saturating_add(e.f)));
                        }
                        let calls = if apportion.is_some() { e.c } else { 1 };
                        spans.push(SpanRec { begin: e.a.min(e.t), end: e.t, family, apportion, calls, x: if e.flags & span_flags::HLE != 0 { e.x } else { 0 }, sched });
                    }
                    Some(Kind::Block) => {
                        if let Some(&k) = by_tid.get(&(e.b as u16)) {
                            blocks.push((k, e.a.min(e.t), e.t, e.c as u16));
                        }
                    }
                    Some(Kind::Present) => model.presents.push((e.t, e.a, by_tid[&t.tid])),
                    _ => {}
                }
            }
            th.submits = spans.iter().filter(|s| s.apportion.is_none() && is_family(&model, s.family, "submit")).count();
            th.records = spans.iter().filter(|s| s.apportion.is_some() && model.families.get(&s.family).is_some_and(|n| n.starts_with("list_record"))).count();
            th.waits.sort_by_key(|w| (w.end, w.begin));
            th.cp.sort_by_key(|c| c.0);
            th.pieces = pieces(spans, &th.waits);
            model.threads.push(th);
        }
        for (k, a, t, f) in blocks {
            model.threads[k].blocks.push((a, t, f));
        }
        model.threads.iter_mut().for_each(|th| th.blocks.sort_unstable());
        super::spins::resolve(&mut model, writes);
        model.presents.sort_by_key(|p| p.0);
        model.presents.dedup_by_key(|p| p.1);
        model.assign_roles();
        model
    }

    /// `submit` for the thread that runs the most submits, `job` for threads that record command lists,
    /// else the thread's own name.
    fn assign_roles(&mut self) {
        let submit = self.threads.iter().enumerate().filter(|(_, t)| t.submits >= 3).max_by_key(|(_, t)| t.submits).map(|(i, _)| i);
        for (i, t) in self.threads.iter_mut().enumerate() {
            t.role = if Some(i) == submit {
                "submit".to_owned()
            } else if t.records >= 3 {
                "job".to_owned()
            } else {
                t.name.clone()
            };
        }
    }
}

/// Cuts a thread's spans into non-overlapping pieces: where exact spans nest the innermost wins; apportioned
/// spans give their share of whatever exact span is not there. An exact span that read the scheduler accounting
/// also gets the share of its own running time spent on a core and runnable (`Piece::sched`).
fn pieces(mut spans: Vec<SpanRec>, waits: &[Wait]) -> Vec<Piece> {
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_by_key(|s| (s.begin, std::cmp::Reverse(s.end)));
    let own = Own::of(&spans, waits);
    let mut bounds: Vec<u64> = spans.iter().flat_map(|s| [s.begin, s.end]).collect();
    bounds.sort_unstable();
    bounds.dedup();
    let mut out = Vec::with_capacity(bounds.len());
    let mut next = 0usize;
    let mut active: Vec<usize> = Vec::new();
    for w in bounds.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        while next < spans.len() && spans[next].begin <= t0 {
            active.push(next);
            next += 1;
        }
        active.retain(|&i| spans[i].end > t0);
        let inner = active.iter().filter(|&&i| spans[i].apportion.is_none()).max_by_key(|&&i| (spans[i].begin, std::cmp::Reverse(spans[i].end))).copied();
        let exact = inner.map(|i| spans[i].family);
        let mut mix: Vec<Mix> = Vec::new();
        if exact.is_none() {
            for &i in &active {
                if let Some(d) = spans[i].apportion {
                    let s = &spans[i];
                    let calls_per_ns = s.calls as f64 / s.end.saturating_sub(s.begin).max(1) as f64;
                    match mix.iter_mut().find(|m| m.family == s.family && m.x == s.x) {
                        Some(m) => {
                            m.share += d;
                            m.calls_per_ns += calls_per_ns;
                        }
                        None => mix.push(Mix { family: s.family, x: s.x, share: d, calls_per_ns }),
                    }
                }
            }
            let sum: f64 = mix.iter().map(|m| m.share).sum();
            if sum > 1.0 {
                mix.iter_mut().for_each(|m| m.share /= sum);
            }
        }
        if exact.is_some() || !mix.is_empty() {
            let exact_x = inner.map_or(0, |i| spans[i].x);
            out.push(Piece { t0, t1, exact, exact_x, mix, sched: inner.and_then(|i| own.shares(i)) });
        }
    }
    out
}

impl Th {
    /// The thread's cumulative CPU / runnable ns at `t`, read off its checkpoints (exact at a checkpoint, linear between
    /// two). `None` outside the checkpoints or without any.
    fn cum_at(&self, t: u64) -> Option<(f64, f64)> {
        let i = self.cp.partition_point(|c| c.0 <= t);
        let prev = *self.cp.get(i.checked_sub(1)?)?;
        if prev.0 == t {
            return Some((prev.1 as f64, prev.2 as f64));
        }
        let next = *self.cp.get(i)?;
        let f = (t - prev.0) as f64 / (next.0 - prev.0).max(1) as f64;
        let lerp = |a: u64, b: u64| a as f64 + (b as f64 - a as f64) * f;
        Some((lerp(prev.1, next.1), lerp(prev.2, next.2)))
    }

    /// CPU ns run and ns runnable-but-not-running this thread spent in `[a, b)`, from its scheduler checkpoints.
    pub fn sched_between(&self, a: u64, b: u64) -> Option<(f64, f64)> {
        let (c0, d0) = self.cum_at(a)?;
        let (c1, d1) = self.cum_at(b)?;
        Some(((c1 - c0).max(0.0), (d1 - d0).max(0.0)))
    }
}

/// What an exact span ran by itself, once what is nested in it and the waits inside it are taken away.
struct Own {
    /// Per span (sorted order): its own interval's running wall time, and the CPU / runnable ns of its own.
    rows: Vec<Option<(u64, u64, u64)>>,
}

impl Own {
    fn of(spans: &[SpanRec], waits: &[Wait]) -> Own {
        // `inner[i]`: the exact spans nested directly in span `i`; found with a stack of the open ones.
        let mut child_wall = vec![0u64; spans.len()];
        let mut child_cpu = vec![0u64; spans.len()];
        let mut child_delay = vec![0u64; spans.len()];
        let mut stack: Vec<usize> = Vec::new();
        for (i, s) in spans.iter().enumerate().filter(|(_, s)| s.apportion.is_none()) {
            while stack.last().is_some_and(|&p| spans[p].end < s.end || spans[p].end <= s.begin) {
                stack.pop();
            }
            if let Some(&p) = stack.last() {
                child_wall[p] += wait_free(s.begin, s.end, waits);
                if let Some((cpu, delay)) = s.sched {
                    child_cpu[p] += cpu;
                    child_delay[p] += delay;
                }
            }
            stack.push(i);
        }
        let rows = spans
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let (cpu, delay) = s.sched?;
                let wall = wait_free(s.begin, s.end, waits).saturating_sub(child_wall[i]);
                Some((wall, cpu.saturating_sub(child_cpu[i]), delay.saturating_sub(child_delay[i])))
            })
            .collect();
        Own { rows }
    }

    fn shares(&self, i: usize) -> Option<(f64, f64)> {
        let (wall, cpu, delay) = self.rows.get(i).copied().flatten()?;
        let wall = wall.max(1) as f64;
        let run = (cpu as f64 / wall).min(1.0);
        let runnable = (delay as f64 / wall).min(1.0 - run);
        Some((run, runnable))
    }
}

/// `[a, b)` less the time this thread spent in recorded waits (`waits` do not overlap and are sorted).
fn wait_free(a: u64, b: u64, waits: &[Wait]) -> u64 {
    let mut left = b.saturating_sub(a);
    let mut i = waits.partition_point(|w| w.end <= a);
    while let Some(w) = waits.get(i).filter(|w| w.begin < b) {
        left = left.saturating_sub(w.end.min(b).saturating_sub(w.begin.max(a)));
        i += 1;
    }
    left
}
