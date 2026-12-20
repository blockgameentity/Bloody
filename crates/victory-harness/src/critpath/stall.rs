//! The long stretches on the critical path, named.
//!
//! A frame's per-category totals (`job hooks 369.8`) say how much, not which single stretch. Every charge the walk makes
//! is also kept as a [`Seg`] with its interval; here the segments of one thread and one class that touch are merged
//! into a stretch, and a stretch of [`STALL_NS`] or more is a [`Stall`]. Each one is described by what it was made of
//! (the hook families, the import, the fault answer), how the scheduler split it (running / runnable / blocked), the
//! recorded event just before and just after it on its thread (what woke it, what it blocked on next), and what the
//! other threads were doing meanwhile (their longest exact spans over the same time).

use std::collections::HashMap;

use super::Analysis;
use super::model::{Model, WaitKind};
use super::render::{class, site_text};
use super::walk::{Cat, FramePath};

/// A stretch of the path this long is a stall.
pub const STALL_NS: u64 = 50_000_000;
/// Segments of one thread and class closer than this are one stretch.
const GAP_NS: u64 = 100_000;
/// The slack when matching a stretch's edge to the recorded event beside it.
const EDGE_NS: u64 = 300_000;

/// One charge of the walk with its interval: `ns` of `cat` somewhere in `[a, b)` of thread `th`.
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub th: usize,
    pub cat: Cat,
    pub a: u64,
    pub b: u64,
    pub ns: u64,
    pub site: u64,
    /// `[ns the scheduler accounting covers, of them running, of them runnable]`; all zero without accounting.
    pub sched: [u64; 3],
}

#[derive(Clone, Debug)]
pub struct Stall {
    pub frame: u64,
    pub th: usize,
    pub class: &'static str,
    pub a: u64,
    pub b: u64,
    pub ns: u64,
    /// `(category, site, ns)`, biggest first.
    pub parts: Vec<(Cat, u64, u64)>,
    pub sched: [u64; 3],
}

/// Merges one frame's segments into stretches and keeps the ones of [`STALL_NS`] or more.
pub fn find(frames: &[FramePath], min_ns: u64) -> Vec<Stall> {
    let mut out = Vec::new();
    for f in frames {
        let mut idx: Vec<usize> = (0..f.segs.len()).collect();
        idx.sort_by_key(|&i| (f.segs[i].th, class(f.segs[i].cat), f.segs[i].a));
        let mut cur: Option<Stall> = None;
        let mut parts: HashMap<(Cat, u64), u64> = HashMap::new();
        let flush = |cur: &mut Option<Stall>, parts: &mut HashMap<(Cat, u64), u64>, out: &mut Vec<Stall>| {
            if let Some(mut s) = cur.take() {
                if s.ns >= min_ns {
                    s.parts = parts.drain().map(|((c, site), ns)| (c, site, ns)).collect();
                    s.parts.sort_by(|x, y| y.2.cmp(&x.2).then_with(|| x.0.cmp(&y.0)).then_with(|| x.1.cmp(&y.1)));
                    out.push(s);
                }
            }
            parts.clear();
        };
        for &i in &idx {
            let g = &f.segs[i];
            let cl = class(g.cat);
            let joins = cur.as_ref().is_some_and(|s| s.th == g.th && s.class == cl && g.a <= s.b + GAP_NS);
            if !joins {
                flush(&mut cur, &mut parts, &mut out);
                cur = Some(Stall { frame: f.frame, th: g.th, class: cl, a: g.a, b: g.b, ns: 0, parts: Vec::new(), sched: [0; 3] });
            }
            let s = cur.as_mut().expect("set above");
            s.b = s.b.max(g.b);
            s.ns += g.ns;
            s.sched.iter_mut().zip(g.sched).for_each(|(x, y)| *x += y);
            *parts.entry((g.cat, g.site)).or_default() += g.ns;
        }
        flush(&mut cur, &mut parts, &mut out);
    }
    out.sort_by_key(|s| (s.frame, s.a));
    out
}

fn ms(ns: f64) -> f64 {
    ns / 1e6
}

/// `HH:MM:SS.mmm` (UTC, as the run log's timestamps) of a trace time.
fn clock(origin_unix_us: u64, ns: u64) -> String {
    let us = origin_unix_us + ns / 1000;
    let (s, m) = (us / 1_000_000 % 86_400, us / 1000 % 1000);
    format!("{:02}:{:02}:{:02}.{m:03}", s / 3600, s / 60 % 60, s % 60)
}

impl Stall {
    /// `blocked` / `running` / `runnable` when the scheduler accounting says one of them is 70 % of the stretch, else `mixed`;
    /// empty without accounting.
    fn mode(&self) -> &'static str {
        let [known, run, runnable] = self.sched;
        if known == 0 || known * 2 < self.ns {
            return "";
        }
        let blocked = known.saturating_sub(run + runnable);
        match () {
            _ if blocked * 10 >= known * 7 => "blocked",
            _ if run * 10 >= known * 7 => "running",
            _ if runnable * 10 >= known * 7 => "runnable",
            _ => "mixed",
        }
    }
}

impl Model {
    /// The kernel wait names the sampler saw `th` in over `[a, b)`: `(name, ns)`, longest first (empty without samples).
    pub(super) fn kernel_waits(&self, th: usize, a: u64, b: u64) -> Vec<(String, u64)> {
        let mut by: HashMap<u16, u64> = HashMap::new();
        for &(x, y, f) in &self.threads[th].blocks {
            let ov = y.min(b).saturating_sub(x.max(a));
            if ov > 0 {
                *by.entry(f).or_default() += ov;
            }
        }
        let mut v: Vec<(String, u64)> = by.into_iter().map(|(f, ns)| (self.families.get(&f).cloned().unwrap_or_else(|| format!("family-{f}")), ns)).collect();
        v.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        v
    }

    /// The recorded event of `th` that ended at `t` (within the edge slack), as text: a wait (kind, site, how long, who woke
    /// it) or an exact span / burst family.
    fn before(&self, th: usize, t: u64, fam: &dyn Fn(u16) -> String) -> Option<(String, String)> {
        let thr = &self.threads[th];
        let w = thr.waits.iter().rev().skip_while(|w| w.end > t + EDGE_NS).find(|w| w.end + EDGE_NS >= t);
        let p = {
            let i = thr.pieces.partition_point(|p| p.t1 <= t + EDGE_NS);
            i.checked_sub(1).map(|i| &thr.pieces[i]).filter(|p| p.t1 + EDGE_NS >= t)
        };
        match (w, p) {
            (Some(w), p) if p.is_none_or(|p| w.end >= p.t1) => {
                let key = self.wait_key(w);
                let by = w.waker.filter(|_| w.signal_ns != 0).map_or(String::new(), |k| format!(", woken by {}", self.threads[k].name));
                Some((key.clone(), format!("{key} ({:.1} ms{by})", ms((w.end - w.begin) as f64))))
            }
            (_, Some(p)) => {
                let name = p.exact.map_or_else(|| p.mix.first().map_or("code".to_owned(), |m| format!("burst {}", fam(m.family))), fam);
                Some((name.clone(), format!("{name} ({:.1} ms)", ms((p.t1 - p.t0) as f64))))
            }
            _ => None,
        }
    }

    /// The recorded event of `th` that began at `t` (within the edge slack).
    fn after(&self, th: usize, t: u64, fam: &dyn Fn(u16) -> String) -> Option<(String, String)> {
        let thr = &self.threads[th];
        let w = thr.waits.get(thr.waits.partition_point(|w| w.end <= t)..).and_then(|r| r.iter().find(|w| w.begin + EDGE_NS >= t)).filter(|w| w.begin <= t + EDGE_NS);
        let p = thr.pieces.get(thr.pieces.partition_point(|p| p.t1 <= t)..).and_then(|r| r.first()).filter(|p| p.t0 <= t + EDGE_NS);
        match (w, p) {
            (Some(w), p) if p.is_none_or(|p| w.begin <= p.t0) => {
                let key = self.wait_key(w);
                Some((key.clone(), format!("{key} ({:.1} ms)", ms((w.end - w.begin) as f64))))
            }
            (_, Some(p)) => {
                let name = p.exact.map_or_else(|| p.mix.first().map_or("code".to_owned(), |m| format!("burst {}", fam(m.family))), fam);
                Some((name.clone(), format!("{name} ({:.1} ms)", ms((p.t1 - p.t0) as f64))))
            }
            _ => None,
        }
    }

    fn wait_key(&self, w: &super::model::Wait) -> String {
        match &w.kind {
            WaitKind::Object if w.fence => format!("fence wait@{}", site_text(w.site)),
            WaitKind::Object => format!("wait@{}", site_text(w.site)),
            WaitKind::TimedOut => format!("timed-out wait@{}", site_text(w.site)),
            WaitKind::Sleep => "Sleep".to_owned(),
            WaitKind::Fault(f) => format!("fault {} at {}", self.families.get(f).map_or("?", |s| s.as_str()), site_text(w.site)),
            WaitKind::Spin => format!("Sleep(0) spin@{}", site_text(w.site)),
        }
    }
}

impl Analysis {
    /// The exact spans of other threads that overlap `[a, b)` the most: `(thread, family, ns)`, biggest first.
    fn meanwhile(&self, th: usize, a: u64, b: u64) -> Vec<(String, String, u64)> {
        let mut by: HashMap<(usize, u16), u64> = HashMap::new();
        for (k, t) in self.model.threads.iter().enumerate().filter(|(k, _)| *k != th) {
            let mut i = t.pieces.partition_point(|p| p.t1 <= a);
            while let Some(p) = t.pieces.get(i).filter(|p| p.t0 < b) {
                if let Some(f) = p.exact {
                    *by.entry((k, f)).or_default() += p.t1.min(b) - p.t0.max(a);
                }
                i += 1;
            }
        }
        let mut v: Vec<(String, String, u64)> = by.into_iter().map(|((k, f), ns)| (self.model.threads[k].name.clone(), self.family(f), ns)).collect();
        v.sort_by(|x, y| y.2.cmp(&x.2).then_with(|| x.0.cmp(&y.0)).then_with(|| x.1.cmp(&y.1)));
        v.retain(|x| x.2 * 4 >= (b - a));
        v.truncate(3);
        v
    }

    /// CPU ns the other threads ran in `[a, b)` (from their scheduler checkpoints), the thread count that has readings, and the
    /// busiest one. A stall during which every other thread was idle is not lock contention among our threads.
    fn others_cpu(&self, th: usize, a: u64, b: u64) -> (f64, usize, Option<(String, f64)>) {
        let (mut sum, mut n, mut top): (f64, usize, Option<(String, f64)>) = (0.0, 0, None);
        for (k, t) in self.model.threads.iter().enumerate().filter(|(k, _)| *k != th) {
            if let Some((cpu, _)) = t.sched_between(a, b) {
                sum += cpu;
                n += 1;
                if top.as_ref().is_none_or(|x| cpu > x.1) {
                    top = Some((t.name.clone(), cpu));
                }
            }
        }
        (sum, n, top)
    }

    fn parts_text(&self, s: &Stall) -> String {
        let list: Vec<String> = s
            .parts
            .iter()
            .take(3)
            .map(|&(cat, site, ns)| {
                let label = self.label(s.th, cat, site);
                let label = label.strip_prefix(self.role(s.th)).map_or(label.as_str(), str::trim_start);
                format!("{label} {:.1}", ms(ns as f64))
            })
            .collect();
        list.join(", ")
    }

    /// The text that names a stall's cause without its numbers, to group equal causes.
    fn cause_key(&self, s: &Stall) -> String {
        let fam = |f: u16| self.family(f);
        let edge = |e: Option<(String, String)>| e.map_or("?".to_owned(), |e| e.0);
        let top = s.parts.first().map(|&(cat, site, _)| match cat {
            Cat::Title => String::new(),
            Cat::Hook(f) => fam(f),
            Cat::Hle(f) => format!("{} from {}", self.symbol(f), self.caller_text(site)),
            Cat::Fault(f) => format!("{} at {}", fam(f), self.caller_text(site)),
            other => self.label(s.th, other, site),
        });
        let what = top.filter(|t| !t.is_empty()).map_or(String::new(), |t| format!(" {t}"));
        let title = if s.class == "title" { format!(": after {}, up to {}", edge(self.model.before(s.th, s.a, &fam)), edge(self.model.after(s.th, s.b, &fam))) } else { String::new() };
        let kernel = self.model.kernel_waits(s.th, s.a, s.b).first().map_or(String::new(), |(n, _)| format!(" in {n}"));
        format!("{} {}{what} {}{kernel}{title}", self.role(s.th), s.class, s.mode()).replace("  ", " ").trim().to_owned()
    }

    /// One stall, in full.
    pub(super) fn stall_text(&self, s: &Stall) -> String {
        let fam = |f: u16| self.family(f);
        let [known, run, runnable] = s.sched;
        let split = if known > 0 { format!("; run {:.1} + runnable {:.1} + blocked {:.1} ms{}", ms(run as f64), ms(runnable as f64), ms(known.saturating_sub(run + runnable) as f64), if known * 10 < s.ns * 9 { format!(" of {:.1} measured", ms(known as f64)) } else { String::new() }) } else { String::new() };
        let edge = |e: Option<(String, String)>| e.map_or("nothing recorded".to_owned(), |e| e.1);
        let others = self.meanwhile(s.th, s.a, s.b);
        let meanwhile = if others.is_empty() { String::new() } else { format!("; meanwhile {}", others.iter().map(|(t, f, ns)| format!("{t} {f} {:.0}", ms(*ns as f64))).collect::<Vec<_>>().join(", ")) };
        let (cpu, threads, top) = self.others_cpu(s.th, s.a, s.b);
        let kernel = self.model.kernel_waits(s.th, s.a, s.b);
        let kernel = if kernel.is_empty() { String::new() } else { format!("; kernel wait {}", kernel.iter().take(3).map(|(n, ns)| format!("{n} {:.0}", ms(*ns as f64))).collect::<Vec<_>>().join(", ")) };
        let busy = if threads == 0 { String::new() } else { format!("; other threads' CPU {:.1} ms over {threads} threads{}", ms(cpu), top.map_or(String::new(), |(n, c)| format!(", most {n} {:.1}", ms(c)))) };
        format!(
            "stall {:.1} ms at {} {} {}: {}{split}; after {}; up to {}{meanwhile}{kernel}{busy}",
            ms(s.ns as f64),
            clock(self.model.origin_unix_us, s.a),
            self.role(s.th),
            s.class,
            self.parts_text(s),
            edge(self.model.before(s.th, s.a, &fam)),
            edge(self.model.after(s.th, s.b, &fam)),
        )
    }

    /// `perf crit     stalls ...`: the stalls over the window grouped by cause, the biggest first.
    pub(super) fn stall_lines(&self, top: usize) -> Vec<String> {
        if self.stalls.is_empty() {
            return vec![format!("perf crit     stalls: none over {:.0} ms on the path", ms(STALL_NS as f64))];
        }
        let window: u64 = self.frames.iter().map(|f| f.len).sum();
        let total: u64 = self.stalls.iter().map(|s| s.ns).sum();
        let frames = self.stalls.iter().map(|s| s.frame).collect::<std::collections::BTreeSet<_>>().len();
        let mut groups: HashMap<String, Vec<&Stall>> = HashMap::new();
        for s in &self.stalls {
            groups.entry(self.cause_key(s)).or_default().push(s);
        }
        let mut rows: Vec<(String, Vec<&Stall>)> = groups.into_iter().collect();
        let sum = |v: &[&Stall]| v.iter().map(|s| s.ns).sum::<u64>();
        rows.sort_by(|a, b| sum(&b.1).cmp(&sum(&a.1)).then_with(|| a.0.cmp(&b.0)));
        let mut out = vec![format!(
            "perf crit     stalls: {} stretches of {:.0} ms or more in {frames} frames, {:.0} ms of the window's {:.0} ms on the path ({:.1} %); by cause:",
            self.stalls.len(),
            ms(STALL_NS as f64),
            ms(total as f64),
            ms(window as f64),
            100.0 * total as f64 / window.max(1) as f64
        )];
        for (i, (key, v)) in rows.iter().take(top).enumerate() {
            let worst = v.iter().max_by_key(|s| s.ns).expect("a group has a stall");
            out.push(format!(
                "  #{:<2} {}x {:7.1} ms (max {:.0}, worst frame {} at {})  {key}",
                i + 1,
                v.len(),
                ms(sum(v) as f64),
                ms(worst.ns as f64),
                worst.frame,
                clock(self.model.origin_unix_us, worst.a)
            ));
        }
        out
    }

    /// The stalls of one frame, as lines.
    pub(super) fn frame_stall_lines(&self, frame: u64) -> Vec<String> {
        self.stalls.iter().filter(|s| s.frame == frame).map(|s| format!("      {}", self.stall_text(s))).collect()
    }
}
