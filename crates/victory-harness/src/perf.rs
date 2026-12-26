//! The `perf` section of a report: what tracks the 300 fps goal.
//!
//! Frame rate from the window's present statistics, GPU ms per frame and the
//! busiest pipelines from the log's `GPU time by pipeline` windows
//! (`VICTORY_GPU_TIMESTAMPS=1`), and CPU ms per frame of each busy thread from
//! the per-thread snapshots. Everything but the frame-rate line covers the
//! run's *steady window* (its second half: a world load is slow while it
//! streams, and averaging that in hides the number being chased).

use std::collections::{BTreeMap, HashMap};

use crate::perf_log::{self, GpuBlock};
use crate::report::json_quoted;
use crate::report_window::WindowStats;
use crate::thread_cpu::{Snap, TICK_S};

/// Pipelines kept.
pub const TOP: usize = 40;
/// Threads kept (above [`MIN_CORE_PCT`]).
const THREADS: usize = 12;
const MIN_CORE_PCT: f64 = 1.0;

#[derive(Clone, Debug, PartialEq)]
pub struct PipeCost {
    pub key: String,
    pub label: String,
    pub ms_frame: f64,
    pub ms_bind: f64,
    pub binds_frame: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThreadCost {
    pub name: String,
    pub tid: u32,
    pub core_pct: f64,
    /// `None` when no frame count was known for the window.
    pub ms_frame: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Perf {
    pub pacing: Option<Pacing>,
    pub fps_p50: Option<f64>,
    pub fps_low1: Option<f64>,
    pub frame_p99_ms: Option<f64>,
    pub frames: Option<f64>,
    pub ran_s: f64,
    /// Steady window: seconds, frames presented in it, fps.
    pub steady_s: f64,
    pub steady_frames: Option<f64>,
    pub gpu_ms_frame: Option<f64>,
    pub gpu_busy_pct: Option<f64>,
    pub gpu_blocks: usize,
    /// Every `GPU time by pipeline` window of the log, in or out of the steady window.
    pub gpu_blocks_all: usize,
    /// Where the world starts (the steady window starts there when it is later than half).
    pub world: Option<crate::perf_world::WorldStart>,
    /// A dump PNG that shows a world when no `passes.md` was written ([`crate::shown_dumps`]).
    pub shown_world: Option<crate::shown_dumps::ShownWorld>,
    /// Seconds to the first pass dump whose lit HDR passes the threshold (`None` = not measured or never).
    pub first_lit: Option<crate::lit_clock::Hit>,
    /// Passes were polled during the run (so `first_lit: None` means "never").
    pub lit_polled: bool,
    pub threads: Vec<ThreadCost>,
    pub pipelines: Vec<PipeCost>,
    /// GPU time below the top [`TOP`] pipelines and the profiler's mark floor ([`crate::perf_tail`]).
    pub tail: Option<crate::perf_tail::Tail>,
    /// Where a frame's wall time goes (`perf frame` lines), when the counters had stage timers.
    pub budget: Option<crate::perf_frame::FrameBudget>,
    /// The steady window in Unix seconds (`from`, `to`), for readers of other files.
    pub steady_window: Option<(f64, f64)>,
    /// Gaps between submissions on the GPU (`perf queue`, `queue-timeline-*.txt`).
    pub queue: Option<crate::queue_timeline::QueueCost>,
    /// `perf crit` lines of a `VICTORY_CRIT_PATH=1` run ([`crate::critpath`]).
    pub crit: Vec<String>,
    /// `free ...` lines of a `VICTORY_FREE_HOOKS` window ([`crate::free_hooks`]).
    pub free: Vec<String>,
    /// What the machine did to the child in the steady window (`perf host`).
    pub host: Option<crate::perf_host::Host>,
    /// Swap and memory stalls in the steady window (`perf memory`).
    pub memory: Option<crate::perf_memory::Memory>,
    /// The run in windows of the scene, each valid or void by itself (`perf scene`).
    pub scene: Option<crate::scene::Track>,
}

pub struct Inputs<'a> {
    pub log: &'a str,
    pub window: Option<&'a WindowStats>,
    pub snaps: &'a [Snap],
    pub names: &'a HashMap<String, String>,
    pub ran_s: f64,
}

/// Frames presented between two instants, from snapshots that know the count,
/// else from the log's `frame presented` lines.
fn series(i: &Inputs) -> Vec<(f64, f64)> {
    let snaps: Vec<(f64, f64)> = i.snaps.iter().filter_map(|s| Some((s.unix, s.frames?))).collect();
    if snaps.len() >= 2 { snaps } else { perf_log::frame_series(i.log) }
}

/// How far a window may reach past the first or last present of the trace and still be counted from it.
const COVER_SLACK_S: f64 = 2.0;

struct Counts {
    samples: Vec<(f64, f64)>,
    presents: Vec<f64>,
}

mod pacing;
pub use pacing::Pacing;

pub(crate) fn present_times(timeline: &str) -> Vec<f64> {
    let mut presents: Vec<_> = timeline.lines().filter_map(|line| {
        let t = line.strip_prefix("P ")?.split_ascii_whitespace().next()?.parse::<u64>().ok()?;
        Some(t as f64 / 1e6)
    }).collect();
    presents.sort_unstable_by(f64::total_cmp);
    presents
}

impl Counts {
    fn new(i: &Inputs, timeline: &str) -> Self {
        Self { samples: series(i), presents: present_times(timeline) }
    }

    fn between(&self, a: f64, b: f64) -> Option<f64> {
        // Count actual presents in (a,b]. Timeline output is buffered and
        // size limited, so only use it for windows covered at both ends.
        let p = &self.presents;
        // The ends may lie a moment outside the trace (the log's last line, or the child's start,
        // is not the first or last present): no present is missing in a gap that short.
        if p.first().is_some_and(|&t| t <= a + COVER_SLACK_S) && p.last().is_some_and(|&t| t + COVER_SLACK_S >= b) {
            let at = |t| p.partition_point(|&v| v <= t);
            return Some(at(b).saturating_sub(at(a)) as f64);
        }
        let at = |t| perf_log::frames_at(&self.samples, t);
        Some((at(b)? - at(a)?).max(0.0))
    }
}

pub fn compute(i: &Inputs) -> Perf {
    with_timeline(i, "")
}

pub fn with_timeline(i: &Inputs, timeline: &str) -> Perf {
    let mut p = Perf { ran_s: i.ran_s, pacing: Pacing::from_trace(timeline), ..Perf::default() };
    if let Some(w) = i.window {
        let (d50, d99) = (w.get("duration_p50_ms"), w.get("duration_p99_ms"));
        p.fps_p50 = (d50 > 0.0).then(|| 1000.0 / d50);
        p.fps_low1 = (d99 > 0.0).then(|| 1000.0 / d99);
        p.frame_p99_ms = (d99 > 0.0).then_some(d99);
        p.frames = Some(w.get("frames"));
    }
    let times: Vec<f64> = i.snaps.iter().map(|s| s.unix).collect();
    let (t0, t1) = match (times.first(), times.last()) {
        (Some(a), Some(b)) if b - a >= 5.0 => (*a, *b),
        _ => (f64::NAN, f64::NAN),
    };
    let (t0, t1) = if t0.is_nan() { log_range(i.log) } else { (t0, t1) };
    if !(t1 > t0) {
        return p;
    }
    let frames = Counts::new(i, timeline);
    let t1 = live_end(&frames.samples, t0, t1);
    let half = t0 + (t1 - t0) * 0.5;
    // A run that loaded for most of its length: measure from where the world starts, not the half.
    let world = crate::perf_world::find(&|a, b| frames.between(a, b), i.log, t0, t1).filter(|w| t0 + w.t > half);
    let steady = world.as_ref().map_or(half, |w| t0 + w.t);
    p.world = world;
    p.steady_s = t1 - steady;
    p.steady_window = Some((steady, t1));
    p.steady_frames = frames.between(steady, t1);
    gpu(&mut p, i, &frames, steady);
    threads(&mut p, i, &frames, steady);
    budget(&mut p, i, &frames, steady);
    host(&mut p, i, &frames, steady);
    p
}

/// A tail with no frame progress longer than this is a dead title (a crash, the
/// watchdog), not a slow world.
const DEAD_TAIL_S: f64 = 10.0;

/// The end of the run's *live* part: `t1`, or the last instant the frame count
/// rose when nothing was presented for the last `DEAD_TAIL_S`. b19: the title
/// died at ~94 s of a 129 s run, so the "second half" steady window held 35 s
/// of a dead process and read 1.17 fps / GPU busy 34 % where the live world ran
/// ~2.1 fps with the GPU 78-90 % busy. `VICTORY_PERF_DEAD_TAIL=0` = old window.
fn live_end(frames: &[(f64, f64)], t0: f64, t1: f64) -> f64 {
    if std::env::var("VICTORY_PERF_DEAD_TAIL").is_ok_and(|v| v.trim() == "0") {
        return t1;
    }
    let last_rise = frames.windows(2).rev().find(|w| w[1].1 > w[0].1).map(|w| w[1].0);
    match last_rise {
        Some(t) if t > t0 + 2.0 * DEAD_TAIL_S && t1 - t > DEAD_TAIL_S => t,
        _ => t1,
    }
}

/// First and last timestamp of the log.
fn log_range(log: &str) -> (f64, f64) {
    let mut it = log.lines().filter_map(perf_log::parse_ts);
    let first = it.next().unwrap_or(f64::NAN);
    (first, it.last().unwrap_or(first))
}

fn steady_blocks(blocks: &[GpuBlock], steady: f64) -> Vec<&GpuBlock> {
    let whole: Vec<&GpuBlock> = blocks.iter().filter(|b| b.t - b.window_s >= steady).collect();
    if !whole.is_empty() {
        return whole;
    }
    blocks.iter().filter(|b| b.t >= steady).collect()
}

fn gpu(p: &mut Perf, i: &Inputs, frames: &Counts, steady: f64) {
    let all = perf_log::gpu_blocks(i.log);
    let used = steady_blocks(&all, steady);
    p.gpu_blocks = used.len();
    p.gpu_blocks_all = all.len();
    if used.is_empty() {
        return;
    }
    let (mut ms, mut n, mut busy, mut elapsed) = (0.0, 0.0, 0.0, 0.0);
    let mut by: BTreeMap<String, (String, f64, u64)> = BTreeMap::new();
    for b in &used {
        busy += b.busy_pct * b.window_s;
        elapsed += b.window_s;
        let f = frames.between(b.t - b.window_s, b.t).unwrap_or(0.0);
        ms += b.gpu_ms;
        n += f;
        for e in &b.entries {
            let s = by.entry(e.key.clone()).or_insert_with(|| (e.label.clone(), 0.0, 0));
            s.1 += e.ms;
            s.2 += e.binds;
            if perf_log::names_of(&s.0).is_empty() {
                s.0 = e.label.clone();
            }
        }
    }
    p.gpu_busy_pct = (elapsed > 0.0).then(|| busy / elapsed);
    if n >= 1.0 {
        p.gpu_ms_frame = Some(ms / n);
    }
    let mut rows: Vec<(String, (String, f64, u64))> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let ms_binds: Vec<(f64, u64)> = rows.iter().map(|r| (r.1.1, r.1.2)).collect();
    p.tail = crate::perf_tail::Tail::build(&ms_binds, ms, n, i.log, &used);
    p.pipelines = rows
        .into_iter()
        .take(TOP)
        .map(|(key, (label, ms, binds))| PipeCost {
            label: named(&label, &key, i.names),
            ms_frame: if n >= 1.0 { ms / n } else { f64::NAN },
            ms_bind: ms / binds.max(1) as f64,
            binds_frame: if n >= 1.0 { binds as f64 / n } else { f64::NAN },
            key,
        })
        .collect();
}

/// The label, with `(Name)` added from the names table when the log had none.
pub fn named(label: &str, key: &str, names: &HashMap<String, String>) -> String {
    if !perf_log::names_of(label).is_empty() {
        return label.to_owned();
    }
    let parts: Vec<String> = key
        .split('+')
        .map(|part| {
            let hash = part.rsplit(':').next().unwrap_or(part);
            names.get(hash).map_or_else(|| part.to_owned(), |n| format!("{part}({n})"))
        })
        .collect();
    parts.join("+")
}

fn threads(p: &mut Perf, i: &Inputs, frames: &Counts, steady: f64) {
    let Some(last) = i.snaps.last() else { return };
    let Some(first) = i.snaps.iter().find(|s| s.unix >= steady).filter(|s| s.unix < last.unix) else { return };
    let dt = last.unix - first.unix;
    let f = frames.between(first.unix, last.unix).filter(|f| *f >= 1.0);
    let mut out: Vec<ThreadCost> = last
        .threads
        .iter()
        .filter_map(|t| {
            let was = first.threads.iter().find(|o| o.tid == t.tid)?;
            let cpu_s = t.ticks.saturating_sub(was.ticks) as f64 * TICK_S;
            let core_pct = 100.0 * cpu_s / dt;
            (core_pct >= MIN_CORE_PCT).then(|| ThreadCost {
                name: t.comm.clone(),
                tid: t.tid,
                core_pct,
                ms_frame: f.map(|f| cpu_s * 1000.0 / f),
            })
        })
        .collect();
    out.sort_by(|a, b| b.core_pct.total_cmp(&a.core_pct));
    out.truncate(THREADS);
    p.threads = out;
}

/// The host's view of the steady window: system CPU split, run-queue waits ([`crate::perf_host`]).
fn host(p: &mut Perf, i: &Inputs, frames: &Counts, steady: f64) {
    let mem: Vec<_> = i.snaps.iter().filter(|s| s.unix >= steady).map(|s| (s.unix, s.mem)).collect();
    p.memory = crate::perf_memory::window(&mem);
    let Some(last) = i.snaps.last() else { return };
    let Some(first) = i.snaps.iter().find(|s| s.unix >= steady && !s.sys.cpus.is_empty()).filter(|s| s.unix < last.unix) else { return };
    let Some(f) = frames.between(first.unix, last.unix) else { return };
    let topo = victory_core::topology::host();
    p.host = crate::perf_host::window(first, last, f, &topo.p_cores, &topo.e_cores);
}

/// The frame budget: stage timers between the first snapshot of the steady window and the last.
fn budget(p: &mut Perf, i: &Inputs, frames: &Counts, steady: f64) {
    let Some(last) = i.snaps.last() else { return };
    let Some(first) = i.snaps.iter().find(|s| s.unix >= steady && !s.stages.is_empty()).filter(|s| s.unix < last.unix) else { return };
    let Some(f) = frames.between(first.unix, last.unix) else { return };
    p.budget = crate::perf_frame::compute(first, last, f, p.gpu_ms_frame);
}

/// `"key":number` after `"perf":{` in a previous report.json.
fn prev_num(prev_json: &str, key: &str) -> Option<f64> {
    let body = &prev_json[prev_json.find("\"perf\":{")?..];
    let k = format!("\"{key}\":");
    let v = &body[body.find(&k)? + k.len()..];
    v[..v.find([',', '}'])?].parse().ok()
}

/// `--vs` line: fps and GPU ms/frame against a previous `report.json`.
pub fn vs_line(prev_json: &str, now: &Perf) -> Option<String> {
    let cell = |name: &str, key: &str, now: Option<f64>, digits: usize| {
        let before = prev_num(prev_json, key);
        (before.is_some() || now.is_some()).then(|| format!("{name} {} -> {}", opt(before, digits), opt(now, digits)))
    };
    let steady = now.steady_frames.map(|f| f / now.steady_s.max(1e-9));
    let cells: Vec<String> = [
        cell("fps p50", "fps_p50", now.fps_p50, 1),
        cell("1% low", "fps_low1", now.fps_low1, 1),
        cell("GPU ms/frame", "gpu_ms_frame", now.gpu_ms_frame, 2),
        cell("steady fps", "steady_fps", steady, 1),
        cell("first lit s", "first_lit_s", now.first_lit.as_ref().map(|h| h.secs), 1),
    ]
    .into_iter()
    .flatten()
    .collect();
    (!cells.is_empty()).then(|| format!("delta perf   : {}", cells.join(" | ")))
}

fn opt(v: Option<f64>, digits: usize) -> String {
    v.filter(|v| v.is_finite()).map_or_else(|| "?".to_owned(), |v| format!("{v:.digits$}"))
}

impl Perf {
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.fps_p50.is_none() && self.fps_low1.is_none() && self.frames.is_none() {
            out.push(format!("perf          no window stats (the run had no --window): frame rate from the presents, see perf steady | ran {:.0} s", self.ran_s));
        } else {
            out.push(format!(
                "perf          fps p50 {} | 1% low {} (p99 frame {} ms) | {} frames in {:.0} s",
                opt(self.fps_p50, 1),
                opt(self.fps_low1, 1),
                opt(self.frame_p99_ms, 1),
                opt(self.frames, 0),
                self.ran_s
            ));
        }
        if let Some(pacing) = &self.pacing {
            out.push(pacing.line());
        }
        if let Some(w) = &self.shown_world {
            out.push(w.line());
        } else if self.lit_polled {
            out.push(match &self.first_lit {
                Some(h) => format!("perf lit      first lit frame at {:.1} s (frame {}, lit HDR {:.1}%)", h.secs, h.frame.map_or("?".to_owned(), |f| f.to_string()), h.lit_pct),
                None => "perf lit      no pass dump had the lit HDR above the threshold (never lit in the dumps seen)".to_owned(),
            });
        }
        if self.steady_s > 0.0 {
            let fps = self.steady_frames.map(|f| f / self.steady_s);
            let world = self.world.as_ref().map_or(String::new(), |w| format!(", from the world at {:.0} s ({})", w.t, w.via));
            out.push(format!(
                "perf steady   {:.0} s window{world}: {} frames = {} fps | GPU {}",
                self.steady_s,
                opt(self.steady_frames, 0),
                opt(fps, 1),
                self.gpu_cell()
            ));
        }
        if let Some(m) = crate::perf_mode::classify(self) {
            out.push(m.line());
        }
        if !self.threads.is_empty() {
            let cells: Vec<String> = self
                .threads
                .iter()
                .map(|t| format!("{} {} ms ({:.0}% core)", t.name, opt(t.ms_frame, 2), t.core_pct))
                .collect();
            out.push(format!("perf cpu      ms/frame per busy thread: {}", cells.join(", ")));
        }
        if let Some(b) = &self.budget {
            out.extend(b.lines_with_busy(self.gpu_busy_pct));
        }
        if let Some(h) = &self.host {
            out.push(h.line());
        }
        out.extend(self.memory.iter().flat_map(crate::perf_memory::Memory::lines));
        out.extend(self.scene.iter().flat_map(crate::scene::Track::lines));
        if let Some(q) = &self.queue {
            out.extend(q.lines());
        }
        out.extend(self.crit.iter().cloned());
        out.extend(self.free.iter().cloned());
        if let Some(t) = &self.tail {
            out.extend(t.lines());
        }
        if !self.pipelines.is_empty() {
            out.push(format!("perf gpu      top {} pipelines (ms/frame, ms/bind, binds/frame):", self.pipelines.len()));
            for (n, c) in self.pipelines.iter().enumerate() {
                out.push(format!(
                    "  #{:<2} {:8.3} ms/frame {:8.3} ms/bind x{:<6.1} {}",
                    n + 1,
                    c.ms_frame,
                    c.ms_bind,
                    c.binds_frame,
                    c.label
                ));
            }
        }
        out
    }

    /// `7.45 ms/frame (busy 24%, 8 timestamp windows)`, or why there is no number.
    pub fn gpu_cell(&self) -> String {
        match (self.gpu_ms_frame, self.gpu_blocks, self.gpu_blocks_all) {
            (Some(ms), n, _) => format!("{ms:.2} ms/frame (busy {}%, {n} timestamp windows)", opt(self.gpu_busy_pct, 0)),
            (None, 0, 0) => "n/a (no `GPU time by pipeline` window in the log: VICTORY_GPU_TIMESTAMPS unset)".to_owned(),
            (None, 0, all) => format!("n/a (the log's {all} timestamp windows all lie outside the steady window)"),
            (None, n, _) => format!("n/a ({n} timestamp windows but no frame count to divide by)"),
        }
    }

    pub fn json(&self) -> String {
        let n = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or_else(|| "null".to_owned(), |v| format!("{v:.4}"));
        let pipes: Vec<String> = self
            .pipelines
            .iter()
            .map(|c| {
                format!(
                    "{{\"key\":{},\"label\":{},\"ms_frame\":{},\"ms_bind\":{:.4},\"binds_frame\":{}}}",
                    json_quoted(&c.key),
                    json_quoted(&c.label),
                    n(Some(c.ms_frame)),
                    c.ms_bind,
                    n(Some(c.binds_frame))
                )
            })
            .collect();
        let threads: Vec<String> = self
            .threads
            .iter()
            .map(|t| format!("{{\"name\":{},\"tid\":{},\"core_pct\":{:.2},\"ms_frame\":{}}}", json_quoted(&t.name), t.tid, t.core_pct, n(t.ms_frame)))
            .collect();
        format!(
            "{{\"fps_p50\":{},\"fps_low1\":{},\"frame_p99_ms\":{},\"frames\":{},\"ran_s\":{:.1},\"steady_s\":{:.1},\"steady_frames\":{},\"steady_fps\":{},\"gpu_ms_frame\":{},\"gpu_busy_pct\":{},\"gpu_blocks\":{},\"first_lit_s\":{},\"gpu_blocks_all\":{},\"world_from_s\":{},\"world_via\":{},\"shown_world\":{},\"threads\":[{}],\"pipelines\":[{}],\"frame\":{},\"queue\":{},\"pacing\":{},\"mode\":{},\"host\":{},\"memory\":{},\"scene\":{}}}",
            n(self.fps_p50),
            n(self.fps_low1),
            n(self.frame_p99_ms),
            n(self.frames),
            self.ran_s,
            self.steady_s,
            n(self.steady_frames),
            n(self.steady_frames.map(|f| f / self.steady_s.max(1e-9))),
            n(self.gpu_ms_frame),
            n(self.gpu_busy_pct),
            self.gpu_blocks,
            n(self.first_lit.as_ref().map(|h| h.secs)),
            self.gpu_blocks_all,
            n(self.world.as_ref().map(|w| w.t)),
            self.world.as_ref().map_or("null".to_owned(), |w| json_quoted(w.via)),
            self.shown_world.as_ref().map_or("null".to_owned(), crate::shown_dumps::ShownWorld::json),
            threads.join(","),
            pipes.join(","),
            self.budget.as_ref().map_or("null".to_owned(), |b| b.json()),
            self.queue.as_ref().map_or("null".to_owned(), |q| q.json()),
            self.pacing.as_ref().map(Pacing::json).unwrap_or_default(),
            crate::perf_mode::classify(self).map_or_else(|| "null".to_owned(), |m| m.json()),
            self.host.as_ref().map_or_else(|| "null".to_owned(), crate::perf_host::Host::json),
            self.memory.as_ref().map_or_else(|| "null".to_owned(), crate::perf_memory::Memory::json),
            self.scene.as_ref().map_or_else(|| "null".to_owned(), crate::scene::Track::json)
        )
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_cpu::ThreadTicks;

    const LOG: &str = include_str!("../fixtures/crawl1-log.txt");

    fn snaps() -> Vec<Snap> {
        // The fixture's blocks are logged 05:58:22..05:58:43 (the run began 05:57:04).
        let t = perf_log::parse_ts("2026-12-10T05:57:04.000Z").unwrap();
        let th = |render: u64, main: u64| {
            vec![
                ThreadTicks { tid: 1, comm: "title-main".into(), ticks: main, run_delay_ns: 0, cpu: None },
                ThreadTicks { tid: 2, comm: "guest-19".into(), ticks: render, run_delay_ns: 0, cpu: None },
                ThreadTicks { tid: 3, comm: "idle".into(), ticks: 1, run_delay_ns: 0, cpu: None },
            ]
        };
        vec![
            Snap { unix: t, frames: Some(0.0), threads: th(0, 0), ..Snap::default() },
            Snap { unix: t + 50.0, frames: Some(1000.0), threads: th(2000, 1000), stages: vec![("t.submit.all.sum_us".into(), 0), ("t.submit.all.count".into(), 0)], ..Snap::default() },
            Snap { unix: t + 100.0, frames: Some(2000.0), threads: th(4000, 1500), stages: vec![("t.submit.all.sum_us".into(), 10_000_000), ("t.submit.all.count".into(), 2000), ("t.submit.guest-19.sum_us".into(), 10_000_000)], ..Snap::default() },
        ]
    }

    #[test]
    fn present_counts_are_exact_for_covered_windows_and_fall_back_on_truncation() {
        let names = HashMap::new();
        let i = Inputs { log: "", window: None, snaps: &[], names: &names, ran_s: 10.0 };
        let mut c = Counts::new(&i, "P 1000000 1\nP 1200000 2\nS g 2\nP 1300000 3\nP 4000000 4\n");
        c.samples = vec![(0.0, 0.0), (10.0, 10.0)];
        assert_eq!(c.between(1.0, 1.3), Some(2.0));
        assert_eq!(c.between(1.3, 3.9), Some(0.0));
        assert_eq!(c.between(1.0, 8.0), Some(7.0));
    }

    #[test]
    fn a_dead_tail_does_not_dilute_the_steady_window() {
        // Frames rise to t=60, then nothing until t=100.
        let f: Vec<(f64, f64)> = (0..=20).map(|k| (k as f64 * 5.0, (k.min(12) * 10) as f64)).collect();
        assert_eq!(live_end(&f, 0.0, 100.0), 60.0);
        // A short stall at the end is not a dead tail.
        let g: Vec<(f64, f64)> = (0..=20).map(|k| (k as f64 * 5.0, (k.min(19) * 10) as f64)).collect();
        assert_eq!(live_end(&g, 0.0, 100.0), 100.0);
    }

    #[test]
    fn steady_window_costs_come_from_the_second_half() {
        let names = HashMap::new();
        let w = WindowStats::parse(include_str!("../fixtures/window-stats.json"));
        let p = compute(&Inputs { log: LOG, window: Some(&w), snaps: &snaps(), names: &names, ran_s: 98.5 });
        assert!((p.fps_p50.unwrap() - 1000.0).abs() < 1.0, "{p:?}");
        assert!(p.fps_low1.unwrap() < 5.0);
        // Second half of 100 s = 50 s, 1000 frames.
        assert_eq!(p.steady_frames, Some(1000.0));
        // render thread: 2000 ticks = 20 s over 1000 frames = 20 ms/frame, 40% of a core.
        let render = p.threads.iter().find(|t| t.name == "guest-19").unwrap();
        assert!((render.ms_frame.unwrap() - 20.0).abs() < 1e-6);
        assert!((render.core_pct - 40.0).abs() < 1e-6);
        assert!(p.threads.iter().all(|t| t.name != "idle"));
        assert_eq!(p.threads[0].name, "guest-19");
        // GPU blocks at +78..+99 s lie inside the steady window (from +50 s).
        assert!(p.gpu_blocks >= 3, "{p:?}");
        assert!(p.gpu_ms_frame.unwrap() > 0.0);
        assert!(!p.pipelines.is_empty() && p.pipelines.len() <= TOP);
        assert!(p.pipelines.windows(2).all(|w| w[0].ms_frame >= w[1].ms_frame));
        let text = p.lines().join("\n");
        assert!(text.contains("perf cpu") && text.contains("guest-19 20.00 ms"), "{text}");
        assert!(text.contains("ms/bind"), "{text}");
        assert!(p.json().contains("\"gpu_blocks\":"));
        // Stage timers: 10 s of submit over the 1000 frames after the +50 s snapshot = 10 ms/frame.
        let b = p.budget.as_ref().expect("a budget");
        assert!((b.stages[0].ms_frame - 10.0).abs() < 1e-6, "{b:?}");
        assert!(text.contains("perf frame    wall 50.0 ms/frame"), "{text}");
    }

    #[test]
    fn vs_line_compares_with_a_previous_report() {
        let names = HashMap::new();
        let w = WindowStats::parse(include_str!("../fixtures/window-stats.json"));
        let p = compute(&Inputs { log: LOG, window: Some(&w), snaps: &snaps(), names: &names, ran_s: 98.5 });
        let prev = format!("{{\"perf\":{}}}", p.json());
        let line = vs_line(&prev, &p).unwrap();
        assert!(line.starts_with("delta perf   : fps p50 1000.0 -> 1000.0"), "{line}");
        assert!(line.contains("steady fps 20.0 -> 20.0"), "{line}");
        assert!(vs_line("{}", &Perf::default()).is_none());
    }

    #[test]
    fn names_are_added_from_the_table() {
        let mut names = HashMap::new();
        names.insert("ffdf73bddb63bc03".to_owned(), "CS_X".to_owned());
        assert_eq!(named("compute:ffdf73bddb63bc03", "compute:ffdf73bddb63bc03", &names), "compute:ffdf73bddb63bc03(CS_X)");
        assert_eq!(named("compute:a(N)", "compute:a", &names), "compute:a(N)");
    }

    #[test]
    fn no_snapshots_falls_back_to_the_log_range() {
        let names = HashMap::new();
        let p = compute(&Inputs { log: LOG, window: None, snaps: &[], names: &names, ran_s: 80.0 });
        assert!(p.steady_s > 0.0);
        assert!(p.threads.is_empty());
        assert!(p.fps_p50.is_none());
    }
}
