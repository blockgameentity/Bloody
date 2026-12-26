//! `perf scene`: frame time, GPU time and critical path in 5 s windows of the *scene*, not of the process.
//!
//! The standard load plays a real-time cutscene and ms/frame follows it (28 to 75 ms within one run), so the mean of a
//! run says mostly which part of the scene it covered. Here a run is cut into windows counted from its first world frame
//! ([`crate::perf_world`]), each with its own validity: a build that ran for ten seconds, or a burst of memory reclaim,
//! voids the windows it touched and not the run. `--vs` ([`align`]) compares windows that show the same moment.
//!
//! The per-frame figures are kept in `scene-<n>.tsv` beside the counters, so a later `--vs` needs neither this run's
//! 1 GB trace nor its 50 MB timeline. A run from before that file is read from its timeline and log.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::critpath::Split;
use crate::perf::Perf;
use crate::thread_cpu::Snap;

mod align;
#[cfg(test)]
mod tests;

/// Length of a window, s: that of the host samples (`thread_cpu::CLOCK`).
pub const WINDOW_S: f64 = 5.0;
/// Other programs above this share of the P cores void a window (`scripts/load` voids a run at the same share).
const OTHERS_PCT: f64 = 20.0;
/// Memory-reclaim stalls a second above this void a window: the 5,000 `scripts/load` allows in a steady window of 60 s.
const RECLAIM_PER_S: f64 = 5000.0 / 60.0;
/// A host sample that shares less than this with a window says nothing about it, s.
const TOUCH_S: f64 = 0.5;
/// The share of a window's frames that must have a figure before their mean is printed.
const KNOWN: f64 = 0.9;

/// One present of the world.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    /// Unix s.
    pub unix: f64,
    pub number: u64,
    /// GPU time of the graphics submissions handed over since the previous present; `None` when one has no marks.
    pub gpu_ms: Option<f64>,
    pub path: Option<Split>,
}

/// What the machine did between two host snapshots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostSample {
    pub from: f64,
    pub to: f64,
    /// Other programs, % of the P cores.
    pub others_pct: Option<f64>,
    /// Direct-reclaim stalls of the whole machine.
    pub reclaims: Option<u64>,
}

/// A run on the scene's clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    /// The first world frame, Unix s, and the signal that named it. The rate signal is good to 2 s.
    pub zero: f64,
    pub via: String,
    pub frames: Vec<Frame>,
    /// When the title first bound each shader (hash, Unix s), from the world's start on: its own timeline.
    pub marks: Vec<(String, f64)>,
    pub host: Vec<HostSample>,
}

/// The means of a window.
#[derive(Clone, Debug, PartialEq)]
pub struct Cost {
    pub frames: usize,
    pub frame_ms: f64,
    pub gpu_ms: Option<f64>,
    pub path: Option<Split>,
}

impl Cost {
    /// The critical path without its waits for the GPU.
    pub fn cpu_ms(&self) -> Option<f64> {
        self.path.map(|[title, hooks, _, other]| title + hooks + other)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Health {
    Clean,
    Void(String),
    /// No host samples over the window: neither clean nor void.
    Unchecked,
}

fn number<T: std::str::FromStr>(field: Option<&str>) -> Option<T> {
    field?.parse().ok()
}

/// GPU time per submission, ms: each instant between marks counted once, where submissions overlap for the earlier one.
fn gpu_by_submission(mut spans: Vec<(u64, u64, u64)>) -> HashMap<u64, f64> {
    spans.sort_unstable();
    let mut out: HashMap<u64, f64> = HashMap::new();
    let mut end = 0u64;
    for (first, last, value) in spans {
        *out.entry(value).or_default() += last.saturating_sub(first.max(end)) as f64 / 1e6;
        end = end.max(last);
    }
    out
}

impl Track {
    /// From the text of `queue-timeline-*.txt` and the run's log. `None` when no world was seen.
    pub fn from_trace(timeline: &str, log: &str) -> Option<Track> {
        let mut presents: Vec<(f64, u64)> = Vec::new();
        let mut submits: Vec<(f64, u64)> = Vec::new();
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        for line in timeline.lines() {
            let mut f = line.split_ascii_whitespace();
            match (f.next(), line.as_bytes().get(2)) {
                (Some("P"), _) => {
                    if let Some(us) = number::<u64>(f.next()) {
                        presents.push((us as f64 / 1e6, number(f.next()).unwrap_or(0)));
                    }
                }
                // S g <value> <enter us> <wait> <exec> <lists>; a submission without lists has no marks to miss.
                (Some("S"), Some(b'g')) => {
                    if let (Some(value), Some(enter), Some(lists)) = (number(f.nth(1)), number::<u64>(f.next()), number::<u64>(f.nth(2)))
                        && lists > 0
                    {
                        submits.push((enter as f64 / 1e6, value));
                    }
                }
                // G g <value> <slot> <first ns> <last ns> <timed>
                (Some("G"), Some(b'g')) => {
                    if let (Some(value), Some(first), Some(last)) = (number(f.nth(1)), number(f.nth(1)), number(f.next())) {
                        spans.push((first, last, value));
                    }
                }
                _ => {}
            }
        }
        presents.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (t0, t1) = (presents.first()?.0, presents.last()?.0);
        let at = |t: f64| presents.partition_point(|p| p.0 <= t);
        let between = |a: f64, b: f64| Some(at(b).saturating_sub(at(a)) as f64);
        let world = crate::perf_world::find(&between, log, t0, t1)?;
        let zero = t0 + world.t;
        let marked = !spans.is_empty();
        let mut frames: Vec<Frame> = presents[at(zero)..]
            .iter()
            .map(|&(unix, number)| Frame { unix, number, gpu_ms: marked.then_some(0.0), path: None })
            .collect();
        let gpu = gpu_by_submission(spans);
        for (enter, value) in submits.into_iter().filter(|s| s.0 > zero) {
            let i = frames.partition_point(|f| f.unix < enter);
            if let Some(f) = frames.get_mut(i) {
                f.gpu_ms = f.gpu_ms.zip(gpu.get(&value)).map(|(sum, ms)| sum + ms);
            }
        }
        Some(Track { zero, via: world.via.to_owned(), frames, marks: first_binds(log, zero), host: Vec::new() })
    }

    pub fn set_paths(&mut self, splits: &HashMap<u64, Split>) {
        for f in &mut self.frames {
            f.path = splits.get(&f.number).copied();
        }
    }

    pub fn set_host(&mut self, snaps: &[Snap], p_cores: &[usize]) {
        self.host = snaps
            .windows(2)
            .filter(|w| w[1].unix > self.zero)
            .map(|w| HostSample {
                from: w[0].unix,
                to: w[1].unix,
                others_pct: crate::perf_host::window(w, 0.0, p_cores, &[]).map(|h| (h.p_busy_pct - h.child_p_pct).max(0.0)),
                reclaims: (w[0].mem.known && w[1].mem.known).then(|| w[1].mem.reclaim_stalls.saturating_sub(w[0].mem.reclaim_stalls)),
            })
            .collect();
    }

    /// The means over the frames presented in `(from, to]`, Unix s. `None` when there are none.
    pub fn cost(&self, from: f64, to: f64) -> Option<Cost> {
        let at = |t: f64| self.frames.partition_point(|f| f.unix <= t);
        let frames = self.frames.get(at(from)..at(to)).filter(|f| !f.is_empty())?;
        let n = frames.len();
        let enough = |known: usize| known as f64 >= KNOWN * n as f64;
        let gpu: Vec<f64> = frames.iter().filter_map(|f| f.gpu_ms).collect();
        let paths: Vec<Split> = frames.iter().filter_map(|f| f.path).collect();
        Some(Cost {
            frames: n,
            frame_ms: (to - from) * 1000.0 / n as f64,
            gpu_ms: enough(gpu.len()).then(|| gpu.iter().sum::<f64>() / gpu.len() as f64),
            path: enough(paths.len()).then(|| std::array::from_fn(|k| paths.iter().map(|p| p[k]).sum::<f64>() / paths.len() as f64)),
        })
    }

    /// Whether the machine left `[from, to]` alone. One bad host sample that touches it is enough to void it.
    pub fn health(&self, from: f64, to: f64) -> Health {
        let shared = |s: &HostSample| s.to.min(to) - s.from.max(from);
        let touching: Vec<&HostSample> = self.host.iter().filter(|s| shared(s) > TOUCH_S).collect();
        let others = touching.iter().filter_map(|s| s.others_pct).fold(0.0, f64::max);
        let reclaim = touching.iter().filter_map(|s| Some(s.reclaims? as f64 / (s.to - s.from).max(1e-9))).fold(0.0, f64::max);
        let mut why = Vec::new();
        if others > OTHERS_PCT {
            why.push(format!("other programs took {others:.0} % of the P cores"));
        }
        if reclaim > RECLAIM_PER_S {
            why.push(format!("{reclaim:.0} memory-reclaim stalls a second"));
        }
        if !why.is_empty() {
            return Health::Void(why.join(", "));
        }
        let seen: f64 = touching.iter().filter(|s| s.others_pct.is_some() && s.reclaims.is_some()).map(|s| shared(s)).sum();
        if seen >= KNOWN * (to - from) { Health::Clean } else { Health::Unchecked }
    }

    /// Whether the machine was watched during the run at all (not so before 2026-12-26).
    fn watched(&self) -> bool {
        self.host.iter().any(|s| s.others_pct.is_some() && s.reclaims.is_some())
    }

    /// Start of every whole window, seconds on the scene's clock.
    pub fn starts(&self) -> Vec<f64> {
        let end = self.frames.last().map_or(0.0, |f| f.unix - self.zero);
        (0..(end / WINDOW_S) as usize).map(|k| k as f64 * WINDOW_S).collect()
    }

    fn windows(&self) -> Vec<(f64, Option<Cost>, Health)> {
        let row = |s: f64| (s, self.cost(self.zero + s, self.zero + s + WINDOW_S), self.health(self.zero + s, self.zero + s + WINDOW_S));
        self.starts().into_iter().map(row).collect()
    }

    /// `perf scene` lines. `scripts/load` reads the counts of the first.
    pub fn lines(&self) -> Vec<String> {
        let rows = self.windows();
        let count = |f: fn(&Health) -> bool| rows.iter().filter(|r| f(&r.2)).count();
        let mut out = vec![format!(
            "perf scene    {} windows of {WINDOW_S:.0} s from the first world frame ({}): {} clean, {} void, {} unchecked",
            rows.len(),
            self.via,
            count(|h| *h == Health::Clean),
            count(|h| matches!(h, Health::Void(_))),
            count(|h| *h == Health::Unchecked),
        )];
        for (start, cost, health) in &rows {
            let mut line = format!("perf scene      +{start:<3.0} s ");
            match cost {
                Some(c) => {
                    line.push_str(&format!("{:6.1} ms/frame ({} frames)", c.frame_ms, c.frames));
                    if let Some(gpu) = c.gpu_ms {
                        line.push_str(&format!(" | GPU {gpu:.1}"));
                    }
                    if let (Some([title, hooks, wait, other]), Some(cpu)) = (c.path, c.cpu_ms()) {
                        line.push_str(&format!(" | critical path CPU {cpu:.1} (title {title:.1}, hooks {hooks:.1}, other {other:.1}) + GPU wait {wait:.1}"));
                    }
                }
                None => line.push_str("no frame presented"),
            }
            match health {
                Health::Clean => {}
                Health::Void(why) => line.push_str(&format!(" | VOID: {why}")),
                Health::Unchecked => line.push_str(" | unchecked (no host samples)"),
            }
            out.push(line);
        }
        out
    }

    pub fn json(&self) -> String {
        let num = |v: Option<f64>| v.map_or_else(|| "null".to_owned(), |v| format!("{v:.3}"));
        let rows: Vec<String> = self
            .windows()
            .iter()
            .map(|(start, c, health)| {
                let c = c.as_ref();
                let void = match health {
                    Health::Clean => "false".to_owned(),
                    Health::Void(why) => crate::report::json_quoted(why),
                    Health::Unchecked => "null".to_owned(),
                };
                format!(
                    "{{\"at_s\":{start:.1},\"frames\":{},\"frame_ms\":{},\"gpu_ms\":{},\"path_cpu_ms\":{},\"path_gpu_wait_ms\":{},\"void\":{void}}}",
                    c.map_or(0, |c| c.frames),
                    num(c.map(|c| c.frame_ms)),
                    num(c.and_then(|c| c.gpu_ms)),
                    num(c.and_then(Cost::cpu_ms)),
                    num(c.and_then(|c| c.path).map(|p| p[2])),
                )
            })
            .collect();
        format!("{{\"zero_unix\":{:.3},\"via\":{},\"windows\":[{}]}}", self.zero, crate::report::json_quoted(&self.via), rows.join(","))
    }

    /// The text of a `scene-*.tsv`: `-` is a figure that is not known.
    fn to_tsv(&self) -> String {
        let num = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
        let mut out = format!("Z\t{:.6}\t{}\n", self.zero, self.via);
        for f in &self.frames {
            out.push_str(&format!("F\t{:.6}\t{}\t{}", f.unix, f.number, num(f.gpu_ms)));
            (0..4).for_each(|k| out.push_str(&format!("\t{}", num(f.path.map(|p| p[k])))));
            out.push('\n');
        }
        self.marks.iter().for_each(|(hash, t)| out.push_str(&format!("M\t{t:.6}\t{hash}\n")));
        for s in &self.host {
            out.push_str(&format!("H\t{:.6}\t{:.6}\t{}\t{}\n", s.from, s.to, num(s.others_pct), s.reclaims.map_or_else(|| "-".to_owned(), |r| r.to_string())));
        }
        out
    }

    fn parse_tsv(text: &str) -> Option<Track> {
        let mut t = Track::default();
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let num = |i: usize| number::<f64>(f.get(i).copied());
            match (f[0], num(1)) {
                ("Z", Some(zero)) => (t.zero, t.via) = (zero, f.get(2)?.to_string()),
                ("F", Some(unix)) => {
                    let path = num(4).zip(num(5)).zip(num(6)).zip(num(7)).map(|(((a, b), c), d)| [a, b, c, d]);
                    t.frames.push(Frame { unix, number: number(f.get(2).copied())?, gpu_ms: num(3), path });
                }
                ("M", Some(at)) => t.marks.push((f.get(2)?.to_string(), at)),
                ("H", Some(from)) => t.host.push(HostSample { from, to: num(2)?, others_pct: num(3), reclaims: number(f.get(4).copied()) }),
                _ => return None,
            }
        }
        (t.zero > 0.0 && !t.frames.is_empty()).then_some(t)
    }

    /// The track of a finished run: its newest log's `scene-*.tsv`, or without one its timeline and log.
    pub fn load_dir(dir: &Path) -> Option<Track> {
        let log = crate::rereport::newest_log(dir)?;
        let suffix = log.file_stem()?.to_str()?.strip_prefix("run-")?.to_owned();
        let kept = std::fs::read_to_string(dir.join(format!("scene-{suffix}.tsv"))).ok();
        if let Some(track) = kept.and_then(|text| Track::parse_tsv(&text)) {
            return Some(track);
        }
        let timeline = std::fs::read_to_string(dir.join(format!("queue-timeline-{suffix}.txt"))).ok()?;
        let text = String::from_utf8_lossy(&std::fs::read(&log).ok()?).into_owned();
        // A `VICTORY_FREE_HOOKS` window is not part of the run's perf.
        match crate::free_hooks::find(&text) {
            Some(w) => Track::from_trace(&crate::free_hooks::normal_timeline(&timeline, &w), &text[..w.at]),
            None => Track::from_trace(&timeline, &text),
        }
    }
}

/// `first bind ... hash=H` lines from `zero` on. A hash bound before it has no mark: loading order is not the scene's.
fn first_binds(log: &str, zero: f64) -> Vec<(String, f64)> {
    let mut first: HashMap<&str, f64> = HashMap::new();
    for line in log.lines().filter(|l| l.contains("first bind ")) {
        let hash = line.split_once(" hash=").and_then(|(_, h)| h.split_ascii_whitespace().next());
        if let (Some(hash), Some(t)) = (hash, crate::perf_log::parse_ts(line)) {
            first.entry(hash).or_insert(t);
        }
    }
    let mut out: Vec<(String, f64)> = first.into_iter().filter(|m| m.1 >= zero).map(|(h, t)| (h.to_owned(), t)).collect();
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn path_for(counters: &Path) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    counters.with_file_name(format!("scene{}.tsv", stem.strip_prefix("counters").unwrap_or("")))
}

/// After a run: the critical path (`perf.crit`) and the scene windows from one reading of its trace.
pub fn attach(perf: &mut Perf, timeline: &str, log: &str, snaps: &[Snap], counters: &Path) {
    perf.scene = Track::from_trace(timeline, log);
    let mut splits = HashMap::new();
    if let Some((from, to)) = perf.steady_window {
        let bin = victory_core::critpath::default_path_for(counters);
        (perf.crit, splits) = crate::critpath::lines_and_splits(&bin, from, to, timeline, perf.scene.as_ref().map(|t| t.zero));
    }
    if let Some(track) = &mut perf.scene {
        track.set_paths(&splits);
        track.set_host(snaps, &victory_core::topology::host().p_cores);
        if let Err(why) = std::fs::write(path_for(counters), track.to_tsv()) {
            tracing::warn!(%why, "the scene windows were not kept: a later --vs reads the timeline instead");
        }
    }
}

/// `delta scene` lines: the run in `prev_dir` against `now`.
pub fn vs_lines(prev_dir: &Path, now: &Track) -> Vec<String> {
    match Track::load_dir(prev_dir) {
        Some(prev) => align::lines(&prev, now),
        None => vec![format!("delta scene  : no world or no present trace in {}: nothing to match", prev_dir.display())],
    }
}
