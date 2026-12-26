//! `victory-soak --critpath DIR` and the `perf crit` lines: what bounds the frame, from a
//! `VICTORY_CRIT_PATH=1` run's `critpath-*.bin` (`victory_core::critpath`).
//!
//! For each frame in the steady window, [`walk`] starts at the title's present and goes back along the
//! chain of waits to the previous present, charging every stretch to a thread and a category: title code,
//! our hooks (by family), waiting on the GPU (split into GPU busy / idle with the queue timeline), the
//! wake latency of a signal, sleeps and timeouts, and waits no waker was seen for. The charges add up to
//! the frame's length, so the split says what a cut can shorten.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_core::critpath::event::{Event, Kind};
use victory_core::critpath::file::{self, Trace};

mod events;
mod fault;
mod mmap;
mod model;
mod render;
mod rows;
mod spins;
mod split;
mod splits;
mod stall;
#[cfg(test)]
mod tests;
mod walk;

pub use mmap::{Holders, Row as HolderRow};
pub use model::Model;
pub use spins::SpinWho;
pub use splits::{Split, split_of};
pub use walk::{FramePath, Walker};

/// What to analyze.
#[derive(Default, Debug, Clone)]
pub struct Opts {
    /// Frames whose present is inside `[from, to]` (trace ns); the second half of the run when unset.
    pub window: Option<(u64, u64)>,
    /// GPU busy intervals, trace ns (sorted, merged); empty = no GPU timeline.
    pub gpu_busy: Vec<(u64, u64)>,
    /// A frame longer than this is a stall or a pause, not a steady frame, and is left out.
    pub max_frame_ns: u64,
}

pub struct Analysis {
    pub model: Model,
    pub frames: Vec<FramePath>,
    pub gpu_timeline: bool,
    /// Stretches of the path of [`stall::STALL_NS`] or more, in frame order.
    pub stalls: Vec<stall::Stall>,
    gpu_wait_families: Vec<u16>,
    hle_families: Vec<u16>,
}

/// Family names that are waits on the GPU's progress (a ring slot, a timeline value, a fence).
const GPU_WAIT_FAMILIES: [&str; 3] = ["slot_wait", "timeline_wait", "fence_block"];
/// A longer frame is a stall or a pause, unless [`Opts::max_frame_ns`] says otherwise.
const MAX_FRAME_NS: u64 = 2_000_000_000;

/// Walks every steady frame of `trace`. `None` when it holds fewer than two presents.
pub fn analyze(trace: &Trace, opts: &Opts) -> Option<Analysis> {
    let model = Model::build(trace);
    let (first, last) = (model.presents.first()?.0, model.presents.last()?.0);
    if model.presents.len() < 2 {
        return None;
    }
    let (from, to) = opts.window.unwrap_or(((first + last) / 2, last));
    let max_frame = if opts.max_frame_ns == 0 { MAX_FRAME_NS } else { opts.max_frame_ns };
    let gpu_wait_families: Vec<u16> = model.families.iter().filter(|(_, n)| GPU_WAIT_FAMILIES.contains(&n.as_str())).map(|(i, _)| *i).collect();
    let hle_families: Vec<u16> = model.families.iter().filter(|(_, n)| n.starts_with("hle.")).map(|(i, _)| *i).collect();
    let walker = Walker { model: &model, gpu_busy: &opts.gpu_busy, gpu_wait_families: &gpu_wait_families, hle_families: &hle_families };
    let frames: Vec<FramePath> = model
        .presents
        .windows(2)
        .filter(|w| w[1].0 >= from && w[1].0 <= to && w[1].0 - w[0].0 <= max_frame)
        .map(|w| walker.frame(w[1].1, w[1].2, w[1].0, w[0].0))
        .collect();
    let gpu_timeline = !opts.gpu_busy.is_empty();
    let stalls = stall::find(&frames, stall::STALL_NS);
    Some(Analysis { model, frames, gpu_timeline, stalls, gpu_wait_families, hle_families })
}

/// Merges overlapping intervals (and sorts them).
pub fn merge(mut iv: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    iv.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(iv.len());
    for (s, e) in iv {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// The newest `critpath-*.bin` in a directory.
pub fn newest_in(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.starts_with("critpath") && n.ends_with(".bin")
        })
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .map(|e| e.path())
}

/// The trace at `bin`, with only the events `keep` wants (`file::read`).
fn load(bin: &Path, keep: impl FnMut(u64, &Event) -> bool) -> Option<file::Trace> {
    file::read(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(bin).ok()?), keep)
}

/// Events this long before and after a window are read too: the waits, wakers and checkpoints its first and last frames reach.
const MARGIN_NS: u64 = 2_000_000_000;

/// Whether the walk of a frame in `windows` can ask for `e`. Presents are all kept: they say where frames begin.
fn near(windows: &[(u64, u64)], e: &Event) -> bool {
    let begin = match e.kind() {
        Some(Kind::Present) => return true,
        Some(Kind::Wait | Kind::Sched | Kind::Sleep | Kind::Spin | Kind::Span | Kind::Block) => e.a.min(e.t),
        _ => e.t,
    };
    windows.iter().any(|&(from, to)| e.t.saturating_add(MARGIN_NS) >= from && begin <= to.saturating_add(MARGIN_NS))
}

/// The lines for a run: the trace at `bin` over the steady window `[from_s, to_s]` (Unix s), joined with
/// the run's queue timeline text for the GPU's busy time. Empty when there is no usable trace.
pub fn perf_lines(bin: &Path, from_s: f64, to_s: f64, timeline: &str) -> Vec<String> {
    lines_and_splits(bin, from_s, to_s, timeline, None).0
}

/// [`perf_lines`], and from the same reading of the trace (it is over 1 GB) the split of every frame presented after
/// `splits_from` (Unix s), by frame number.
pub fn lines_and_splits(bin: &Path, from_s: f64, to_s: f64, timeline: &str, splits_from: Option<f64>) -> (Vec<String>, HashMap<u64, Split>) {
    let Some(trace) = load(bin, |_, _| true) else { return Default::default() };
    let to_ns = |s: f64| ((s * 1e6) as i64 - trace.origin_unix_us as i64).max(0) as u64 * 1000;
    let opts = Opts {
        window: Some((to_ns(from_s), to_ns(to_s))),
        gpu_busy: gpu_busy(timeline, trace.origin_unix_us),
        ..Opts::default()
    };
    let analysis = analyze(&trace, &opts);
    let splits = analysis.as_ref().zip(splits_from).map(|(a, from)| a.splits(&opts.gpu_busy, to_ns(from))).unwrap_or_default();
    let lines = match analysis {
        Some(a) if !a.frames.is_empty() => {
            let mut lines = a.lines(10);
            lines.extend(mmap::load(bin).map(|c| a.mmap_lines(&c, 8)).unwrap_or_default());
            lines
        }
        Some(_) => vec!["perf crit     no whole frame (present to present) inside the steady window".to_owned()],
        None => vec!["perf crit     the trace holds fewer than two presents".to_owned()],
    };
    (lines, splits)
}

/// GPU busy intervals in trace ns from a queue timeline (empty when it has no GPU marks to join).
pub fn gpu_busy(timeline: &str, origin_unix_us: u64) -> Vec<(u64, u64)> {
    let iv = crate::queue_timeline::busy::intervals_unix_us(timeline);
    merge(iv.into_iter().map(|(s, e)| (s.saturating_sub(origin_unix_us) * 1000, e.saturating_sub(origin_unix_us) * 1000)).collect())
}

/// `5:20,65:70` (seconds) as spans of trace ns, counted from `zero_ns`; `None` when a part is not `from:to` with from < to.
fn parse_windows(text: &str, zero_ns: i64) -> Option<Vec<(u64, u64)>> {
    let at = |s: &str| s.trim().parse::<f64>().ok().map(|s| (zero_ns + (s * 1e9) as i64).max(0) as u64);
    text.split(',').map(|w| w.split_once(':').and_then(|(a, b)| Some((at(a)?, at(b)?))).filter(|(a, b)| a < b)).collect()
}

/// The first world frame of the run (the `Z` line of its `scene-*.tsv`), Unix s.
fn scene_zero(tsv: &str) -> Option<f64> {
    tsv.lines().find_map(|l| l.strip_prefix("Z\t"))?.split('\t').next()?.parse().ok()
}

impl Analysis {
    /// Walks the frames presented inside any of `windows` (trace ns) in place of the ones held.
    fn rewindow(&mut self, windows: &[(u64, u64)], gpu_busy: &[(u64, u64)]) {
        let walker = Walker { model: &self.model, gpu_busy, gpu_wait_families: &self.gpu_wait_families, hle_families: &self.hle_families };
        let inside = |t: u64| windows.iter().any(|&(from, to)| t >= from && t < to);
        let frames = self.model.presents.windows(2).filter(|w| inside(w[1].0) && w[1].0 - w[0].0 <= MAX_FRAME_NS);
        self.frames = frames.map(|w| walker.frame(w[1].1, w[1].2, w[1].0, w[0].0)).collect();
        self.stalls = stall::find(&self.frames, stall::STALL_NS);
    }
}

/// Prints the analysis of the frames in `windows`, by role and, with `threads`, by thread.
fn window_lines(trace: &file::Trace, windows: &[(u64, u64)], timeline: &str, text: &str, threads: bool) -> anyhow::Result<()> {
    let busy = gpu_busy(timeline, trace.origin_unix_us);
    // Nothing is walked by `analyze`: `rewindow` walks the frames.
    let mut a = analyze(trace, &Opts { window: Some((u64::MAX, u64::MAX)), ..Opts::default() }).ok_or_else(|| anyhow::anyhow!("the trace holds fewer than two presents"))?;
    a.gpu_timeline = !busy.is_empty();
    a.rewindow(windows, &busy);
    println!("window        {text} s from the first world frame");
    if a.frames.is_empty() {
        println!("perf crit     no whole frame in the window");
        return Ok(());
    }
    a.lines(10).iter().for_each(|l| println!("{l}"));
    if threads {
        a.model.threads.iter_mut().for_each(|t| t.role = t.name.clone());
        println!("window        {text} s, by thread");
        a.lines(10).iter().for_each(|l| println!("{l}"));
    }
    Ok(())
}

/// `victory-soak --critpath DIR [--frames N] [--window A:B[,C:D]]... [--threads]`: reads the newest trace in `DIR` (and
/// its queue timeline) and prints the analysis; `--frames N` also lists the first N frames. Each `--window` prints one
/// analysis over its spans in place of the second half of the run, in seconds from the first world frame (the clock of
/// the `perf scene` lines); `--threads` prints each again with a row per thread, not per role.
pub fn offline(args: &[String]) -> anyhow::Result<()> {
    let target = PathBuf::from(args.get(1).ok_or_else(|| anyhow::anyhow!("usage: victory-soak --critpath DIR|FILE [--frames N] [--window A:B[,C:D]]... [--threads]"))?);
    let bin = if target.is_dir() { newest_in(&target).ok_or_else(|| anyhow::anyhow!("no critpath-*.bin in {}", target.display()))? } else { target };
    let per_frame: usize = args.iter().position(|a| a == "--frames").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0);
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = name.strip_prefix("critpath").and_then(|s| s.strip_suffix(".bin")).unwrap_or("");
    let timeline = std::fs::read_to_string(bin.with_file_name(format!("queue-timeline{suffix}.txt"))).unwrap_or_default();
    let not_one = || anyhow::anyhow!("{} is not a critpath file", bin.display());
    let asked: Vec<&String> = args.iter().zip(args.iter().skip(1)).filter(|(k, _)| *k == "--window").map(|(_, v)| v).collect();
    if !asked.is_empty() {
        let tsv = bin.with_file_name(format!("scene{suffix}.tsv"));
        let zero = std::fs::read_to_string(&tsv).ok().and_then(|t| scene_zero(&t)).ok_or_else(|| anyhow::anyhow!("no first world frame in {}", tsv.display()))?;
        for text in asked {
            let windows = |origin: u64| parse_windows(text, ((zero * 1e6) as i64 - origin as i64) * 1000);
            anyhow::ensure!(windows(0).is_some(), "--window takes A:B[,C:D] in seconds, not {text}");
            // Each window reads the file again: what is held is its own events, not the run's.
            let mut spans = None;
            let trace = load(&bin, |origin, e| near(spans.get_or_insert_with(|| windows(origin).unwrap_or_default()), e)).ok_or_else(not_one)?;
            window_lines(&trace, &windows(trace.origin_unix_us).unwrap_or_default(), &timeline, text, args.iter().any(|a| a == "--threads"))?;
        }
        return Ok(());
    }
    let trace = load(&bin, |_, _| true).ok_or_else(not_one)?;
    if let (Some(th), Some(f), Some(t)) = (arg("--events"), arg("--from"), arg("--to")) {
        events::lines(&trace, th, f, t).iter().for_each(|l| println!("{l}"));
        return Ok(());
    }
    let opts = Opts { gpu_busy: gpu_busy(&timeline, trace.origin_unix_us), ..Opts::default() };
    println!("critpath      {} ({} events, {} threads, {} lost)", bin.display(), trace.event_count(), trace.threads.len(), trace.lost());
    match analyze(&trace, &opts) {
        Some(a) if !a.frames.is_empty() => {
            for line in a.lines(10) {
                println!("{line}");
            }
            if let Some(census) = mmap::load(&bin) {
                a.mmap_lines(&census, 12).iter().for_each(|l| println!("{l}"));
            }
            for line in a.frame_lines(per_frame) {
                println!("{line}");
            }
        }
        _ => println!("perf crit     no whole frame in the steady window (presents are the `P` marks of the title's Present)"),
    }
    Ok(())
}

pub(crate) fn mean(v: &[u64]) -> f64 {
    v.iter().sum::<u64>() as f64 / v.len().max(1) as f64
}
