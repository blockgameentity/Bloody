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

/// The lines for a run: the trace at `bin` over the steady window `[from_s, to_s]` (Unix s), joined with
/// the run's queue timeline text for the GPU's busy time. Empty when there is no usable trace.
pub fn perf_lines(bin: &Path, from_s: f64, to_s: f64, timeline: &str) -> Vec<String> {
    lines_and_splits(bin, from_s, to_s, timeline, None).0
}

/// [`perf_lines`], and from the same reading of the trace (it is over 1 GB) the split of every frame presented after
/// `splits_from` (Unix s), by frame number.
pub fn lines_and_splits(bin: &Path, from_s: f64, to_s: f64, timeline: &str, splits_from: Option<f64>) -> (Vec<String>, HashMap<u64, Split>) {
    let Some(trace) = std::fs::read(bin).ok().and_then(|b| file::parse(&b)) else { return Default::default() };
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

/// `victory-soak --critpath DIR [--frames N]`: reads the newest trace in `DIR` (and its queue timeline) and prints
/// the analysis; `--frames N` also lists the first N frames.
pub fn offline(args: &[String]) -> anyhow::Result<()> {
    let target = PathBuf::from(args.get(1).ok_or_else(|| anyhow::anyhow!("usage: victory-soak --critpath DIR|FILE [--frames N]"))?);
    let bin = if target.is_dir() { newest_in(&target).ok_or_else(|| anyhow::anyhow!("no critpath-*.bin in {}", target.display()))? } else { target };
    let per_frame: usize = args.iter().position(|a| a == "--frames").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0);
    let trace = file::parse(&std::fs::read(&bin)?).ok_or_else(|| anyhow::anyhow!("{} is not a critpath file", bin.display()))?;
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    if let (Some(th), Some(f), Some(t)) = (arg("--events"), arg("--from"), arg("--to")) {
        events::lines(&trace, th, f, t).iter().for_each(|l| println!("{l}"));
        return Ok(());
    }
    let name = bin.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = name.strip_prefix("critpath").and_then(|s| s.strip_suffix(".bin")).unwrap_or("");
    let timeline = std::fs::read_to_string(bin.with_file_name(format!("queue-timeline{suffix}.txt"))).unwrap_or_default();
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
