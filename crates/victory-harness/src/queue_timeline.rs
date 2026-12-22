//! The `perf queue` line: where the GPU's idle time between submissions comes
//! from, read from the child's `queue-timeline-*.txt` (`victory_gpu::queue_timeline`).
//!
//! `perf frame` gives GPU busy and idle per frame, and the submitting thread's
//! slot wait, but not which caused which. Over the steady window this joins
//! each graphics submission (`S`) with its command buffers' GPU marks (`G`,
//! needs `VICTORY_GPU_TIMESTAMPS=1`) and splits the gap between one
//! submission's last mark and the next one's first:
//!
//! - **serial**: the next submission had waited for a free ring slot, i.e. for
//!   the previous one to finish; the gap is its wake-up, recording and
//!   `vkQueueSubmit` (what `VICTORY_RING_DEPTH=2` overlaps);
//! - **starved**: it had not waited: the CPU was elsewhere (the title's own
//!   work, a capture on the present thread) and handed nothing over.
//!
//! Plus how often the queue had run dry when a submission arrived (`behind` 0),
//! and on async compute runs the compute lane's GPU time, how much of it ran
//! beside graphics marks, and the cross-lane waits (`overlap`).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

mod anatomy;
pub mod busy;
pub mod head;
/// Sets the ring line of `queue` from the run's `counters-*.json`.
pub fn attach_ring(queue: Option<&mut QueueCost>, counters: &Path, steady_fps: Option<f64>) {
    if let Some(q) = queue {
        q.waits = waits::lines(&std::fs::read_to_string(counters).unwrap_or_default(), steady_fps);
        q.ring = ring::line(&std::fs::read_to_string(counters).unwrap_or_default());
    }
}

pub mod issue;
mod lock;
mod overlap;
mod ring;
mod waits;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QueueCost {
    pub frames: f64,
    pub submits: usize,
    pub lists: usize,
    /// GPU time inside submissions (first to last mark), summed, ms.
    pub span_ms: f64,
    /// Of that, the timed pipeline intervals, ms.
    pub timed_ms: f64,
    pub serial_gap_ms: f64,
    pub starved_gap_ms: f64,
    pub serial_gaps: usize,
    pub starved_gaps: usize,
    /// Submissions handed over with nothing earlier left on the GPU.
    pub dry: usize,
    pub wait_ms: f64,
    /// Over all submissions: our work before the slot wait, and the title's time between calls.
    pub prep_ms: f64,
    pub between_ms: f64,
    /// The same two and the record+submit time, over the submissions that followed a starved gap.
    pub starved_prep_ms: f64,
    pub starved_between_ms: f64,
    pub starved_exec_ms: f64,
    pub exec_ms: Vec<f64>,
    /// The compute lane (async compute runs; `submits` 0 otherwise).
    pub compute: overlap::Overlap,
    /// Submissions with command buffers. Signal-only submits have no GPU marks.
    pub nonempty: usize,
    /// Submissions with GPU marks.
    pub with_gpu: usize,
    /// The title's calls of `ExecuteCommandLists` (`C` lines): how many, and the time its own thread spent inside them, ms.
    pub calls: usize,
    pub call_ms: f64,
    pub call_ms_list: Vec<f64>,
    /// Per submission: the call's own work plus its time in a backlog before the issue started, and the lane-turn wait inside `prep`, ms.
    pub head_ms: f64,
    pub turn_ms: f64,
    /// Whether any submission carried the head/turn fields.
    pub has_head: bool,
    /// Clock-joined decomposition of the idle time and the in-flight replay (`anatomy`).
    pub anatomy: Option<anatomy::Anatomy>,
    /// Where the title's thread spends the call-side half of `ExecuteCommandLists` (`head`).
    pub head_split: Option<head::HeadSplit>,
    /// Inline vs queued issue path and the long heads cut in three (`issue`).
    pub issue_split: Option<issue::IssueSplit>,
    /// The `ring.*` counters read as one line ([`ring`]), set by the caller that has the counters file.
    pub ring: Option<String>,
    /// The `perf waits` and `perf publish` lines (`waits`), from the run's counters.
    pub waits: Vec<String>,
}

/// The file for a counters path (same rule as the child's).
pub fn path_for(counters: &Path) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    let suffix = stem.strip_prefix("counters").unwrap_or("");
    counters.with_file_name(format!("queue-timeline{suffix}.txt"))
}

struct Sub {
    head_us: Option<u64>,
    plan_us: u64,
    entry_us: u64,
    turn_us: u64,
    enter_us: u64,
    wait_us: u64,
    exec_us: u64,
    lists: usize,
    behind: u64,
    prep_us: u64,
    between_us: u64,
}

/// Reads `path` and costs the graphics lane between `t0` and `t1` (Unix s).
/// `frames` is the window's frame count when the file has no presents in it.
pub fn load(path: &Path, t0: f64, t1: f64, frames: Option<f64>) -> Option<QueueCost> {
    let text = std::fs::read_to_string(path).ok()?;
    compute(&text, t0, t1, frames)
}

pub fn compute(text: &str, t0: f64, t1: f64, frames: Option<f64>) -> Option<QueueCost> {
    let (a, b) = ((t0 * 1e6) as u64, (t1 * 1e6) as u64);
    compute_selected(text, frames, |us| (a..=b).contains(&us))
}

/// Select by host entry time. GPU marks can arrive outside the selected
/// windows, so join them by submission value without filtering their clock.
pub(crate) fn compute_selected(text: &str, frames: Option<f64>, selected: impl Fn(u64) -> bool) -> Option<QueueCost> {
    let mut subs: Vec<(u64, Sub)> = Vec::new();
    let mut gpu: HashMap<u64, (u64, u64, u64)> = HashMap::new();
    let mut presents = 0usize;
    let mut calls: Vec<f64> = Vec::new();
    // Both lanes, for the compute lane's overlap (`overlap`).
    let mut lane_subs: [HashSet<u64>; 2] = Default::default();
    let mut lane_gpu: [HashMap<u64, (u64, u64)>; 2] = Default::default();
    let mut waits: Vec<(usize, u64)> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_ascii_whitespace().collect();
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok());
        let lane = match f.get(1).copied() {
            Some("g") => Some(0),
            Some("c") => Some(1),
            _ => None,
        };
        match (f.first().copied(), lane) {
            (Some("S"), Some(l)) if f.len() >= 8 => {
                if let (Some(value), Some(enter_us)) = (num(2), num(3))
                    && selected(enter_us)
                {
                    lane_subs[l].insert(value);
                }
            }
            (Some("G"), Some(l)) if f.len() >= 7 => {
                if let (Some(value), Some(first), Some(last)) = (num(2), num(4), num(5)) {
                    let e = lane_gpu[l].entry(value).or_insert((u64::MAX, 0));
                    e.0 = e.0.min(first);
                    e.1 = e.1.max(last);
                }
            }
            (Some("W"), Some(l)) => {
                if let Some(value) = num(2) {
                    waits.push((l, value));
                }
            }
            _ => {}
        }
        match f.first().copied() {
            Some("S") if f.get(1) == Some(&"g") && f.len() >= 8 => {
                let (Some(value), Some(enter_us)) = (num(2), num(3)) else { continue };
                if !selected(enter_us) {
                    continue;
                }
                let sub = Sub {
                    head_us: num(10),
                    plan_us: num(12).unwrap_or(0),
                    entry_us: num(13).unwrap_or(0),
                    turn_us: num(11).unwrap_or(0),
                    enter_us,
                    wait_us: num(4).unwrap_or(0),
                    exec_us: num(5).unwrap_or(0),
                    lists: num(6).unwrap_or(0) as usize,
                    behind: num(7).unwrap_or(0),
                    prep_us: num(8).unwrap_or(0),
                    between_us: num(9).unwrap_or(0),
                };
                subs.push((value, sub));
            }
            Some("G") if f.get(1) == Some(&"g") && f.len() >= 7 => {
                let (Some(value), Some(first), Some(last), Some(timed)) = (num(2), num(4), num(5), num(6)) else { continue };
                let e = gpu.entry(value).or_insert((u64::MAX, 0, 0));
                e.0 = e.0.min(first);
                e.1 = e.1.max(last);
                e.2 += timed;
            }
            Some("C") if f.len() >= 3 => {
                if let (Some(enter_us), Some(call)) = (num(1), num(2))
                    && selected(enter_us)
                {
                    calls.push(call as f64 / 1e3);
                }
            }
            Some("P") => {
                if num(1).is_some_and(&selected) {
                    presents += 1;
                }
            }
            _ => {}
        }
    }
    if subs.is_empty() {
        return None;
    }
    subs.sort_by_key(|(v, _)| *v);
    let frames = if presents > 0 { presents as f64 } else { frames.unwrap_or(0.0) };
    let compute = overlap::measure([&lane_subs[0], &lane_subs[1]], [&lane_gpu[0], &lane_gpu[1]], &waits);
    let mut q = QueueCost { frames, submits: subs.len(), compute, ..QueueCost::default() };
    q.calls = calls.len();
    q.call_ms = calls.iter().sum();
    q.call_ms_list = calls;
    let mut previous_value: Option<u64> = None;
    let mut previous_end = None;
    let mut waited = false;
    let mut pending = [0.0; 3];
    for &(value, ref s) in &subs {
        q.lists += s.lists;
        q.wait_ms += s.wait_us as f64 / 1e3;
        q.prep_ms += s.prep_us as f64 / 1e3;
        if let Some(h) = s.head_us {
            q.has_head = true;
            q.head_ms += h as f64 / 1e3;
            q.turn_ms += s.turn_us as f64 / 1e3;
        }
        q.between_ms += s.between_us as f64 / 1e3;
        q.exec_ms.push(s.exec_us as f64 / 1e3);
        q.dry += usize::from(s.behind == 0);
        // Signal-only submissions have no command buffers. Bridge them, but
        // never bridge a missing submission or a nonempty one lacking marks.
        if previous_value.and_then(|v| v.checked_add(1)) != Some(value) {
            previous_end = None;
        }
        previous_value = Some(value);
        waited |= s.wait_us > 0;
        pending[0] += s.prep_us as f64 / 1e3;
        pending[1] += s.between_us as f64 / 1e3;
        pending[2] += s.exec_us as f64 / 1e3;
        if s.lists == 0 {
            continue;
        }
        q.nonempty += 1;
        let serial = std::mem::take(&mut waited);
        let [prep, between, exec] = std::mem::take(&mut pending);
        let Some(&(first, last, timed)) = gpu.get(&value) else {
            previous_end = None;
            continue;
        };
        q.with_gpu += 1;
        q.span_ms += last.saturating_sub(first) as f64 / 1e6;
        q.timed_ms += timed as f64 / 1e3;
        let Some(prev_last) = previous_end.replace(last) else { continue };
        let gap = first.saturating_sub(prev_last) as f64 / 1e6;
        if serial {
            q.serial_gap_ms += gap;
            q.serial_gaps += 1;
        } else {
            q.starved_gap_ms += gap;
            q.starved_prep_ms += prep;
            q.starved_between_ms += between;
            q.starved_exec_ms += exec;
            q.starved_gaps += 1;
        }
    }
    let rows: Vec<anatomy::Row> = subs
        .iter()
        .filter(|(_, s)| s.lists > 0)
        .filter_map(|(v, s)| {
            let &(first, last, _) = gpu.get(v)?;
            Some(anatomy::Row { enter_us: s.enter_us, prep_us: s.prep_us, wait_us: s.wait_us, exec_us: s.exec_us, head_us: s.head_us.unwrap_or(s.prep_us).min(s.prep_us), plan_us: s.plan_us, entry_us: s.entry_us, first_ns: first, last_ns: last })
        })
        .collect();
    q.anatomy = anatomy::analyze(&rows, q.frames);
    q.head_split = Some(head::analyze(text, &selected)).filter(|h| h.calls > 0);
    q.issue_split = Some(issue::analyze(text, &selected)).filter(|i| i.inline.subs + i.queued.subs > 0);
    Some(q)
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

impl QueueCost {
    fn per_frame(&self, v: f64) -> String {
        if self.frames >= 1.0 { format!("{:.1}", v / self.frames) } else { "?".to_owned() }
    }

    pub fn lines(&self) -> Vec<String> {
        let n = self.submits.max(1) as f64;
        let mut out = vec![format!(
            "perf queue    {} submits/frame ({:.1} lists) | queue ran dry before {:.0}% of them | record+submit p50 {:.2} ms, slot wait {} ms/frame",
            self.per_frame(self.submits as f64),
            self.lists as f64 / n,
            100.0 * self.dry as f64 / n,
            median(&self.exec_ms),
            self.per_frame(self.wait_ms),
        )];
        if self.calls > 0 {
            let mut c = self.call_ms_list.clone();
            c.sort_by(f64::total_cmp);
            let at = |q: f64| c.get(((c.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
            out.push(format!(
                "perf queue    the title's own thread was inside ExecuteCommandLists {} ms/frame over {} calls (p50 {:.2} / p90 {:.2} / max {:.1} ms per call){}",
                self.per_frame(self.call_ms),
                self.calls,
                at(0.5),
                at(0.9),
                at(1.0),
                if self.has_head {
                    format!(" | per submission before its lane turn: head {} ms/frame (call-side work, backlog, injection), of prep's lane-turn wait {} ms/frame", self.per_frame(self.head_ms), self.per_frame(self.turn_ms))
                } else {
                    String::new()
                },
            ));
        }
        if self.with_gpu == 0 {
            out.push("perf queue    no GPU marks (run with VICTORY_GPU_TIMESTAMPS=1 for gaps between submissions)".to_owned());
            out.extend(self.waits.clone());
            return out;
        }
        out.push(format!(
            "perf queue    GPU in submissions {} ms/frame (timed {}) | gaps between them: {} ms/frame serial (after a slot wait: wake+record+submit, x{}), {} ms/frame starved (nothing handed over, x{}) | GPU marks for {:.0}% of nonempty submissions",
            self.per_frame(self.span_ms),
            self.per_frame(self.timed_ms),
            self.per_frame(self.serial_gap_ms),
            self.serial_gaps,
            self.per_frame(self.starved_gap_ms),
            self.starved_gaps,
            100.0 * self.with_gpu as f64 / self.nonempty.max(1) as f64,
        ));
        if self.prep_ms + self.between_ms > 0.0 {
            out.push(format!(
                "perf queue    who holds the GPU idle: title time between calls {} ms/frame and our prep before the slot wait {} ms/frame (all submits); before starved gaps: title {} + prep {} + record/submit {} ms/frame against {} ms/frame of starved gap",
                self.per_frame(self.between_ms),
                self.per_frame(self.prep_ms),
                self.per_frame(self.starved_between_ms),
                self.per_frame(self.starved_prep_ms),
                self.per_frame(self.starved_exec_ms),
                self.per_frame(self.starved_gap_ms),
            ));
        }
        if let Some(a) = &self.anatomy {
            out.extend(a.lines());
        }
        if let Some(line) = self.head_split.as_ref().and_then(|h| h.line(self.frames)) {
            out.push(line);
        }
        if let Some(line) = self.issue_split.as_ref().and_then(|i| i.line(self.frames)) {
            out.push(line);
        }
        out.extend(self.ring.clone());
        out.extend(self.waits.clone());
        let c = &self.compute;
        if c.submits > 0 {
            out.push(format!(
                "perf queue    compute lane {} submits/frame, GPU {} ms/frame, {} ms/frame beside graphics ({:.0}% overlapped) | {} cross-lane waits/frame",
                self.per_frame(c.submits as f64),
                self.per_frame(c.span_ms),
                self.per_frame(c.beside_ms),
                if c.span_ms > 0.0 { 100.0 * c.beside_ms / c.span_ms } else { 0.0 },
                self.per_frame(c.cross_waits as f64),
            ));
        }
        out
    }

    pub fn json(&self) -> String {
        let pf = |v: f64| if self.frames >= 1.0 { format!("{:.3}", v / self.frames) } else { "null".to_owned() };
        format!(
            "{{\"frames\":{:.1},\"submits\":{},\"lists\":{},\"span_ms_frame\":{},\"timed_ms_frame\":{},\"serial_gap_ms_frame\":{},\"starved_gap_ms_frame\":{},\"serial_gaps\":{},\"starved_gaps\":{},\"dry\":{},\"wait_ms_frame\":{},\"exec_p50_ms\":{:.3},\"nonempty\":{},\"with_gpu\":{},\"compute_submits\":{},\"compute_span_ms_frame\":{},\"compute_beside_ms_frame\":{},\"cross_waits\":{}}}",
            self.frames,
            self.submits,
            self.lists,
            pf(self.span_ms),
            pf(self.timed_ms),
            pf(self.serial_gap_ms),
            pf(self.starved_gap_ms),
            self.serial_gaps,
            self.starved_gaps,
            self.dry,
            pf(self.wait_ms),
            median(&self.exec_ms),
            self.nonempty,
            self.with_gpu,
            self.compute.submits,
            pf(self.compute.span_ms),
            pf(self.compute.beside_ms),
            self.compute.cross_waits
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two frames: value 2 waited for 1 (serial, 1 ms gap), value 3 came late
    /// with nothing queued (starved, 8 ms gap), value 4 was queued behind 3.
    const T: &str = "\
S g 1 1000000 0 500 1 0
G g 1 0 1000000 3000000 1900
S g 2 1003000 2000 800 2 0
G g 2 0 4000000 6000000 2000
G g 2 1 4500000 6500000 1500
P 1004000 1
S g 3 1014000 0 600 1 0
G g 3 0 14500000 15000000 500
S g 4 1014700 0 600 1 1
G g 4 0 15000000 16000000 1000
P 1016000 2
S c 9 1003000 0 1 1 0
";

    #[test]
    fn gaps_split_by_whether_the_next_submission_waited() {
        let q = compute(T, 1.0, 2.0, None).unwrap();
        assert_eq!(q.frames, 2.0);
        assert_eq!(q.submits, 4, "the compute lane is not counted");
        assert_eq!(q.with_gpu, 4);
        assert!((q.serial_gap_ms - 1.0).abs() < 1e-9, "{q:?}");
        assert_eq!(q.serial_gaps, 1);
        // 3 after 2: 14.5 - 6.5 = 8 ms; 4 after 3: 0 ms.
        assert!((q.starved_gap_ms - 8.0).abs() < 1e-9, "{q:?}");
        assert_eq!(q.starved_gaps, 2);
        assert_eq!(q.dry, 3);
        // spans: 2 + 2.5 + 0.5 + 1 ms
        assert!((q.span_ms - 6.0).abs() < 1e-9, "{q:?}");
        let lines = q.lines().join("\n");
        assert!(lines.contains("2.0 submits/frame"), "{lines}");
        assert!(lines.contains("0.5 ms/frame serial"), "{lines}");
        assert!(lines.contains("4.0 ms/frame starved"), "{lines}");
        assert!(lines.contains("compute lane 0.5 submits/frame, GPU 0.0 ms/frame"), "compute 9 has no marks: {lines}");
    }

    #[test]
    fn prep_and_between_fields_are_read_when_present_and_optional_when_not() {
        let t = "S g 1 1000000 0 100 1 0 300 900\nG g 1 0 1000 2000 1\nS g 2 1100000 0 100 1 0 2500 40000\nG g 2 0 9000000 9001000 1\n";
        let q = compute(t, 1.0, 2.0, Some(1.0)).unwrap();
        assert!((q.prep_ms - 2.8).abs() < 1e-9 && (q.between_ms - 40.9).abs() < 1e-9, "{q:?}");
        // only the second submission follows a starved gap
        assert!((q.starved_between_ms - 40.0).abs() < 1e-9 && (q.starved_prep_ms - 2.5).abs() < 1e-9, "{q:?}");
        assert!(q.lines().join("\n").contains("title time between calls 40.9 ms/frame"));
        let old = compute(T, 1.0, 2.0, None).unwrap();
        assert_eq!((old.prep_ms, old.between_ms), (0.0, 0.0));
    }

    #[test]
    fn the_compute_lane_line_measures_time_beside_graphics() {
        let t = format!("{T}G c 9 0 5000000 7000000 2000\nW c 9 2 0\n");
        let q = compute(&t, 1.0, 2.0, None).unwrap();
        assert_eq!(q.submits, 4);
        // Compute 5..7 ms beside graphics 4..6.5 ms: 1.5 ms of 2.
        assert!((q.compute.beside_ms - 1.5).abs() < 1e-9, "{q:?}");
        let lines = q.lines().join("\n");
        assert!(lines.contains("compute lane 0.5 submits/frame, GPU 1.0 ms/frame, 0.8 ms/frame beside graphics (75% overlapped) | 0.5 cross-lane waits/frame"), "{lines}");
        assert!(q.json().contains("\"compute_submits\":1,"), "{}", q.json());
    }

    #[test]
    fn outside_the_window_is_ignored_and_no_marks_is_said() {
        let only_s = "S g 1 5000000 10 100 1 0\n";
        assert!(compute(only_s, 1.0, 2.0, None).is_none());
        let q = compute(only_s, 4.0, 6.0, Some(1.0)).unwrap();
        assert!(q.lines()[1].contains("no GPU marks"));
    }

    #[test]
    fn gaps_bridge_only_signal_submissions() {
        let t = "S g 1 1010000 0 100 1 0\nG g 1 0 0 1000000 1000\n\
                 S g 2 1020000 0 100 0 0 200 300\nS g 3 1030000 0 100 0 0 100 200\n\
                 S g 4 1040000 0 100 1 0 100 100\nG g 4 0 3000000 4000000 1000\n";
        let q = compute(t, 1.0, 2.0, Some(1.0)).unwrap();
        assert_eq!((q.submits, q.nonempty, q.with_gpu), (4, 2, 2));
        assert_eq!((q.starved_gaps, q.starved_gap_ms, q.starved_prep_ms), (1, 2.0, 0.4));
        assert!(q.lines()[1].contains("100% of nonempty"));
        let waited = t.replace("1020000 0", "1020000 100");
        assert_eq!(compute(&waited, 1.0, 2.0, None).unwrap().serial_gap_ms, 2.0);
        for broken in [t.replace("100 0 0 200", "100 1 0 200"), t.replace("S g 3", "S g 9")] {
            assert_eq!(compute(&broken, 1.0, 2.0, None).unwrap().starved_gaps, 0);
        }
    }

    #[test]
    fn the_path_follows_the_counters_suffix() {
        assert_eq!(path_for(Path::new("/o/counters-1-1.json")), Path::new("/o/queue-timeline-1-1.txt"));
    }
}
