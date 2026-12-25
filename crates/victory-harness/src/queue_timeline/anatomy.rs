//! Where a frame's GPU idle time comes from, and what deeper pipelining could recover.
//!
//! `perf queue` splits a gap between two submissions into *serial* (the next one had
//! waited for a ring slot) and *starved* (it had not). That cannot say whether a starved
//! gap is the title thinking, our own path (hold, lane turn, injection, recording), or the
//! wake after a slot wait, and a sum of per-submission `prep` over several threads
//! (`prep` counts a held submission's whole wait in the backlog) is not a time on any
//! one clock. This module puts both clocks on one axis and decomposes each gap along the
//! submission that ended it:
//!
//! - **title**: the gap before that submission's `ExecuteCommandLists` call (nothing had
//!   been handed to us: the title's own CPU work, or its wait for a fence we told);
//! - **ours**: from the call to `vkQueueSubmit`'s return: `prep` (publish, hold, lane turn,
//!   injection), the slot `wait` and `exec` (record + submit);
//! - **latency**: the driver and GPU between the submit and the first GPU mark.
//!
//! **Clock join.** Host times are Unix us; GPU marks are the device's ns. A submission
//! that waited for a ring slot woke when the GPU finished the submission `depth` back, so
//! `wake - last_mark(k - depth)` is the clock offset plus the wake latency. The depth is
//! the one whose residuals are tightest (the right one has an IQR of a fraction of a ms,
//! a wrong one several ms), the offset the median per 5 s bucket (the clocks drift a few
//! ppm).
//!
//! **Run-ahead.** For a gap that was the title's, what the title did after its last call
//! returned: the GPU work still queued at that moment (`backlog`) against the time until
//! its next call (`think`). A queue that is nearly empty when the title returns is a
//! title that was held in our slot wait until the GPU was nearly done, then needed
//! `think` more ms of its own CPU work before it could hand over the next burst.
//!
//! **Replay.** The same submissions replayed with `K` allowed in flight instead of the
//! run's depth, holding the title's think times, our record+submit times and each
//! submission's GPU span fixed. `K` = the run's depth reproduces the measured frame time
//! (the fit); larger `K` is the frame time if the title's call returned without waiting
//! for the GPU. It ignores the title's own fence waits (which a deeper queue would also
//! shorten), so it is the optimistic bound of that change, never below the GPU busy time.

/// One graphics submission with command buffers and GPU marks, in issue order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub enter_us: u64,
    pub prep_us: u64,
    pub wait_us: u64,
    pub exec_us: u64,
    /// Of `prep_us`: the part before the lane-turn wait began (the call's own work, a hold or a backlog);
    /// the rest is the lane turn (a timeline that predates the field counts all of `prep` as before the turn).
    pub head_us: u64,
    /// Of `head_us`: call to the ticket being planned (the call's own work), and call to `issue` being entered (so
    /// `entry - plan` is a hold, a backlog or the release worker, `head - entry` the issue prologue).
    pub plan_us: u64,
    pub entry_us: u64,
    /// First and last GPU mark, device ns.
    pub first_ns: u64,
    pub last_ns: u64,
}

impl Row {
    fn ready_us(&self) -> f64 {
        (self.enter_us + self.prep_us) as f64
    }
    fn wake_us(&self) -> f64 {
        (self.enter_us + self.prep_us + self.wait_us) as f64
    }
    fn submitted_us(&self) -> f64 {
        (self.enter_us + self.prep_us + self.wait_us + self.exec_us) as f64
    }
    fn span_us(&self) -> f64 {
        self.last_ns.saturating_sub(self.first_ns) as f64 / 1e3
    }
}

/// Ring depths tried for the clock join: up to the largest ring (`VICTORY_RING_DEPTH` 16). Until 2026-12-25 it stopped at 4: a
/// ring of 16 was joined 8 ms off, which moved the GPU's wait for our recording to "queued".
const DEPTHS: std::ops::RangeInclusive<usize> = 1..=16;
/// A slot wait shorter than this is not a wake-up.
const MIN_WAIT_US: u64 = 500;
/// Calibration bucket, Unix us.
const BUCKET_US: u64 = 5_000_000;
/// Gaps shorter than this are noise of the clock join.
const GAP_FLOOR_US: f64 = 2_000.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Anatomy {
    pub frames: f64,
    /// The ring depth the clock join found (0 = no slot waits to join with).
    pub depth: usize,
    pub busy_ms: f64,
    /// Idle between consecutive submissions, split (ms, summed over the window).
    pub gap_ms: f64,
    pub title_ms: f64,
    pub prep_ms: f64,
    /// Of `prep_ms`: before the lane turn (call-side work, hold, backlog) and the lane turn itself.
    pub head_ms: f64,
    pub turn_ms: f64,
    /// Of `head_ms`: the call's own work, time queued (hold, backlog, worker wake) and the issue prologue.
    pub call_ms: f64,
    pub queued_ms: f64,
    pub prologue_ms: f64,
    pub wait_ms: f64,
    pub exec_ms: f64,
    pub latency_ms: f64,
    /// Title-late gaps over 2 ms: how many, and the run-ahead each left (ms).
    pub late_gaps: usize,
    pub backlog_p50_ms: f64,
    pub backlog_p90_ms: f64,
    pub think_p50_ms: f64,
    pub think_p90_ms: f64,
    /// `(K, ms per frame)`; `K` 0 = unlimited.
    pub replay: Vec<(usize, f64)>,
    /// Whether the title's next call follows the GPU or its own clock (`lock`).
    pub lock: Option<super::lock::Lock>,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted.get(((sorted.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0)
}

/// Residuals `wake - last_mark(k - depth)` (ns) of the rows that really waited.
fn residuals(rows: &[Row], depth: usize) -> Vec<(u64, f64)> {
    rows.iter()
        .enumerate()
        .filter(|(k, r)| *k >= depth && r.wait_us > MIN_WAIT_US)
        .map(|(k, r)| (r.enter_us, r.wake_us() * 1e3 - rows[k - depth].last_ns as f64))
        .collect()
}

/// The ring depth and the clock offset per bucket (`bucket -> unix_ns - gpu_ns`).
pub(super) fn calibrate(rows: &[Row]) -> Option<(usize, std::collections::BTreeMap<u64, f64>)> {
    let iqr = |depth: usize| {
        let mut r: Vec<f64> = residuals(rows, depth).into_iter().map(|(_, x)| x).collect();
        if r.len() < 16 {
            return None;
        }
        r.sort_by(f64::total_cmp);
        Some(percentile(&r, 0.75) - percentile(&r, 0.25))
    };
    let depth = DEPTHS.filter_map(|d| iqr(d).map(|i| (d, i))).min_by(|a, b| a.1.total_cmp(&b.1))?.0;
    let mut by_bucket: std::collections::BTreeMap<u64, Vec<f64>> = Default::default();
    for (enter, x) in residuals(rows, depth) {
        by_bucket.entry(enter / BUCKET_US).or_default().push(x);
    }
    let offsets = by_bucket
        .into_iter()
        .filter(|(_, v)| v.len() >= 4)
        .map(|(b, mut v)| {
            v.sort_by(f64::total_cmp);
            (b, percentile(&v, 0.25))
        })
        .collect();
    Some((depth, offsets))
}

pub(super) fn offset_at(offsets: &std::collections::BTreeMap<u64, f64>, enter_us: u64) -> Option<f64> {
    let b = enter_us / BUCKET_US;
    [b, b.wrapping_sub(1), b + 1].iter().find_map(|k| offsets.get(k).copied())
}

/// The frame time (ms per frame) with at most `k` submissions in flight (`0` = unlimited).
pub fn replay(rows: &[Row], k: usize, frames: f64) -> f64 {
    if rows.is_empty() || frames <= 0.0 {
        return 0.0;
    }
    let mut end: Vec<f64> = Vec::with_capacity(rows.len());
    let (mut t_sub_prev, mut gpu_prev, mut prev_obs) = (0.0f64, 0.0f64, rows[0].submitted_us());
    for (i, r) in rows.iter().enumerate() {
        let think = if i == 0 { 0.0 } else { (r.ready_us() - prev_obs).max(0.0) };
        let ready = t_sub_prev + think;
        let wake = if k == 0 || i < k { ready } else { ready.max(end[i - k]) };
        let submitted = wake + r.exec_us as f64;
        let start = submitted.max(gpu_prev);
        let finish = start + r.span_us();
        end.push(finish);
        (t_sub_prev, gpu_prev, prev_obs) = (submitted, finish, r.submitted_us());
    }
    end.last().copied().unwrap_or(0.0) / 1e3 / frames
}

/// Analyses `rows` (issue order). `None` with fewer than two rows.
pub fn analyze(rows: &[Row], frames: f64) -> Option<Anatomy> {
    if rows.len() < 2 || frames < 1.0 {
        return None;
    }
    let mut a = Anatomy { frames, ..Anatomy::default() };
    a.busy_ms = rows.iter().map(Row::span_us).sum::<f64>() / 1e3;
    let mut ks = vec![1usize, 2, 3, 4, 8, 16, 0];
    if let Some((depth, offsets)) = calibrate(rows) {
        a.depth = depth;
        if !ks.contains(&depth) {
            ks.push(depth);
        }
        decompose(rows, &offsets, &mut a);
    }
    ks.sort_unstable();
    a.replay = ks.into_iter().map(|k| (k, replay(rows, k, frames))).collect();
    Some(a)
}

fn decompose(rows: &[Row], offsets: &std::collections::BTreeMap<u64, f64>, a: &mut Anatomy) {
    let at = |r: &Row, ns: u64| offset_at(offsets, r.enter_us).map(|o| (ns as f64 + o) / 1e3);
    // Submissions by the time their call returned, for the run-ahead of a title-late gap.
    let mut returns: Vec<(f64, f64)> = Vec::new();
    for r in rows {
        if let Some(end) = at(r, r.last_ns) {
            returns.push((r.submitted_us(), end));
        }
    }
    returns.sort_by(|x, y| x.0.total_cmp(&y.0));
    let ends: Vec<Option<f64>> = rows.iter().map(|r| at(r, r.last_ns)).collect();
    let mut late: Vec<(usize, f64, f64)> = Vec::new();
    let (mut backlog, mut think) = (Vec::new(), Vec::new());
    for (row, pair) in rows.windows(2).enumerate() {
        let (prev, next) = (&pair[0], &pair[1]);
        let (Some(prev_end), Some(start)) = (at(prev, prev.last_ns), at(next, next.first_ns)) else { continue };
        let gap = start - prev_end;
        if gap <= 0.0 {
            continue;
        }
        // The gap, walked backwards from the next submission's first mark.
        let title = (next.enter_us as f64 - prev_end).clamp(0.0, gap);
        let mut t = prev_end + title;
        let mut take = |until: f64| {
            let d = (until.min(start) - t).max(0.0);
            t += d;
            d
        };
        let prep = take(next.ready_us());
        // The head comes first inside prep, then the lane turn: only the turn is ours to shorten by ordering.
        let head = prep.min(next.head_us as f64);
        let wait = take(next.wake_us());
        let exec = take(next.submitted_us());
        let latency = (start - t).max(0.0);
        a.gap_ms += gap / 1e3;
        a.title_ms += title / 1e3;
        a.prep_ms += prep / 1e3;
        a.head_ms += head / 1e3;
        a.turn_ms += (prep - head) / 1e3;
        // Within the head, in order: the call's own work, then queued, then the prologue; the gap may have started
        // inside any of them, so each takes what of it fell into the gap (counted from the head's end).
        let prologue = head.min(next.head_us.saturating_sub(next.entry_us) as f64);
        let queued = (head - prologue).min(next.entry_us.saturating_sub(next.plan_us) as f64);
        a.prologue_ms += prologue / 1e3;
        a.queued_ms += queued / 1e3;
        a.call_ms += (head - prologue - queued) / 1e3;
        a.wait_ms += wait / 1e3;
        a.exec_ms += exec / 1e3;
        a.latency_ms += latency / 1e3;
        if title > GAP_FLOOR_US {
            // The last call that returned before the next one came.
            let i = returns.partition_point(|(ret, _)| *ret <= next.enter_us as f64);
            if let Some(&(ret, end)) = i.checked_sub(1).and_then(|i| returns.get(i)) {
                backlog.push((end - ret) / 1e3);
                think.push((next.enter_us as f64 - ret) / 1e3);
                late.push((row + 1, next.enter_us as f64, ret));
            }
        }
    }
    a.late_gaps = think.len();
    a.lock = super::lock::scan(&ends, &late);
    backlog.sort_by(f64::total_cmp);
    think.sort_by(f64::total_cmp);
    a.backlog_p50_ms = percentile(&backlog, 0.5);
    a.backlog_p90_ms = percentile(&backlog, 0.9);
    a.think_p50_ms = percentile(&think, 0.5);
    a.think_p90_ms = percentile(&think, 0.9);
}

impl Anatomy {
    fn pf(&self, v: f64) -> String {
        format!("{:.1}", v / self.frames)
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.depth > 0 && self.gap_ms > 0.0 {
            out.push(format!(
                "perf queue    anatomy: GPU busy {} + idle {} ms/frame (ring depth {} found by the clock join); idle = title {} (nothing handed over) + our path {} (prep/hold/turn {} = before the turn {} + lane turn {}, slot wait {}, record+submit {}) + driver latency {}",
                self.pf(self.busy_ms),
                self.pf(self.gap_ms),
                self.depth,
                self.pf(self.title_ms),
                self.pf(self.prep_ms + self.wait_ms + self.exec_ms),
                self.pf(self.prep_ms),
                self.pf(self.head_ms),
                self.pf(self.turn_ms),
                self.pf(self.wait_ms),
                self.pf(self.exec_ms),
                self.pf(self.latency_ms),
            ));
            out.push(format!(
                "perf queue    before the turn, ms/frame of gap: the call's own work {}, queued (hold, backlog, release worker) {}, issue prologue {}",
                self.pf(self.call_ms),
                self.pf(self.queued_ms),
                self.pf(self.prologue_ms),
            ));
            out.push(format!(
                "perf queue    run-ahead: before {} title-late gaps the GPU still had p50 {:.1} / p90 {:.1} ms queued when the title's last call returned, and its next call came p50 {:.1} / p90 {:.1} ms later",
                self.late_gaps, self.backlog_p50_ms, self.backlog_p90_ms, self.think_p50_ms, self.think_p90_ms,
            ));
        }
        if let Some(l) = &self.lock {
            out.push(l.line());
        }
        if !self.replay.is_empty() {
            let cells: Vec<String> = self
                .replay
                .iter()
                .map(|(k, ms)| format!("K={} {:.0}{}", if *k == 0 { "inf".to_owned() } else { k.to_string() }, ms, if *k == self.depth { " (run)" } else { "" }))
                .collect();
            out.push(format!(
                "perf queue    replay ms/frame by submissions allowed in flight (title think, record+submit and GPU spans held; optimistic): {} | GPU busy floor {}",
                cells.join(", "),
                self.pf(self.busy_ms),
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A title that thinks `think_us` after each burst of `burst` submissions of `gpu_us` GPU each,
    /// against a ring of `depth`: the closed form of the frame time the replay must reproduce.
    fn trace(depth: usize, burst: usize, bursts: usize, think_us: u64, gpu_us: u64) -> Vec<Row> {
        let mut rows = Vec::new();
        let mut ends: Vec<u64> = Vec::new();
        let (mut t, mut gpu_end) = (1_000_000u64, 0u64);
        for b in 0..bursts {
            if b > 0 {
                t += think_us;
            }
            for _ in 0..burst {
                let i = rows.len();
                let (enter, prep) = (t, 0);
                let wake = if i >= depth { enter.max(ends[i - depth]) } else { enter };
                let submitted = wake + 100;
                let start = submitted.max(gpu_end);
                // Spans vary, as real ones do: with equal spans every depth fits the join.
                gpu_end = start + gpu_us + (i as u64 * 7919) % (gpu_us / 2);
                ends.push(gpu_end);
                rows.push(Row {
                    enter_us: enter,
                    prep_us: prep,
                    wait_us: wake - enter,
                    exec_us: 100,
                    head_us: 0,
                    plan_us: 0,
                    entry_us: 0,
                    // The device clock runs 7 s ahead of Unix.
                    first_ns: (start + 7_000_000) * 1000,
                    last_ns: (gpu_end + 7_000_000) * 1000,
                });
                t = submitted;
            }
        }
        rows
    }

    #[test]
    fn replay_at_the_run_depth_reproduces_the_run_and_unlimited_reaches_the_gpu_floor() {
        let rows = trace(3, 24, 40, 60_000, 5_000);
        let frames = 40.0;
        let run_ms = (rows.last().unwrap().last_ns / 1000 - 7_000_000 - rows[0].enter_us) as f64 / 1e3 / frames;
        let fit = replay(&rows, 3, frames);
        assert!((fit - run_ms).abs() / run_ms < 0.02, "fit {fit} vs run {run_ms}");
        let floor = 24.0 * 6.25;
        let inf = replay(&rows, 0, frames);
        assert!(inf < fit && inf >= floor - 1.0, "inf {inf}, fit {fit}, floor {floor}");
        assert!(replay(&rows, 1, frames) >= fit && replay(&rows, 8, frames) <= fit);
    }

    #[test]
    fn the_clock_join_finds_the_depth_and_the_title_gap() {
        let rows = trace(3, 24, 40, 60_000, 5_000);
        let a = analyze(&rows, 40.0).unwrap();
        assert_eq!(a.depth, 3);
        // Each frame: 24 x ~6.25 ms GPU; the title returns from its last call while 3 submissions (~19 ms)
        // are queued and thinks 60 ms: the GPU waits ~41 ms, all of it the title's.
        let (idle, title) = (a.gap_ms / 40.0, a.title_ms / 40.0);
        assert!((title - 41.0).abs() < 4.0, "title {title} idle {idle}");
        assert!((a.backlog_p50_ms - 19.0).abs() < 7.0, "backlog {}", a.backlog_p50_ms);
        assert!((a.think_p50_ms - 60.0).abs() < 3.0, "think {}", a.think_p50_ms);
        assert!(a.prep_ms + a.wait_ms + a.exec_ms < 0.2 * a.gap_ms, "ours {a:?}");
        let lines = a.lines().join("\n");
        assert!(lines.contains("ring depth 3") && lines.contains("K=inf"), "{lines}");
    }

    #[test]
    fn the_clock_join_finds_a_ring_of_sixteen() {
        assert_eq!(analyze(&trace(16, 48, 40, 60_000, 1_000), 40.0).unwrap().depth, 16);
    }

    #[test]
    fn no_slot_waits_means_no_decomposition_but_the_replay_still_runs() {
        let rows = trace(64, 4, 10, 1_000, 500);
        let a = analyze(&rows, 10.0).unwrap();
        assert_eq!(a.depth, 0);
        assert!(a.lines().iter().all(|l| !l.contains("anatomy")));
        assert!(a.lines().iter().any(|l| l.contains("replay")));
        assert!(analyze(&rows[..1], 1.0).is_none());
    }
}

#[cfg(test)]
mod real_trace {
    use super::*;

    /// `VICTORY_TEST_TIMELINE=<queue-timeline-*.txt> cargo nextest run -p victory-harness real_trace --run-ignored all --no-capture`
    /// prints the lines a run's file gives over its second half.
    #[test]
    #[ignore = "reads a run's queue-timeline file"]
    fn prints_the_lines_of_a_real_timeline() {
        let Some(path) = std::env::var_os("VICTORY_TEST_TIMELINE") else { return };
        let text = std::fs::read_to_string(path).unwrap();
        let (mut first, mut last) = (u64::MAX, 0u64);
        for l in text.lines().filter(|l| l.starts_with("P ")) {
            if let Some(t) = l.split_whitespace().nth(1).and_then(|s| s.parse::<u64>().ok()) {
                first = first.min(t);
                last = last.max(t);
            }
        }
        let from = (first + (last - first) / 2) as f64 / 1e6;
        let q = crate::queue_timeline::compute(&text, from, last as f64 / 1e6, None).unwrap();
        for l in q.lines() {
            println!("{l}");
        }
        assert_eq!(q.anatomy.as_ref().map(|a| a.depth), Some(3));
    }
}
