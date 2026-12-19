//! What the time between a submission's call and its lane turn is made of, and who spends it.
//!
//! `perf queue` sums `head` (call to the start of the lane-turn wait) over every submission, which
//! mixes two things: a submission **issued inline** (the title's own thread runs its slot wait and
//! recording inside the call) and one **queued** behind a value-wait hold or the release worker (the
//! call returns at once; its head is time in a backlog, not CPU, and not the title's). This module
//! joins each `S` line to its call's `C` line (same entry time) and splits them: an `S` whose call
//! lasted about its own `prep + wait + exec` was issued by the title's thread.
//!
//! For the inline ones with a long head the newer `S` fields cut it in three: `plan_us` (the call's
//! own work until the submission was planned), `entry_us - plan_us` (a hold, a backlog or the
//! release worker's wake: a submission cut at a wait runs its later segments from the same call),
//! and `head_us - entry_us` (the issue prologue). Older timelines have no such fields: the cut is
//! then reported as head only.

use std::collections::HashMap;

/// Heads over this are "long" (ms), the lane-turn-free CPU work of a big submission.
const LONG_HEAD_US: u64 = 5_000;
/// A call is the submission's own when it lasted at least its issue less this.
const INLINE_SLACK_US: u64 = 300;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Part {
    pub subs: usize,
    pub head_ms: f64,
    pub turn_ms: f64,
    pub wait_ms: f64,
    pub exec_ms: f64,
}

impl Part {
    fn add(&mut self, s: &Sub) {
        self.subs += 1;
        self.head_ms += s.head as f64 / 1e3;
        self.turn_ms += s.turn as f64 / 1e3;
        self.wait_ms += s.wait as f64 / 1e3;
        self.exec_ms += s.exec as f64 / 1e3;
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IssueSplit {
    /// Issued by the title's own thread inside its call.
    pub inline: Part,
    /// Queued (hold or backlog) and issued by the release worker.
    pub queued: Part,
    /// Inline submissions with a head over 5 ms, and their head cut in three (when the `S` lines have it).
    pub long: Part,
    pub long_plan_ms: f64,
    pub long_hold_ms: f64,
    pub long_prologue_ms: f64,
    pub long_has_cut: bool,
    /// Lists of the long ones (a list is a command buffer the call-side half walks).
    pub long_lists: usize,
}

struct Sub {
    head: u64,
    turn: u64,
    wait: u64,
    exec: u64,
    prep: u64,
    lists: usize,
    cut: Option<(u64, u64)>,
}

/// Reads `text`'s `S`/`C` lines whose entry time `selected` admits.
pub fn analyze(text: &str, selected: impl Fn(u64) -> bool) -> IssueSplit {
    let mut calls: HashMap<u64, u64> = HashMap::new();
    let mut subs: Vec<(u64, Sub)> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_ascii_whitespace().collect();
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok());
        match f.first().copied() {
            Some("C") if f.len() >= 3 => {
                if let (Some(enter), Some(call)) = (num(1), num(2)) {
                    calls.insert(enter, call);
                }
            }
            Some("S") if f.get(1) == Some(&"g") && f.len() >= 12 => {
                let (Some(enter), Some(wait), Some(exec), Some(prep)) = (num(3), num(4), num(5), num(8)) else { continue };
                if !selected(enter) {
                    continue;
                }
                let cut = num(12).zip(num(13));
                subs.push((
                    enter,
                    Sub { head: num(10).unwrap_or(0), turn: num(11).unwrap_or(0), wait, exec, prep, lists: num(6).unwrap_or(0) as usize, cut },
                ));
            }
            _ => {}
        }
    }
    let mut out = IssueSplit::default();
    for (enter, s) in subs {
        let own = s.prep + s.wait + s.exec;
        let inline = calls.get(&enter).is_some_and(|&c| c >= 300 && c + INLINE_SLACK_US >= own);
        if !inline {
            out.queued.add(&s);
            continue;
        }
        out.inline.add(&s);
        if s.head > LONG_HEAD_US {
            out.long.add(&s);
            out.long_lists += s.lists;
            if let Some((plan, entry)) = s.cut {
                out.long_has_cut = true;
                out.long_plan_ms += plan as f64 / 1e3;
                out.long_hold_ms += entry.saturating_sub(plan) as f64 / 1e3;
                out.long_prologue_ms += s.head.saturating_sub(entry) as f64 / 1e3;
            }
        }
    }
    out
}

impl IssueSplit {
    /// The `perf queue` line, `None` without submissions.
    pub fn line(&self, frames: f64) -> Option<String> {
        if self.inline.subs + self.queued.subs == 0 || frames < 1.0 {
            return None;
        }
        let f = |v: f64| format!("{:.1}", v / frames);
        let n = |v: usize| format!("{:.1}", v as f64 / frames);
        let mut line = format!(
            "perf queue    issue path per frame: inline (the title's thread) {} subs = head {} + lane turn {} + slot wait {} + record/submit {} ms | queued (release worker) {} subs = backlog/hold {} + lane turn {} + slot wait {} + record/submit {} ms | inline heads over 5 ms: {} subs ({} lists) = {} ms",
            n(self.inline.subs),
            f(self.inline.head_ms),
            f(self.inline.turn_ms),
            f(self.inline.wait_ms),
            f(self.inline.exec_ms),
            n(self.queued.subs),
            f(self.queued.head_ms),
            f(self.queued.turn_ms),
            f(self.queued.wait_ms),
            f(self.queued.exec_ms),
            n(self.long.subs),
            n(self.long_lists),
            f(self.long.head_ms),
        );
        if self.long_has_cut {
            line.push_str(&format!(
                " (call-side plan {} + hold/backlog/worker wake {} + issue prologue {})",
                f(self.long_plan_ms),
                f(self.long_hold_ms),
                f(self.long_prologue_ms)
            ));
        }
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::analyze;

    #[test]
    fn a_submission_whose_call_lasted_its_own_issue_is_inline_and_a_returned_call_is_queued() {
        // enter, wait, exec, lists, behind, prep, between, head, turn, plan, entry
        let t = "S g 1 1000000 2000 500 4 0 9000 0 8000 1000 100 7500\nC 1000000 11500\n\
                 S g 2 2000000 0 100 1 0 6000 0 6000 0 50 6000\nC 2000000 40\n\
                 S g 3 3000000 0 100 1 0 100 0 100 0 10 100\nC 3000000 250\n";
        let s = analyze(t, |_| true);
        assert_eq!((s.inline.subs, s.queued.subs), (1, 2), "{s:?}");
        assert!((s.inline.head_ms - 8.0).abs() < 1e-9 && (s.inline.turn_ms - 1.0).abs() < 1e-9);
        assert!((s.queued.head_ms - 6.1).abs() < 1e-9, "{s:?}");
        assert_eq!((s.long.subs, s.long_lists), (1, 4));
        assert!(s.long_has_cut);
        // head 8 ms = plan 0.1 + hold (entry - plan) 7.4 + prologue (head - entry) 0.5.
        assert!((s.long_plan_ms - 0.1).abs() < 1e-9 && (s.long_hold_ms - 7.4).abs() < 1e-9 && (s.long_prologue_ms - 0.5).abs() < 1e-9, "{s:?}");
        let line = s.line(1.0).unwrap();
        assert!(line.contains("inline (the title's thread) 1.0 subs") && line.contains("hold/backlog/worker wake 7.4"), "{line}");
    }

    #[test]
    fn older_lines_without_the_cut_report_the_head_only_and_the_window_filters() {
        let t = "S g 1 1000000 0 500 4 0 9000 0 9000 0\nC 1000000 9500\nS g 2 9000000 0 500 4 0 9000 0 9000 0\nC 9000000 9500\n";
        let s = analyze(t, |us| us < 5_000_000);
        assert_eq!((s.inline.subs, s.queued.subs, s.long.subs), (1, 0, 1));
        assert!(!s.long_has_cut);
        assert!(!s.line(1.0).unwrap().contains("hold/backlog/worker wake 0"));
        assert!(analyze("", |_| true).line(1.0).is_none());
    }
}
