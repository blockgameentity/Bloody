//! Does the title's next call follow the GPU, or its own clock?
//!
//! A title-late gap (the GPU idle, nothing handed over) ends when the title's next
//! `ExecuteCommandLists` comes. If the title waits for the GPU to finish something first (a fence
//! told after the GPU, a label written after the GPU, a page fault that drains the queue) the call
//! comes a *constant* time after that submission's GPU end, whatever the title did before: the
//! spread of `call - end(k-1-j)` over the run collapses at the submission `j` it waits for. If it
//! thinks on its own clock, the spread is smallest against the previous call's return and every
//! `j` is as bad as the next.
//!
//! This decides what deeper pipelining can recover. A title that is not locked to the GPU
//! (`best_sd` far above the floor, `think_sd` the smaller one) gains from `VICTORY_SUBMIT_ASYNC`:
//! its CPU phase overlaps the GPU. A locked one does not: its frame is GPU + CPU phase, and the
//! lever is whatever it waits for.

/// Anchors scanned: submissions `1..=ANCHORS` back from the one the late call made.
const ANCHORS: usize = 24;
/// A lock needs this many late gaps to mean anything.
const MIN_GAPS: usize = 30;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lock {
    pub gaps: usize,
    /// Anchor `j` (submission `k-1-j`) with the smallest spread of `call - end`, its mean and sd (ms).
    pub best_j: usize,
    pub best_mean_ms: f64,
    pub best_sd_ms: f64,
    /// The same spread against the previous call's own return (the title's think time), ms.
    pub think_mean_ms: f64,
    pub think_sd_ms: f64,
    /// Spread against the newest GPU end at the time of the call's predecessor's return (`j` = 0 is
    /// "the GPU ran dry, then the title came").
    pub dry_mean_ms: f64,
    pub dry_sd_ms: f64,
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (m, (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt())
}

/// A robust spread: the interquartile range over 1.349 (an sd for a normal), so the 700 ms outliers
/// of a run do not hide a lock that holds for most frames.
fn robust(v: &[f64]) -> (f64, f64) {
    if v.len() < 4 {
        return mean_sd(v);
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    (q(0.5), (q(0.75) - q(0.25)) / 1.349)
}

/// `late`: for each title-late gap, the index of the row whose call ended it, its call time, and
/// the previous call's return (host us). `ends[i]`: row `i`'s GPU end on the host clock (us).
pub fn scan(ends: &[Option<f64>], late: &[(usize, f64, f64)]) -> Option<Lock> {
    if late.len() < MIN_GAPS {
        return None;
    }
    let mut best: Option<(usize, f64, f64)> = None;
    for j in 0..ANCHORS {
        let d: Vec<f64> = late
            .iter()
            .filter_map(|&(i, call, _)| i.checked_sub(1 + j).and_then(|a| ends.get(a).copied().flatten()).map(|e| (call - e) / 1e3))
            .collect();
        if d.len() < MIN_GAPS {
            continue;
        }
        let (m, sd) = robust(&d);
        if best.is_none_or(|(_, _, b)| sd < b) {
            best = Some((j, m, sd));
        }
    }
    let (best_j, best_mean_ms, best_sd_ms) = best?;
    let think: Vec<f64> = late.iter().map(|&(_, call, ret)| (call - ret) / 1e3).collect();
    let (think_mean_ms, think_sd_ms) = robust(&think);
    let dry: Vec<f64> = late
        .iter()
        .filter_map(|&(i, call, _)| i.checked_sub(1).and_then(|a| ends.get(a).copied().flatten()).map(|e| (call - e) / 1e3))
        .collect();
    let (dry_mean_ms, dry_sd_ms) = robust(&dry);
    Some(Lock { gaps: late.len(), best_j, best_mean_ms, best_sd_ms, think_mean_ms, think_sd_ms, dry_mean_ms, dry_sd_ms })
}

impl Lock {
    /// Whether one GPU anchor explains the resume time clearly better than the title's own clock.
    pub fn locked(&self) -> bool {
        self.best_sd_ms * 2.0 < self.think_sd_ms && self.best_sd_ms < 8.0
    }

    pub fn line(&self) -> String {
        format!(
            "perf queue    title lock: over {} title-late gaps the next call came {:.1} ms (robust sd {:.1}) after the GPU end of submission k-{}, against sd {:.1} after the GPU ran dry and sd {:.1} after its own last return (mean think {:.1}) -> {}",
            self.gaps,
            self.best_mean_ms,
            self.best_sd_ms,
            self.best_j + 1,
            self.dry_sd_ms,
            self.think_sd_ms,
            self.think_mean_ms,
            if self.locked() {
                "LOCKED to the GPU: the title waits for it (fence/label/fault); deeper queues alone will not overlap its CPU phase"
            } else {
                "not locked: the title runs on its own clock; deeper queues (VICTORY_SUBMIT_ASYNC) overlap its CPU phase with the GPU"
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random number in `0..m` (a plain modulo of a linear term is bimodal in differences).
    fn jit(i: usize, k: u64, m: u64) -> f64 {
        let mut x = (i as u64).wrapping_mul(k).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 32;
        (x % m) as f64
    }

    /// A title that always resumes 5 ms after the GPU end of submission k-3 is locked to anchor j=2.
    #[test]
    fn a_title_waiting_for_a_submission_is_found_at_its_anchor() {
        let ends: Vec<Option<f64>> = (0..400).map(|i| Some(i as f64 * 7_000.0 + jit(i, 7919, 101) * 100.0)).collect();
        let late: Vec<(usize, f64, f64)> =
            (10..390).step_by(3).map(|i| (i, ends[i - 3].unwrap() + 5_000.0, ends[i - 1].unwrap() - 30_000.0 + jit(i, 31, 50) * 900.0)).collect();
        let l = scan(&ends, &late).unwrap();
        assert_eq!(l.best_j, 2, "{l:?}");
        assert!((l.best_mean_ms - 5.0).abs() < 0.5 && l.best_sd_ms < 0.1, "{l:?}");
        assert!(l.locked(), "{l:?}");
        assert!(l.line().contains("LOCKED"));
    }

    /// A title on its own clock: the call time is the previous return plus a constant think, the GPU
    /// ends are unrelated to it.
    #[test]
    fn a_title_on_its_own_clock_is_not_locked() {
        let ends: Vec<Option<f64>> = (0..400).map(|i| Some(i as f64 * 9_000.0 + jit(i, 104729, 37) * 1_000.0)).collect();
        let late: Vec<(usize, f64, f64)> = (10..390).step_by(3).map(|i| {
            let ret = i as f64 * 9_500.0 + jit(i, 17, 31) * 700.0;
            (i, ret + 40_000.0, ret)
        }).collect();
        let l = scan(&ends, &late).unwrap();
        assert!(!l.locked(), "{l:?}");
        assert!(l.think_sd_ms < 1.0, "{l:?}");
        assert!(l.line().contains("not locked"));
    }

    #[test]
    fn too_few_gaps_say_nothing() {
        let ends = vec![Some(1.0); 50];
        assert!(scan(&ends, &[(10, 5.0, 4.0); 5]).is_none());
    }
}
