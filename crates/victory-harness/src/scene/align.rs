//! Two runs at the same moments of the scene.
//!
//! The first world frame alone does not line two runs up: it is read off the frame rate to 2 s, one run enters the scene
//! earlier than the other, and a slow run falls behind. The title's own timeline is in every log: a shader is first bound
//! when the thing it draws first appears. Of the hashes both runs bound first in the world, most agree on one offset to
//! 0.1 s (w307 and w314 against w309, 2026-12-25: +-0.1 s from 20 s into the world to its end); streaming scatters the rest.
//! So the offset at a moment is the one most marks near it agree on. The frame-time curves are not used: fitting them, as
//! `scripts/scene-diff` does, picks the shift that hides part of the difference it then measures.

use super::{Cost, Health, Track, WINDOW_S};

/// Marks this far to either side of a moment vote on its offset, s; the wider reach where the scene binds little new.
const REACH_S: [f64; 2] = [10.0, 20.0];
/// Offsets within this of each other agree, s.
const AGREE_S: f64 = 1.0;
/// Marks that must be in reach, and of them agree (as must half of all in reach).
const MIN_MARKS: usize = 8;
const MIN_AGREE: usize = 5;
/// Matched windows needed before a median is printed.
const MIN_MATCHED: usize = 5;

/// From a run's scene clock to another's.
struct Clock {
    /// Per shared mark: its second in the base run, and how much later the other run had it. Empty = no usable marks.
    marks: Vec<(f64, f64)>,
}

impl Clock {
    fn new(base: &Track, now: &Track) -> Clock {
        let there: std::collections::HashMap<&str, f64> = now.marks.iter().map(|(h, t)| (h.as_str(), t - now.zero)).collect();
        let shared = |(hash, t): &(String, f64)| Some((t - base.zero, there.get(hash.as_str())? - (t - base.zero)));
        let marks: Vec<(f64, f64)> = base.marks.iter().filter_map(shared).collect();
        Clock { marks: if marks.len() >= MIN_MARKS { marks } else { Vec::new() } }
    }

    /// How much later the other run is at second `at` of the base run; `None` when the marks there do not agree.
    fn offset(&self, at: f64) -> Option<f64> {
        if self.marks.is_empty() {
            return Some(0.0);
        }
        REACH_S.iter().find_map(|reach| {
            let mut v: Vec<f64> = self.marks.iter().filter(|m| (m.0 - at).abs() <= *reach).map(|m| m.1).collect();
            v.sort_by(f64::total_cmp);
            let agreeing = |i: usize| v.partition_point(|o| *o <= v[i] + AGREE_S) - i;
            // The first of equals, so the answer does not depend on the order of the marks.
            let i = (0..v.len()).max_by_key(|&i| (agreeing(i), std::cmp::Reverse(i)))?;
            let n = agreeing(i);
            (v.len() >= MIN_MARKS && n >= MIN_AGREE && 2 * n >= v.len()).then(|| v[i + n / 2])
        })
    }
}

struct Row {
    at: f64,
    base: Cost,
    now: Cost,
    unchecked: bool,
}

#[derive(Default)]
struct Matched {
    rows: Vec<Row>,
    void: usize,
    /// Windows without host samples in a run that has some elsewhere: they may be disturbed ones.
    unwatched: usize,
    unmatched: usize,
    /// Smallest and largest offset used, s.
    offsets: Option<(f64, f64)>,
}

fn matched(base: &Track, now: &Track, clock: &Clock) -> Matched {
    let mut out = Matched::default();
    let now_end = now.frames.last().map_or(now.zero, |f| f.unix);
    for at in base.starts() {
        // Both ends are mapped, so a run that falls behind inside the window is still cut at the same two moments.
        let offsets = clock.offset(at).zip(clock.offset(at + WINDOW_S));
        let pair = offsets.and_then(|(o0, o1)| {
            let (from, to) = (base.zero + at, base.zero + at + WINDOW_S);
            let (nfrom, nto) = (now.zero + at + o0, now.zero + at + WINDOW_S + o1);
            if nfrom < now.zero || nto > now_end || nto <= nfrom {
                return None;
            }
            Some((base.cost(from, to)?, now.cost(nfrom, nto)?, [base.health(from, to), now.health(nfrom, nto)], (o0, o1)))
        });
        let Some((b, n, health, (o0, o1))) = pair else {
            out.unmatched += 1;
            continue;
        };
        if health.iter().any(|h| matches!(h, Health::Void(_))) {
            out.void += 1;
            continue;
        }
        if [base, now].iter().zip(&health).any(|(t, h)| *h == Health::Unchecked && t.watched()) {
            out.unwatched += 1;
            continue;
        }
        let (lo, hi) = out.offsets.unwrap_or((o0, o0));
        out.offsets = Some((lo.min(o0).min(o1), hi.max(o0).max(o1)));
        out.rows.push(Row { at, base: b, now: n, unchecked: health.contains(&Health::Unchecked) });
    }
    out
}

/// Lower quartile, median, upper quartile.
fn quartiles(mut v: Vec<f64>) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    [0.25, 0.5, 0.75].map(|q| v[((v.len() - 1) as f64 * q).round() as usize])
}

/// `frame 35.1 -> 34.0 ms, median -3.1 % (quartiles -4.0 .. -2.2)`: the median is of the windows' own changes.
fn term(name: &str, rows: &[Row], value: impl Fn(&Cost) -> Option<f64>) -> Option<String> {
    let pairs: Vec<(f64, f64)> = rows.iter().filter_map(|r| Some((value(&r.base)?, value(&r.now)?))).filter(|p| p.0 > 0.0).collect();
    if pairs.len() < MIN_MATCHED {
        return None;
    }
    let mean = |f: fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / pairs.len() as f64;
    let [low, mid, high] = quartiles(pairs.iter().map(|(a, b)| (b / a - 1.0) * 100.0).collect());
    let some = if pairs.len() < rows.len() { format!(", {} windows", pairs.len()) } else { String::new() };
    Some(format!("{name} {:.1} -> {:.1} ms, median {mid:+.1} % (quartiles {low:+.1} .. {high:+.1}{some})", mean(|p| p.0), mean(|p| p.1)))
}

pub(super) fn lines(base: &Track, now: &Track) -> Vec<String> {
    let clock = Clock::new(base, now);
    let m = matched(base, now, &clock);
    let by = match (clock.marks.len(), m.offsets) {
        (0, _) => "by the first world frame only (good to 2 s: too few shared first binds)".to_owned(),
        (n, Some((lo, hi))) => format!("by {n} shared first binds (offset {lo:+.1} .. {hi:+.1} s)"),
        (n, None) => format!("by {n} shared first binds"),
    };
    let unchecked = m.rows.iter().filter(|r| r.unchecked).count();
    let unwatched = if m.unwatched > 0 { format!("{} without host samples, ", m.unwatched) } else { String::new() };
    let counts = format!("{} windows of {WINDOW_S:.0} s matched {by}; left out: {} void, {}{} without a match", m.rows.len(), m.void, unwatched, m.unmatched);
    let counts = if unchecked > 0 { format!("{counts}; {unchecked} used unchecked (no host samples)") } else { counts };
    let terms: Vec<String> = [term("frame", &m.rows, |c| Some(c.frame_ms)), term("GPU", &m.rows, |c| c.gpu_ms), term("critical path CPU", &m.rows, Cost::cpu_ms)]
        .into_iter()
        .flatten()
        .collect();
    if terms.is_empty() {
        return vec![format!("delta scene  : too few windows to compare: {counts}")];
    }
    let each: Vec<String> = m.rows.iter().map(|r| format!("+{:.0} s {:.1} -> {:.1}", r.at, r.base.frame_ms, r.now.frame_ms)).collect();
    vec![
        format!("delta scene  : {}", terms.join(" | ")),
        format!("delta scene  : {counts}"),
        format!("delta scene  : frame ms by window: {}", each.join(", ")),
    ]
}

#[cfg(test)]
pub(super) fn offset_between(base: &Track, now: &Track, at: f64) -> Option<f64> {
    Clock::new(base, now).offset(at)
}
