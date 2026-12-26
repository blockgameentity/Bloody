//! Paired statistics: one difference per cycle, a 95 % confidence interval, a verdict.
//!
//! Each cycle runs both arms at nearly the same moment of the scene, so the pair's difference carries the change
//! and little of the noise. Differences are of logarithms (`ln(b/a)`): a heavy moment scales both arms, and the
//! answer is a ratio. The answer is the 20 % trimmed mean of those with Yuen's interval (Student's t over the winsorized
//! variance): a compile stall or a scene cut makes one pair 3x and a plain mean then says nothing (w353-ab, 2026-12-26). With many hashes judged at once, about one in
//! twenty "faster/slower" at the edge of its interval is chance: repeat a run before acting on a small one.

/// Pairs needed before a verdict.
pub const MIN_PAIRS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Faster,
    Slower,
    NotToldApart,
    TooFewPairs,
}

impl Verdict {
    pub fn text(self) -> &'static str {
        match self {
            Verdict::Faster => "faster",
            Verdict::Slower => "slower",
            Verdict::NotToldApart => "not told apart",
            Verdict::TooFewPairs => "too few pairs",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Paired {
    pub pairs: usize,
    /// Median of the pairs' A and B values.
    pub a: f64,
    pub b: f64,
    /// B against A as a change in percent (trimmed geometric mean of the ratios) and its 95 % interval.
    pub change_pct: f64,
    pub low_pct: f64,
    pub high_pct: f64,
    pub verdict: Verdict,
}

/// Two-sided 95 % quantile of Student's t for `df` degrees of freedom.
fn t95(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ];
    match df {
        0 => f64::INFINITY,
        1..=30 => T[df - 1],
        31..=60 => 2.02,
        _ => 1.97,
    }
}

/// The share of the pairs left out at each end.
const TRIM: f64 = 0.2;

fn median(v: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = v.collect();
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len() % 2 == 1 { v[mid] } else { (v[mid - 1] + v[mid]) / 2.0 }
}

/// The trimmed mean of the sorted `d` and half its 95 % interval (Yuen: Student's t over the winsorized variance).
fn trimmed(d: &[f64]) -> (f64, f64) {
    let n = d.len();
    // Under `MIN_PAIRS` there is no verdict anyway: every pair counts.
    let cut = if n < MIN_PAIRS { 0 } else { (n as f64 * TRIM) as usize };
    let kept = &d[cut..n - cut];
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    let held: Vec<f64> = d.iter().map(|x| x.clamp(kept[0], kept[kept.len() - 1])).collect();
    let centre = held.iter().sum::<f64>() / n as f64;
    let var = held.iter().map(|x| (x - centre).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
    let half = if n < 2 {
        f64::INFINITY
    } else {
        t95(kept.len() - 1) * (var * (n as f64 - 1.0) / (kept.len() * (kept.len() - 1)) as f64).sqrt()
    };
    (mean, half)
}

fn verdict(pairs: usize, mean: f64, half: f64) -> Verdict {
    if pairs < MIN_PAIRS {
        Verdict::TooFewPairs
    } else if mean + half < 0.0 {
        Verdict::Faster
    } else if mean - half > 0.0 {
        Verdict::Slower
    } else {
        Verdict::NotToldApart
    }
}

/// A change in the values' own unit, for sums of a cycle (`b - a`), where the parts must add up.
#[derive(Clone, Copy, Debug)]
pub struct Change {
    pub pairs: usize,
    /// Trimmed mean of the base's values.
    pub base: f64,
    /// Trimmed mean of the pairs' differences and its 95 % interval.
    pub change: f64,
    pub low: f64,
    pub high: f64,
    pub verdict: Verdict,
}

/// As [`paired`], of the differences and not of the ratios.
pub fn change(pairs: &[(f64, f64)]) -> Option<Change> {
    let used: Vec<(f64, f64)> = pairs.iter().copied().filter(|&(a, b)| a > 0.0 && b > 0.0).collect();
    if used.is_empty() {
        return None;
    }
    let of = |value: fn(&(f64, f64)) -> f64| {
        let mut v: Vec<f64> = used.iter().map(value).collect();
        v.sort_by(f64::total_cmp);
        trimmed(&v)
    };
    let (mean, half) = of(|(a, b)| b - a);
    let base = of(|p| p.0).0;
    Some(Change { pairs: used.len(), base, change: mean, low: mean - half, high: mean + half, verdict: verdict(used.len(), mean, half) })
}

/// Lower is better (milliseconds): `(a, b)` per cycle, `a` the base. Pairs with a value `<= 0` are left out.
pub fn paired(pairs: &[(f64, f64)]) -> Option<Paired> {
    let used: Vec<(f64, f64)> = pairs.iter().copied().filter(|&(a, b)| a > 0.0 && b > 0.0).collect();
    let n = used.len();
    if n == 0 {
        return None;
    }
    let mut d: Vec<f64> = used.iter().map(|(a, b)| (b / a).ln()).collect();
    d.sort_by(f64::total_cmp);
    let (mean, half) = trimmed(&d);
    let pct = |x: f64| (x.exp() - 1.0) * 100.0;
    Some(Paired {
        pairs: n,
        a: median(used.iter().map(|p| p.0)),
        b: median(used.iter().map(|p| p.1)),
        change_pct: pct(mean),
        low_pct: pct(mean - half),
        high_pct: pct(mean + half),
        verdict: verdict(n, mean, half),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (splitmix64), so the synthetic runs are the same everywhere.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % 10_000) as f64 / 10_000.0 - 0.5
    }

    /// Cycles whose scene cost swings 4x (what two separate loads cannot see through), each arm +-10 %.
    fn run(effect: f64, seed: u64, n: usize) -> Vec<(f64, f64)> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                let scene = 2.0 + 3.0 * ((i as f64 / 40.0).sin() + 1.0) / 2.0;
                (scene * (1.0 + 0.2 * noise(&mut s)), scene * effect * (1.0 + 0.2 * noise(&mut s)))
            })
            .collect()
    }

    #[test]
    fn a_five_percent_gain_is_found_and_bounded() {
        let p = paired(&run(0.95, 7, 400)).unwrap();
        assert_eq!(p.verdict, Verdict::Faster, "{p:?}");
        assert!(p.low_pct < -5.0 && p.high_pct > -5.0 && p.high_pct < 0.0, "{p:?}");
        assert!((p.change_pct + 5.0).abs() < 1.5, "{p:?}");
        assert_eq!(paired(&run(1.05, 7, 400)).unwrap().verdict, Verdict::Slower);
    }

    #[test]
    fn no_difference_is_not_claimed() {
        let claimed = (1..=200u64)
            .filter(|&seed| paired(&run(1.0, seed * 977, 200)).unwrap().verdict != Verdict::NotToldApart)
            .count();
        // A 95 % interval: about 10 of 200 by chance.
        assert!(claimed <= 20, "{claimed} of 200 equal runs were told apart");
    }

    /// Eight of 120 pairs hold a stall of one arm: a plain mean cannot see the 3 % then.
    #[test]
    fn stalls_in_a_few_pairs_do_not_hide_a_small_gain() {
        let mut v = run(0.97, 11, 120);
        for i in 0..8 {
            let p = &mut v[i * 14 + 3];
            if i % 4 == 0 { p.1 *= 3.0 } else { p.0 *= 3.0 }
        }
        let p = paired(&v).unwrap();
        assert_eq!(p.verdict, Verdict::Faster, "{p:?}");
        assert!((p.change_pct + 3.0).abs() < 2.0 && p.high_pct - p.low_pct < 6.0, "{p:?}");
    }

    #[test]
    fn a_change_in_milliseconds_is_bounded_and_survives_stalls() {
        let mut pairs: Vec<(f64, f64)> = run(1.0, 11, 300).into_iter().map(|(a, b)| (a, a - 0.2 + (b - a) / 20.0)).collect();
        for p in pairs.iter_mut().step_by(12) {
            p.1 += 40.0;
        }
        let c = change(&pairs).unwrap();
        assert_eq!((c.pairs, c.verdict), (300, Verdict::Faster), "{c:?}");
        assert!((c.change + 0.2).abs() < 0.01 && c.low < c.change && c.change < c.high, "{c:?}");
        assert_eq!(change(&pairs[1..5]).unwrap().verdict, Verdict::TooFewPairs);
        assert!(change(&[(0.0, 1.0)]).is_none());
    }

    #[test]
    fn few_pairs_and_empty_pairs_give_no_verdict() {
        assert_eq!(paired(&run(0.5, 3, MIN_PAIRS - 1)).unwrap().verdict, Verdict::TooFewPairs);
        assert!(paired(&[(0.0, 1.0)]).is_none());
        assert!(paired(&[]).is_none());
    }
}
