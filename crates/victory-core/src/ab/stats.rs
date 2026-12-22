//! Paired statistics: one difference per cycle, a 95 % confidence interval, a verdict.
//!
//! Each cycle runs both arms at nearly the same moment of the scene, so the pair's difference carries the change
//! and little of the noise. Differences are of logarithms (`ln(b/a)`): a heavy moment scales both arms, and the
//! answer is a ratio. The interval is Student's t on those. With many hashes judged at once, about one in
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
    /// Mean of the pairs' A and B values.
    pub a: f64,
    pub b: f64,
    /// B against A as a change in percent (geometric mean of the ratios) and its 95 % interval.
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

/// Lower is better (milliseconds): `(a, b)` per cycle, `a` the base. Pairs with a value `<= 0` are left out.
pub fn paired(pairs: &[(f64, f64)]) -> Option<Paired> {
    let used: Vec<(f64, f64)> = pairs.iter().copied().filter(|&(a, b)| a > 0.0 && b > 0.0).collect();
    let n = used.len();
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let d: Vec<f64> = used.iter().map(|(a, b)| (b / a).ln()).collect();
    let mean = d.iter().sum::<f64>() / nf;
    let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0).max(1.0);
    let half = if n < 2 { f64::INFINITY } else { t95(n - 1) * (var / nf).sqrt() };
    let pct = |x: f64| (x.exp() - 1.0) * 100.0;
    let verdict = if n < MIN_PAIRS {
        Verdict::TooFewPairs
    } else if mean + half < 0.0 {
        Verdict::Faster
    } else if mean - half > 0.0 {
        Verdict::Slower
    } else {
        Verdict::NotToldApart
    };
    Some(Paired {
        pairs: n,
        a: used.iter().map(|p| p.0).sum::<f64>() / nf,
        b: used.iter().map(|p| p.1).sum::<f64>() / nf,
        change_pct: pct(mean),
        low_pct: pct(mean - half),
        high_pct: pct(mean + half),
        verdict,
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

    #[test]
    fn few_pairs_and_empty_pairs_give_no_verdict() {
        assert_eq!(paired(&run(0.5, 3, MIN_PAIRS - 1)).unwrap().verdict, Verdict::TooFewPairs);
        assert!(paired(&[(0.0, 1.0)]).is_none());
        assert!(paired(&[]).is_none());
    }
}
