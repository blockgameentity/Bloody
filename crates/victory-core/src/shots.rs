//! The moments `VICTORY_SHOTS` / `--shots <from>:<to>:<step>` and `--dump-at w:<s>,..` name, in seconds after the first world frame.

/// Two times closer than this are one (steps are sums of thousandths).
const EPS: f64 = 1e-6;
/// Most pictures of one run.
const MAX: f64 = 10_000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub from: f64,
    pub to: f64,
    pub step: f64,
}

impl Spec {
    pub fn parse(text: &str) -> Option<Spec> {
        let v: Vec<f64> = text.trim().split(':').map(|p| p.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect::<Option<_>>()?;
        let [from, to, step] = v[..] else { return None };
        (from >= 0.0 && to >= from && step >= 0.001 && (to - from) / step <= MAX).then_some(Spec { from, to, step })
    }

    pub fn count(&self) -> u64 {
        ((self.to - self.from) / self.step + EPS).floor() as u64 + 1
    }

    /// Whether picture `next` (0-based) is due at `at`; the number of the one after it. Moments already passed are one picture.
    pub fn due(&self, at: f64, next: u64) -> Option<u64> {
        if next >= self.count() || at + EPS < self.from + next as f64 * self.step {
            return None;
        }
        Some((((at - self.from) / self.step + EPS).floor() as u64 + 1).max(next + 1))
    }
}

/// `w:0.4,0.8,4.2`: sorted seconds; `None` for anything else.
pub fn parse_world_times(text: &str) -> Option<Vec<f64>> {
    let mut at: Vec<f64> =
        text.trim().strip_prefix("w:")?.split(',').map(|p| p.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)).collect::<Option<_>>()?;
    at.sort_by(f64::total_cmp);
    Some(at)
}

/// The folder of a dump at `at` seconds of world time: `at-w0.4`.
pub fn world_dir(at: f64) -> String {
    format!("at-w{at}")
}

/// The seconds a dump folder's name says: `at-90`, `at-w0.4`.
pub fn dir_seconds(name: &str) -> Option<f64> {
    let rest = name.strip_prefix("at-")?;
    rest.strip_prefix('w').unwrap_or(rest).parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_parses_or_is_refused() {
        assert_eq!(Spec::parse("0:60:0.5"), Some(Spec { from: 0.0, to: 60.0, step: 0.5 }));
        assert_eq!(Spec::parse("0:60:0.5").unwrap().count(), 121);
        assert_eq!(Spec::parse("4:4:1").unwrap().count(), 1);
        for bad in ["", "0:60", "0:60:0", "5:1:1", "-1:3:1", "a:b:c", "0:1:1:1", "0:inf:1", "0:60:nan", "0:1000000:0.01"] {
            assert_eq!(Spec::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn every_step_gives_one_picture_at_the_first_present_not_before_it() {
        let s = Spec::parse("0:2:0.5").unwrap();
        let (mut next, mut taken) = (0, Vec::new());
        for n in 0..100u32 {
            let at = f64::from(n) * 0.033333;
            if let Some(after) = s.due(at, next) {
                taken.push(n);
                next = after;
            }
        }
        // 0.5 s is present 16 (0.533 s): 15 is at 0.499995 s.
        assert_eq!(taken, [0, 16, 31, 46, 61]);
        // A present far past several moments is one picture.
        assert_eq!(s.due(1.6, 1), Some(4));
        assert_eq!(s.due(9.0, 5), None);
    }

    #[test]
    fn world_times_and_their_folders() {
        assert_eq!(parse_world_times("w:4.2,0.4, 0.8"), Some(vec![0.4, 0.8, 4.2]));
        for bad in ["t:4", "4,5", "w:", "w:x", "w:-1", "w:1,,2"] {
            assert_eq!(parse_world_times(bad), None, "{bad}");
        }
        assert_eq!(world_dir(0.4), "at-w0.4");
        assert_eq!(world_dir(12.0), "at-w12");
        assert_eq!(dir_seconds("at-w0.4"), Some(0.4));
        assert_eq!(dir_seconds("at-90"), Some(90.0));
        assert_eq!(dir_seconds("at-x"), None);
    }
}
