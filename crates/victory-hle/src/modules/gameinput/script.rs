//! `VICTORY_PAD` as a parsed script: `<at>:BUTTON` entries where `<at>` is a
//! time in seconds (`2.8`, `2.8-3.4`) or a title frame (`f120`), mixed in one
//! list (PLAN §24 R1). A press with no end is held 0.25 s, or two frames.
//!
//! A frame entry needs `VICTORY_FRAME_STEP` (`victory_core::frame_clock::frame`
//! counts the presents): without
//! it nothing counts the title's frames, so the entry is refused by name (one
//! warn per entry, once per run) and skipped, and the rest of the script runs.
//! A script of time entries parses and behaves the same either way.
#![cfg_attr(windows, allow(dead_code))]

use std::time::Duration;

use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, MENU, RIGHT, RIGHT_SHOULDER, STICK, UP, VIEW, X, Y};

/// How long a press with no end is held on the real clock.
const HOLD: Duration = Duration::from_millis(250);
/// How many frames a press with no end lasts: the one it names and the next,
/// so a press read once per frame cannot fall between two reads.
const HOLD_FRAMES: u64 = 2;

/// When a press starts or stops: seconds since the pad started, or the title
/// frame it is keyed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When {
    Seconds(Duration),
    Frame(u64),
}

/// One button pressed once, from one instant to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Press {
    pub bit: u32,
    pub from: Option<When>,
    pub to: Option<When>,
}

impl Press {
    /// Whether this press is down at `now` (since the pad started), in title
    /// frame `frame`. An end on the frame clock needs `frame`: without it (no
    /// `VICTORY_FRAME_STEP`) the press cannot be placed and does not fire.
    pub fn holds(&self, now: Duration, frame: Option<u64>) -> bool {
        match (self.from, self.to) {
            // An interval, on one clock or across both.
            (Some(from), Some(to)) => {
                matches!(
                    (reached(from, now, frame), reached(to, now, frame)),
                    (Some(true), Some(false))
                )
            }
            (Some(When::Seconds(start)), None) => (start..start + HOLD).contains(&now),
            (Some(When::Frame(first)), None) => {
                frame.is_some_and(|f| (first..first + HOLD_FRAMES).contains(&f))
            }
            (None, _) => false,
        }
    }
}

/// Whether `when` has come at `now`, frame `frame`; `None` when the clock it is
/// on is not running.
fn reached(when: When, now: Duration, frame: Option<u64>) -> Option<bool> {
    match when {
        When::Seconds(s) => Some(now >= s),
        When::Frame(n) => frame.map(|f| f >= n),
    }
}

/// A parsed script: its presses, and the `f:` entries it refused.
#[derive(Debug, Default)]
pub struct Script {
    pub presses: Vec<Press>,
    pub refused: Vec<String>,
}

impl Script {
    pub fn is_empty(&self) -> bool {
        self.presses.is_empty()
    }

    /// Presses with a frame on either end.
    pub fn frames(&self) -> usize {
        self.presses
            .iter()
            .filter(|p| {
                matches!(p.from, Some(When::Frame(_))) || matches!(p.to, Some(When::Frame(_)))
            })
            .count()
    }

    /// The buttons down at `now` (since the pad started), in title frame
    /// `frame`; `None` is a run with no frame clock.
    pub fn buttons(&self, now: Duration, frame: Option<u64>) -> u32 {
        self.presses
            .iter()
            .filter(|press| press.holds(now, frame))
            .fold(0, |bits, press| bits | press.bit)
    }
}

/// `raw` (`entry,entry,...`) parsed for a run with the frame clock (`step`: is
/// `VICTORY_FRAME_STEP` set). An `f:` entry without it is refused here, by
/// name, and skipped; an entry neither form accepts is skipped as always.
pub fn parse(raw: &str, step: bool) -> Script {
    let mut script = Script::default();
    for entry in raw.split(',') {
        let Some((at, btn)) = entry.trim().split_once(':') else {
            continue;
        };
        let Some(bit) = button(btn) else { continue };
        if let Some(frame) = frame_at(at) {
            if !step {
                refused(&mut script, entry.trim());
            } else {
                script.presses.push(Press {
                    bit,
                    from: Some(When::Frame(frame)),
                    to: None,
                });
            }
            continue;
        }
        let Some((from, to)) = interval(at) else {
            continue;
        };
        let ends = (Some(When::Seconds(from)), to.map(When::Seconds));
        script.presses.push(Press {
            bit,
            from: ends.0,
            to: ends.1,
        });
    }
    script
}

fn refused(script: &mut Script, entry: &str) {
    tracing::warn!(
        entry,
        "VICTORY_PAD: `f:` entry skipped: frame numbers need VICTORY_FRAME_STEP"
    );
    script.refused.push(entry.to_owned());
}

/// `f0` -> `0`. `f`, `f-1`, `fx`, `f1.5` and `f+1` are not frames (`None`):
/// digits and nothing else, so a comment's `f:+1` is not read as frame 1.
fn frame_at(text: &str) -> Option<u64> {
    let digits = text.trim().strip_prefix(['f', 'F'])?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// `2.8` -> 2.8 and no end; `2.8-3.4` -> both. A bad number on either side is
/// no entry, as it has always been.
fn interval(text: &str) -> Option<(Duration, Option<Duration>)> {
    let seconds = |s: &str| Duration::try_from_secs_f64(s.trim().parse().ok()?).ok();
    match text.split_once('-') {
        Some((a, b)) => Some((seconds(a)?, Some(seconds(b)?))),
        None => seconds(text).map(|t| (t, None)),
    }
}

/// The button bits `VICTORY_PAD` names; `None` for anything else, which a
/// script skips.
fn button(name: &str) -> Option<u32> {
    Some(match name.trim().to_ascii_uppercase().as_str() {
        "A" => A,
        "B" => B,
        "X" => X,
        "Y" => Y,
        "MENU" | "START" => MENU,
        "VIEW" | "BACK" => VIEW,
        "UP" => UP,
        "DOWN" => DOWN,
        "LEFT" => LEFT,
        "RIGHT" => RIGHT,
        "LB" => LEFT_SHOULDER,
        "RB" => RIGHT_SHOULDER,
        // Not buttons: a stick pushed to its end, a trigger pulled
        // (`STICK` bits, turned into axes when the state is read).
        "LS_UP" => STICK,
        "LS_DOWN" => STICK << 1,
        "LS_LEFT" => STICK << 2,
        "LS_RIGHT" => STICK << 3,
        "RS_UP" => STICK << 4,
        "RS_DOWN" => STICK << 5,
        "RS_LEFT" => STICK << 6,
        "RS_RIGHT" => STICK << 7,
        "LT" => STICK << 8,
        "RT" => STICK << 9,
        _ => return None,
    })
}

/// Presses A while the title's start screen is up: the clock script cannot know
/// when it arrives (6-14 s in), so its A lands up to 0.7 s late. A press is held
/// [`HOLD`] and repeated every [`AUTO_EVERY`] while the screen stays (a press
/// that lands while the prompts still fade in is dropped by the title).
#[derive(Default)]
pub struct AutoA {
    last: Option<Duration>,
}

/// Spacing of automatic presses.
const AUTO_EVERY: Duration = Duration::from_millis(700);

impl AutoA {
    /// Whether A is down at `now` (since the pad started), `on_start_screen`
    /// saying the title's start screen is shown.
    pub fn held(&mut self, now: Duration, on_start_screen: bool) -> bool {
        if let Some(at) = self.last
            && now < at + HOLD {
                return true;
            }
        if on_start_screen && self.last.is_none_or(|at| now >= at + AUTO_EVERY) {
            self.last = Some(now);
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The buttons down at `at` seconds, in `frame`.
    fn at(script: &Script, seconds: f64, frame: Option<u64>) -> u32 {
        script.buttons(Duration::from_secs_f64(seconds), frame)
    }

    #[test]
    fn a_script_of_times_reads_as_it_always_did() {
        for step in [true, false] {
            let s = parse("2.8:A, 3.0-3.4:B", step);
            assert_eq!(s.frames(), 0, "step {step}");
            assert_eq!(at(&s, 2.75, Some(0)), 0);
            assert_eq!(at(&s, 2.8, Some(0)), A);
            assert_eq!(at(&s, 2.9, Some(0)), A);
            assert_eq!(at(&s, 3.1, Some(0)), B);
            assert_eq!(at(&s, 3.4, Some(0)), 0);
        }
    }

    #[test]
    fn times_and_frames_mix_in_one_script() {
        let s = parse("2.8:A,f3:B,f0:X,4.0:Y", true);
        assert_eq!(s.presses.len(), 4);
        assert_eq!(s.frames(), 2);
        // Frame 0 and 2.8 s at once: X's two frames and A's hold overlap.
        assert_eq!(at(&s, 2.8, Some(0)), A | X);
        assert_eq!(at(&s, 2.8, Some(2)), A, "f0 is over by frame 2");
        assert_eq!(at(&s, 2.8, Some(3)), A | B);
        assert_eq!(at(&s, 4.0, Some(0)), X | Y);
        assert_eq!(at(&s, 4.0, Some(3)), B | Y);
    }

    #[test]
    fn frame_zero_is_a_frame_like_any_other() {
        let s = parse("f0:A", true);
        assert_eq!(at(&s, 0.0, Some(0)), A);
        assert_eq!(at(&s, 0.0, Some(1)), A, "held for two frames");
        assert_eq!(at(&s, 0.0, Some(2)), 0);
        assert_eq!(at(&s, 0.0, None), 0, "no clock, no frame 0");
    }

    #[test]
    fn a_duplicate_frame_presses_both_buttons() {
        let s = parse("f5:A,f5:B", true);
        assert_eq!(at(&s, 0.0, Some(5)), A | B);
        assert_eq!(at(&s, 0.0, Some(4)), 0);
        assert_eq!(at(&s, 0.0, Some(6)), A | B, "frame 5 is held for two");
        assert_eq!(at(&s, 0.0, Some(7)), 0);
    }

    #[test]
    fn auto_a_presses_on_the_start_screen_and_repeats() {
        let mut a = AutoA::default();
        let ms = Duration::from_millis;
        assert!(!a.held(ms(100), false), "no start screen, no press");
        assert!(a.held(ms(200), true), "press at once");
        assert!(a.held(ms(400), true), "held 0.25 s");
        assert!(!a.held(ms(500), true), "released between presses");
        assert!(!a.held(ms(850), true), "0.7 s not yet");
        assert!(a.held(ms(900), true), "second press");
        assert!(a.held(ms(1100), false), "a press in progress finishes");
        assert!(!a.held(ms(1200), false), "screen gone: no new press");
        assert!(!a.held(ms(3000), false));
    }

    #[test]
    fn an_empty_script_holds_nothing() {
        for raw in ["", " ", ",", ",,", "  ,  ,  "] {
            let s = parse(raw, true);
            assert!(s.is_empty(), "{raw:?}");
            assert_eq!(s.buttons(Duration::ZERO, Some(0)), 0, "{raw:?}");
        }
    }

    #[test]
    fn a_bad_frame_entry_is_skipped() {
        for raw in [
            "f:A",
            "f:",
            "Fx:B",
            "f-1:A",
            "f+1:A",
            "f1.5:A",
            "f: A",
            "f:A,2.8:B",
        ] {
            let s = parse(raw, true);
            assert!(s.refused.is_empty(), "{raw:?} is not a frame");
            assert_eq!(s.frames(), 0, "{raw:?}");
            // The times around it still run.
            assert_eq!(
                s.presses.len(),
                usize::from(raw.ends_with("2.8:B")),
                "{raw:?}"
            );
        }
    }

    #[test]
    fn without_a_locked_clock_a_frame_entry_is_refused_by_name() {
        let s = parse("2.8:A,f3:B,4.0:A", false);
        assert_eq!(s.refused, ["f3:B"]);
        assert_eq!(s.presses.len(), 2, "the time entries still run");
        assert_eq!(s.frames(), 0);
        assert_eq!(at(&s, 2.8, None), A);
        // Refused and skipped: nothing fires for frame 3.
        assert_eq!(at(&s, 3.5, Some(3)), 0);
    }

    #[test]
    fn a_time_and_a_frame_can_name_the_same_instant() {
        let s = parse("2.8:A,f1:B", true);
        assert_eq!(at(&s, 2.8, Some(1)), A | B, "both at once");
        assert_eq!(at(&s, 2.8, None), A, "only the time one without a clock");
        // Five seconds in, a title still on frame 1 has B down and A's hold
        // long over: the title's frame places a frame press, not the clock.
        assert_eq!(at(&s, 5.0, Some(1)), B);
        assert_eq!(at(&s, 5.0, Some(3)), 0, "both over by frame 3");
    }
}
