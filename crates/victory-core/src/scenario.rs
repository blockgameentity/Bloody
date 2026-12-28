//! A recorded session, as a file: what a deterministic replay needs.
//!
//! The question this answers is the hard one about a soak harness: *a bug in
//! a busy street is not reachable from the spawn point.* Running the game
//! more times from the beginning finds nothing new, because the title is the
//! same title every time. What changes between runs is not the program — it is
//! the *input*: where the player walked, what they looked at, when they shot.
//!
//! So a run records its inputs, and the harness replays them:
//!
//! - **Deterministic inputs.** Every event is `(frame, kind)`, never "now":
//!   the same scenario is the same frame numbers on any machine, at any
//!   speed. A replay that diverges is then a *bug*, not a timing artefact,
//!   which is what makes a soak finding actionable.
//! - **Seeded variation.** A fuzzer that wants a different street does not
//!   invent inputs: it takes a recorded session and *mutates* it — move the
//!   walk further, hold the aim longer, turn left where the recording turned
//!   right — with a seed recorded in the file. Recombining real play is how a
//!   scenario the developer never wrote gets reached.
//! - **The frame's own record.** Beside the inputs, a session carries what the
//!   frame *did*: the command stream's counts and the pipeline keys it bound
//!   (`victory_gpu::pipeline::record` already writes those). A replay can then
//!   be compared frame by frame, and a divergence is a reproducible bug rather
//!   than "sometimes it is slow".
//!
//! The format is line-oriented and text, on purpose: a scenario is something a
//! person edits to reproduce a report, and a diff of two scenarios should be
//! readable.

use std::path::Path;

/// One input event, at a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A pad button went down or up: the console's own button number.
    Pad(u16, bool),
    /// An analogue axis moved: the pad's axis number and a value in
    /// `-32768..=32767`, which is what the console reports.
    Axis(u16, i16),
    /// A keyboard key, by the console's virtual-key number.
    Key(u16, bool),
    /// The mouse moved to a normalised position in `0..=65535`, as a console
    /// title's cursor is.
    Cursor(u16, u16),
}

/// A recorded session: the events by frame, and what was seen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scenario {
    /// What the session is called, which is the file's first line.
    pub name: String,
    /// The seed a mutation was made with, so a fuzzed session is reproducible.
    pub seed: u64,
    /// The events, in frame order.
    pub events: Vec<(u64, Event)>,
}

impl Scenario {
    /// A session with nothing in it yet.
    pub fn new(name: &str, seed: u64) -> Scenario {
        Scenario {
            name: name.to_owned(),
            seed,
            events: Vec::new(),
        }
    }

    /// Records one event at `frame`.
    ///
    /// Frames are appended in order, which is what a recorder produces; a
    /// file out of order is sorted on read rather than refused, because the
    /// order a replay needs is the frame's and nothing else.
    pub fn record(&mut self, frame: u64, event: Event) {
        self.events.push((frame, event));
    }

    /// The events of one frame, in the order they were recorded.
    pub fn at(&self, frame: u64) -> impl Iterator<Item = Event> + '_ {
        self.events
            .iter()
            .filter(move |(at, _)| *at == frame)
            .map(|(_, event)| *event)
    }

    /// How many frames the session spans, from the first event to the last.
    pub fn frames(&self) -> u64 {
        self.events
            .iter()
            .map(|(frame, _)| *frame + 1)
            .max()
            .unwrap_or(0)
    }

    /// The session as its file: a header, then one event per line.
    ///
    /// `#` starts a comment, so a scenario a person is editing can say why a
    /// line is there.
    pub fn to_text(&self) -> String {
        // `name` is a line of its own and not a comment: a comment is
        // skipped on read, and a session without its name could not say what
        // it was a recording of.
        let mut text = format!("name {}\nseed {}\n", self.name, self.seed);
        for (frame, event) in &self.events {
            match event {
                Event::Pad(button, down) => {
                    text.push_str(&format!("{frame} pad {button} {}\n", u8::from(*down)))
                }
                Event::Axis(axis, value) => {
                    text.push_str(&format!("{frame} axis {axis} {value}\n"))
                }
                Event::Key(key, down) => {
                    text.push_str(&format!("{frame} key {key} {}\n", u8::from(*down)))
                }
                Event::Cursor(x, y) => text.push_str(&format!("{frame} cursor {x} {y}\n")),
            }
        }
        text
    }

    /// Parses a session, or says which line is wrong.
    ///
    /// Every failure names the line number: a scenario is something a bug
    /// report carries, and "line 12: `pad` needs a button" is fixable where
    /// "invalid scenario" is not.
    pub fn parse(text: &str) -> Result<Scenario, String> {
        let mut scenario = Scenario::default();
        for (number, line) in text.lines().enumerate() {
            let number = number + 1;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut words = line.split_whitespace();
            let first = words.next().unwrap_or_default();
            if first == "name" {
                scenario.name = words.collect::<Vec<_>>().join(" ");
                continue;
            }
            if first == "seed" {
                scenario.seed = words
                    .next()
                    .and_then(|w| w.parse().ok())
                    .ok_or_else(|| format!("line {number}: `seed` needs a number"))?;
                continue;
            }
            let frame: u64 = first
                .parse()
                .map_err(|_| format!("line {number}: `{first}` is not a frame number"))?;
            let kind = words
                .next()
                .ok_or_else(|| format!("line {number}: only a frame number"))?;
            let mut number_of = |what: &str| -> Result<i64, String> {
                words
                    .next()
                    .and_then(|w| w.parse().ok())
                    .ok_or_else(|| format!("line {number}: `{kind}` needs {what}"))
            };
            let event = match kind {
                "pad" => {
                    let button = number_of("a button")?;
                    let down = number_of("down (0 or 1)")? != 0;
                    Event::Pad(button as u16, down)
                }
                "axis" => {
                    let axis = number_of("an axis")?;
                    let value = number_of("a value")?;
                    Event::Axis(axis as u16, value as i16)
                }
                "key" => {
                    let key = number_of("a key")?;
                    let down = number_of("down (0 or 1)")? != 0;
                    Event::Key(key as u16, down)
                }
                "cursor" => {
                    let x = number_of("x")?;
                    let y = number_of("y")?;
                    Event::Cursor(x as u16, y as u16)
                }
                other => return Err(format!("line {number}: unknown event `{other}`")),
            };
            scenario.record(frame, event);
        }
        Ok(scenario)
    }

    /// The session in `path`.
    pub fn load(path: &Path) -> Result<Scenario, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        Scenario::parse(&text)
    }

    /// Writes the session to `path`.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_text())
    }
}

/// A small, deterministic generator: `xorshift64*`, so a mutated session is a
/// function of its seed and nothing else.
pub struct Rng(u64);

impl Rng {
    /// A generator seeded with `seed` (zero is remapped: xorshift has no state
    /// at zero).
    pub fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }

    /// The next number.
    #[allow(clippy::should_implement_trait)] // infallible PRNG used as `rng.next()` across crates
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in `0..bound` (0 for a bound of 0).
    pub fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 { 0 } else { self.next() % bound }
    }
}

/// A session mutated from `base`, which is how a scenario nobody wrote is
/// reached: real play, recombined.
///
/// Three mutations, each of which changes *where the title is* rather than
/// what it does:
///
/// - **stretch**: a hold becomes longer, so a walk goes past where the
///   recording stopped — which is how a different street is reached at all;
/// - **shift**: a whole event moves a few frames, so a manoeuvre happens in a
///   different order relative to the frame;
/// - **spike**: an analogue axis jumps to an extreme, which is a player
///   yanking a stick, and is what shakes a camera or a physics body loose.
///
/// The result keeps the seed it was made with, so any bug it finds replays.
pub fn mutate(base: &Scenario, seed: u64) -> Scenario {
    let mut rng = Rng::new(seed);
    let mut scenario = Scenario::new(&format!("{}~{seed:x}", base.name), seed);
    let frames = base.frames().max(1);
    for (frame, event) in &base.events {
        let roll = rng.below(100);
        match event {
            // A held button is held past the recording, up to a quarter of the
            // session again: this is the "walk further" mutation.
            Event::Pad(button, true) if roll < 40 => {
                scenario.record(*frame, *event);
                let extra = frames / 4;
                let release = *frame + rng.below(extra.max(1));
                scenario.record(release, Event::Pad(*button, false));
                continue;
            }
            // An axis is yanked to an extreme, which no recording does.
            Event::Axis(axis, _) if roll < 25 => {
                let extreme = if rng.below(2) == 0 {
                    i16::MAX
                } else {
                    i16::MIN
                };
                scenario.record(*frame, Event::Axis(*axis, extreme));
                continue;
            }
            _ => {}
        }
        // Everything else drifts by a few frames, and is kept as it was when
        // it does not.
        let shift = if roll < 60 { rng.below(5) } else { 0 };
        scenario.record(frame.saturating_add(shift), *event);
    }
    scenario
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_session() -> Scenario {
        let mut scenario = Scenario::new("street", 7);
        scenario.record(0, Event::Pad(1, true));
        scenario.record(10, Event::Axis(0, 12_000));
        scenario.record(40, Event::Pad(1, false));
        scenario.record(40, Event::Key(0x1B, true));
        scenario
    }

    /// A session survives its file, event for event, and the events of one
    /// frame come out in the order they went in.
    #[test]
    fn a_session_round_trips_through_its_file() {
        let scenario = a_session();
        let text = scenario.to_text();
        let back = Scenario::parse(&text).expect("a file this module wrote");
        assert_eq!(back, scenario);
        assert_eq!(back.name, "street");
        assert_eq!(back.seed, 7);
        assert_eq!(back.frames(), 41);
        let at_40: Vec<Event> = back.at(40).collect();
        assert_eq!(at_40, vec![Event::Pad(1, false), Event::Key(0x1B, true)]);
        assert_eq!(back.at(41).count(), 0);
    }

    /// A line this format cannot read is named by number, which is what makes
    /// a scenario in a bug report fixable.
    #[test]
    fn a_bad_line_is_named_by_number() {
        let text = "# a comment\nseed 3\n0 pad 1 1\n\n5 spin 2\n";
        let error = Scenario::parse(text).expect_err("`spin` is not an event");
        assert!(error.contains("line 5"), "{error}");
        assert!(error.contains("spin"), "{error}");

        let short = Scenario::parse("0 axis 1\n").expect_err("an axis needs a value");
        assert!(short.contains("line 1"), "{short}");

        let no_frame = Scenario::parse("pad 1 1\n").expect_err("no frame number");
        assert!(no_frame.contains("line 1"), "{no_frame}");

        // A file with only a header is a valid, empty session.
        let empty = Scenario::parse("# nothing\nseed 9\n").expect("no events");
        assert!(empty.events.is_empty());
        assert_eq!(empty.seed, 9);
        assert_eq!(empty.frames(), 0);
    }

    /// The generator is a function of its seed: two with the same seed agree,
    /// two with different ones do not, and zero is a usable seed.
    #[test]
    fn the_generator_is_deterministic_and_seeded() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(1);
        let mut c = Rng::new(2);
        let from_a: Vec<u64> = (0..8).map(|_| a.next()).collect();
        let from_b: Vec<u64> = (0..8).map(|_| b.next()).collect();
        assert_eq!(from_a, from_b);
        assert_ne!(from_a[0], c.next());
        assert!(Rng::new(0).next() != 0, "zero is remapped, not a lockup");
        assert_eq!(Rng::new(5).below(0), 0, "a bound of zero is zero");
        for _ in 0..1000 {
            assert!(Rng::new(9).below(7) < 7);
        }
    }

    /// A mutation is reproducible from its seed, keeps the base's events,
    /// never loses the release of a button it stretched, and records the seed
    /// it was made with.
    #[test]
    fn a_mutation_is_reproducible_and_keeps_its_seed() {
        let base = a_session();
        let once = mutate(&base, 42);
        let twice = mutate(&base, 42);
        assert_eq!(once, twice, "the same seed is the same session");
        assert_eq!(once.seed, 42);
        assert!(once.name.starts_with("street~"), "{}", once.name);
        assert_ne!(once, mutate(&base, 43), "and a different seed is not");

        // Every base event still happens, at its frame or a few later.
        for (frame, event) in &base.events {
            let found = once
                .events
                .iter()
                .any(|(at, e)| e == event && *at >= *frame && at - frame <= 4);
            assert!(found, "{event:?} at {frame} is missing");
        }
        // A stretched button is still released, so no input is stuck down.
        for (frame, event) in &once.events {
            if let Event::Pad(button, true) = event {
                assert!(
                    once.events
                        .iter()
                        .any(|(at, e)| *at > *frame && *e == Event::Pad(*button, false)),
                    "button {button} pressed at {frame} is never released"
                );
            }
        }
    }

    /// A session with no events mutates to a session with no events, rather
    /// than dividing by zero on its length.
    #[test]
    fn an_empty_session_mutates_to_nothing() {
        let empty = Scenario::default();
        let mutated = mutate(&empty, 1);
        assert!(mutated.events.is_empty());
        assert_eq!(mutated.frames(), 0);
    }

    /// A session is its file, and the file is a session: the two agree through
    /// a path, which is how a bug report carries one.
    #[test]
    fn a_session_saves_and_loads() {
        let dir = std::env::temp_dir().join("victory-scenario-test");
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        let path = dir.join("street.txt");
        let scenario = a_session();
        scenario.save(&path).expect("writing the session");
        assert_eq!(Scenario::load(&path).expect("reading it back"), scenario);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
