//! The deltas one run derived its frame times from (`--trace-dt`, PLAN §24
//! Physics).
//!
//! `victory-soak --trace-dt` hands the child a per-run file
//! (`VICTORY_TRACE_DT=<out>/trace-dt-<attempt>-<seq>.txt`, the way
//! `VICTORY_FRAME_DUMP` gets one) and reads it back here: one `<frame>
//! <dt_ns>` line per frame the title derived its delta on. Both halves are
//! functions of text — the parser skips a line it cannot read rather than
//! guessing at it — so the whole section is table-tested with no child, no
//! device and no clock.
//!
//! **The child half does not exist yet:** nothing writes that file today, so a
//! run that asks for the trace gets an empty one and no section. A summary
//! invented from nothing would be worse than an admitted gap; `soak_run` says
//! where the emission belongs.

use std::path::Path;

/// The switch this section appears under.
pub const SWITCH: &str = "VICTORY_TRACE_DT";

/// A delta above this many times the median is a spike.
const SPIKE_FACTOR: f64 = 2.0;

/// How many spike frame numbers the summary names.
const NAMED_SPIKES: usize = 5;

/// Whether a switch's value turns it on: set, and neither empty nor `0`.
fn is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether this run asked for the trace, read from the environment.
pub fn asked() -> bool {
    is_on(std::env::var_os(SWITCH).as_deref())
}

/// One line of the child's trace: the frame number and the delta it derived.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dt {
    frame: u64,
    ns: u64,
}

/// What one run's trace adds up to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraceDt {
    /// Lines that parsed: one per frame the title derived a delta on.
    pub frames: usize,
    pub min_ms: f64,
    pub median_ms: f64,
    pub max_ms: f64,
    /// Deltas of exactly zero: frames that did not advance the title's clock.
    pub zeros: usize,
    /// Deltas more than twice the median.
    pub spikes: usize,
    /// The frame numbers of the first five spikes, in the file's order.
    pub first_spikes: Vec<u64>,
}

impl TraceDt {
    /// Reads the child's trace; `None` when the run wrote none, or wrote
    /// nothing this can read (an empty file, every line malformed).
    pub fn load(path: &Path) -> Option<TraceDt> {
        let text = std::fs::read_to_string(path).ok()?;
        let trace = TraceDt::parse(&text);
        (trace.frames > 0).then_some(trace)
    }

    /// One `<frame> <dt_ns>` line per frame, anything else skipped.
    pub fn parse(text: &str) -> TraceDt {
        let mut samples = Vec::new();
        for line in text.lines() {
            let mut fields = line.split_whitespace();
            let (Some(frame), Some(ns)) = (fields.next(), fields.next()) else {
                continue;
            };
            let (Ok(frame), Ok(ns)) = (frame.parse::<u64>(), ns.parse::<u64>()) else {
                continue;
            };
            samples.push(Dt { frame, ns });
        }
        TraceDt::of(&samples)
    }

    /// The summary of a frame-order list of deltas. An empty list is an empty
    /// summary, not a zero that reads like a measurement.
    fn of(samples: &[Dt]) -> TraceDt {
        if samples.is_empty() {
            return TraceDt::default();
        }
        let mut ns: Vec<u64> = samples.iter().map(|d| d.ns).collect();
        ns.sort_unstable();
        let median = median_ns(&ns);
        let spikes: Vec<u64> = samples
            .iter()
            .filter(|d| median > 0.0 && d.ns as f64 > SPIKE_FACTOR * median)
            .map(|d| d.frame)
            .collect();
        TraceDt {
            frames: samples.len(),
            min_ms: ns[0] as f64 / 1e6,
            median_ms: median / 1e6,
            max_ms: ns[ns.len() - 1] as f64 / 1e6,
            zeros: samples.iter().filter(|d| d.ns == 0).count(),
            spikes: spikes.len(),
            first_spikes: spikes.iter().copied().take(NAMED_SPIKES).collect(),
        }
    }

    /// Lines for `report.txt`, in the counters section's shape: what the run
    /// derived its deltas from, then what that adds up to.
    pub fn lines(&self) -> Vec<String> {
        let spikes = if self.first_spikes.is_empty() {
            "none".to_owned()
        } else {
            self.first_spikes
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        vec![
            format!(
                "trace dt      {} frames, dt {:.3}/{:.3}/{:.3} ms min/median/max ({SWITCH})",
                self.frames, self.min_ms, self.median_ms, self.max_ms
            ),
            format!(
                "  {} zero, {} spike (>2x median) at frames {spikes}",
                self.zeros, self.spikes
            ),
        ]
    }

    /// The `"trace_dt"` object for `report.json`.
    pub fn json(&self) -> String {
        let spikes: Vec<String> = self.first_spikes.iter().map(u64::to_string).collect();
        format!(
            "{{\"frames\":{},\"min_ms\":{:.3},\"median_ms\":{:.3},\"max_ms\":{:.3},\
             \"zeros\":{},\"spikes\":{},\"first_spikes\":[{}]}}",
            self.frames,
            self.min_ms,
            self.median_ms,
            self.max_ms,
            self.zeros,
            self.spikes,
            spikes.join(",")
        )
    }
}

/// The median of a sorted list of deltas, in nanoseconds.
fn median_ns(sorted: &[u64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2] as f64
    } else {
        (sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_file_is_no_section() {
        let trace = TraceDt::parse("");
        assert_eq!(trace, TraceDt::default());
        assert_eq!(trace.frames, 0);
        // White space and blank lines are not frames either.
        assert_eq!(TraceDt::parse("\n  \n\t\n").frames, 0);
        // Neither is a file that does not exist.
        assert!(TraceDt::load(Path::new("/nonexistent/trace-dt.txt")).is_none());
    }

    #[test]
    fn a_single_line_is_its_own_median() {
        let trace = TraceDt::parse("7 16666667\n");
        assert_eq!(trace.frames, 1);
        assert_eq!(trace.min_ms, 16.666667);
        assert_eq!(trace.median_ms, 16.666667);
        assert_eq!(trace.max_ms, 16.666667);
        assert_eq!(trace.zeros, 0);
        assert_eq!(trace.spikes, 0);
        assert!(trace.first_spikes.is_empty());
        // One line is not a spike against itself, however long it is.
        assert_eq!(TraceDt::parse("1 9000000000\n").spikes, 0);
    }

    #[test]
    fn junk_lines_are_skipped_not_guessed_at() {
        let text = "frame dt_ns\n\nnonsense\n3\n4 abc\n-1 500\n5 16000000 99\n";
        let trace = TraceDt::parse(text);
        assert_eq!(trace.frames, 1, "{trace:?}");
        assert_eq!(trace.median_ms, 16.0);
        // A partial or negative line keeps nothing.
        assert_eq!(TraceDt::parse("2 -16000000\n").frames, 0);
    }

    #[test]
    fn zero_deltas_are_counted() {
        // Most frames did not advance the clock: the median is zero, so there
        // is no rate for anything to spike against.
        let trace = TraceDt::parse("0 0\n1 0\n2 16666667\n3 0\n4 16666667\n");
        assert_eq!(trace.frames, 5);
        assert_eq!(trace.zeros, 3);
        assert_eq!(trace.spikes, 0);
        assert_eq!(trace.min_ms, 0.0);
        assert_eq!(trace.median_ms, 0.0);
        assert_eq!(trace.max_ms, 16.666667);
    }

    #[test]
    fn a_spike_series_names_its_first_five_frames() {
        // Ten frames at 16.6 ms, then one 500 ms stall: the stall is the only
        // delta above twice the median.
        let mut text = String::new();
        for frame in 0..10 {
            text.push_str(&format!("{frame} 16666667\n"));
        }
        text.push_str("10 500000000\n");
        let trace = TraceDt::parse(&text);
        assert_eq!(trace.frames, 11);
        assert_eq!(trace.spikes, 1);
        assert_eq!(trace.first_spikes, vec![10]);
        assert_eq!(trace.max_ms, 500.0);

        // Six spikes: the summary names only the first five.
        let mut text = String::new();
        for frame in 0..4 {
            text.push_str(&format!("{frame} 10000000\n"));
        }
        for frame in 4..10 {
            text.push_str(&format!("{frame} 30000000\n"));
        }
        let trace = TraceDt::parse(&text);
        // The median of a deliberate series is the dominance, not the rate:
        // two rates in one file leave nothing more than twice the median.
        assert_eq!(trace.median_ms, 30.0);
        assert_eq!(trace.spikes, 0, "{trace:?}");
        let text = format!(
            "{text}10 90000000\n11 91000000\n12 92000000\n13 93000000\n14 94000000\n15 95000000\n"
        );
        let trace = TraceDt::parse(&text);
        assert_eq!(trace.spikes, 6, "{trace:?}");
        assert_eq!(trace.first_spikes, vec![10, 11, 12, 13, 14]);
    }

    #[test]
    fn the_report_lines_and_json_carry_every_number() {
        let trace = TraceDt::parse("0 16666667\n1 16666667\n2 0\n3 40000000\n");
        let lines = trace.lines().join("\n");
        assert!(lines.contains("4 frames"), "{lines}");
        assert!(
            lines.contains("0.000/16.667/40.000 ms min/median/max"),
            "{lines}"
        );
        assert!(
            lines.contains("1 zero, 1 spike (>2x median) at frames 3"),
            "{lines}"
        );
        assert!(lines.contains(SWITCH), "{lines}");
        let json = trace.json();
        assert!(json.contains("\"frames\":4"), "{json}");
        assert!(json.contains("\"median_ms\":16.667"), "{json}");
        assert!(json.contains("\"first_spikes\":[3]"), "{json}");
        // Nothing spiking says so in words, not with an empty list.
        assert!(TraceDt::parse("0 1000000\n1 1000000\n").lines()[1].ends_with("at frames none"));
    }

    #[test]
    fn unset_empty_and_zero_do_not_ask() {
        use std::ffi::OsStr;
        assert!(!is_on(None));
        assert!(!is_on(Some(OsStr::new(""))));
        assert!(!is_on(Some(OsStr::new("0"))));
        assert!(is_on(Some(OsStr::new("/out/trace-dt-1-1.txt"))));
    }
}
