//! The range-probe table of one run (`VICTORY_RANGE_PROBE`, PLAN §24 R4).
//!
//! `victory_formats::range_probe` owns what a count of NaN means for a console
//! pixel format and how the pass table reads; this module is the harness half:
//! the child's `frame_dump` writes one line per pass of the presented frame
//! (`index|shader|width|height|format`) because that is where a frame's passes
//! are recorded, and here that list becomes the table `report.txt` prints
//! beside the counters. `report.json` carries the same rows.
//!
//! **Nothing is reduced.** The device half (`victory_gpu::range_probe`) answers
//! `None` today, so no row has stats and every one reads `not probed` — a
//! number the report could not attribute is worse than an admitted gap.

use std::path::Path;

use victory_formats::range_probe::{Pass, Report};

/// The switch this section appears under.
pub const SWITCH: &str = "VICTORY_RANGE_PROBE";

/// Whether a switch's value turns it on: set, and neither empty nor `0`.
fn is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether this run asked for the probe, read from the environment.
pub fn asked() -> bool {
    is_on(std::env::var_os(SWITCH).as_deref())
}

/// One run's pass list, as the probe's report.
pub struct RangeProbe {
    report: Report,
}

impl RangeProbe {
    /// Reads the child's pass list; `None` when the run wrote none, or wrote
    /// nothing this can read (no passes recorded, every line malformed).
    pub fn load(path: &Path) -> Option<RangeProbe> {
        let text = std::fs::read_to_string(path).ok()?;
        let probe = RangeProbe::parse(&text);
        (!probe.report.passes().is_empty()).then_some(probe)
    }

    /// The pass list of a frame, one `index|name|width|height|format` per
    /// pass. A line that does not parse is skipped rather than guessed at.
    pub fn parse(text: &str) -> RangeProbe {
        let mut report = Report::new();
        for line in text.lines() {
            let mut fields = line.trim().split('|');
            let (Some(index), Some(name), Some(width), Some(height), Some(dxgi)) = (
                fields.next().and_then(|f| f.parse::<u32>().ok()),
                fields.next(),
                fields.next().and_then(|f| f.parse::<u32>().ok()),
                fields.next().and_then(|f| f.parse::<u32>().ok()),
                fields.next().and_then(|f| f.parse::<i32>().ok()),
            ) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            report.push(Pass {
                index,
                name: name.to_owned(),
                width,
                height,
                // A Vulkan format number is not a DXGI one: the pass list
                // stores the number the console named, which `Reduction::of`
                // classifies (`DXGI_FORMAT_<n>` for one it does not).
                dxgi: u32::try_from(dxgi.max(0)).unwrap_or(0),
                reversed_z: false,
                // The device half never ran: this is the hole, said out loud.
                stats: None,
            });
        }
        RangeProbe { report }
    }

    /// Lines for `report.txt`, in the counters section's shape: a heading that
    /// says what asked, then the table.
    pub fn lines(&self) -> Vec<String> {
        let passes = self.report.passes().len();
        let mut out = vec![format!(
            "range probe   {passes} passes of the presented frame ({SWITCH}); no device reduction ran, so no row carries a number:"
        )];
        for line in self.report.table().lines() {
            out.push(format!("  {line}"));
        }
        out
    }

    /// The `"range_probe"` object for `report.json`: one record per pass, with
    /// `probed` false until a device reduction answers.
    pub fn json(&self) -> String {
        let rows: Vec<String> = self
            .report
            .passes()
            .iter()
            .map(|p| {
                format!(
                    "{{\"index\":{},\"name\":{},\"width\":{},\"height\":{},\"format\":{},\"probed\":{}}}",
                    p.index,
                    crate::report::json_quoted(&p.name),
                    p.width,
                    p.height,
                    p.dxgi,
                    p.stats.is_some()
                )
            })
            .collect();
        format!("{{\"passes\":[{}]}}", rows.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_list_becomes_rows_that_admit_nothing_was_probed() {
        let probe = RangeProbe::parse("0|PS_Fullscreen|8|8|26\n1|CS_Bloom_Down|4|4|67\n");
        assert_eq!(probe.report.passes().len(), 2);
        let text = probe.lines().join("\n");
        assert!(text.contains("2 passes"), "{text}");
        assert!(text.contains("PS_Fullscreen") && text.contains("R11G11B10"), "{text}");
        // Every row is unprobed: the seam answers `None`, so no number here.
        assert_eq!(text.matches("not probed").count(), 2, "{text}");
        assert!(probe.json().contains("\"probed\":false"));
    }

    #[test]
    fn malformed_lines_are_skipped_and_an_empty_list_is_no_section() {
        let probe = RangeProbe::parse("garbage\n|||\n0|PS_A|1|2|41\n");
        assert_eq!(probe.report.passes().len(), 1);
        assert!(RangeProbe::parse("").report.passes().is_empty());
        assert!(RangeProbe::load(Path::new("/nonexistent/range-probe.txt")).is_none());
    }

    #[test]
    fn unset_empty_and_zero_do_not_ask() {
        use std::ffi::OsStr;
        assert!(!is_on(None));
        assert!(!is_on(Some(OsStr::new(""))));
        assert!(!is_on(Some(OsStr::new("0"))));
        assert!(is_on(Some(OsStr::new("1"))));
    }
}
