//! The pass table of one run (`VICTORY_RANGE_PROBE`, PLAN §24 R3/R4).
//!
//! `victory-gpu`'s frame dump records a frame's passes, and with the probe on
//! the child writes one line per pass beside the dump: the pass index, the
//! shader that wrote it, its extent, its destination's format, and — once the
//! device reduction runs — the NaN and infinity counts and each channel's
//! extremes. This module is the harness half: a tolerant parser for that list,
//! the table `report.txt` prints, and the rows `report.json` carries so
//! `--diff` can name the first pass that differs.
//!
//! **Tolerant on purpose.** The record is another worker's to define, so a line
//! with only the five columns the list has always had is a pass no reduction
//! covered (`not probed`), a line whose extra columns do not parse keeps its
//! pass and drops only the numbers, and a run that never asked writes no list
//! at all — then there is no section and the report is what it was.

use std::path::Path;

use victory_formats::range_probe::Reduction;

/// The switch this section appears under.
pub const SWITCH: &str = "VICTORY_RANGE_PROBE";

/// One channel's extremes over a pass's target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub min: f32,
    pub max: f32,
}

/// What a pass's reduction counted. `channels` is empty for a format whose
/// values were not ranged (an integer one), which is a fact, not a gap.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub nan: u64,
    pub inf: u64,
    pub channels: Vec<Channel>,
}

/// One row of the table: a pass, and what a reduction found in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The pass's index in the frame, as a dump numbers them (`22`).
    pub index: u32,
    /// The pass's name, as the shader table names it (`CS_Bloom_Down`).
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// DXGI format number of the image the pass wrote.
    pub dxgi: u32,
    /// `None` when no reduction covered the pass: every row of a run that has
    /// not landed the device half, which is said rather than guessed at.
    pub stats: Option<Stats>,
}

/// Whether a switch's value turns it on: set, and neither empty nor `0`.
fn is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether this run asked for the probe, read from the environment.
pub fn asked() -> bool {
    is_on(std::env::var_os(SWITCH).as_deref())
}

/// One run's pass list.
pub struct RangeProbe {
    rows: Vec<Row>,
}

impl RangeProbe {
    /// Reads the child's pass list; `None` when the run wrote none, or wrote
    /// nothing this can read (no passes recorded, every line malformed).
    pub fn load(path: &Path) -> Option<RangeProbe> {
        let text = std::fs::read_to_string(path).ok()?;
        let probe = RangeProbe::parse(&text);
        (!probe.rows.is_empty()).then_some(probe)
    }

    /// The pass list of a frame, one `index|shader|width|height|format` line
    /// per pass, the last three columns (`nan|inf|min:max,...`) present only
    /// once a reduction ran.
    pub fn parse(text: &str) -> RangeProbe {
        RangeProbe {
            rows: text.lines().filter_map(row_of).collect(),
        }
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The first pass whose reduction counted a NaN in a format that can hold
    /// one: `first NaN: pass 22 CS_Bloom_Down (R11G11B10, 4211 px)`.
    pub fn first_nan(&self) -> Option<String> {
        let row = self.rows.iter().find(|row| {
            row.stats.as_ref().is_some_and(|s| s.nan > 0)
                && Reduction::of(row.dxgi).is_some_and(|c| c.counts_nan())
        })?;
        let stats = row.stats.as_ref()?;
        let class = Reduction::of(row.dxgi)?;
        Some(format!(
            "first NaN: pass {} {} ({}, {} {})",
            row.index,
            row.name,
            class.label(),
            stats.nan,
            class.unit().word()
        ))
    }

    /// Lines for `report.txt`: a heading that says what asked, the columns,
    /// then one row per pass.
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "range probe   {} passes of the presented frame ({SWITCH}):",
            self.rows.len()
        )];
        out.push(format!(
            "  {:<5}{:<24}{:<20}{:<11}min..max per channel",
            "pass", "shader", "format", "size"
        ));
        for row in &self.rows {
            out.push(format!("  {}", row.line()));
        }
        if let Some(first) = self.first_nan() {
            out.push(format!("  {first}"));
        }
        out
    }

    /// The `"range_probe"` object for `report.json`: one record per pass.
    pub fn json(&self) -> String {
        let rows: Vec<String> = self.rows.iter().map(Row::json).collect();
        format!("{{\"passes\":[{}]}}", rows.join(","))
    }
}

impl Row {
    /// The format, as a report names it.
    fn format(&self) -> String {
        Row::format_of(self.dxgi)
    }

    /// The DXGI name less a `_FLOAT` the class column implies, or
    /// `DXGI_FORMAT_<n>` for a number no reduction reads.
    pub fn format_of(dxgi: u32) -> String {
        Reduction::of(dxgi).map_or_else(|| Reduction::name_of(dxgi), |c| c.label().to_owned())
    }

    /// One row: `22 CS_Bloom_Down  R11G11B10  960x540  ch0 0.000..8.000  nan 4211  inf 7`.
    fn line(&self) -> String {
        let size = format!("{}x{}", self.width, self.height);
        let Some(stats) = &self.stats else {
            return format!(
                "{:<5}{:<24}{:<20}{:<11}not probed",
                self.index,
                self.name,
                self.format(),
                size
            );
        };
        let ranges = if stats.channels.is_empty() {
            "no ranges".to_owned()
        } else {
            stats
                .channels
                .iter()
                .enumerate()
                .map(|(i, c)| format!("ch{i} {:.3}..{:.3}", c.min, c.max))
                .collect::<Vec<_>>()
                .join(" ")
        };
        // A count of NaN in a format that cannot hold one says nothing about
        // the pass, so the column reads `-` there.
        let counts = match Reduction::of(self.dxgi) {
            Some(class) => class.counts_nan(),
            None => true,
        };
        let (nan, inf) = if counts {
            (stats.nan.to_string(), stats.inf.to_string())
        } else {
            ("-".to_owned(), "-".to_owned())
        };
        format!(
            "{:<5}{:<24}{:<20}{:<11}{ranges}  nan {nan}  inf {inf}",
            self.index,
            self.name,
            self.format(),
            size
        )
    }

    fn json(&self) -> String {
        let mut out = format!(
            "{{\"index\":{},\"name\":{},\"width\":{},\"height\":{},\"format\":{},\"probed\":{}",
            self.index,
            crate::report::json_quoted(&self.name),
            self.width,
            self.height,
            self.dxgi,
            self.stats.is_some()
        );
        if let Some(stats) = &self.stats {
            let range: Vec<String> = stats
                .channels
                .iter()
                .map(|c| format!("{:.6},{:.6}", c.min, c.max))
                .collect();
            out.push_str(&format!(
                ",\"nan\":{},\"inf\":{},\"range\":[{}]",
                stats.nan,
                stats.inf,
                range.join(",")
            ));
        }
        out.push('}');
        out
    }
}

/// One `index|shader|width|height|format[|nan|inf|min:max,...]` line. A line
/// that does not parse is skipped rather than guessed at.
fn row_of(line: &str) -> Option<Row> {
    let mut fields = line.trim().split('|');
    let index = fields.next()?.trim().parse::<u32>().ok()?;
    let name = fields.next()?.trim();
    if name.is_empty() {
        return None;
    }
    let width = fields.next()?.trim().parse::<u32>().ok()?;
    let height = fields.next()?.trim().parse::<u32>().ok()?;
    // The console names its format as a signed number; a negative one is not a
    // format a reduction reads and reads as `DXGI_FORMAT_0`.
    let dxgi = fields.next()?.trim().parse::<i64>().ok()?.max(0);
    Some(Row {
        index,
        name: name.to_owned(),
        width,
        height,
        dxgi: u32::try_from(dxgi).unwrap_or(0),
        stats: stats_of(fields.next(), fields.next(), fields.next()),
    })
}

/// The columns a reduction adds, `None` when the line stops before them.
fn stats_of(nan: Option<&str>, inf: Option<&str>, ranges: Option<&str>) -> Option<Stats> {
    Some(Stats {
        nan: nan?.trim().parse().ok()?,
        inf: inf?.trim().parse().ok()?,
        channels: ranges.map(channels_of).unwrap_or_default(),
    })
}

/// `min:max,min:max` (or space-separated) into channels; a pair that does not
/// parse is dropped, not worth failing the row over.
fn channels_of(text: &str) -> Vec<Channel> {
    text.split([',', ' '])
        .filter(|pair| !pair.is_empty())
        .filter_map(|pair| {
            let (min, max) = pair.trim().split_once(':')?;
            Some(Channel {
                min: min.trim().parse().ok()?,
                max: max.trim().parse().ok()?,
            })
        })
        .collect()
}

/// The pass table a `report.json` carries, as rows; empty when it carries none
/// (a CPU-only run, or a run that never asked for the probe).
pub fn rows_in_report(text: &str) -> Vec<Row> {
    const TABLE: &str = "\"range_probe\":";
    const PASSES: &str = "\"passes\":[";
    let Some(at) = text.find(TABLE) else {
        return Vec::new();
    };
    let rest = &text[at + TABLE.len()..];
    let Some(start) = rest.find(PASSES) else {
        return Vec::new();
    };
    // Each record is one flat object, so the array's own end is the `]` at
    // depth zero and the records are its newline-separated lines.
    let (mut body, mut depth, mut inside) = (String::new(), 0usize, false);
    for ch in rest[start + PASSES.len()..].chars() {
        match ch {
            '{' => {
                depth += 1;
                inside = true;
                body.push(ch);
            }
            '}' => {
                depth = depth.saturating_sub(1);
                body.push(ch);
                if depth == 0 {
                    body.push('\n');
                }
            }
            ']' if depth == 0 => break,
            _ if inside => body.push(ch),
            _ => {}
        }
    }
    body.lines().filter_map(row_of_json).collect()
}

/// The value of `"key":<number>` in one record.
fn json_number(row: &str, key: &str) -> Option<f64> {
    let at = row.find(&format!("\"{key}\":"))? + key.len() + 3;
    let value: String = row[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))
        .collect();
    value.parse().ok()
}

/// The value of `"key":"text"` in one record.
fn json_text(row: &str, key: &str) -> Option<String> {
    let at = row.find(&format!("\"{key}\":\""))? + key.len() + 4;
    Some(row[at..].split('"').next()?.to_owned())
}

/// One record of `"passes":[...]`; a record missing a required field is
/// skipped, as a malformed line is.
fn row_of_json(row: &str) -> Option<Row> {
    let stats = json_number(row, "nan").map(|nan| Stats {
        nan: nan as u64,
        inf: json_number(row, "inf").unwrap_or(0.0) as u64,
        channels: json_range(row),
    });
    Some(Row {
        index: json_number(row, "index")? as u32,
        name: json_text(row, "name")?,
        width: json_number(row, "width")? as u32,
        height: json_number(row, "height")? as u32,
        dxgi: json_number(row, "format")? as u32,
        stats,
    })
}

/// `"range":[min,max,min,max,...]` into channels, `(min, max)` per channel.
fn json_range(row: &str) -> Vec<Channel> {
    const RANGE: &str = "\"range\":[";
    let Some(at) = row.find(RANGE) else {
        return Vec::new();
    };
    let body = &row[at + RANGE.len()..];
    let body = body.split(']').next().unwrap_or("");
    let values: Vec<f32> = body
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    values
        .as_chunks::<2>().0.iter()
        .map(|pair| Channel {
            min: pair[0],
            max: pair[1],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_pass_list_becomes_rows_that_admit_nothing_was_probed() {
        let probe = RangeProbe::parse("0|PS_Fullscreen|8|8|26\n1|CS_Bloom_Down|4|4|67\n");
        assert_eq!(probe.rows().len(), 2);
        let text = probe.lines().join("\n");
        assert!(text.contains("2 passes"), "{text}");
        assert!(
            text.contains("PS_Fullscreen") && text.contains("R11G11B10"),
            "{text}"
        );
        // Every row is unprobed: no reduction ran, so no number here.
        assert_eq!(text.matches("not probed").count(), 2, "{text}");
        assert!(probe.json().contains("\"probed\":false"));
    }

    #[test]
    fn a_reductions_numbers_are_read_with_their_channels() {
        let probe = RangeProbe::parse(
            "22|CS_Bloom_Down|960|540|26|4211|7|0.000:8.000,-1.500:1.500,0.000:0.000\n\
             23|CS_Clear|8|8|42\n",
        );
        let rows = probe.rows();
        assert_eq!(rows.len(), 2);
        let stats = rows[0].stats.as_ref().expect("probed");
        assert_eq!((stats.nan, stats.inf), (4211, 7));
        assert_eq!(stats.channels.len(), 3);
        assert_eq!(
            stats.channels[1],
            Channel {
                min: -1.5,
                max: 1.5
            }
        );
        assert!(rows[1].stats.is_none());
        let text = probe.lines().join("\n");
        assert!(text.contains("ch0 0.000..8.000"), "{text}");
        assert!(text.contains("nan 4211"), "{text}");
        assert!(
            text.contains("first NaN: pass 22 CS_Bloom_Down (R11G11B10, 4211 px)"),
            "{text}"
        );
        let json = probe.json();
        assert!(json.contains("\"nan\":4211"), "{json}");
        assert!(json.contains("\"range\":[0.000000,8.000000,"), "{json}");
    }

    #[test]
    fn a_count_from_a_format_that_cannot_hold_a_nan_is_not_believed() {
        let integer = RangeProbe::parse("1|CS_Opaque|8|8|42|99|3\n");
        let stats = integer.rows()[0].stats.as_ref().expect("probed");
        assert_eq!(stats.nan, 99);
        assert!(integer.first_nan().is_none());
        let text = integer.lines().join("\n");
        assert!(
            text.contains("R32_UINT") && text.contains("nan -"),
            "{text}"
        );
        assert!(text.contains("no ranges"), "{text}");
        // A probed row with no channels at all is a ranged format with nothing
        // to range, not a malformed line: the row survives.
        let bare = RangeProbe::parse("2|CS_Clear|8|8|42|0|0\n");
        assert_eq!(bare.rows().len(), 1);
        assert_eq!(
            bare.rows()[0].stats.as_ref().map(|s| s.channels.len()),
            Some(0)
        );
    }

    #[test]
    fn malformed_lines_are_skipped_and_an_empty_list_is_no_section() {
        let probe = RangeProbe::parse("garbage\n|||\n0|PS_A|1|2|41\n");
        assert_eq!(probe.rows().len(), 1);
        // Extra columns that do not parse cost the numbers, not the pass.
        let partial = RangeProbe::parse("0|PS_A|1|2|41|oops\n");
        assert_eq!(partial.rows().len(), 1);
        assert!(partial.rows()[0].stats.is_none());
        assert!(RangeProbe::parse("").rows().is_empty());
        assert!(RangeProbe::load(Path::new("/nonexistent/range-probe.txt")).is_none());
    }

    #[test]
    fn the_rows_a_report_json_carries_read_back_for_a_diff() {
        let probe = RangeProbe::parse("22|CS_Bloom_Down|960|540|26|4211|7|0.000:8.000\n");
        let json = format!("{{\"verdict\":\"ran\",\"range_probe\":{}}}", probe.json());
        assert_eq!(rows_in_report(&json).as_slice(), probe.rows());
        assert!(rows_in_report("{\"verdict\":\"ran\",\"range_probe\":null}").is_empty());
        assert!(rows_in_report("{\"verdict\":\"ran\"}").is_empty());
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
