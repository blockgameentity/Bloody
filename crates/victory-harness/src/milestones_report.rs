//! `report.txt` / `report.json` / diff rendering of [`Milestones`].

use std::path::Path;

use crate::milestones::{Hit, Milestones, Sample, KEYS};

/// Series rows shown in `report.txt` (the JSON keeps every window).
const MAX_ROWS: usize = 24;

impl Milestones {
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!("load milestones  (log span {:.1} s; time since the first log line)", self.span)];
        for (key, label) in KEYS {
            out.push(match self.get(key) {
                Some(h) => format!("  {label:<34} {:>7.1} s  frame {:<7} [{}]", h.t, h.frame, h.via),
                None => format!("  {label:<34} not reached"),
            });
        }
        if !self.series.is_empty() {
            out.push("  series (10 s windows, start): t  frame  null binds graphics/compute (reasons: `work`)  queue  drawn/draws".to_owned());
            let step = self.series.len().div_ceil(MAX_ROWS).max(1);
            for s in self.series.iter().step_by(step) {
                out.push(format!(
                    "    {:>5.0}s {:>7} {:>6}/{:<8} {:>5} {}",
                    s.t,
                    s.frame,
                    s.null_graphics,
                    s.null_binds - s.null_graphics,
                    s.queue.map_or("-".to_owned(), |q| q.to_string()),
                    s.ratio().map_or("-".to_owned(), |r| format!("{r:.2}")),
                ));
            }
        }
        out
    }

    pub fn json(&self) -> String {
        let hits: Vec<String> = self
            .hits
            .iter()
            .map(|h| format!("\"{}\":{{\"t\":{:.2},\"frame\":{},\"via\":\"{}\"}}", h.key, h.t, h.frame, h.via))
            .collect();
        let series: Vec<String> = self.series.iter().map(Sample::json).collect();
        let sep = if hits.is_empty() { "" } else { "," };
        format!("{{\"span\":{:.2}{sep}{},\"series\":[{}]}}", self.span, hits.join(","), series.join(","))
    }

    /// Rebuilds the milestones (not the series) from a `report.json`.
    pub fn from_json(text: &str) -> Option<Milestones> {
        let at = text.find("\"milestones\":{\"span\":")?;
        let body = &text[at..];
        let body = &body[..body.find("\"series\":").unwrap_or(body.len())];
        let num = |s: &str, m: &str| -> Option<f64> {
            let a = s.find(m)? + m.len();
            s[a..].split([',', '}']).next()?.parse().ok()
        };
        let hits = KEYS
            .iter()
            .filter_map(|(key, _)| {
                let a = body.find(&format!("\"{key}\":{{"))?;
                let s = &body[a..];
                Some(Hit { key, t: num(s, "\"t\":")?, frame: num(s, "\"frame\":")? as u64, via: "report.json" })
            })
            .collect();
        Some(Milestones { hits, series: Vec::new(), span: num(body, "\"span\":")? })
    }

    /// The previous run's milestones: its `report.json`, else its log.
    pub fn previous(report_json: &str, dir: &Path) -> Option<Milestones> {
        Self::from_json(report_json).or_else(|| Self::from_dir(dir))
    }

    /// `before -> after` per milestone, for `--diff` and `--vs`.
    pub fn delta_lines(&self, before: Option<&Milestones>, prefix: &str) -> Vec<String> {
        let show = |h: Option<&Hit>| h.map_or("never".to_owned(), |h| format!("{:.1} s", h.t));
        KEYS.iter()
            .filter_map(|(key, label)| {
                let (a, b) = (before.and_then(|m| m.get(key)), self.get(key));
                (a.is_some() || b.is_some()).then(|| {
                    let d = a.zip(b).map_or(String::new(), |(a, b)| format!(" ({:+.1} s)", b.t - a.t));
                    format!("{prefix}{label}: {} -> {}{d}", show(a), show(b))
                })
            })
            .collect()
    }
}

impl Sample {
    pub fn json(&self) -> String {
        format!(
            "{{\"t\":{:.0},\"frame\":{},\"null_binds\":{},\"null_graphics\":{},\"queue\":{},\"draws\":{},\"drawn\":{}}}",
            self.t,
            self.frame,
            self.null_binds,
            self.null_graphics,
            self.queue.map_or("null".to_owned(), |q| q.to_string()),
            self.draws,
            self.drawn
        )
    }
}
