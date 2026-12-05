//! The present statistics of a windowed run: what `victory-vulkan`'s presenter
//! wrote to `VICTORY_WINDOW_STATS` (rewritten once a second, so exact to within
//! that whenever the run was killed).
//!
//! A headless run has no swapchain and writes nothing; `--window` is how a
//! report gets this section. Frame duration is the gap between two presents as
//! the title made them, `blocked` the time the presenting thread sat in the
//! acquire (FIFO's pacing), `call` the whole present call.

use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct WindowStats {
    /// The present mode of the swapchain at the last write.
    pub mode: String,
    /// `name -> number`, in the order the child wrote them.
    pub fields: Vec<(String, f64)>,
}

impl WindowStats {
    /// Reads the stats file; `None` when the run wrote none (no window, or no
    /// frame presented).
    pub fn load(path: &Path) -> Option<WindowStats> {
        let text = std::fs::read_to_string(path).ok()?;
        let stats = WindowStats::parse(&text);
        (!stats.fields.is_empty()).then_some(stats)
    }

    /// The flat `{"k":v,...}` the presenter writes. A string value (the mode)
    /// is kept apart; everything else is a number.
    pub fn parse(text: &str) -> WindowStats {
        let mut stats = WindowStats::default();
        let body = text.trim().trim_start_matches('{').trim_end_matches('}');
        for pair in body.split(',') {
            let Some((name, value)) = pair.split_once(':') else {
                continue;
            };
            let name = name.trim().trim_matches('"');
            let value = value.trim();
            if let Some(text) = value.strip_prefix('"') {
                if name == "present_mode" {
                    stats.mode = text.trim_end_matches('"').to_owned();
                }
            } else if let Ok(number) = value.parse::<f64>() {
                stats.fields.push((name.to_owned(), number));
            }
        }
        stats
    }

    pub fn get(&self, name: &str) -> f64 {
        self.fields
            .iter()
            .find(|(n, _)| n == name)
            .map_or(0.0, |(_, v)| *v)
    }

    /// Lines for `report.txt`.
    pub fn lines(&self) -> Vec<String> {
        let g = |n| self.get(n);
        vec![
            format!(
                "window        {} frames in {:.1} s ({:.1} fps), present mode {}, {}x{}",
                g("frames"),
                g("ran_s"),
                g("fps"),
                if self.mode.is_empty() {
                    "unknown"
                } else {
                    &self.mode
                },
                g("width"),
                g("height"),
            ),
            format!(
                "  frame time  p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms (gap between presents); blocked in acquire p50 {:.2} / p99 {:.2} ms; present call p99 {:.2} ms",
                g("duration_p50_ms"),
                g("duration_p99_ms"),
                g("duration_max_ms"),
                g("blocked_p50_ms"),
                g("blocked_p99_ms"),
                g("call_p99_ms"),
            ),
            format!(
                "  swapchain   {} recreations (worst resize wait {:.2} ms), {} out of date, {} suboptimal, {} dropped (display did not release an image in time), {} mode switches ({} rebuilt the swapchain)",
                g("recreations"),
                g("resize_wait_max_ms"),
                g("out_of_date"),
                g("suboptimal"),
                g("dropped"),
                g("mode_switches"),
                g("mode_recreations"),
            ),
        ]
    }

    /// The `"window"` object for `report.json`.
    pub fn json(&self) -> String {
        let mut body: Vec<String> = vec![format!("\"present_mode\":\"{}\"", self.mode)];
        body.extend(self.fields.iter().map(|(n, v)| format!("\"{n}\":{v}")));
        format!("{{{}}}", body.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "{\"present_mode\":\"FIFO\",\"frames\":1193,\"ran_s\":5.003,\"fps\":238.37,\
        \"duration_p50_ms\":4.168,\"duration_p99_ms\":6.533,\"duration_max_ms\":14.620,\
        \"recreations\":2,\"width\":1280,\"height\":720}\n";

    #[test]
    fn the_presenters_file_reads_back_and_prints() {
        let stats = WindowStats::parse(FILE);
        assert_eq!(stats.mode, "FIFO");
        assert_eq!(stats.get("frames"), 1193.0);
        assert_eq!(stats.get("duration_p99_ms"), 6.533);
        let lines = stats.lines();
        assert!(
            lines[0].starts_with(
                "window        1193 frames in 5.0 s (238.4 fps), present mode FIFO, 1280x720"
            ),
            "{lines:?}"
        );
        assert!(
            lines[1].contains("p50 4.17 ms, p99 6.53 ms, max 14.62 ms"),
            "{lines:?}"
        );
        assert!(lines[2].contains("2 recreations"), "{lines:?}");
        assert!(stats.json().contains("\"present_mode\":\"FIFO\""));
    }

    #[test]
    fn no_file_is_no_section() {
        assert!(WindowStats::load(Path::new("/nonexistent/window-stats.json")).is_none());
    }
}
