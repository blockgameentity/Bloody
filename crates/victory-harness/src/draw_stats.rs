//! `draw stats` lines: the `draw-stats.tsv` of a `VICTORY_DRAW_STATS=<n>` run (`victory_vulkan::draw_stats`) over the steady
//! window: what each pipeline's GPU time is a pixel, a mesh workgroup and a draw.

use std::path::Path;

use victory_vulkan::draw_stats::table::{self, Window};

/// Pipelines listed.
const TOP: usize = 30;

/// The windows of the file whose middle lies in `steady` (Unix seconds); without one, the second half of them.
fn pick(windows: &[Window], steady: Option<(f64, f64)>) -> Vec<&Window> {
    match steady {
        Some((from, to)) => windows.iter().filter(|w| (from..=to).contains(&(w.end_ms as f64 / 1e3 - w.secs / 2.0))).collect(),
        None => windows.iter().skip(windows.len() / 2).collect(),
    }
}

/// The lines of the run in `dir`; none without a file, or when it is another run's (nothing of it in `steady`).
pub fn lines(dir: &Path, steady: Option<(f64, f64)>) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(dir.join(table::FILE)) else { return Vec::new() };
    table::lines(&table::merge(pick(&table::parse(&text), steady)), TOP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_steady_windows_count_and_an_old_file_gives_nothing() {
        let window = |end_s: u64| Window { end_ms: end_s * 1000, secs: 5.0, every: 30, frames: 1, lost: 0, rows: Vec::new() };
        let all = [window(105), window(110), window(115), window(120)];
        let ends = |s| pick(&all, s).iter().map(|w| w.end_ms / 1000).collect::<Vec<_>>();
        assert_eq!(ends(Some((106.0, 113.0))), [110, 115]);
        assert_eq!(ends(None), [115, 120]);
        assert!(ends(Some((500.0, 600.0))).is_empty());
        assert!(lines(Path::new("/nonexistent"), None).is_empty());
    }
}
