//! Parses `victory-gpu` periodic frame & lock breakdown lines from child output
//! into structured medians for `report.txt` and `report.json`.

use std::collections::VecDeque;

use crate::report::strip_ansi;
use crate::sample::percentile;

/// Aggregated GPU frame & lock metrics across periodic log windows.
#[derive(Clone, Debug, Default)]
pub struct GpuSummary {
    pub windows: usize,
    pub median_draws: Option<f64>,
    pub median_frame_ms: Option<f64>,
    pub median_preparing_ms: Option<f64>,
    pub median_views_lock_ms: Option<f64>,
    pub median_texture_queue_lock_ms: Option<f64>,
}

impl GpuSummary {
    pub fn from_output(tail: &VecDeque<String>) -> Option<Self> {
        let mut draws = Vec::new();
        let mut frame_ms = Vec::new();
        let mut preparing_ms = Vec::new();
        let mut views_lock_ms = Vec::new();
        let mut tex_lock_ms = Vec::new();

        for raw in tail {
            let line = strip_ansi(raw);
            if let Some(v) = extract_before(&line, "draws/frame") {
                draws.push(v);
            }
            if let Some(v) = extract_before(&line, "ms/frame") {
                frame_ms.push(v);
            }
            if let Some(v) = extract_after(&line, "preparing") {
                preparing_ms.push(v);
            }
            if let Some(v) = extract_after(&line, "the views' lock") {
                views_lock_ms.push(v);
            }
            if let Some(v) = extract_after(&line, "the texture queue's lock") {
                tex_lock_ms.push(v);
            }
        }

        let windows = draws
            .len()
            .max(frame_ms.len())
            .max(preparing_ms.len())
            .max(views_lock_ms.len())
            .max(tex_lock_ms.len());
        if windows == 0 {
            return None;
        }
        let med = |v: &mut Vec<f64>| (!v.is_empty()).then(|| percentile(v, 50.0));
        Some(GpuSummary {
            windows,
            median_draws: med(&mut draws),
            median_frame_ms: med(&mut frame_ms),
            median_preparing_ms: med(&mut preparing_ms),
            median_views_lock_ms: med(&mut views_lock_ms),
            median_texture_queue_lock_ms: med(&mut tex_lock_ms),
        })
    }

    pub fn line(&self) -> String {
        let mut parts = vec![format!("{} windows", self.windows)];
        if let Some(v) = self.median_frame_ms {
            parts.push(format!("p50 {v:.1} ms/frame"));
        }
        if let Some(v) = self.median_draws {
            parts.push(format!("p50 {v:.0} draws/frame"));
        }
        if let Some(v) = self.median_preparing_ms {
            parts.push(format!("preparing {v:.1} ms"));
        }
        if let Some(v) = self.median_views_lock_ms {
            parts.push(format!("views_lock {v:.1} ms"));
        }
        if let Some(v) = self.median_texture_queue_lock_ms {
            parts.push(format!("tex_queue_lock {v:.1} ms"));
        }
        parts.join(", ")
    }

    pub fn json(&self) -> String {
        let opt = |v: Option<f64>| {
            v.map(|x| format!("{x:.2}"))
                .unwrap_or_else(|| "null".to_owned())
        };
        format!(
            "{{\"windows\":{},\"median_draws\":{},\"median_frame_ms\":{},\
             \"median_preparing_ms\":{},\"median_views_lock_ms\":{},\
             \"median_texture_queue_lock_ms\":{}}}",
            self.windows,
            opt(self.median_draws),
            opt(self.median_frame_ms),
            opt(self.median_preparing_ms),
            opt(self.median_views_lock_ms),
            opt(self.median_texture_queue_lock_ms),
        )
    }
}

/// Extracts the number immediately preceding `marker` (e.g. `2839 draws/frame`).
fn extract_before(line: &str, marker: &str) -> Option<f64> {
    let idx = line.find(marker)?;
    let before = line[..idx].trim_end();
    let tok = before.split_whitespace().next_back()?;
    tok.replace(',', "").parse::<f64>().ok()
}

/// Extracts the first number following `marker` (e.g. `preparing 21.1 ms`).
fn extract_after(line: &str, marker: &str) -> Option<f64> {
    let idx = line.find(marker)?;
    let after = &line[idx + marker.len()..];
    for tok in after.split_whitespace().take(4) {
        let cleaned = tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != ',');
        if !cleaned.is_empty()
            && let Ok(v) = cleaned.replace(',', "").parse::<f64>()
        {
            return Some(v);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gpu_frame_and_lock_buckets() {
        let mut tail = VecDeque::new();
        tail.push_back("frame: 47.7 ms/frame, 7,517 draws/frame, preparing 36.2 ms".into());
        tail.push_back("frame: 51.1 ms/frame, 7,651 draws/frame, preparing 38.9 ms".into());
        tail.push_back(
            "the views' lock wait: 18.4 ms, the texture queue's lock wait: 226.4 ms".into(),
        );
        let g = GpuSummary::from_output(&tail).expect("parsed");
        assert_eq!(g.windows, 2);
        assert_eq!(g.median_frame_ms, Some(47.7));
        assert_eq!(g.median_draws, Some(7517.0));
        assert_eq!(g.median_preparing_ms, Some(36.2));
        assert_eq!(g.median_views_lock_ms, Some(18.4));
        assert_eq!(g.median_texture_queue_lock_ms, Some(226.4));
    }
}
