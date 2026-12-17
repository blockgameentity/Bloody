//! What a perf section reads out of a run's whole log: timestamps, the
//! `frame presented` series and every `GPU time by pipeline` block (the
//! triage keeps only the worst row of each label; a perf number needs them all).

use crate::report_triage::parse_gpu_entry;

/// Seconds since the Unix epoch of a log line that starts with an ISO-8601
/// UTC stamp (`2026-12-10T05:58:37.317551Z`).
pub fn parse_ts(line: &str) -> Option<f64> {
    let b = line.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[10] != b'T' {
        return None;
    }
    let n = |r: std::ops::Range<usize>| line.get(r)?.parse::<i64>().ok();
    let (y, m, d) = (n(0..4)?, n(5..7)?, n(8..10)?);
    let (hh, mm, ss) = (n(11..13)?, n(14..16)?, n(17..19)?);
    let frac: f64 = if b.get(19) == Some(&b'.') {
        let end = line[20..].find(|c: char| !c.is_ascii_digit()).map_or(line.len(), |e| e + 20);
        format!("0.{}", &line[20..end]).parse().unwrap_or(0.0)
    } else {
        0.0
    };
    let days = days_from_civil(y, m, d);
    Some((days * 86400 + hh * 3600 + mm * 60 + ss) as f64 + frac)
}

/// Howard Hinnant's days-from-civil.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `(time, frame)` points from `frame presented ... frame=N` lines.
pub fn frame_series(log: &str) -> Vec<(f64, f64)> {
    log.lines()
        .filter(|l| l.contains("frame presented"))
        .filter_map(|l| {
            let t = parse_ts(l)?;
            let at = l.find(" frame=")? + 7;
            let end = l[at..].find(|c: char| !c.is_ascii_digit()).map_or(l.len(), |e| e + at);
            Some((t, l[at..end].parse().ok()?))
        })
        .collect()
}

/// Frames at time `t`, linearly interpolated (clamped at both ends).
pub fn frames_at(series: &[(f64, f64)], t: f64) -> Option<f64> {
    let (first, last) = (series.first()?, series.last()?);
    if t <= first.0 {
        return Some(first.1);
    }
    if t >= last.0 {
        return Some(last.1);
    }
    let i = series.partition_point(|p| p.0 <= t);
    let (a, b) = (series[i - 1], series[i]);
    let span = (b.0 - a.0).max(1e-9);
    Some(a.1 + (b.1 - a.1) * (t - a.0) / span)
}

/// One pipeline row of a block.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// The label without names (`compute:HASH`, `vertex:H+pixel:H`): stable across name tables.
    pub key: String,
    /// The label as logged (with names when the table was loaded).
    pub label: String,
    pub ms: f64,
    pub binds: u64,
}

/// One logged window of `GPU time by pipeline`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuBlock {
    /// Time the block was logged (the window's end).
    pub t: f64,
    pub window_s: f64,
    pub gpu_ms: f64,
    pub busy_pct: f64,
    pub entries: Vec<Entry>,
}

/// `compute:abc(Name)` -> `compute:abc`: every parenthesised group dropped.
pub fn key_of(label: &str) -> String {
    let (mut out, mut depth) = (String::new(), 0u32);
    for c in label.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// The `(Name)` groups of a label, joined by `+`; empty when it has none.
pub fn names_of(label: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let (mut depth, mut cur) = (0u32, String::new());
    for c in label.chars() {
        match c {
            '(' => {
                depth += 1;
                if depth == 1 {
                    continue;
                }
                cur.push(c);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    out.push(std::mem::take(&mut cur));
                } else {
                    cur.push(c);
                }
            }
            _ if depth > 0 => cur.push(c),
            _ => {}
        }
    }
    out.join("+")
}

/// Every complete block of the log, in order.
pub fn gpu_blocks(log: &str) -> Vec<GpuBlock> {
    let mut out = Vec::new();
    let mut cur: Option<GpuBlock> = None;
    for line in log.lines() {
        if line.contains("GPU time by pipeline:") {
            cur = parse_ts(line).map(|t| GpuBlock { t, window_s: 0.0, gpu_ms: 0.0, busy_pct: 0.0, entries: Vec::new() });
            continue;
        }
        let Some(block) = cur.as_mut() else { continue };
        match parse_gpu_entry(line) {
            Some((e, summary)) => {
                block.entries.push(Entry { key: key_of(&e.label), label: e.label, ms: e.total_ms, binds: e.dispatches });
                if let Some((w, g, b)) = summary {
                    block.window_s = w;
                    block.gpu_ms = g;
                    block.busy_pct = b as f64;
                    out.extend(cur.take());
                }
            }
            None => cur = None,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = include_str!("../fixtures/crawl1-log.txt");

    #[test]
    fn fractional_gpu_totals_close_the_timestamp_window() {
        let log = "2026-12-17T17:21:42.000000Z INFO GPU time by pipeline:\n\
                   \x20 100.2 ms 5.2% x3 compute:aa window_s=5.065492 gpu_ms=4202.047 busy=83% unmarked_binds=0\n";
        let blocks = gpu_blocks(log);
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].window_s, blocks[0].gpu_ms), (5.065492, 4202.047));
    }

    #[test]
    fn timestamps_parse_to_epoch_seconds() {
        let t = parse_ts("2026-12-10T05:58:37.500000Z  INFO x").unwrap();
        let u = parse_ts("2026-12-10T05:58:38.000000Z").unwrap();
        assert!((u - t - 0.5).abs() < 1e-6);
        // 2026-12-10 is day 20,797 since the epoch.
        assert_eq!(parse_ts("2026-12-10T00:00:00Z").unwrap() as i64, 20_797 * 86_400);
        assert!(parse_ts("no stamp").is_none());
    }

    #[test]
    fn frames_interpolate() {
        let s = vec![(10.0, 100.0), (20.0, 200.0)];
        assert_eq!(frames_at(&s, 15.0), Some(150.0));
        assert_eq!(frames_at(&s, 0.0), Some(100.0));
        assert_eq!(frames_at(&s, 99.0), Some(200.0));
        assert_eq!(frames_at(&[], 1.0), None);
    }

    #[test]
    fn labels_split_into_key_and_names() {
        let l = "mesh:0eef6c957b18b114(MSNC_VS_BakeDecorations)+pixel:7638ef47ca974229(PS_BakeDecorations_0000)";
        assert_eq!(key_of(l), "mesh:0eef6c957b18b114+pixel:7638ef47ca974229");
        assert_eq!(names_of(l), "MSNC_VS_BakeDecorations+PS_BakeDecorations_0000");
        assert_eq!(names_of("compute:ffdf73bddb63bc03"), "");
        assert_eq!(key_of("compute:a(x:y(z))"), "compute:a");
    }

    #[test]
    fn a_real_log_gives_blocks_and_frames() {
        let blocks = gpu_blocks(LOG);
        assert_eq!(blocks.len(), 5, "{blocks:?}");
        let b = &blocks[0];
        assert_eq!(b.entries.len(), 12);
        assert!((b.window_s - 5.1).abs() < 1e-9 || b.window_s > 4.0);
        assert!(b.gpu_ms > 1000.0 && b.busy_pct > 10.0);
        assert!(b.entries[0].key.starts_with("compute:"));
        assert!(!b.entries[0].key.contains('('));
        let frames = frame_series(LOG);
        assert!(frames.len() > 10);
        assert!(frames.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1));
    }
}
