//! `victory-soak --rereport DIR [--vs PREV]`: runs today's picture report code
//! (`lit-world` with the lit target's channel balance, `--dump-at` lines,
//! `picture checks`, `srv mapping`) on a previous `--out`, without a run. The
//! `delta lit` line compares with `PREV/report.json`, or with `DIR`'s own
//! `report.json` (what the report said then against what it says now).

use std::path::{Path, PathBuf};

use crate::lit_world::{self, LitWorld};

/// The newest `run-*.log` in `dir`.
pub(crate) fn newest_log(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("run-") && n.ends_with(".log")))
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}

pub fn lines(dir: &Path, vs: Option<&Path>) -> Vec<String> {
    let mut out = vec![format!("rereport      {}", dir.display())];
    let lit = LitWorld::load(dir);
    match &lit {
        Some(l) => out.extend(l.lines()),
        None => {
            out.push(format!("lit-world     no passes.md in {} (nor capture/, at-*/)", dir.display()));
            out.extend(crate::shown_dumps::scan(dir).iter().map(|s| format!("lit-world     {}", s.line())));
        }
    }
    let log = newest_log(dir);
    out.extend(log.as_deref().and_then(|l| crate::world_clock::WorldClock::load(l, dir)).iter().flat_map(crate::world_clock::WorldClock::lines));
    if let Some(path) = log.as_deref() {
        recount_trace(path, &mut out);
    }
    if let Some(times) = log.as_deref().and_then(crate::shader_times::Times::load) {
        out.extend(times.lines(5));
    }
    if let Some(file) = log.as_ref().and_then(|path| std::fs::File::open(path).ok()) {
        use std::io::BufRead;
        let lines = std::io::BufReader::new(file).lines().map_while(Result::ok);
        out.extend(crate::report::Refusals::parse(lines).lines());
    }
    match log.and_then(|log| crate::srv_mapping::SrvMapping::load(&log)) {
        Some(s) => out.extend(s.lines()),
        None => out.push("srv mapping   no `an SRV asks for a component mapping` line in the log".to_owned()),
    }
    let prev = vs.map_or_else(|| dir.join("report.json"), |p| if p.is_dir() { p.join("report.json") } else { p.to_path_buf() });
    // Old reports embedded the whole frame dump (b22d: 1.2 GB of json): never read those whole.
    let prev_text = std::fs::metadata(&prev).ok().filter(|m| m.len() <= 64 << 20).and_then(|_| std::fs::read_to_string(&prev).ok());
    if prev.is_file() && prev_text.is_none() {
        out.push(format!("rereport      {} is over 64 MiB (an old report with the frame dump embedded): not read", prev.display()));
    }
    if let (Some(l), Some(text)) = (&lit, prev_text)
        && let Some(line) = lit_world::vs_line(&text, l)
    {
        out.push(format!("{line}   (vs {})", prev.display()));
    }
    out
}

/// Recount archived GPU windows without interpolating the five-second CPU
/// samples. Old reports may only have rounded durations. Keep the scope
/// explicit and omit partial windows at either end of the present trace.
fn recount_trace(log: &Path, out: &mut Vec<String>) -> Option<()> {
    let suffix = log.file_stem()?.to_str()?.strip_prefix("run-")?;
    let timeline = std::fs::read_to_string(log.with_file_name(format!("queue-timeline-{suffix}.txt"))).ok()?;
    if let Some(pacing) = crate::perf::Pacing::from_trace(&timeline) {
        out.push(pacing.line());
    }
    let text = std::fs::read_to_string(log).ok()?;
    out.extend(recount(&timeline, &text));
    Some(())
}

fn recount(timeline: &str, log: &str) -> Option<String> {
    let p = crate::perf::present_times(timeline);
    let (first, last) = (*p.first()?, *p.last()?);
    let midpoint = first + (last - first) / 2.0;
    let (mut frames, mut gpu_ms) = (0usize, 0.0);
    let mut ranges = Vec::new();
    let at = |t| p.partition_point(|&v| v <= t);
    for block in crate::perf_log::gpu_blocks(log) {
        let start = block.t - block.window_s;
        if start >= midpoint && block.t <= last && block.window_s > 0.0 {
            frames += at(block.t) - at(start);
            gpu_ms += block.gpu_ms;
            ranges.push((start, block.t));
        }
    }
    if frames == 0 {
        return None;
    }
    let windows = ranges.len();
    let mut line = format!(
        "GPU recount   {:.2} ms/frame over {frames} presents in {windows} complete timestamp windows in the second half of the present trace",
        gpu_ms / frames as f64
    );
    // Same (start, end] membership as at(end) - at(start). Slots resolve
    // later than submission, so a residual difference is still possible.
    let selected = |us: u64| {
        let t = us as f64 / 1e6;
        ranges.iter().any(|&(a, b)| a < t && t <= b)
    };
    if let Some(q) = crate::queue_timeline::compute_selected(timeline, None, selected)
        && q.frames == frames as f64 && q.with_gpu > 0 && q.compute.submits == 0
    {
        line.push_str(&format!(
            " | same windows by queue entry {:.2} ms/frame timed ({}/{} nonempty submissions marked)",
            q.timed_ms / q.frames, q.with_gpu, q.nonempty
        ));
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recount_excludes_partial_windows_and_counts_exact_presents() {
        let p = "P 1000000 1\nP 5500000 2\nP 6100000 3\nP 6800000 4\nP 8000000 5\n";
        let log = [4, 7, 9].map(|s| format!(
            "1970-01-01T00:00:0{s}.000Z INFO GPU time by pipeline:\n  10.1 ms 5.2% x3 compute:aa window_s=1.5 gpu_ms=100.25 busy=7% unmarked_binds=0\n"
        )).concat();
        assert!(recount(p, &log).unwrap().contains("50.12 ms/frame over 2 presents in 1 complete"));
        let trace = format!("{p}S g 1 5500000 0 0 1 0\nS g 2 7000000 0 0 1 0\nS g 3 7000001 0 0 1 0\n\
            G g 1 0 0 99000000 99000\nG g 2 0 0 18000000 18000\nG g 3 0 0 88000000 88000\n");
        assert!(recount(&trace, &log).unwrap().contains("queue entry 9.00 ms/frame timed (1/1"));
        assert_eq!(recount("", &log), None);
    }

    #[test]
    fn rereads_a_previous_out_dir() {
        let dir = std::env::temp_dir().join(format!("rereport-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("passes.md"), include_str!("../fixtures/passes-wcap-10.md")).unwrap();
        let prev = format!("{{\"lit_world\":{}}}", LitWorld::parse(include_str!("../fixtures/passes-lw-on.md")).unwrap().json());
        std::fs::write(dir.join("report.json"), prev).unwrap();
        std::fs::write(dir.join("run-1-1.log"), "WARN no Vulkan pipeline for a title pipeline stages=[compute ff50dc44dd404070] why=invalid\nx INFO a: an SRV asks for a component mapping the view does not apply n=3 format=61 swizzle=ComponentMapping { r: R, g: R, b: R, a: ONE }\n").unwrap();
        let text = lines(&dir, None).join("\n");
        std::fs::remove_dir_all(&dir).ok();
        assert!(text.contains("lit-world: gbuffer 36%"), "{text}");
        assert!(text.contains("picture checks  first empty pass after content: #63"), "{text}");
        assert!(text.contains("srv mapping   3 SRVs"), "{text}");
        assert!(text.contains("refused     stages=[compute ff50dc44dd404070] why=invalid"), "{text}");
        assert!(text.contains("delta lit    : gbuffer 31% -> 36%"), "{text}");
    }
}
