//! Repeated batch runs (`--repeat`), fault-site tallies, baseline diffing,
//! differential call traces, and structured `repeat.json` output.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::Result;
use parking_lot::Mutex;

use crate::budget;
use crate::cli::Options;
use crate::report::{Report, json_list, json_quoted, strip_ansi};
use crate::run::EXIT_ERROR;
use crate::sample::percentile;
use std::collections::VecDeque;

use crate::soak_run::soak;

/// Runs the same command `times` times, `parallel` of them at a time.
fn batch(
    options: &Options,
    budget: &budget::Budget,
    times: u64,
    parallel: u64,
) -> Result<Vec<(u64, Report)>> {
    let workers = parallel.clamp(1, times);
    if workers == 1 {
        let mut out = Vec::with_capacity(usize::try_from(times).unwrap_or(0));
        for attempt in 1..=times {
            let place = budget::admit(budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
            let report = soak(options, budget.max_rss << 20, attempt)?;
            drop(place);
            let failed = report.crashed || report.stalled;
            out.push((attempt, report));
            if options.fail_fast && failed {
                break;
            }
        }
        return Ok(out);
    }
    let place = budget::admit(budget).map_err(|why| anyhow::anyhow!("--budget: {why}"))?;
    let next = AtomicU64::new(1);
    let fail_fast_hit = AtomicBool::new(false);
    let collected: Mutex<Vec<(u64, Report)>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let fail_fast_hit = &fail_fast_hit;
            let collected = &collected;
            let failure = &failure;
            scope.spawn(move || loop {
                if fail_fast_hit.load(Ordering::Acquire) {
                    break;
                }
                let attempt = next.fetch_add(1, Ordering::Relaxed);
                if attempt > times || failure.lock().is_some() {
                    break;
                }
                // One place per run in flight, not one per batch: `--parallel
                // 8` is eight GPU contexts, and admitting the batch once let
                // eight of them share one run's VRAM/RAM promise, so the card
                // was over-subscribed and nothing said so (measured: one run
                // in eight froze on a timeline value that never arrived, and
                // the title's own watchdog aborted it). A worker waits for
                // room rather than starting anyway.
                let _place = match admitted(budget, fail_fast_hit) {
                    Ok(Some(place)) => place,
                    Ok(None) => break,
                    Err(why) => {
                        failure.lock().replace(anyhow::anyhow!("--budget: {why}"));
                        break;
                    }
                };
                match soak(options, budget.max_rss << 20, attempt) {
                    Ok(report) => {
                        if options.fail_fast && (report.crashed || report.stalled) {
                            fail_fast_hit.store(true, Ordering::Release);
                        }
                        collected.lock().push((attempt, report));
                    }
                    Err(why) => {
                        failure.lock().replace(why);
                        break;
                    }
                }
            });
        }
    });
    drop(place);
    if let Some(why) = failure.into_inner() {
        return Err(why);
    }
    let mut out = collected.into_inner();
    out.sort_by_key(|(attempt, _)| *attempt);
    Ok(out)
}

/// Runs `--repeat N` and writes `faults.txt`, `repeat.txt`, and `repeat.json`.
pub fn repeat(options: &Options, budget: &budget::Budget, times: u64) -> Result<()> {
    let mut seen: Vec<(&'static str, u64)> = Vec::new();
    let mut waits: Vec<(String, u64)> = Vec::new();
    let mut threads: Vec<(String, u64)> = Vec::new();
    let mut sites: Vec<(String, u64)> = Vec::new();
    let mut stall_stacks: Vec<String> = Vec::new();
    let mut ran_ms: Vec<f64> = Vec::new();
    let mut slowest = Duration::ZERO;
    let mut max_imports = 0u64;
    let mut max_tls = 0u64;
    let mut max_hle = 0u64;
    let mut all_traces: Vec<PathBuf> = Vec::new();
    let mut faulted_traces: Vec<PathBuf> = Vec::new();
    let mut stalled_traces: Vec<PathBuf> = Vec::new();
    // The picture across the batch: a fix that makes the frame non-blank is a
    // win the fault tallies cannot state, so it is counted the same way.
    let mut blank_runs = 0u64;
    let mut black_runs = 0u64;
    let mut pictured = 0u64;
    let mut losses = 0u64;
    let mut timeline_runs = 0u64;
    let mut timeline_worst_ms = 0u64;
    let mut timeline_worst = String::new();

    // A batch's worst case is `parallel` GPU contexts at once, and a title
    // takes far more than the budget's per-run promise to draw a 4K frame.
    // When the promises cannot all fit on the card at once, say it before the
    // first run rather than after one freezes on a timeline value that never
    // arrives (measured: 1 run in 8 at `--parallel 8` with 8 x 4 GiB on one
    // 24 GiB card; 0 of 8 with `--vram 2048` bounding admission).
    if options.parallel > 1 && budget.vram > 0 {
        let promised = budget.vram.saturating_mul(options.parallel);
        match crate::vram::cached() {
            Some(card) if promised > card.free() => {
                lines_warn(budget.vram, promised, card.free(), card.total)
            }
            _ => {}
        }
    }
    for (attempt, report) in batch(options, budget, times, options.parallel)? {
        slowest = slowest.max(report.ran);
        ran_ms.push(report.ran.as_secs_f64() * 1000.0);
        max_imports = max_imports.max(report.progress.imports_bound);
        max_tls = max_tls.max(report.progress.tls_callbacks);
        max_hle = max_hle.max(report.progress.hle_calls);

        if let Some(path) = &report.trace_file {
            all_traces.push(path.clone());
            if report.stalled {
                stalled_traces.push(path.clone());
            } else if report.crashed {
                faulted_traces.push(path.clone());
            }
        }

        let reason = report.stop_reason();
        tally(&mut seen, reason);
        if !report.waiting_in.is_empty() {
            tally_owned(&mut waits, &report.waiting_in);
        }
        for thread in &report.waiting_threads {
            tally_owned(&mut threads, thread);
        }
        if stall_stacks.is_empty() && !report.stall_stacks.is_empty() {
            stall_stacks = report.stall_stacks.clone();
        }
        println!(
            "run {attempt}/{times}  {reason}  {:.3}s",
            report.ran.as_secs_f64()
        );
        if let Some(picture) = &report.picture {
            pictured += 1;
            if picture.blank() {
                blank_runs += 1;
            }
            if picture.fully_black() {
                black_runs += 1;
            }
        }
        if report.lost.any() {
            losses += 1;
        }
        if let Some(site) = report.fault_site() {
            println!("           VIctory: {site}");
            tally_owned(&mut sites, &site);
        }
        for thread in &report.waiting_threads {
            println!("           {thread}");
        }
        // A run that faulted or stalled and never completed GPU work: the
        // freeze came first and the fault is its symptom (a title watchdog
        // aborting on stale work looks like a crash). Said here, where the
        // reader already is, instead of buried in the run's log.
        let (waits, worst_ms, worst) = timeline_waits(&report.tail);
        if waits > 0 {
            timeline_runs += 1;
            if worst_ms >= timeline_worst_ms {
                timeline_worst_ms = worst_ms;
                timeline_worst = worst.clone();
            }
            let after = if report.crashed || report.stalled {
                " - the queue stopped completing work before this fault"
            } else {
                ""
            };
            println!("           timeline waits {waits}x, worst {worst_ms} ms{after}");
            if !worst.is_empty() {
                println!("           {worst}");
            }
        }
    }

    seen.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    waits.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    threads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sites.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p50_ms = percentile(&mut ran_ms, 50.0);
    let p95_ms = percentile(&mut ran_ms, 95.0);

    let mut lines = vec![format!("repeat        {times} runs of the same command")];
    for (reason, count) in &seen {
        lines.push(format!(
            "  {reason:<24} {count:>4} of {times}  ({:.0}%)",
            100.0 * *count as f64 / times as f64
        ));
    }
    let verdict = if seen.len() == 1 {
        "the same outcome every time".to_owned()
    } else {
        format!("NONDETERMINISTIC: {} different outcomes", seen.len())
    };
    lines.push(format!("verdict       {verdict}"));
    for (wait, count) in &waits {
        lines.push(format!("  waiting in    {wait} ({count} of {times})"));
    }
    for (thread, count) in &threads {
        lines.push(format!("  thread        {thread} ({count} of {times})"));
    }
    for (site, count) in &sites {
        lines.push(format!("  fault         {site} ({count} of {times})"));
    }
    if !stall_stacks.is_empty() {
        lines.push("stall stacks  (first stalled run)".to_owned());
        for s in &stall_stacks {
            lines.push(format!("  {}", strip_ansi(s)));
        }
    }
    if pictured > 0 {
        lines.push(format!(
            "picture       {pictured} of {times} runs captured one; {blank_runs} of {pictured} were \
             one flat colour, {black_runs} entirely black"
        ));
    }
    if losses > 0 {
        lines.push(format!(
            "device lost   {losses} of {times} runs reported a lost device"
        ));
    }
    if timeline_runs > 0 {
        lines.push(format!(
            "timeline      {timeline_runs} of {times} runs waited on a GPU value that never arrived"
        ));
        lines.push(format!("  worst         {}", timeline_worst.trim()));
    }
    if max_imports > 0 || max_tls > 0 || max_hle > 0 {
        lines.push(format!(
            "progress      max {max_imports} imports, {max_tls} tls callbacks, {max_hle} traced calls"
        ));
    }

    let mut faults = std::fs::File::create(options.out.join("faults.txt"))?;
    for (site, count) in &sites {
        writeln!(faults, "{site}\t{count}\t{times}")?;
    }
    faults.flush()?;

    let diff_lines = options
        .baseline
        .as_deref()
        .map(|base| compare(base, &sites, times))
        .unwrap_or_default();
    lines.extend(diff_lines.iter().cloned());

    // Only read traces created by *this* batch — never stale `calls-*.txt` from earlier runs.
    let common = common_calls_of(&all_traces);
    if !common.is_empty() {
        lines.push("common calls  (every traced run, nearest the end)".to_owned());
        for call in &common {
            lines.push(format!("  {call}"));
        }
    }
    let diff_calls = differential_calls(&faulted_traces, &stalled_traces);
    if !diff_calls.is_empty() {
        lines.push("call diff     (stalled vs faulted tail)".to_owned());
        for line in &diff_calls {
            lines.push(format!("  {line}"));
        }
    }

    lines.push(format!(
        "timing        p50 {p50_ms:.1} ms, p95 {p95_ms:.1} ms, slowest {:.3}s",
        slowest.as_secs_f64()
    ));
    lines.push(format!(
        "budget        {} MiB VRAM, {} MiB RAM each",
        budget.vram, budget.ram
    ));
    for line in &lines {
        println!("{line}");
    }
    std::fs::write(options.out.join("repeat.txt"), lines.join("\n"))?;
    std::fs::write(
        options.out.join("repeat.json"),
        repeat_json(
            times,
            &verdict,
            &seen,
            &sites,
            &waits,
            &stall_stacks,
            &common,
            &diff_lines,
            p50_ms,
            p95_ms,
            slowest.as_secs_f64() * 1000.0,
            max_imports,
            max_tls,
            max_hle,
        ),
    )?;

    if seen.len() > 1 {
        std::process::exit(EXIT_ERROR);
    }
    Ok(())
}

/// A place for one run of a parallel batch: admission is per run in flight,
/// so a worker waits for room (a slot, VRAM, RAM) instead of starting anyway
/// and sharing one run's promise. `Ok(None)` is a batch that is stopping;
/// `Err` is a budget nothing is running against and nothing can free.
fn admitted(
    budget: &budget::Budget,
    stopping: &AtomicBool,
) -> Result<Option<budget::Place>, String> {
    loop {
        match budget::admit(budget) {
            Ok(place) => return Ok(Some(place)),
            Err(why) => {
                if stopping.load(Ordering::Acquire) {
                    return Ok(None);
                }
                if budget::in_flight() == 0 {
                    return Err(why);
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        }
    }
}

/// How many times a run's tail says the GPU queue never completed work, and
/// its worst sampled wait (the `wanted`/`at`/`waited_ms` line).
fn timeline_waits(tail: &VecDeque<String>) -> (u64, u64, String) {
    let (mut n, mut worst_ms, mut worst) = (0u64, 0u64, String::new());
    for line in tail {
        // The child's fields are ANSI-coloured per segment (`waited_ms`, `=`
        // and the number are separate), so the parse runs on the plain text:
        // splitting the raw line on `waited_ms=` finds nothing and every
        // worst wait reads 0 ms.
        let plain = strip_ansi(line);
        let Some(rest) = plain.split("still waiting for a timeline value").nth(1) else {
            continue;
        };
        n += 1;
        let ms = rest
            .split("waited_ms=")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        if ms >= worst_ms {
            worst_ms = ms;
            worst = plain.trim().to_owned();
        }
    }
    (n, worst_ms, worst)
}

/// One line before the batch: the promises do not fit on the card at once.
fn lines_warn(per_run: u64, promised: u64, free: u64, total: u64) {
    println!(
        "budget        {promised} MiB promised at --parallel ({per_run} MiB each), but only \
         {free} of {total} MiB VRAM is free: runs serialise on admission, and one that takes \
         more than its promise can freeze the queue (see `timeline waits` below)"
    );
}

fn tally(list: &mut Vec<(&'static str, u64)>, key: &'static str) {
    match list.iter_mut().find(|(name, _)| *name == key) {
        Some((_, count)) => *count += 1,
        None => list.push((key, 1)),
    }
}

fn tally_owned(list: &mut Vec<(String, u64)>, key: &str) {
    match list.iter_mut().find(|(name, _)| name == key) {
        Some((_, count)) => *count += 1,
        None => list.push((key.to_owned(), 1)),
    }
}

/// Common suffix of HLE calls across the given trace files (newest 8 calls).
pub fn common_calls_of(paths: &[PathBuf]) -> Vec<String> {
    let traces: Vec<Vec<String>> = paths.iter().filter_map(|p| read_trace(p)).collect();
    if traces.len() < 2 {
        return Vec::new();
    }
    let mut common = Vec::new();
    let shortest = traces.iter().map(|t| t.len()).min().unwrap_or(0);
    for back in 1..=shortest {
        let candidate = &traces[0][traces[0].len() - back];
        if traces.iter().all(|t| &t[t.len() - back] == candidate) {
            common.push(candidate.clone());
        } else {
            break;
        }
    }
    common.reverse();
    let keep = common.len().saturating_sub(8);
    common.split_off(keep)
}

/// Compares the last calls of faulted runs vs stalled runs to highlight where they diverge.
pub fn differential_calls(faulted: &[PathBuf], stalled: &[PathBuf]) -> Vec<String> {
    let Some(f_trace) = faulted.first().and_then(|p| read_trace(p)) else {
        return Vec::new();
    };
    let Some(s_trace) = stalled.first().and_then(|p| read_trace(p)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let f_tail: Vec<&str> = f_trace.iter().rev().take(4).rev().map(String::as_str).collect();
    let s_tail: Vec<&str> = s_trace.iter().rev().take(4).rev().map(String::as_str).collect();
    if f_tail != s_tail {
        out.push(format!("faulted last: {}", f_tail.join(" -> ")));
        out.push(format!("stalled last: {}", s_tail.join(" -> ")));
    }
    out
}

fn read_trace(path: &Path) -> Option<Vec<String>> {
    let text = std::fs::read_to_string(path).ok()?;
    let lines: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    (!lines.is_empty()).then_some(lines)
}

/// Exact normalized baseline comparison with rate deltas (`before -> after`).
pub fn compare(baseline: &Path, sites: &[(String, u64)], times: u64) -> Vec<String> {
    let dir = if baseline.is_dir() {
        baseline.to_path_buf()
    } else {
        baseline.parent().unwrap_or(Path::new(".")).to_path_buf()
    };
    let mut before: Vec<(String, u64, u64)> = Vec::new();
    let faults = dir.join("faults.txt");
    if let Ok(text) = std::fs::read_to_string(&faults) {
        for line in text.lines() {
            let mut parts = line.split('\t');
            if let Some(site) = parts.next() {
                let count = parts.next().and_then(|n| n.parse().ok()).unwrap_or(1);
                let total = parts.next().and_then(|n| n.parse().ok()).unwrap_or(1);
                before.push((site.trim().to_owned(), count, total));
            }
        }
    } else {
        let report = if baseline.is_dir() {
            baseline.join("report.json")
        } else {
            baseline.to_path_buf()
        };
        let Ok(text) = std::fs::read_to_string(&report) else {
            return vec![format!(
                "baseline      {} could not be read, so there is nothing to compare",
                dir.display()
            )];
        };
        for l in strip_ansi(&text).lines() {
            if let Some(site) = l.trim().strip_prefix("fault at      ") {
                before.push((site.trim().to_owned(), 1, 1));
            }
        }
    }

    let mut out = vec![format!("baseline      {}", dir.display())];
    let mut gone = 0;
    for (old, old_count, old_total) in &before {
        if !sites.iter().any(|(site, _)| site.trim() == old) {
            out.push(format!(
                "  gone        {old} (was {old_count}/{old_total})"
            ));
            gone += 1;
        }
    }
    let mut fresh = 0;
    for (site, count) in sites {
        let key = site.trim();
        if let Some((_, old_count, old_total)) = before.iter().find(|(old, _, _)| old == key) {
            out.push(format!(
                "  still there {key} ({old_count}/{old_total} -> {count}/{times})"
            ));
        } else {
            out.push(format!("  new         {key} ({count}/{times})"));
            fresh += 1;
        }
    }
    if gone == 0 && fresh == 0 && sites.is_empty() {
        out.push("  (no faults in either batch)".to_owned());
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn repeat_json(
    times: u64,
    verdict: &str,
    seen: &[(&'static str, u64)],
    sites: &[(String, u64)],
    waits: &[(String, u64)],
    stall_stacks: &[String],
    common_calls: &[String],
    baseline_diff: &[String],
    p50_ms: f64,
    p95_ms: f64,
    slowest_ms: f64,
    max_imports: u64,
    max_tls: u64,
    max_hle: u64,
) -> String {
    let outcomes: Vec<String> = seen
        .iter()
        .map(|(k, v)| format!("{{\"outcome\":{},\"count\":{v}}}", json_quoted(k)))
        .collect();
    let fault_rows: Vec<String> = sites
        .iter()
        .map(|(k, v)| format!("{{\"site\":{},\"count\":{v},\"of\":{times}}}", json_quoted(k)))
        .collect();
    let wait_rows: Vec<String> = waits
        .iter()
        .map(|(k, v)| format!("{{\"wchan\":{},\"count\":{v}}}", json_quoted(k)))
        .collect();
    format!(
        "{{\"times\":{times},\"verdict\":{},\"nondeterministic\":{},\
         \"outcomes\":[{}],\"faults\":[{}],\"waits\":[{}],\
         \"stall_stacks\":{},\"common_calls\":{},\"baseline_diff\":{},\
         \"timing_ms\":{{\"p50\":{p50_ms:.2},\"p95\":{p95_ms:.2},\"max\":{slowest_ms:.2}}},\
         \"progress\":{{\"max_imports\":{max_imports},\"max_tls\":{max_tls},\"max_hle_calls\":{max_hle}}}}}",
        json_quoted(verdict),
        seen.len() > 1,
        outcomes.join(","),
        fault_rows.join(","),
        wait_rows.join(","),
        json_list(stall_stacks),
        json_list(common_calls),
        json_list(baseline_diff),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A freeze's signature in a tail: the same value sampled twice, and the
    /// summary names the worst wait.
    #[test]
    fn a_stuck_timeline_is_read_out_of_the_tail() {
        let tail: VecDeque<String> = [
            "INFO something else",
            "WARN victory_gpu::record::shared: still waiting for a timeline value wanted=82 at=81 waited_ms=2000 submission=\"draw(3x1@0)\"",
            "WARN victory_gpu::record::shared: still waiting for a timeline value wanted=82 at=81 waited_ms=30000 submission=\"\"",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let (n, ms, worst) = timeline_waits(&tail);
        assert_eq!(n, 2);
        assert_eq!(ms, 30000);
        assert!(worst.contains("wanted=82 at=81"), "{worst}");
    }

    /// The child's fields are ANSI-coloured, and the wait still reads out.
    #[test]
    fn an_ansi_coloured_wait_still_reads_its_time() {
        let line = "WARN \u{1b}[2mstill waiting for a timeline value\u{1b}[0m \
                    \u{1b}[2mwanted\u{1b}[0m\u{1b}[2m=\u{1b}[0m\u{1b}[2m82\u{1b}[0m \
                    \u{1b}[2mwaited_ms\u{1b}[0m\u{1b}[2m=\u{1b}[0m\u{1b}[2m30000\u{1b}[0m";
        let tail: VecDeque<String> = [line].iter().map(|s| (*s).to_owned()).collect();
        let (n, ms, worst) = timeline_waits(&tail);
        assert_eq!(n, 1);
        assert_eq!(ms, 30000, "the time is read out of the coloured line");
        assert!(!worst.contains('\u{1b}'), "and the summary is plain text: {worst}");
    }

    /// A wait that resolved is not a freeze.
    #[test]
    fn a_wait_that_resolved_is_not_counted() {
        let tail: VecDeque<String> = ["WARN victory_gpu::record::shared: the queue reached the value it was waiting for wanted=41 after_ms=4120"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(timeline_waits(&tail).0, 0);
    }

    #[test]
    fn compare_uses_exact_site_keys_and_rate_deltas() {
        let dir = std::env::temp_dir().join("victory-harness-compare-test");
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(
            dir.join("faults.txt"),
            "game+0x123\t8\t8\ngame+0x999\t4\t8\n",
        )
        .unwrap();
        let current = vec![
            ("game+0x123".to_owned(), 2),
            ("game+0x1234".to_owned(), 6),
        ];
        let diff = compare(&dir, &current, 8);
        let joined = diff.join("\n");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(joined.contains("gone        game+0x999 (was 4/8)"), "{joined}");
        assert!(joined.contains("still there game+0x123 (8/8 -> 2/8)"), "{joined}");
        assert!(joined.contains("new         game+0x1234 (6/8)"), "{joined}");
    }
}
