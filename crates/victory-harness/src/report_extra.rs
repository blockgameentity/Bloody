//! High-signal single-run report helpers: auto-disassembly of fault frames,
//! traced call tails from `calls-*.txt`, and startup-noise filtering for stdout.

use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

use crate::report::{Report, strip_ansi};

/// Reads the last `limit` non-empty lines from `calls-*.txt`, run-length
/// compressing repeating 1..=4 call poll cycles (e.g. `QPC; Sleep` x400) so
/// the calls *before* a poll loop stay visible.
pub fn call_tail(trace_file: Option<&Path>, limit: usize) -> Vec<String> {
    let Some(path) = trace_file else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let raw: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect();
    let mut compressed = compress_call_cycles(&raw);
    if compressed.len() > limit {
        compressed.drain(..compressed.len() - limit);
    }
    compressed
}

/// Collapses consecutive repeating cycles of period 1..=4 (when repeated >= 3x).
pub fn compress_call_cycles(lines: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len().min(64));
    let mut i = 0usize;
    while i < lines.len() {
        let mut matched = None;
        for period in 1..=4usize {
            if i + period * 3 > lines.len() {
                continue;
            }
            let pat = &lines[i..i + period];
            let mut reps = 1usize;
            while i + (reps + 1) * period <= lines.len()
                && &lines[i + reps * period..i + (reps + 1) * period] == pat
            {
                reps += 1;
            }
            if reps >= 3 {
                matched = Some((period, reps));
                break;
            }
        }
        if let Some((period, reps)) = matched {
            if period == 1 {
                out.push(format!("{}  (x{reps})", lines[i]));
            } else {
                out.push(format!(
                    "[{}]  (x{reps})",
                    lines[i..i + period].join(" ; ")
                ));
            }
            i += period * reps;
        } else {
            out.push(lines[i].clone());
            i += 1;
        }
    }
    out
}

/// Checks if `bin` is older than the newest `.rs` file in `crates/` or `apps/`.
pub fn check_stale_binary(bin: &OsString) -> Option<String> {
    let bin_path = Path::new(bin);
    let bin_mtime = std::fs::metadata(bin_path).ok()?.modified().ok()?;
    let mut newest: Option<(std::time::SystemTime, std::path::PathBuf)> = None;
    for root in ["crates", "apps"] {
        scan_newest_rs(Path::new(root), &mut newest);
    }
    let (src_mtime, src_path) = newest?;
    (src_mtime > bin_mtime).then(|| {
        format!(
            "warn          {} is older than {} (rebuild or pass --build)",
            bin_path.display(),
            src_path.display()
        )
    })
}

fn scan_newest_rs(dir: &Path, newest: &mut Option<(std::time::SystemTime, std::path::PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            // `victory` does not depend on `victory-harness`, so harness edits
            // should not flag the `victory` binary as stale.
            if path.file_name().is_some_and(|n| n == "victory-harness") {
                continue;
            }
            scan_newest_rs(&path, newest);
        } else if path.extension().is_some_and(|e| e == "rs")
            && let Ok(meta) = entry.metadata()
            && let Ok(mtime) = meta.modified()
            && newest.as_ref().is_none_or(|(cur, _)| mtime > *cur)
        {
            *newest = Some((mtime, path));
        }
    }
}

/// Extra pattern-based bring-up diagnosis hints from disasm + call tail.
pub fn extra_diagnosis(report: &Report, disasm: &[String], calls: &[String]) -> Vec<String> {
    let mut hints = Vec::new();
    let disasm_joined = disasm.join("\n");
    if disasm_joined.contains("gs:[0x10]") && disasm_joined.contains("mov byte ptr [r11],0") {
        hints.push(
            "hint          __chkstk probed gs:[0x10] (TEB.StackLimit): worker thread likely \
             inherited title-main's TEB instead of having its own TEB/stack bounds"
                .to_owned(),
        );
    }
    if report.crashed
        && calls
            .iter()
            .any(|c| c.contains("CreateThread") || c.contains("ResumeThread -> 0x0"))
        && report
            .fault_site()
            .is_some_and(|f| f.contains("0xc0000005") && f.contains("([0, 0])"))
    {
        hints.push(
            "hint          null deref right after CreateThread/ResumeThread -> 0x0: check \
             CREATE_SUSPENDED init ordering or worker thread setup"
                .to_owned(),
        );
    }
    // A stall's story: which thread is parked, and on what. The lines were
    // already in the tail and nothing lifted them, so a report of a 47 s hang
    // said `stalled` and left the reader to grep.
    for wait in blocked_waits(report) {
        hints.push(format!("hint          {wait}"));
    }
    // The range probe's own result, as a hint: a table of numbers a reader has
    // to scan is not a diagnosis, and "pass 22 went NaN" is.
    if let Some(probe) = &report.range_probe
        && let Some(first) = probe.first_nan()
    {
        hints.push(format!("hint          {first}"));
    }
    hints
}

/// Symbolizes any `VIctory: in our own code at +0x...` host fault lines using `addr2line`.
pub fn symbolize_host_faults(command: &[OsString], report: &Report) -> Vec<String> {
    let Some(bin) = command.first() else {
        return Vec::new();
    };
    let mut offsets = Vec::new();
    for raw in &report.tail {
        let clean = strip_ansi(raw);
        if let Some((_, after)) = clean.split_once("in our own code at +0x") {
            let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len > 0 {
                let off = format!("0x{}", &after[..hex_len]);
                if !offsets.contains(&off) {
                    offsets.push(off);
                }
            }
        }
    }
    let syms = crate::stall_fmt::symbolize_offsets(Path::new(bin), &offsets);
    offsets
        .into_iter()
        .filter_map(|off| syms.get(&off).map(|sym| format!("host fault    +{off}  {sym}")))
        .collect()
}

/// The `has waited ... on handle` lines the HLE wrote, one per thread and
/// handle, at most three -- or nothing when the run recorded none.
///
/// A stall's whole story is *which handle and which thread*: a title blocked on
/// an auto-reset event it made itself is a different bug from one blocked on a
/// mutex, and both are a line the report already kept and never lifted. Three at
/// most: past that the run is one story told many times, which the counts
/// already say.
pub fn blocked_waits(report: &Report) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in &report.tail {
        let line = strip_ansi(raw);
        let Some(at) = line.find(" has waited ") else { continue };
        // The word before the phrase, not the first word of the line: a
        // `tracing` line starts with a timestamp and the module path.
        let thread = line[..at].split_whitespace().next_back().unwrap_or("?").to_owned();
        let Some((_, rest)) = line[at..].split_once("on handle ") else { continue };
        let handle = rest.split_whitespace().next().unwrap_or("?");
        let text = format!("blocked wait  {thread} on handle {handle}");
        if !out.contains(&text) {
            out.push(text);
        }
        if out.len() >= 3 {
            break;
        }
    }
    out
}

/// Extracts all `VIctory: probe ...` lines from `report.tail`.
pub fn probe_lines(report: &Report) -> Vec<String> {
    report
        .tail
        .iter()
        .map(|l| strip_ansi(l))
        .filter(|l| l.trim().starts_with("VIctory: probe "))
        .map(|l| l.trim().to_owned())
        .collect()
}

/// Runs `<victory> inspect <exe> --disasm <rva1>,<rva2>,<rva3>` for the top
/// main-image frames in `fault_site`.
pub fn disasm_fault(command: &[OsString], fault_site: &str) -> Vec<String> {
    let Some((bin, exe)) = extract_victory_run(command) else {
        return Vec::new();
    };
    let exe_name = Path::new(exe)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if exe_name.is_empty() {
        return Vec::new();
    }
    let rvas = extract_frame_rvas(fault_site, exe_name, 3);
    if rvas.is_empty() {
        return Vec::new();
    }
    let spec = rvas
        .iter()
        .enumerate()
        .map(|(i, rva)| {
            let len = if i == 0 { 64 } else { 48 };
            format!("{rva}:{len}")
        })
        .collect::<Vec<_>>()
        .join(",");
    let Ok(out) = Command::new(bin)
        .arg("inspect")
        .arg(exe)
        .arg("--disasm")
        .arg(&spec)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Runs `<victory> inspect <exe> --disasm <rva1>,<rva2>` for stalled guest threads.
pub fn disasm_stall(command: &[OsString], stall_stacks: &[String]) -> Vec<String> {
    let Some((bin, exe)) = extract_victory_run(command) else {
        return Vec::new();
    };
    let exe_name = Path::new(exe)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if exe_name.is_empty() {
        return Vec::new();
    }
    let rvas = crate::stall_fmt::extract_stall_guest_rvas(stall_stacks, exe_name, 2);
    if rvas.is_empty() {
        return Vec::new();
    }
    let spec = rvas
        .iter()
        .map(|rva| format!("{rva}:48"))
        .collect::<Vec<_>>()
        .join(",");
    let Ok(out) = Command::new(bin)
        .arg("inspect")
        .arg(exe)
        .arg("--disasm")
        .arg(&spec)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Returns `(victory_bin, exe_path)` when `command` is `<victory> run <exe> ...`.
fn extract_victory_run(command: &[OsString]) -> Option<(&OsString, &OsString)> {
    let bin = command.first()?;
    let run_idx = command.iter().position(|a| a == "run")?;
    let exe = command[run_idx + 1..]
        .iter()
        .find(|a| !a.to_string_lossy().starts_with('-'))?;
    Some((bin, exe))
}

/// Extracts up to `max` unique `0x...` RVAs belonging to `exe_name` from a
/// `first chance ... frames ["exe+0x...", ...]` line.
fn extract_frame_rvas(fault_site: &str, exe_name: &str, max: usize) -> Vec<String> {
    let prefix = format!("{exe_name}+0x");
    let mut out = Vec::new();
    let mut rest = fault_site
        .split_once("frames [")
        .map_or(fault_site, |(_, after)| after);
    while let Some(pos) = rest.find(&prefix) {
        let after = &rest[pos + prefix.len()..];
        let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
        if hex_len > 0 {
            let rva = format!("0x{}", &after[..hex_len]);
            if !out.contains(&rva) {
                out.push(rva);
                if out.len() >= max {
                    break;
                }
            }
        }
        rest = &after[hex_len..];
    }
    out
}

/// True for repetitive loader startup chatter that adds noise to terminal summaries
/// (still preserved in full in `report.txt` and `report.json`).
pub fn is_startup_noise(line: &str) -> bool {
    let clean = strip_ansi(line);
    let t = clean.trim();
    t.starts_with("title dll ")
        || t.starts_with("bound ")
        || t.starts_with("title patch ")
        || t.starts_with("build ")
        || t.starts_with("mapped at ")
        || t.contains("victory_loader::linux::image: image mapped")
        || t.contains("victory_loader::linux::image: imports bound")
        || t.contains("victory_hle::volumes: virtual drive")
}

/// High-signal terminal summary for a single run: verdict, fault/probe lines,
/// auto-disasm, last traced calls (with args), and filtered non-noise output.
pub fn terminal_lines(
    command: &[OsString],
    report: &Report,
    disasm: &[String],
    calls: &[String],
) -> Vec<String> {
    let mut out = report.header_lines(true);
    out.extend(extra_diagnosis(report, disasm, calls));
    out.extend(symbolize_host_faults(command, report));
    let victory_lines: Vec<String> = report
        .tail
        .iter()
        .map(|l| strip_ansi(l))
        .filter(|l| {
            let t = l.trim();
            t.starts_with("VIctory: first chance")
                || t.starts_with("VIctory: fault ")
                || t.starts_with("VIctory: probe ")
        })
        .collect();
    if !victory_lines.is_empty() {
        out.push("fault details:".to_owned());
        for line in victory_lines {
            out.push(format!("  {}", line.trim()));
        }
    }
    if !disasm.is_empty() {
        out.push("fault disasm:".to_owned());
        for line in disasm {
            out.push(format!("  {line}"));
        }
    }
    if !calls.is_empty() {
        out.push(format!("last {} traced calls:", calls.len()));
        for call in calls {
            out.push(format!("  {call}"));
        }
    }
    let mut skipped = 0usize;
    let mut interesting = Vec::new();
    for raw in &report.tail {
        let clean = strip_ansi(raw);
        let t = clean.trim();
        if t.starts_with("VIctory: first chance")
            || t.starts_with("VIctory: fault ")
            || t.starts_with("VIctory: probe ")
            || crate::stall_fmt::is_stack_dump_line(t)
        {
            continue;
        }
        if is_startup_noise(&clean) {
            skipped += 1;
        } else {
            interesting.push(clean);
        }
    }
    if !interesting.is_empty() {
        let (deduped, collapsed) = dedup_tail(&interesting, 15);
        let hidden = skipped + collapsed;
        if hidden > 0 {
            out.push(format!(
                "last output ({hidden} startup/duplicate/earlier lines omitted; see report.txt):"
            ));
        } else {
            out.push("last output:".to_owned());
        }
        for line in deduped {
            out.push(format!("  {line}"));
        }
    }
    out
}

/// Deduplicates `lines` by normalized log shape, keeping the latest occurrence
/// of each distinct shape with an `(xN)` suffix when repeated, and returns the
/// last `limit` unique shapes plus how many input lines were collapsed/omitted.
pub fn dedup_tail(lines: &[String], limit: usize) -> (Vec<String>, usize) {
    use std::collections::HashMap;
    let mut order: Vec<(String, String, usize)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for line in lines {
        let shape = crate::picture::shape_of(crate::picture::strip_timestamp(line));
        if let Some(&pos) = index.get(&shape) {
            order[pos].1 = line.clone();
            order[pos].2 += 1;
        } else {
            let pos = order.len();
            index.insert(shape.clone(), pos);
            order.push((shape, line.clone(), 1));
        }
    }
    let total = lines.len();
    let start = order.len().saturating_sub(limit);
    let kept: Vec<String> = order[start..]
        .iter()
        .map(|(_, line, count)| {
            if *count > 1 {
                format!("{line}  (x{count})")
            } else {
                line.clone()
            }
        })
        .collect();
    let collapsed = total.saturating_sub(kept.len());
    (kept, collapsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_unique_main_image_frame_rvas() {
        let fault = "first chance 0x80000003 at game.exe+0x2237178 frames [\"game.exe+0x2237178\", \"game.exe+0x2236dae\", \"other.dll+0x10\", \"game.exe+0x2240eab\"]";
        assert_eq!(
            extract_frame_rvas(fault, "game.exe", 3),
            vec!["0x2237178", "0x2236dae", "0x2240eab"]
        );
    }

    #[test]
    fn compresses_repeating_poll_cycles() {
        let mut raw = vec!["OpenFile -> 0x0".to_owned()];
        for _ in 0..5 {
            raw.push("QPC -> 0x1".to_owned());
            raw.push("Sleep -> 0x0".to_owned());
        }
        let compressed = compress_call_cycles(&raw);
        assert_eq!(
            compressed,
            vec!["OpenFile -> 0x0", "[QPC -> 0x1 ; Sleep -> 0x0]  (x5)"]
        );
    }

    #[test]
    fn filters_loader_startup_noise() {
        assert!(is_startup_noise("  title dll      msvcp140.dll at 0x180000000"));
        assert!(is_startup_noise("  bound          game.exe: 378 hle, 0 host"));
        assert!(!is_startup_noise("  INFO victory_hle::modules::gameinput: GameInputCreate"));
    }

    #[test]
    fn dedup_tail_keeps_distinct_events_past_warn_spam() {
        let mut lines = vec![
            "2026-12-02T10:00:01Z INFO victory_gpu::pipeline: first bind frame=2".to_owned(),
            "2026-12-02T10:00:02Z INFO victory_gpu::queue: frame presented frame=10".to_owned(),
        ];
        for i in 0..50 {
            lines.push(format!(
                "2026-12-02T10:00:03Z WARN victory_gpu::list::roots: stamped slot=0x{i:x}"
            ));
        }
        let (kept, collapsed) = dedup_tail(&lines, 15);
        assert_eq!(kept.len(), 3);
        assert_eq!(collapsed, 49);
        assert!(kept[0].contains("first bind"));
        assert!(kept[1].contains("frame presented"));
        assert!(kept[2].contains("(x50)"));
    }
}

/// HLE and host imports one `imports bound hle=N host=N missing=N` line of
/// the loader names.
pub(crate) fn imports_on_line(line: &str) -> Option<u64> {
    let at = line.find("imports bound ")?;
    let mut total = 0;
    for token in line[at + 14..].split_whitespace() {
        if let Some(n) = token.strip_prefix("hle=").or_else(|| token.strip_prefix("host=")) {
            total += n.parse::<u64>().unwrap_or(0);
        }
    }
    Some(total)
}

/// The imports every image of the run bound, from its whole log; the lines
/// are in its first seconds, so reading stops 20,000 lines past the last one.
pub(crate) fn imports_in_log(path: &Path) -> u64 {
    use std::io::BufRead;
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let (mut total, mut since) = (0u64, 0usize);
    for line in std::io::BufReader::new(file).lines().map_while(Result::ok) {
        if let Some(n) = imports_on_line(&line) {
            total += n;
            since = 0;
        } else {
            since += 1;
            if total > 0 && since > 20_000 {
                break;
            }
        }
    }
    total
}

#[cfg(test)]
mod import_tests {
    use std::collections::VecDeque;
    use std::time::Duration;
    use crate::report::Progress;
    use super::*;

    #[test]
    fn counts_the_loaders_lines() {
        let line = "2026-12-03T01:07:31Z  INFO victory_loader::linux::image: imports bound hle=41 host=2 missing=0";
        assert_eq!(imports_on_line(line), Some(43));
        let mut tail = VecDeque::new();
        tail.push_back(line.to_owned());
        assert_eq!(Progress::from_output(&tail, None, None, Duration::ZERO, false).imports_bound, 43);
    }

    /// A stalled run's blocked-wait line becomes a `hint`, with the thread and
    /// handle intact: that is what lifting it out of the tail is for.
    #[test]
    fn a_blocked_wait_is_named_in_the_hints() {
        let mut report = Report::empty_for_tests();
        report.stalled = true;
        report.tail.push_back(
            "2026-12-05T01:35:17Z  INFO victory_hle::linux::w32_synch: guest-15 has waited 4294967295 ms on handle 0x14ac (event count=0 auto, signalled 47x) for 3.0s, in game+0x8a849f"
                .to_owned(),
        );
        assert_eq!(
            blocked_waits(&report),
            ["blocked wait  guest-15 on handle 0x14ac"]
        );
        let hints = extra_diagnosis(&report, &[], &[]);
        assert!(
            hints.iter().any(|h| h.contains("guest-15 on handle 0x14ac")),
            "{hints:?}"
        );
    }

    /// A run that blocked on nothing says nothing, and a run that blocked on
    /// ten threads names three: past that it is one story told many times.
    #[test]
    fn blocked_waits_are_quiet_when_there_are_none_and_capped_at_three() {
        let mut quiet = Report::empty_for_tests();
        quiet.tail.push_back("frame presented frame=12".to_owned());
        assert!(blocked_waits(&quiet).is_empty());
        assert!(!extra_diagnosis(&quiet, &[], &[]).iter().any(|h| h.contains("blocked wait")));
        let mut many = Report::empty_for_tests();
        for n in 0..10 {
            many.tail.push_back(format!("guest-{n} has waited 1 ms on handle 0x{n:x}"));
        }
        assert_eq!(blocked_waits(&many).len(), 3);
    }
}
