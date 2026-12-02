//! Stall-stack deduplication, host-frame symbolization via `addr2line`, and
//! guest-frame extraction for auto-disassembly on stalls.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;

use crate::report::strip_ansi;

struct ThreadStack {
    name: String,
    frames: Vec<String>,
}

/// Deduplicates identical worker thread stacks and symbolizes `victory+0x...`
/// host frames using a single batched `addr2line` invocation.
pub fn format_stall_stacks(command: &[OsString], raw: &[String]) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }
    let threads = parse_threads(raw);
    if threads.is_empty() {
        return raw.iter().map(|s| strip_ansi(s)).collect();
    }
    let syms = command
        .first()
        .map(|bin| symbolize_victory_frames(bin, &threads))
        .unwrap_or_default();

    // Group threads that share the exact same frame list, preserving first-seen order.
    let mut groups: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    for t in threads {
        if let Some((names, _)) = groups.iter_mut().find(|(_, frames)| *frames == t.frames) {
            names.push(t.name);
        } else {
            groups.push((vec![t.name], t.frames));
        }
    }

    let mut out = Vec::new();
    for (names, frames) in groups {
        if names.len() == 1 {
            out.push(format!("thread \"{}\"", names[0]));
        } else {
            out.push(format!(
                "threads [{}] ({} identical)",
                names.join(", "),
                names.len()
            ));
        }
        for frame in frames {
            if let Some(sym) = resolve_frame(&frame, &syms) {
                out.push(format!("  {frame}  [{sym}]"));
            } else {
                out.push(format!("  {frame}"));
            }
        }
    }
    out
}

/// Extracts up to `max` unique guest RVAs from stalled threads, prioritizing `title-main`.
pub fn extract_stall_guest_rvas(raw: &[String], exe_name: &str, max: usize) -> Vec<String> {
    let threads = parse_threads(raw);
    let prefix = format!("{exe_name}+0x");
    let mut out = Vec::new();
    let mut ordered: Vec<&ThreadStack> = threads
        .iter()
        .filter(|t| t.name == "title-main")
        .collect();
    ordered.extend(threads.iter().filter(|t| t.name != "title-main"));

    for t in ordered {
        for frame in &t.frames {
            if let Some(pos) = frame.find(&prefix) {
                let after = &frame[pos + prefix.len()..];
                let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
                if hex_len > 0 {
                    let rva = format!("0x{}", &after[..hex_len]);
                    if !out.contains(&rva) {
                        out.push(rva);
                        if out.len() >= max {
                            return out;
                        }
                    }
                    break; // one innermost guest frame per distinct thread
                }
            }
        }
    }
    out
}

/// Classifies a stall from a short 150 ms CPU/disk delta probe.
pub fn classify_stall(cpu_ticks_delta: u64, disk_read_delta: u64) -> String {
    if cpu_ticks_delta == 0 {
        "DEADLOCK (0% CPU)".to_owned()
    } else if disk_read_delta > 0 {
        format!(
            "BUSY (CPU advancing, +{} KiB read)",
            disk_read_delta.div_ceil(1024)
        )
    } else {
        "SPIN-LOOP (CPU spinning, no output/disk progress)".to_owned()
    }
}

/// Groups raw `/proc/<pid>/task` rows (`"guest-0 S __futex_wait [...]"`) by
/// `(state, wchan)` into a single compact line for stdout.
pub fn summarize_waiting_threads(threads: &[String]) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for row in threads {
        let mut toks = row.split_whitespace();
        let _name = toks.next();
        let state = toks.next().unwrap_or("?");
        let wchan = toks.next().unwrap_or("?");
        let key = format!("{state} {wchan}");
        if let Some((_, n)) = counts.iter_mut().find(|(k, _)| *k == key) {
            *n += 1;
        } else {
            counts.push((key, 1));
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    counts
        .into_iter()
        .map(|(k, n)| format!("{n}x {k}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// True for stack-dump lines already shown under `stall stacks:`.
pub fn is_stack_dump_line(trimmed: &str) -> bool {
    trimmed.starts_with("VIctory: stacks")
        || (trimmed.starts_with("thread ") && trimmed.contains('"'))
        || (trimmed.starts_with('#')
            && trimmed
                .as_bytes()
                .get(1)
                .is_some_and(u8::is_ascii_digit))
}

fn parse_threads(raw: &[String]) -> Vec<ThreadStack> {
    let mut threads: Vec<ThreadStack> = Vec::new();
    for line in raw {
        let clean = strip_ansi(line);
        let t = clean.trim();
        if t.starts_with("VIctory: stacks") {
            continue;
        }
        if let Some(rest) = t.strip_prefix("thread ") {
            let name = rest.split('"').nth(1).unwrap_or(rest).to_owned();
            threads.push(ThreadStack {
                name,
                frames: Vec::new(),
            });
        } else if let Some(rest) = t.strip_prefix("threads ") {
            threads.push(ThreadStack {
                name: rest.to_owned(),
                frames: Vec::new(),
            });
        } else if t.starts_with('#') {
            if let Some(cur) = threads.last_mut() {
                cur.frames.push(t.to_owned());
            }
        }
    }
    threads
}

/// In-process DWARF symbolication of hex offsets (`0x...`) against `bin`.
pub(crate) fn symbolize_offsets(bin: &Path, offsets: &[String]) -> HashMap<String, String> {
    if offsets.is_empty() || !bin.exists() {
        return HashMap::new();
    }
    let Ok(loader) = addr2line::Loader::new(bin) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    for off in offsets {
        let Some(addr) = off
            .strip_prefix("0x")
            .and_then(|h| u64::from_str_radix(h, 16).ok())
        else {
            continue;
        };
        let Ok(mut frames) = loader.find_frames(addr) else {
            continue;
        };
        let Ok(Some(frame)) = frames.next() else {
            continue;
        };
        let Some(func) = frame
            .function
            .as_ref()
            .and_then(|f| f.demangle().ok())
            .map(|s| s.into_owned())
        else {
            continue;
        };
        let loc = frame.location.as_ref().and_then(|l| l.file).map(|f| {
            let base = Path::new(f)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(f);
            match frame.location.as_ref().and_then(|l| l.line) {
                Some(line) => format!("{base}:{line}"),
                None => base.to_owned(),
            }
        });
        match loc {
            Some(loc) => map.insert(off.clone(), format!("{func} ({loc})")),
            None => map.insert(off.clone(), func),
        };
    }
    map
}

fn symbolize_victory_frames(
    bin: &OsString,
    threads: &[ThreadStack],
) -> HashMap<String, String> {
    let mut offsets: Vec<String> = Vec::new();
    for t in threads {
        for f in &t.frames {
            if let Some(off) = extract_victory_offset(f)
                && !offsets.contains(&off)
            {
                offsets.push(off);
            }
        }
    }
    symbolize_offsets(Path::new(bin), &offsets)
}

fn extract_victory_offset(frame: &str) -> Option<String> {
    let (_, after) = frame.split_once("victory+0x")?;
    let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
    (hex_len > 0).then(|| format!("0x{}", &after[..hex_len]))
}

fn resolve_frame(frame: &str, syms: &HashMap<String, String>) -> Option<String> {
    let off = extract_victory_offset(frame)?;
    syms.get(&off).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_waiting_threads_and_classifies_stalls() {
        let threads = vec![
            "guest-0 S __futex_wait [202]".into(),
            "guest-1 S __futex_wait [202]".into(),
            "title-main S hrtimer_nanosleep [230]".into(),
        ];
        assert_eq!(
            summarize_waiting_threads(&threads),
            "2x S __futex_wait, 1x S hrtimer_nanosleep"
        );
        assert!(classify_stall(0, 0).starts_with("DEADLOCK"));
        assert!(classify_stall(10, 4096).starts_with("BUSY"));
        assert!(classify_stall(10, 0).starts_with("SPIN-LOOP"));
    }

    #[test]
    fn groups_identical_worker_stacks() {
        let raw = vec![
            "VIctory: stacks of 3 threads".into(),
            "  thread 1 \"guest-0\"".into(),
            "    #0  libc.so.6+0x1".into(),
            "    #1  game.exe+0x1234".into(),
            "  thread 2 \"guest-1\"".into(),
            "    #0  libc.so.6+0x1".into(),
            "    #1  game.exe+0x1234".into(),
            "  thread 3 \"title-main\"".into(),
            "    #0  game.exe+0x5678".into(),
            "VIctory: stacks done".into(),
        ];
        let out = format_stall_stacks(&[], &raw);
        assert!(out[0].contains("guest-0, guest-1") && out[0].contains("2 identical"));
        assert_eq!(
            extract_stall_guest_rvas(&raw, "game.exe", 2),
            vec!["0x5678", "0x1234"]
        );
    }
}
