//! `--stacks-at <seconds>[,<seconds>...]`: every thread's stack at chosen
//! times of a run that is *not* stalled, and which threads did not move.
//!
//! A stall gets its stacks for free; a title that keeps presenting frames but
//! never leaves a screen does not, and one snapshot of it cannot tell a
//! thread that is stuck from a loop caught mid-wait. Two or more can: a
//! thread with the same stack at every snapshot is waiting on the same thing
//! for the whole span, and that is what the title is stuck on. The dump is
//! the child's own (`SIGUSR2`, as for a stall), formatted the same way.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

/// One dump: when it was taken, its raw lines, and each thread's context
/// switches so far (`/proc/<pid>/task/<tid>/status`), by thread id.
pub struct Snapshot {
    pub at: Duration,
    pub raw: Vec<String>,
    pub switches: BTreeMap<String, u64>,
}

/// Takes one dump of `pid`'s threads.
pub fn take(pid: u32, at: Duration, tail: &Arc<Mutex<VecDeque<String>>>) -> Snapshot {
    let switches = switches_of(pid);
    Snapshot {
        at,
        raw: crate::procfs::capture_stall_stacks(pid, tail),
        switches,
    }
}

/// Voluntary plus involuntary context switches of every thread of `pid`.
fn switches_of(pid: u32) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return out;
    };
    for task in tasks.flatten() {
        let tid = task.file_name().to_string_lossy().into_owned();
        let Ok(status) = std::fs::read_to_string(task.path().join("status")) else {
            continue;
        };
        let total: u64 = status
            .lines()
            .filter(|l| l.contains("ctxt_switches"))
            .filter_map(|l| l.split_whitespace().last()?.parse::<u64>().ok())
            .sum();
        out.insert(tid, total);
    }
    out
}

/// Each thread of a dump, by id: its name and its frames' addresses.
fn threads(raw: &[String]) -> BTreeMap<String, (String, Vec<String>)> {
    let mut out = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in raw {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("thread ") {
            let mut parts = rest.splitn(2, ' ');
            let id = parts.next().unwrap_or_default().to_owned();
            let name = parts
                .next()
                .unwrap_or_default()
                .trim_matches('"')
                .to_owned();
            out.insert(id.clone(), (name, Vec::new()));
            current = Some(id);
        } else if trimmed.starts_with('#')
            && let Some(id) = &current
            && let Some(frame) = trimmed.split_whitespace().nth(1)
            && let Some(entry) = out.get_mut(id)
        {
            entry.1.push(frame.to_owned());
        }
    }
    out
}

/// The report lines: each dump, formatted as a stall's is, then the title
/// threads whose stacks were the same in every dump, grouped by stack.
pub fn report(command: &[OsString], snapshots: &[Snapshot]) -> Vec<String> {
    let mut lines = Vec::new();
    for snapshot in snapshots {
        lines.push(format!("stacks at {:.1}s:", snapshot.at.as_secs_f64()));
        lines.extend(crate::stall_fmt::format_stall_stacks(
            command,
            &snapshot.raw,
        ));
    }
    lines.extend(unmoved(snapshots));
    lines
}

/// The title threads whose stacks did not change across every snapshot.
pub fn unmoved(snapshots: &[Snapshot]) -> Vec<String> {
    if snapshots.len() < 2 {
        return Vec::new();
    }
    let all: Vec<_> = snapshots.iter().map(|s| threads(&s.raw)).collect();
    let mut groups: BTreeMap<Vec<String>, Vec<String>> = BTreeMap::new();
    for (id, (name, frames)) in &all[0] {
        let title: Vec<String> = frames.iter().filter(|f| is_title(f)).cloned().collect();
        if title.is_empty() {
            continue;
        }
        if all[1..]
            .iter()
            .all(|t| t.get(id).is_some_and(|(_, f)| f == frames))
        {
            // Woken how often over the span: zero is a thread blocked the whole
            // time; more is a loop that keeps coming back to the same wait.
            let woke = match (
                snapshots[0].switches.get(id),
                snapshots[snapshots.len() - 1].switches.get(id),
            ) {
                (Some(a), Some(b)) => Some(b.saturating_sub(*a)),
                _ => None,
            };
            let state = match woke {
                Some(0) => "blocked".to_owned(),
                Some(n) => format!("woke {n}x"),
                None => "?".to_owned(),
            };
            groups
                .entry(title)
                .or_default()
                .push(format!("{name}({state})"));
        }
    }
    let (first, last) = (
        snapshots[0].at.as_secs_f64(),
        snapshots[snapshots.len() - 1].at.as_secs_f64(),
    );
    let mut lines = vec![format!(
        "did not move  {} title stack(s) the same from {first:.1}s to {last:.1}s; (blocked) = no \
         context switch in between, (woke Nx) = a loop back at the same wait:",
        groups.len()
    )];
    let mut ordered: Vec<_> = groups.into_iter().collect();
    ordered.sort_by_key(|(_, names)| std::cmp::Reverse(names.len()));
    for (frames, names) in ordered {
        let shown: Vec<&str> = names.iter().take(4).map(String::as_str).collect();
        let more = names.len().saturating_sub(shown.len());
        lines.push(format!(
            "  {}x {}{}",
            names.len(),
            shown.join(" "),
            if more > 0 {
                format!(" (+{more})")
            } else {
                String::new()
            }
        ));
        lines.push(format!(
            "      {}",
            frames
                .iter()
                .take(6)
                .cloned()
                .collect::<Vec<_>>()
                .join(" < ")
        ));
    }
    lines
}

/// A frame in the title's own code rather than ours or a system library's.
fn is_title(frame: &str) -> bool {
    !frame.starts_with("victory+")
        && !frame.starts_with("libc")
        && !frame.starts_with("ld-linux")
        && frame.contains(".exe+")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump(frames: &[(&str, &str, &[&str])]) -> Vec<String> {
        let mut raw = vec![format!("VIctory: stacks of {} threads", frames.len())];
        for (id, name, stack) in frames {
            raw.push(format!("    thread {id} \"{name}\""));
            for (i, f) in stack.iter().enumerate() {
                raw.push(format!("      #{i}  {f}"));
            }
        }
        raw.push("VIctory: stacks done".into());
        raw
    }

    #[test]
    fn a_thread_that_kept_its_stack_is_named_and_one_that_moved_is_not() {
        let stuck: &[&str] = &["libc.so.6+0x10", "game.exe+0x200", "game.exe+0x300"];
        let a = dump(&[
            ("1", "title-main", stuck),
            ("2", "guest-1", &["game.exe+0x400"]),
        ]);
        let b = dump(&[
            ("1", "title-main", stuck),
            ("2", "guest-1", &["game.exe+0x500"]),
        ]);
        let snaps = [
            Snapshot {
                at: Duration::from_secs(25),
                raw: a,
                switches: [("1".into(), 7)].into(),
            },
            Snapshot {
                at: Duration::from_secs(30),
                raw: b,
                switches: [("1".into(), 7)].into(),
            },
        ];
        let lines = unmoved(&snaps).join("\n");
        assert!(lines.contains("1 title stack(s)"), "{lines}");
        assert!(lines.contains("title-main(blocked)"), "{lines}");
        assert!(!lines.contains("guest-1"), "{lines}");
        assert!(lines.contains("game.exe+0x200 < game.exe+0x300"), "{lines}");
    }

    #[test]
    fn one_snapshot_says_nothing_about_movement() {
        let raw = dump(&[("1", "t", &["g.exe+0x1"])]);
        let snaps = [Snapshot {
            at: Duration::from_secs(1),
            raw,
            switches: BTreeMap::new(),
        }];
        assert!(unmoved(&snaps).is_empty());
    }
}
