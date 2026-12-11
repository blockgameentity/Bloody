//! The Windows counterpart of `journalctl -k | rg "NVRM: Xid"`: the System event log's NVIDIA
//! display-driver records, read with `wevtutil qe System` (no extra privilege needed to read
//! the System log; the command has a 10 s deadline like every `nvidia-smi` call).
//!
//! What maps to what. The Windows driver does not write `NVRM: Xid` lines; it writes events:
//!
//! | log record | meaning | the Linux line it stands for |
//! |---|---|---|
//! | `nvlddmkm` 13, 14 | a graphics-engine exception ("Graphics SM Warp Exception on (GPC ..)", "Graphics Exception: ..") | Xid 13 (and the MMU-fault family around it) |
//! | `nvlddmkm` 153 | the driver reset the GPU after a timeout | Xid 109/154-class "the context stopped answering" |
//! | `Display` 4101 | "Display driver nvlddmkm stopped responding and has successfully recovered": a TDR | the same hang, ended by Windows instead of the RC watchdog |
//! | any other `nvlddmkm` record | printed as it is | any other `NVRM:` line |
//!
//! This is a *mapping by meaning*, not a decode: an event's text is printed in full, the Linux
//! `Xid` number is never invented for it, and `report.txt` labels the line as the Windows event
//! log. Event ids not in the table are still reported (anything from `nvlddmkm` in the run's
//! window is a card-level sign).

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long `wevtutil` may take.
const DEADLINE: Duration = Duration::from_secs(10);

/// One record of the System log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub source: String,
    pub id: u32,
    pub date: String,
    pub text: String,
}

/// What the id means, as the table above says; empty when unknown.
pub fn meaning(source: &str, id: u32) -> &'static str {
    match (source, id) {
        ("nvlddmkm", 13 | 14) => "graphics engine exception, the Xid 13 class",
        ("nvlddmkm", 153) => "driver reset the GPU after a timeout, the Xid 109/154 class",
        ("Display", 4101) => "TDR: the display driver stopped responding and was recovered",
        _ => "",
    }
}

/// The records of `wevtutil qe System /f:text` output, in the order given.
pub fn parse(output: &str) -> Vec<Event> {
    let mut events = Vec::new();
    let mut cur: Option<Event> = None;
    let mut in_text = false;
    for line in output.lines() {
        if line.starts_with("Event[") {
            events.extend(cur.take());
            cur = Some(Event { source: String::new(), id: 0, date: String::new(), text: String::new() });
            in_text = false;
            continue;
        }
        let Some(e) = cur.as_mut() else { continue };
        let t = line.trim();
        if in_text {
            if !t.is_empty() && e.text.len() < 400 {
                if !e.text.is_empty() {
                    e.text.push(' ');
                }
                e.text.push_str(t);
            }
        } else if let Some(v) = t.strip_prefix("Source:") {
            e.source = v.trim().to_owned();
        } else if let Some(v) = t.strip_prefix("Event ID:") {
            e.id = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = t.strip_prefix("Date:") {
            e.date = v.trim().to_owned();
        } else if let Some(v) = t.strip_prefix("Description:") {
            in_text = true;
            if !v.trim().is_empty() {
                e.text.push_str(v.trim());
            }
        }
    }
    events.extend(cur);
    events
}

/// The report line for the newest relevant record (the log is read newest first), or `None`.
pub fn line_of(events: &[Event]) -> Option<String> {
    let e = events.iter().find(|e| e.source == "nvlddmkm" || (e.source == "Display" && e.id == 4101))?;
    let what = meaning(&e.source, e.id);
    Some(format!(
        "{} Windows event log {} event {}{}: {}",
        e.date,
        e.source,
        e.id,
        if what.is_empty() { String::new() } else { format!(" ({what})") },
        e.text
    ))
}

/// The XPath of the query: nvlddmkm records, and the Display TDR record, of the last `within`.
pub fn query_for(within: Duration) -> String {
    let ms = within.as_millis().max(1000);
    format!(
        "*[System[(Provider[@Name='nvlddmkm'] or (Provider[@Name='Display'] and EventID=4101)) and TimeCreated[timediff(@SystemTime) <= {ms}]]]"
    )
}

/// Runs `wevtutil` with a bounded wait; its stdout, or `None` when it is missing, fails or hangs.
fn wevtutil(args: &[String]) -> Option<String> {
    let mut child = Command::new("wevtutil").args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let until = Instant::now() + DEADLINE;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let out = child.wait_with_output().ok()?;
                return status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned());
            }
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
            _ => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    None
}

/// The newest NVIDIA driver record of the last `within`, as a report line (`kernel Xid` on Windows).
pub fn query(within: Duration) -> Option<String> {
    let args = ["qe".to_owned(), "System".to_owned(), format!("/q:{}", query_for(within)), "/f:text".to_owned(), "/rd:true".to_owned(), "/c:20".to_owned()];
    line_of(&parse(&wevtutil(&args)?))
}

/// Whether the System log can be read at all (a `None` from [`query`] is "no record" only if so).
#[cfg_attr(not(test), allow(dead_code))]
pub fn readable() -> bool {
    wevtutil(&["gl".to_owned(), "System".to_owned()]).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
Event[0]:
  Log Name: System
  Source: nvlddmkm
  Date: 2026-12-10T21:55:12.123
  Event ID: 13
  Task: N/A
  Level: Error
  Computer: DESKTOP
  Description:
Graphics SM Warp Exception on (GPC 0, TPC 1, SM 0): Out Of Range Address

Event[1]:
  Log Name: System
  Source: Display
  Date: 2026-12-10T21:55:13.000
  Event ID: 4101
  Description:
Display driver nvlddmkm stopped responding and has successfully recovered.

Event[2]:
  Log Name: System
  Source: nvlddmkm
  Date: 2026-12-10T21:00:00.000
  Event ID: 153
  Description: GPU reset.
";

    #[test]
    fn records_are_read_with_source_id_date_and_text() {
        let e = parse(SAMPLE);
        assert_eq!(e.len(), 3);
        assert_eq!((e[0].source.as_str(), e[0].id), ("nvlddmkm", 13));
        assert!(e[0].text.starts_with("Graphics SM Warp Exception"), "{:?}", e[0]);
        assert_eq!(e[1].id, 4101);
        assert_eq!(e[2].text, "GPU reset.");
    }

    #[test]
    fn the_newest_relevant_record_is_the_line_and_names_what_it_means() {
        let line = line_of(&parse(SAMPLE)).unwrap();
        assert!(line.starts_with("2026-12-10T21:55:12.123 Windows event log nvlddmkm event 13 (graphics engine exception"), "{line}");
        let tdr = line_of(&parse(SAMPLE)[1..]).unwrap();
        assert!(tdr.contains("TDR"), "{tdr}");
        // An unrelated provider is not a GPU fault.
        assert_eq!(line_of(&parse("Event[0]:\n  Source: Kernel-Power\n  Event ID: 41\n")), None);
        assert_eq!(line_of(&[]), None);
    }

    #[test]
    fn the_query_names_the_provider_and_the_window_in_milliseconds() {
        let q = query_for(Duration::from_secs(90));
        assert!(q.contains("@Name='nvlddmkm'") && q.contains("EventID=4101") && q.contains("<= 90000"), "{q}");
    }

    /// The real command, on a real machine: it answers inside its deadline. A box with no NVIDIA
    /// record in the last minute says `None`; either answer is right, a hang or a panic is not.
    #[cfg(windows)]
    #[test]
    fn the_system_log_is_readable_and_a_quiet_minute_is_none_or_a_line() {
        assert!(readable(), "wevtutil gl System failed: the System log cannot be read");
        let began = Instant::now();
        let got = query(Duration::from_secs(60));
        assert!(began.elapsed() < DEADLINE + Duration::from_secs(2));
        if let Some(line) = got {
            assert!(line.contains("Windows event log"), "{line}");
        }
    }
}
