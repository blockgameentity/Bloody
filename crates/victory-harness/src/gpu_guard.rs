//! Keeps soak runs from taking the desktop's GPU down with them.
//!
//! The card that runs the title also runs the user's session. On 2026-12-04
//! a session of soaks ran BAR1 out (3.6M "can't alloc VA space" kernel lines),
//! froze channels again and again (Xid 109/31/13), kept going, and ended with
//! the whole card locked ("RC watchdog: GPU is probably locked",
//! FAULT_UNBOUND_INST_BLOCK for wayfire, Xwayland, every client): the desktop
//! was lost and the machine had to be rebooted. Two rules, from the kernel log:
//!
//! - **Before a run** ([`preflight`]): refuse to start while the driver shows
//!   card-level trouble this boot in the last 30 min, or 3+ channel faults
//!   in the last 10 min (a cool-down, not a verdict on the run).
//! - **During a run** ([`Watch`]): stop the child at the first card-level line,
//!   or at the first channel fault of its own process group, instead of letting
//!   it keep feeding a GPU that is already failing.
//!
//! `VICTORY_GPU_GUARD=off` disables both. Agents use it only when the user
//! said so for that run.

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use parking_lot::Mutex;

/// Card-level trouble: any one of these and nothing else should touch the GPU.
const CARD_LINES: &[&str] = &[
    "GPU is probably locked",
    "can't alloc VA space",
    "FAULT_UNBOUND_INST_BLOCK",
    "fallen off the bus",
    "Idling display engine timed out",
];
/// Xids that are about the card, not one channel: 8 (a channel the display
/// or desktop depends on timed out), 62 (micro-controller halt), 79 (off the
/// bus), 119/120 (GSP timeouts), 154 (the driver asks for a reset).
const CARD_XIDS: &[u32] = &[8, 62, 79, 119, 120, 154];
/// Channel faults our runs cause: graphics exception, MMU fault, GPU stopped
/// processing, context-switch timeout.
const FAULT_XIDS: &[u32] = &[13, 31, 43, 109];

const CARD_WINDOW: Duration = Duration::from_secs(30 * 60);
const FAULT_WINDOW: Duration = Duration::from_secs(10 * 60);
const FAULT_LIMIT: usize = 3;

#[derive(Debug, PartialEq, Eq)]
pub enum Trouble {
    /// The card as a whole is failing.
    Card,
    /// One channel faulted (Xid), in process `pid` when the line names one.
    Fault { xid: u32, pid: Option<u32> },
}

/// What a kernel log line says about the GPU, if anything.
pub fn classify(line: &str) -> Option<Trouble> {
    if CARD_LINES.iter().any(|p| line.contains(p)) {
        return Some(Trouble::Card);
    }
    let (xid, pid) = xid(line)?;
    if CARD_XIDS.contains(&xid) {
        Some(Trouble::Card)
    } else if FAULT_XIDS.contains(&xid) {
        Some(Trouble::Fault { xid, pid })
    } else {
        None
    }
}

/// `NVRM: Xid (PCI:0000:01:00): 109, pid=27287, name=...` -> (109, Some(27287)).
fn xid(line: &str) -> Option<(u32, Option<u32>)> {
    let rest = &line[line.find("NVRM: Xid (")?..];
    let rest = &rest[rest.find("): ")? + 3..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let xid = digits.parse().ok()?;
    let pid = rest.find("pid=").and_then(|at| {
        let n: String = rest[at + 4..].chars().take_while(char::is_ascii_digit).collect();
        n.parse().ok()
    });
    Some((xid, pid))
}

fn disabled() -> bool {
    std::env::var("VICTORY_GPU_GUARD").as_deref() == Ok("off")
}

/// `journalctl -k` of this boot since `within` ago, `short-unix` (each line
/// starts with its time in seconds). `None` when the log cannot be read.
fn kernel_log(within: Duration) -> Option<String> {
    let since = format!("-{}s", within.as_secs());
    let output = Command::new("journalctl")
        .args(["-k", "-b", "0", "--since", &since, "-o", "short-unix", "-q", "--no-pager"])
        .output()
        .ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

fn line_time(line: &str) -> Option<f64> {
    line.split_whitespace().next()?.parse().ok()
}

/// Why a run must not start now, from a `short-unix` kernel log, or `None`.
pub fn refusal(log: &str, now: f64) -> Option<String> {
    let mut faults = Vec::new();
    for line in log.lines() {
        let Some(at) = line_time(line) else { continue };
        match classify(line) {
            Some(Trouble::Card) if now - at <= CARD_WINDOW.as_secs_f64() => {
                return Some(format!(
                    "the GPU driver reported card-level trouble {:.0} min ago:\n  {}\n\
                     Nothing may use the GPU until the user has checked the desktop; a reboot \
                     clears this check (it reads this boot only).",
                    (now - at) / 60.0,
                    line.trim()
                ));
            }
            Some(Trouble::Fault { .. }) if now - at <= FAULT_WINDOW.as_secs_f64() => {
                faults.push((at, line.trim()));
            }
            _ => {}
        }
    }
    if faults.len() >= FAULT_LIMIT {
        let (oldest, _) = faults[faults.len() - FAULT_LIMIT];
        let wait = (oldest + FAULT_WINDOW.as_secs_f64() - now).max(0.0);
        let (_, last) = faults[faults.len() - 1];
        return Some(format!(
            "{} GPU channel faults (Xid {FAULT_XIDS:?}) in the last {} min; the last:\n  {last}\n\
             Cool down: try again in {:.0} min, and change what faulted before rerunning it.",
            faults.len(),
            FAULT_WINDOW.as_secs() / 60,
            (wait / 60.0).ceil()
        ));
    }
    None
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Fails when the GPU should not be given a run now. Prints its verdict.
pub fn preflight() -> Result<()> {
    if disabled() {
        println!("gpu guard      OFF (VICTORY_GPU_GUARD=off)");
        return Ok(());
    }
    let Some(log) = kernel_log(CARD_WINDOW) else {
        println!("gpu guard      kernel log not readable: not checked");
        return Ok(());
    };
    if let Some(why) = refusal(&log, now_secs()) {
        bail!("gpu guard: refusing to start a GPU run: {why}");
    }
    println!("gpu guard      ok (no card trouble in 30 min, < {FAULT_LIMIT} faults in 10 min)");
    Ok(())
}

/// Follows the kernel log for the length of one run.
pub struct Watch {
    follower: Option<Child>,
    found: Arc<Mutex<Option<String>>>,
}

impl Watch {
    /// Starts following new kernel lines; `child` is the run's pid (and its
    /// process group, which the soak makes it lead).
    pub fn start(child: u32) -> Watch {
        let found = Arc::new(Mutex::new(None));
        if disabled() {
            return Watch { follower: None, found };
        }
        let spawned = Command::new("journalctl")
            .args(["-k", "-f", "-n", "0", "-q", "--no-pager"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let Ok(mut follower) = spawned else {
            tracing::warn!("gpu guard: could not follow the kernel log during the run");
            return Watch { follower: None, found };
        };
        if let Some(out) = follower.stdout.take() {
            let found = Arc::clone(&found);
            std::thread::Builder::new()
                .name("gpu-guard".into())
                .spawn(move || {
                    for line in BufReader::new(out).lines().map_while(std::result::Result::ok) {
                        let ours = match classify(&line) {
                            Some(Trouble::Card) => true,
                            Some(Trouble::Fault { pid: Some(pid), .. }) => in_group(pid, child),
                            _ => false,
                        };
                        if ours {
                            found.lock().get_or_insert(line);
                        }
                    }
                })
                .ok();
        }
        Watch { follower: Some(follower), found }
    }

    /// The first kernel line that should end this run, once there is one.
    pub fn trouble(&self) -> Option<String> {
        self.found.lock().clone()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        if let Some(mut follower) = self.follower.take() {
            let _ = follower.kill();
            let _ = follower.wait();
        }
    }
}

/// Whether `pid` is `leader` or in its process group (`/proc/<pid>/stat`
/// field 5). A process that is already gone is not counted.
fn in_group(pid: u32, leader: u32) -> bool {
    if pid == leader {
        return true;
    }
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { return false };
    let after_name = stat.rfind(')').map_or("", |at| &stat[at + 1..]);
    after_name.split_whitespace().nth(2).and_then(|g| g.parse::<u32>().ok()) == Some(leader)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCKED: &str = "1796349399.0 desktop kernel: NVRM: kwdtWatchdog_IMPL: RC watchdog: GPU is probably locked!  Notify Timeout Seconds: 7";
    const BAR1: &str = "1796349000.0 desktop kernel: NVRM: dmaAllocMapping_GM107: can't alloc VA space for mapping.";

    fn fault(at: f64, xid: u32) -> String {
        format!("{at} desktop kernel: NVRM: Xid (PCI:0000:01:00): {xid}, pid=27287, name=vulkan-init, channel 0x00000014")
    }

    #[test]
    fn parses_xid_and_pid() {
        assert_eq!(xid(&fault(1.0, 109)), Some((109, Some(27287))));
        assert_eq!(
            classify("NVRM: Xid (PCI:0000:01:00): 8, pid=51200, name=wayfire, channel 0x00000002"),
            Some(Trouble::Card)
        );
        assert_eq!(
            classify(&fault(1.0, 31)),
            Some(Trouble::Fault { xid: 31, pid: Some(27287) })
        );
        assert_eq!(classify("NVRM: Xid (PCI:0000:01:00): 999, pid=1"), None);
        assert_eq!(classify("usb 1-4: new device"), None);
    }

    #[test]
    fn card_trouble_refuses_for_30_minutes() {
        assert!(refusal(LOCKED, 1796349399.0 + 60.0).is_some());
        assert!(refusal(BAR1, 1796349000.0 + 29.0 * 60.0).is_some());
        assert!(refusal(BAR1, 1796349000.0 + 31.0 * 60.0).is_none());
    }

    #[test]
    fn three_faults_in_ten_minutes_is_a_cool_down() {
        let two = [fault(1000.0, 109), fault(1100.0, 31)].join("\n");
        assert!(refusal(&two, 1200.0).is_none());
        let three = [two.clone(), fault(1150.0, 13)].join("\n");
        let why = refusal(&three, 1200.0).expect("three faults refuse");
        assert!(why.contains("try again in 7 min"), "{why}");
        // The oldest falls out of the window: two left.
        assert!(refusal(&three, 1000.0 + 601.0).is_none());
    }

    #[test]
    fn own_process_is_in_its_group() {
        let me = std::process::id();
        assert!(in_group(me, me));
        assert!(!in_group(u32::MAX - 1, me));
    }
}
