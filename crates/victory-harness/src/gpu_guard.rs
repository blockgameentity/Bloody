//! Keeps soak runs from taking the desktop's GPU down with them.
//!
//! The card that runs the title also runs the user's session, and it was lost
//! twice on 2026-12-04, both times after runs had faulted it earlier in the
//! same boot (history in [`crate::gpu_strikes`]).
//!
//! **The limit is back, and it was the removal that cost the desktop**
//! (2026-12-05, 04:00). A session that could not be refused ran **46 faulting
//! runs** (`Xid 109 CTX SWITCH TIMEOUT` then `Xid 31` MMU fault) between 03:27
//! and 04:00 in one boot, and each one fed a driver that had already faulted:
//! at 04:00:10 the card locked for every client (`RC watchdog: GPU is probably
//! locked`, `Xid 8` for the desktop's own compositor) and the machine had to be
//! rebooted. So [`preflight`] refuses again once this boot has used up
//! [`crate::gpu_strikes::limit`] faulting runs, and after any card-level line:
//! one mistake costs nothing, a run of them ends GPU work until a reboot.
//! `VICTORY_GPU_STRIKES=<n>` is the user's hand on that number, and
//! `VICTORY_GPU_GUARD=off` is the escape hatch for one deliberate run.
//!
//! **During a run** ([`Watch`]) is the protection that stays: stop the child at
//! the first card-level line, or at the first channel fault of its own process
//! group, instead of letting it keep feeding a GPU that is already failing.
//!
//! `VICTORY_GPU_GUARD=off` disables the watch. Agents use it only when the user
//! said so for that run, in that message.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use anyhow::{Result, bail};
use parking_lot::Mutex;

use crate::gpu_strikes::{self, Kind, Strike};

/// Card-level trouble: any one of these and nothing else should touch the GPU.
const CARD_LINES: &[&str] = &[
    "GPU is probably locked",
    "can't alloc VA space",
    "FAULT_UNBOUND_INST_BLOCK",
    "fallen off the bus",
    "Idling display engine timed out",
    "TLB invalidation failed",
    "GSP Timeout",
    "GPU marked for reset",
];
/// Xids that are about the card, not one channel: 8 (a channel the display
/// or desktop depends on timed out), 62 (micro-controller halt), 79 (off the
/// bus), 119/120 (GSP timeouts), 154 (the driver asks for a reset), 175
/// (memory subsystem timeout: the 07:24 loss started with it).
const CARD_XIDS: &[u32] = &[8, 62, 79, 119, 120, 154, 175];
/// Channel faults our runs cause: graphics exception, MMU fault, GPU stopped
/// processing, context-switch timeout.
const FAULT_XIDS: &[u32] = &[13, 31, 43, 109];

#[derive(Debug, PartialEq, Eq)]
pub enum Trouble {
    /// The card as a whole is failing.
    Card,
    /// One channel faulted (Xid), in process `pid` when the line names one.
    Fault { xid: u32, pid: Option<u32> },
}

/// What a kernel log line says about the GPU, if anything.
pub fn classify(line: &str) -> Option<Trouble> {
    if line.contains("NVRM") && CARD_LINES.iter().any(|p| line.contains(p)) {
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
        let n: String = rest[at + 4..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        n.parse().ok()
    });
    Some((xid, pid))
}

fn disabled() -> bool {
    std::env::var("VICTORY_GPU_GUARD").as_deref() == Ok("off")
}

/// This boot's GPU lines (`journalctl -k -b 0`, grepped by journald), read up
/// to and including the first card-level one: a boot that ran BAR1 out holds
/// millions of lines, and scanning them all took 56 s. `None`: not readable.
fn kernel_log() -> Option<String> {
    let card = CARD_LINES
        .iter()
        .map(|p| regex_quote(p))
        .collect::<Vec<_>>()
        .join("|");
    let pattern = format!("NVRM: (Xid |.*({card}))");
    let mut child = Command::new("journalctl")
        .args([
            "-k",
            "-b",
            "0",
            "-o",
            "short-unix",
            "-q",
            "--no-pager",
            "-g",
            &pattern,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let out = child.stdout.take()?;
    let mut log = String::new();
    let mut card_seen = false;
    for line in BufReader::new(out)
        .lines()
        .map_while(std::result::Result::ok)
    {
        card_seen = classify(&line) == Some(Trouble::Card);
        log.push_str(&line);
        log.push('\n');
        if card_seen {
            break;
        }
    }
    if card_seen {
        let _ = child.kill();
    }
    // journalctl exits 1 when nothing matched; only a spawn failure is "unreadable".
    let _ = child.wait();
    Some(log)
}

fn regex_quote(text: &str) -> String {
    text.chars()
        .flat_map(|c| {
            if "\\.+*?()|[]{}^$".contains(c) {
                vec!['\\', c]
            } else {
                vec![c]
            }
        })
        .collect()
}

/// This boot's strike count, or why no run may start. `log` is the kernel
/// log of this boot, `strikes` the ledger's entries for it.
pub fn assess(log: &str, strikes: &[Strike], limit: usize) -> std::result::Result<usize, String> {
    let reboot = "Only a reboot lifts this (the count is per boot). Do not wait it out and do not \
                  ask the user to delete a file: tell the user what faulted and stop GPU work.";
    let mut runs: BTreeSet<String> = BTreeSet::new();
    let mut last = String::new();
    for line in log.lines() {
        match classify(line) {
            Some(Trouble::Card) => {
                return Err(format!(
                    "card-level trouble earlier this boot:\n  {}\n{reboot}",
                    line.trim()
                ));
            }
            Some(Trouble::Fault { pid, .. }) => {
                runs.insert(pid.map_or_else(|| line.to_owned(), |p| format!("pid {p}")));
                last = line.trim().to_owned();
            }
            None => {}
        }
    }
    for strike in strikes {
        if strike.kind == Kind::Card {
            return Err(format!(
                "card-level trouble earlier this boot: {}\n{reboot}",
                strike.detail
            ));
        }
        runs.insert(
            strike
                .pid
                .map_or_else(|| strike.detail.clone(), |p| format!("pid {p}")),
        );
        last.clone_from(&strike.detail);
    }
    if runs.len() >= limit {
        return Err(format!(
            "{} runs faulted or froze the GPU this boot (limit {limit}); the last:\n  {last}\n{reboot}",
            runs.len()
        ));
    }
    Ok(runs.len())
}

/// Reports what this boot's GPU history holds, and refuses when this boot has
/// already used up its run of faults.
///
/// Refusing is what a session cannot do for itself: every run of the
/// 2026-12-05 03:27-04:00 cascade saw its own `Xid` and started another one.
/// The check is per boot, so a single fault (or two, or
/// `VICTORY_GPU_STRIKES`) costs nothing and a reboot lifts it.
pub fn preflight() -> Result<()> {
    if disabled() {
        println!("gpu guard      OFF (VICTORY_GPU_GUARD=off)");
        return Ok(());
    }
    let limit = gpu_strikes::limit();
    let strikes = gpu_strikes::this_boot();
    let log = kernel_log().unwrap_or_else(|| {
        println!("gpu guard      kernel log not readable: only the strike ledger is checked");
        String::new()
    });
    match assess(&log, &strikes, limit) {
        Err(why) => {
            println!("gpu guard      REFUSED: {why}");
            bail!("gpu guard: {why}");
        }
        Ok(0) => println!(
            "gpu guard      ok (no faults this boot; limit {limit} faulting runs per boot)"
        ),
        Ok(n) => println!(
            "gpu guard      ok, but {n} of {limit} strikes this boot: {} more faulting run ends GPU work until a reboot",
            limit - n
        ),
    }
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
            return Watch {
                follower: None,
                found,
            };
        }
        let spawned = Command::new("journalctl")
            .args(["-k", "-f", "-n", "0", "-q", "--no-pager"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let Ok(mut follower) = spawned else {
            tracing::warn!("gpu guard: could not follow the kernel log during the run");
            return Watch {
                follower: None,
                found,
            };
        };
        if let Some(out) = follower.stdout.take() {
            let found = Arc::clone(&found);
            std::thread::Builder::new()
                .name("gpu-guard".into())
                .spawn(move || {
                    for line in BufReader::new(out)
                        .lines()
                        .map_while(std::result::Result::ok)
                    {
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
        Watch {
            follower: Some(follower),
            found,
        }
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
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let after_name = stat.rfind(')').map_or("", |at| &stat[at + 1..]);
    after_name
        .split_whitespace()
        .nth(2)
        .and_then(|g| g.parse::<u32>().ok())
        == Some(leader)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCKED: &str = "1796349399.0 desktop kernel: NVRM: kwdtWatchdog_IMPL: RC watchdog: GPU is probably locked!  Notify Timeout Seconds: 7";
    const BAR1: &str = "1796349000.0 desktop kernel: NVRM: dmaAllocMapping_GM107: can't alloc VA space for mapping.";
    const TLB: &str = "1796365448.3 desktop kernel: NVRM: GPU0 kgmmuInvalidateTlb_GM107: TLB invalidation failed waiting for completion (status=0x00000065)";

    fn fault(pid: u32, xid: u32) -> String {
        format!(
            "1.0 desktop kernel: NVRM: Xid (PCI:0000:01:00): {xid}, pid={pid}, name=vulkan-init, channel 0x00000014"
        )
    }

    #[test]
    fn parses_xid_and_pid() {
        assert_eq!(xid(&fault(27287, 109)), Some((109, Some(27287))));
        assert_eq!(
            classify("NVRM: Xid (PCI:0000:01:00): 8, pid=51200, name=wayfire, channel 0x00000002"),
            Some(Trouble::Card)
        );
        assert_eq!(
            classify("NVRM: Xid (PCI:0000:01:00): 175, GPU memory subsystem timeout"),
            Some(Trouble::Card)
        );
        assert_eq!(
            classify(&fault(27287, 31)),
            Some(Trouble::Fault {
                xid: 31,
                pid: Some(27287)
            })
        );
        assert_eq!(classify(TLB), Some(Trouble::Card));
        assert_eq!(classify("NVRM: Xid (PCI:0000:01:00): 999, pid=1"), None);
        assert_eq!(classify("usb 1-4: new device"), None);
    }

    #[test]
    fn card_trouble_is_reported_for_the_whole_boot() {
        for line in [LOCKED, BAR1, TLB] {
            let why = assess(line, &[], 2).expect_err("card-level is reported");
            assert!(why.contains("reboot"), "{why}");
        }
        let stuck = Strike {
            kind: Kind::Card,
            pid: Some(9),
            detail: "did not die".into(),
        };
        assert!(assess("", &[stuck], 2).is_err());
    }

    /// A boot with no faults is allowed: the limit only ends a run of them.
    ///
    /// This asks `assess`, not `preflight`, on purpose: `preflight` reads the
    /// real kernel log and ledger, so a test that called it would pass or fail
    /// on the history of the machine it ran on -- and it failed here, in the
    /// boot that has two strikes, which is exactly what it is meant to do.
    #[test]
    fn a_clean_boot_is_allowed() {
        assert_eq!(assess("", &[], 2), Ok(0));
    }

    /// One faulting run is inside the limit, the second ends GPU work.
    #[test]
    fn the_second_faulting_run_is_refused() {
        let one = fault(1, 109);
        assert_eq!(assess(&one, &[], 2), Ok(1));
        let two = [one, fault(2, 109)].join("\n");
        assert!(assess(&two, &[], 2).is_err());
        assert_eq!(
            assess(&two, &[], 3),
            Ok(2),
            "VICTORY_GPU_STRIKES is the user's hand"
        );
    }

    /// 07:12 Xid 31 (pid 787756), 07:17 Xid 109 + 31 (pid 798824): the
    /// 07:22 run that took the card down would have been refused.
    #[test]
    fn the_second_faulting_run_ends_the_boot() {
        let one = fault(787756, 31);
        assert_eq!(assess(&one, &[], 2), Ok(1));
        let two = [one, fault(798824, 109), fault(798824, 31)].join("\n");
        let why = assess(&two, &[], 2).expect_err("two runs refuse");
        assert!(why.starts_with("2 runs"), "{why}");
        assert_eq!(assess(&two, &[], 3), Ok(2));
    }

    /// A timeline that froze with no Xid (07:22:53) is a strike too, and a
    /// run in both the ledger and the kernel log counts once.
    #[test]
    fn frozen_runs_count_and_pids_are_not_counted_twice() {
        let frozen = |pid| Strike {
            kind: Kind::Frozen,
            pid: Some(pid),
            detail: "froze".into(),
        };
        assert_eq!(assess(&fault(5, 109), &[frozen(5)], 2), Ok(1));
        assert!(assess(&fault(5, 109), &[frozen(6)], 2).is_err());
        assert!(assess("", &[frozen(1), frozen(2)], 2).is_err());
    }

    #[test]
    fn the_journal_pattern_is_quoted() {
        assert_eq!(regex_quote("can't (x)."), "can't \\(x\\)\\.");
    }

    #[test]
    fn own_process_is_in_its_group() {
        let me = std::process::id();
        assert!(in_group(me, me));
        assert!(!in_group(u32::MAX - 1, me));
    }
}
