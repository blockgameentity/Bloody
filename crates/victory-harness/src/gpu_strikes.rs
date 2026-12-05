//! Strikes against the GPU, counted per boot: what ends GPU work until the
//! machine reboots.
//!
//! The card that runs the title runs the user's desktop. It was lost twice on
//! 2026-12-04, both times minutes after runs had faulted it in the same boot:
//!
//! - ~02:55: repeated Xid 109/31/13 and BAR1 exhaustion, then
//!   "RC watchdog: GPU is probably locked" for every client.
//! - 07:12 Xid 31 (copy engine, `FAULT_PDE`), 07:17 Xid 109 + 31 (another
//!   run). `gpu.STOP` was written, the user removed it on request, the 10-min
//!   cool-down was waited out, and at 07:22:50 the next load started. Its
//!   timeline froze 3 s in **with no Xid at all**; at 07:24:08 a TLB
//!   invalidation timed out, Xid 175 (memory subsystem), GSP timeout, Xid 154
//!   (needs a function-level reset): desktop gone, reboot.
//!
//! A driver that has taken MMU faults is not known to be healthy again until
//! it is reloaded, and with the desktop on the card that means a reboot. So
//! the count is per boot (`/proc/sys/kernel/random/boot_id`), not per window,
//! and nothing a session can delete lifts it: the kernel log of this boot and
//! this ledger are what [`crate::gpu_guard::preflight`] reads.
//!
//! What makes a strike: a channel-fault Xid of any process (from the kernel
//! log), a run whose GPU timeline froze (no Xid needed), a run the guard
//! stopped. What is card-level at once: a card-level kernel line, a child that
//! stays in the driver after SIGKILL, an `nvidia-smi` that does not answer.

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Faulting runs a boot may have before GPU work ends until a reboot.
/// Today's loss came on the run after the second.
pub const STRIKES_PER_BOOT: usize = 2;

/// How long `nvidia-smi` gets. It answers in ~40 ms on a healthy card; one
/// that does not answer in 10 s is stuck in a GSP RPC (the 07:24 log shows
/// exactly that), and asking again only queues more RPCs behind it.
const NVSMI_DEADLINE: Duration = Duration::from_secs(10);

/// How long a killed child gets to leave the driver before it counts as stuck.
const KILL_GRACE: Duration = Duration::from_secs(5);

/// Set once `nvidia-smi` hung: nothing in this process asks it again.
static DRIVER_HUNG: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A run the gpu guard stopped on a channel fault of its own.
    Fault,
    /// A run whose GPU timeline stopped moving.
    Frozen,
    /// The card as a whole: ends GPU work at once.
    Card,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Fault => "fault",
            Kind::Frozen => "frozen",
            Kind::Card => "card",
        }
    }

    fn parse(word: &str) -> Option<Kind> {
        Some(match word {
            "fault" => Kind::Fault,
            "frozen" => Kind::Frozen,
            "card" => Kind::Card,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strike {
    pub kind: Kind,
    pub pid: Option<u32>,
    pub detail: String,
}

/// Where `scripts/gpu` keeps its lock and STOP file, shared by every worktree.
pub fn lock_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("VICTORY_GPU_LOCK_DIR") {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/tmp"), PathBuf::from);
    home.join(".cache/victory")
}

fn ledger() -> PathBuf {
    lock_dir().join("gpu.strikes")
}

pub fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|_| "unknown-boot".to_owned())
}

/// The limit: [`STRIKES_PER_BOOT`], or `VICTORY_GPU_STRIKES` (the user's call).
pub fn limit() -> usize {
    std::env::var("VICTORY_GPU_STRIKES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(STRIKES_PER_BOOT)
}

/// Appends a strike for this boot. A card-level one also writes `gpu.STOP`,
/// which older `scripts/gpu` copies (other worktrees) already obey.
pub fn record(kind: Kind, pid: Option<u32>, detail: &str) {
    let dir = lock_dir();
    let _ = std::fs::create_dir_all(&dir);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let pid_word = pid.map_or_else(|| "-".to_owned(), |p| p.to_string());
    let line = format!(
        "{} {now} {} {pid_word} {}\n",
        boot_id(),
        kind.word(),
        one_line(detail)
    );
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger())
    {
        let _ = file.write_all(line.as_bytes());
    }
    if kind == Kind::Card {
        // No `gpu.STOP` any more (user decision): a card-level line is
        // reported and the run that caused it is stopped, but GPU work for the
        // boot is not locked out. The in-run watch (`gpu_guard::Watch`) still
        // stops the run that faulted.
        println!("gpu guard      CARD-LEVEL: {detail}");
        println!("gpu guard      the run was stopped; GPU work goes on (no boot-wide lock)");
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The ledger's strikes for `boot`, from its text.
pub fn parse_ledger(text: &str, boot: &str) -> Vec<Strike> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.splitn(5, ' ');
            if words.next()? != boot {
                return None;
            }
            let _time = words.next()?;
            let kind = Kind::parse(words.next()?)?;
            let pid = words.next()?.parse().ok();
            let detail = words.next().unwrap_or("").to_owned();
            Some(Strike { kind, pid, detail })
        })
        .collect()
}

/// This boot's strikes from the ledger.
pub fn this_boot() -> Vec<Strike> {
    let text = std::fs::read_to_string(ledger()).unwrap_or_default();
    parse_ledger(&text, &boot_id())
}

/// Runs `nvidia-smi` with a deadline. `None`: no answer (no driver, an error,
/// or a hang, which is recorded as card-level and stops every later call).
pub fn nvidia_smi(args: &[&str]) -> Option<Output> {
    if DRIVER_HUNG.load(Ordering::Acquire) {
        return None;
    }
    let mut child = Command::new("nvidia-smi")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let until = Instant::now() + NVSMI_DEADLINE;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
            _ => break,
        }
    }
    if !DRIVER_HUNG.swap(true, Ordering::AcqRel) {
        let _ = child.kill();
        record(
            Kind::Card,
            Some(child.id()),
            &format!(
                "nvidia-smi {} did not answer in {} s: the driver is stuck",
                args.join(" "),
                NVSMI_DEADLINE.as_secs()
            ),
        );
    }
    // Not waited for: a process stuck in the driver may never exit.
    None
}

/// After a run was killed and not reaped: a child still alive (not a zombie)
/// after [`KILL_GRACE`] is stuck in the kernel, which for this program means
/// in the GPU driver tearing down a hung channel. Card-level when the run was
/// stopped for a GPU reason (`gpu`), a strike otherwise; the message.
pub fn unkillable(pid: u32, gpu: bool) -> Option<String> {
    let until = Instant::now() + KILL_GRACE;
    loop {
        let state = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                let after = stat.rfind(')').map(|at| stat[at + 1..].to_owned())?;
                after.split_whitespace().next().map(str::to_owned)
            });
        match state.as_deref() {
            None | Some("Z" | "X") => return None,
            Some(_) if Instant::now() < until => std::thread::sleep(Duration::from_millis(50)),
            Some(state) => {
                let wchan =
                    std::fs::read_to_string(format!("/proc/{pid}/wchan")).unwrap_or_default();
                let why = format!(
                    "the run (pid {pid}) did not die {} s after SIGKILL (state {state}, wchan {wchan}): stuck in the driver",
                    KILL_GRACE.as_secs()
                );
                record(if gpu { Kind::Card } else { Kind::Frozen }, Some(pid), &why);
                return Some(why);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ledger_keeps_this_boot_only() {
        let text = "aaa 1 frozen 42 timeline froze\n\
                    bbb 2 fault 7 Xid 31\n\
                    aaa 3 card - nvidia-smi hung\n\
                    garbage\n\
                    aaa 4 nonsense 1 x\n";
        let strikes = parse_ledger(text, "aaa");
        assert_eq!(strikes.len(), 2);
        assert_eq!(
            strikes[0],
            Strike {
                kind: Kind::Frozen,
                pid: Some(42),
                detail: "timeline froze".into()
            }
        );
        assert_eq!(strikes[1].kind, Kind::Card);
        assert_eq!(strikes[1].pid, None);
        assert!(parse_ledger(text, "ccc").is_empty());
    }

    #[test]
    fn a_dead_child_is_not_stuck() {
        assert_eq!(unkillable(u32::MAX - 1, true), None);
    }

    #[test]
    fn this_machine_has_a_boot_id() {
        assert!(!boot_id().is_empty());
    }
}
