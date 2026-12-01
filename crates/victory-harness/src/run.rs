//! How a run ends: the exit codes, the group kill, and the watchdog.
//!
//! Split out of `main` because it is the contract a caller reads -- the exit
//! code -- and nothing about it is about *running* a trial. The rule it exists
//! to keep: this program always terminates. A crash, a stall, a refused
//! argument and a stuck pipe all become the same non-zero code rather than a
//! job that never finishes.
#![allow(dead_code)]

use std::time::{Duration, Instant};


pub const EXIT_OK: i32 = 0;
/// Anything the caller has to act on: a crash, a stall, a run we stopped, a
/// disagreement between repeats, a refusal, bad arguments -- and the watchdog.
///
/// One code for every failure on purpose. A soak driver asks "did this run
/// succeed", and a caller that has to branch on *which* failure has the
/// report for that; the exit code only has to be reliable and non-zero.
pub const EXIT_ERROR: i32 = -1;

/// Ends the child and everything it started.
///
/// The child is a process-group leader (see the spawn), so the negative pid
/// signals the whole group: a shell's background job, a launcher's daemon, the
/// title under either. `kill()` alone reaches only the direct child, and a
/// survivor keeps the output pipe open, which blocks the reader thread forever
/// -- a hang, the one outcome this harness must not have.
///
/// The direct kill stays as a fallback: if the group is already gone, or the
/// platform refused the group signal, this still ends the child itself.
pub fn end(child: &mut std::process::Child) {
    let pid = child.id();
    if pid != 0 {
        // SAFETY: `kill` has no memory-safety preconditions; a failure is
        // answered by the fallback below.
        let sent = unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
        if sent != 0 {
            tracing::debug!(pid, "the group kill found nothing; killing the child alone");
        }
    }
    let _ = child.kill();
}
/// Reaps the child without ever blocking on it.
///
/// `Child::wait` is a `waitpid` with no deadline: it returns when the child is
/// reaped, and it does not return while one is not. A child that is killed but
/// whose group holds a process the kill missed -- a `nix develop` wrapper, a
/// launcher -- leaves this loop unable to say the run is over, and the harness
/// sits in `do_wait` until the watchdog. That is the hang the caller sees as a
/// job that never finishes.
///
/// So the wait is bounded twice: a short grace while the child winds down, then
/// [`end`] and another grace. `None` means "it was killed and is still not
/// reaped", which is answered honestly in the report rather than waited out.
pub fn reap(child: &mut std::process::Child) -> Option<std::process::ExitStatus> {
    const GRACE: Duration = Duration::from_millis(300);
    for round in 0..2 {
        let until = Instant::now() + GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) if Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(None) | Err(_) => break,
            }
        }
        if round == 0 {
            end(child);
        }
    }
    None
}
///
/// A wall-clock backstop: the process exits, whatever it is doing.
///
/// Every wait in this program is supposed to be bounded -- a child is killed
/// at `--for`, a reader stops at end of pipe -- but "supposed to" is not a
/// guarantee a script can rely on. A pipe reader blocked on a grandchild that
/// inherited the write end, or a `join` on a thread that is itself waiting,
/// hangs the harness with no output and no exit code, and a soak driver sees
/// a job that never finishes.
///
/// So one thread watches the clock. When the deadline passes it reports the
/// stall and exits with [`EXIT_ERROR`]; it is detached and never joined, which
/// is the point -- nothing else can be relied on to have finished.
pub struct Watchdog {
    /// When to give up, or `None` for no limit.
    pub deadline: Option<Instant>,
}

impl Watchdog {
    /// Arms a watchdog for `after` from now.
    ///
    /// The child gets `--for` and then the stall grace, so the deadline is
    /// both of those plus a margin for the harness's own work. A caller that
    /// passes a smaller budget loses the report, which is worse than waiting:
    /// the margin is deliberately generous.
    pub fn arm(after: Duration) -> Watchdog {
        let deadline = Instant::now().checked_add(after);
        if let Some(at) = deadline {
            std::thread::Builder::new()
                .name("victory-watchdog".into())
                .spawn(move || {
                    let now = Instant::now();
                    if let Some(left) = at.checked_duration_since(now) {
                        std::thread::sleep(left);
                    }
                    // Nothing below this line is guaranteed to have finished,
                    // so it writes its own message rather than a report.
                    eprintln!(
                        "VIctory: the harness passed its wall-clock limit ({after:?}); \
                         the run is reported as stalled"
                    );
                    std::process::exit(EXIT_ERROR);
                })
                .ok();
        }
        Watchdog { deadline }
    }
}
