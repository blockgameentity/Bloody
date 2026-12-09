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
/// Asks a run that is healthy to stop: `SIGTERM` to the group, so the title's
/// process writes its pipeline caches (`vk_cache_term`), then [`end`] if it is
/// still there after `grace` (`VICTORY_SOAK_TERM_GRACE_MS`, default 8000; 0 =
/// plain [`end`]). Not for a stalled or frozen run: that one is killed at once.
pub fn end_gracefully(child: &mut std::process::Child) {
    let grace = term_grace();
    let pid = child.id();
    if grace.is_zero() || pid == 0 {
        return end(child);
    }
    // SAFETY: `kill` has no memory-safety preconditions.
    if unsafe { libc::kill(-(pid as i32), libc::SIGTERM) } != 0 {
        return end(child);
    }
    let until = Instant::now() + grace;
    while Instant::now() < until {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    tracing::warn!(?grace, "the run did not exit after SIGTERM; killing it");
    end(child);
}

/// The grace [`end_gracefully`] gives a run to write its caches.
pub fn term_grace() -> Duration {
    parse_grace(std::env::var("VICTORY_SOAK_TERM_GRACE_MS").ok().as_deref())
}

fn parse_grace(v: Option<&str>) -> Duration {
    Duration::from_millis(v.and_then(|s| s.trim().parse().ok()).unwrap_or(8000))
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

#[cfg(test)]
mod grace_tests {
    use super::*;

    #[test]
    fn the_term_grace_defaults_to_eight_seconds_and_zero_turns_it_off() {
        assert_eq!(parse_grace(None), Duration::from_secs(8));
        assert_eq!(parse_grace(Some("junk")), Duration::from_secs(8));
        assert_eq!(parse_grace(Some("250")), Duration::from_millis(250));
        assert!(parse_grace(Some("0")).is_zero());
    }

    #[test]
    fn a_child_that_handles_sigterm_is_waited_for_and_one_that_does_not_is_killed() {
        use std::process::{Command, Stdio};
        use std::os::unix::process::CommandExt;
        // Default action: SIGTERM ends it at once.
        let mut quick = Command::new("sleep").arg("30").process_group(0).stdout(Stdio::null()).spawn().unwrap();
        let began = Instant::now();
        end_gracefully(&mut quick);
        assert!(began.elapsed() < Duration::from_secs(3));
        assert!(quick.try_wait().unwrap().is_some());
        // Ignores SIGTERM: killed after the grace (shortened through the parser's input).
        let mut stubborn = Command::new("sh")
            .args(["-c", "trap '' TERM; sleep 30 & wait"])
            .process_group(0)
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(Duration::from_millis(200));
        // SAFETY: test-only env change before any other thread reads it here.
        unsafe { std::env::set_var("VICTORY_SOAK_TERM_GRACE_MS", "300") };
        let began = Instant::now();
        end_gracefully(&mut stubborn);
        assert!(began.elapsed() >= Duration::from_millis(300));
        assert!(stubborn.wait().is_ok());
    }
}
