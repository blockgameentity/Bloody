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
        #[cfg(unix)]
        {
            // SAFETY: `kill` has no memory-safety preconditions; a failure is
            // answered by the fallback below.
            let sent = unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
            if sent != 0 {
                tracing::debug!(pid, "the group kill found nothing; killing the child alone");
            }
        }
        // The Job Object is the process group here: `TerminateJobObject` ends the whole tree.
        #[cfg(windows)]
        if !crate::winhost::job::kill_tree(pid) {
            tracing::debug!(pid, "no job for this child; killing it alone");
        }
    }
    let _ = child.kill();
}

/// Makes `cmd` a child the soak owns the whole tree of: a process group of its own on Linux
/// (`kill(-pid)`), a console process group in a Job Object on Windows (started suspended; call
/// [`adopt`] right after `spawn`). Call on the thread that spawns.
pub fn prepare(cmd: &mut std::process::Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    crate::winhost::job::prepare(cmd);
}

/// Completes [`prepare`] on a spawned child. `max_rss_bytes` (0 = none) becomes the Windows Job
/// Object's hard commit limit at 150 % of it; Linux has its cgroup slice instead and does
/// nothing here. An error means the child could not be put in its job and was killed.
pub fn adopt(child: &std::process::Child, max_rss_bytes: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    return crate::winhost::job::adopt(child, max_rss_bytes);
    #[cfg(not(windows))]
    {
        let _ = (child, max_rss_bytes);
        Ok(())
    }
}

/// A helper process (`translate --warm`) must not outlive a soak that is killed: Linux says so
/// with `PR_SET_PDEATHSIG`, Windows with a kill-on-close Job Object ([`adopt`] after `spawn`).
///
/// `idle_priority` is the `nice -n 19` of a CPU-bound helper: Linux wraps the command in `nice`
/// itself, Windows gets `IDLE_PRIORITY_CLASS` from here.
pub fn die_with_soak(cmd: &mut std::process::Command, idle_priority: bool) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl on the child between fork and exec; the forking thread outlives it.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    crate::winhost::job::prepare_with(cmd, if idle_priority { 0x40 } else { 0 });
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = (cmd, idle_priority);
    #[cfg(target_os = "linux")]
    let _ = idle_priority;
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
    #[cfg(unix)]
    {
        // SAFETY: `kill` has no memory-safety preconditions.
        if unsafe { libc::kill(-(pid as i32), libc::SIGTERM) } != 0 {
            return end(child);
        }
        if wait_exit(child, grace) {
            return;
        }
    }
    // The child may wait on its stop event (`VICTORY_SOAK_STOP_EVENT`): it gets half the grace
    // to leave on its own; then Ctrl-Break (which ends a child with no handler at once, and is
    // the child's chance to write its caches when it has a console handler).
    #[cfg(windows)]
    {
        let evented = crate::winhost::job::signal_event(pid);
        if evented && wait_exit(child, grace / 2) {
            return;
        }
        if !crate::winhost::job::ctrl_break(pid) && !evented {
            return end(child);
        }
        if wait_exit(child, grace) {
            return;
        }
    }
    tracing::warn!(?grace, "the run did not exit after the stop request (SIGTERM / Ctrl-Break); killing it");
    end(child);
}

/// A concurrent waitpid can consume a ptrace stop as the child’s exit status.
/// Serialize only the process leader’s samples with the soak’s exit polls.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) static LEADER: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

pub(crate) fn poll_exit(child: &mut std::process::Child) -> std::io::Result<Option<std::process::ExitStatus>> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let _guard = LEADER.lock();
    // The lock cannot cover a tracer that gave up on a sample: its thread exits, and lets the child
    // go, only after the guard is dropped.
    #[cfg(target_os = "linux")]
    if !may_reap(child.id()) {
        return Ok(None);
    }
    child.try_wait()
}

/// Whether `try_wait` can only return an exit. `waitpid` also reports the ptrace stops of a child
/// traced by any of our threads, and `std` keeps such a stop as the exit status. `WNOWAIT` looks
/// without consuming. An error (the child is already reaped) leaves the answer to `try_wait`.
#[cfg(target_os = "linux")]
fn may_reap(pid: u32) -> bool {
    // SAFETY: waitid fills a zero-initialized siginfo_t and, with WNOWAIT, changes no state.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
        if libc::waitid(libc::P_PID, pid, &mut info, flags) != 0 {
            return true;
        }
        info.si_pid() != 0 && matches!(info.si_code, libc::CLD_EXITED | libc::CLD_KILLED | libc::CLD_DUMPED)
    }
}

/// Waits up to `limit` for the child to exit; whether it did.
fn wait_exit(child: &mut std::process::Child, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    while Instant::now() < until {
        if matches!(poll_exit(child), Ok(Some(_))) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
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
            match poll_exit(child) {
                Ok(Some(status)) => {
                    // The job's kill-on-close ends anything the child left behind.
                    #[cfg(windows)]
                    crate::winhost::job::release(child.id());
                    return Some(status);
                }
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

    #[cfg(unix)]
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

    /// The Windows run: the child is a job member, so one stop request ends `cmd` *and* the
    /// `ping` it started, within the grace.
    #[cfg(windows)]
    #[test]
    fn a_windows_child_and_its_grandchild_end_within_the_grace() {
        use std::process::{Command, Stdio};
        // SAFETY: test-only env change; nothing here reads it concurrently with a write.
        unsafe { std::env::set_var("VICTORY_SOAK_TERM_GRACE_MS", "1500") };
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", "ping -n 60 127.0.0.1 >nul"]).stdout(Stdio::null());
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        adopt(&child, 0).unwrap();
        let pid = child.id();
        std::thread::sleep(Duration::from_millis(300));
        let began = Instant::now();
        end_gracefully(&mut child);
        assert!(began.elapsed() < Duration::from_secs(6), "{:?}", began.elapsed());
        eprintln!("end_gracefully took {:?}", began.elapsed());
        // The tree kill is asynchronous in the kernel: the bounded reap is what sees the exit.
        assert!(reap(&mut child).is_some());
        crate::winhost::job::release(pid);
    }

    #[cfg(windows)]
    #[test]
    fn end_kills_the_tree_at_once_and_reap_releases_the_job() {
        use std::process::{Command, Stdio};
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", "ping -n 60 127.0.0.1 >nul"]).stdout(Stdio::null());
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        adopt(&child, 0).unwrap();
        let pid = child.id();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(crate::winhost::job::active_processes(pid), Some(2));
        end(&mut child);
        assert!(reap(&mut child).is_some());
        assert_eq!(crate::winhost::job::active_processes(pid), None, "reap released the job");
    }
}
