//! One short stop on a dedicated tracer thread. A detach before an interrupt
//! lands fails with ESRCH and can strand the tracee at its eventual stop.
//! Every caller must end its tracer thread on Err. Linux then automatically
//! detaches even if the child is still in an uninterruptible driver wait.
//! We never request EXITKILL or send a process-wide SIGSTOP.

use crate::ptrace_frames::{Exec, scan};
use std::time::{Duration, Instant};

pub(crate) struct Snapshot {
    pub rip: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rets: Vec<u64>,
}

pub(crate) fn sample(
    tid: i32,
    mem: Option<&std::fs::File>,
    execs: &[Exec],
    timeout: Duration,
) -> Result<Option<Snapshot>, ()> {
    let null = std::ptr::null_mut::<libc::c_void>;
    // SAFETY: the soak samples its own child. Neither request uses a data buffer.
    unsafe {
        if libc::ptrace(libc::PTRACE_SEIZE, tid, null(), null()) != 0 {
            return Ok(None);
        }
        if libc::ptrace(libc::PTRACE_INTERRUPT, tid, null(), null()) != 0 {
            return Err(());
        }
    }
    let signal = wait_stop(tid, timeout)?;
    // SAFETY: this thread has observed the stop. GETREGS writes the native
    // register set, and DETACH forwards a racing signal-delivery stop.
    unsafe {
        let mut regs: libc::user_regs_struct = std::mem::zeroed();
        let data = (&raw mut regs).cast::<libc::c_void>();
        let snapshot =
            (libc::ptrace(libc::PTRACE_GETREGS, tid, null(), data) == 0).then(|| Snapshot {
                rip: regs.rip,
                rsp: regs.rsp,
                rbp: regs.rbp,
                rets: mem.map(|m| scan(m, execs, regs.rsp)).unwrap_or_default(),
            });
        if libc::ptrace(
            libc::PTRACE_DETACH,
            tid,
            null(),
            signal as usize as *mut libc::c_void,
        ) != 0
        {
            return Err(());
        }
        Ok(snapshot)
    }
}

/// Request only stopped events so that the soak's Child retains the exit status.
fn wait_stop(tid: i32, timeout: Duration) -> Result<i32, ()> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        // SAFETY: waitid fills a zero-initialized siginfo_t for the seized tid.
        unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            let flags = libc::__WALL | libc::WSTOPPED | libc::WNOHANG;
            if libc::waitid(libc::P_PID, tid as _, &mut info, flags) != 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(());
            }
            if info.si_pid() == tid {
                let status = info.si_status();
                // PTRACE_EVENT_STOP has an event code above the signal byte.
                // A plain delivery stop (including SIGTRAP) belongs to the title.
                return Ok(if status >> 8 == 0 { status } else { 0 });
            }
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    Err(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_samples_release_the_child() {
        let mut child = std::process::Command::new("sleep")
            .arg("3")
            .spawn()
            .unwrap();
        let tid = child.id() as i32;
        let ok = std::thread::spawn(move || {
            (0..5).all(|_| {
                matches!(
                    sample(tid, None, &[], Duration::from_millis(100)),
                    Ok(Some(_))
                )
            })
        })
        .join()
        .unwrap();
        let _ = child.kill();
        let _ = child.wait();
        assert!(ok);
    }

    #[test]
    fn tracer_exit_releases_an_uncollected_interrupt() {
        let mut child = std::process::Command::new("sleep")
            .arg("0.3")
            .spawn()
            .unwrap();
        let tid = child.id() as i32;
        let late = std::thread::spawn(move || sample(tid, None, &[], Duration::ZERO).is_err())
            .join()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Some(status) = crate::run::poll_exit(&mut child).unwrap() {
                assert!(late && status.success());
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
        panic!("child remained stopped after tracer exit");
    }

    #[test]
    fn an_exit_poll_leaves_a_pending_stop_to_the_tracer() {
        let mut child = std::process::Command::new("sleep").arg("0.3").spawn().unwrap();
        let tid = child.id() as i32;
        let (stopped_tx, stopped_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let tracer = std::thread::spawn(move || {
            let null = std::ptr::null_mut::<libc::c_void>;
            // SAFETY: seizes and interrupts our own child. Neither request uses a data buffer.
            let ok = unsafe {
                libc::ptrace(libc::PTRACE_SEIZE, tid, null(), null()) == 0
                    && libc::ptrace(libc::PTRACE_INTERRUPT, tid, null(), null()) == 0
            };
            stopped_tx.send(ok).unwrap();
            // Stays the tracer, with the stop uncollected, until the poll has run.
            let _ = release_rx.recv();
        });
        assert!(stopped_rx.recv().unwrap(), "could not trace the child");
        let deadline = Instant::now() + Duration::from_secs(3);
        while !std::fs::read_to_string(format!("/proc/{tid}/stat")).unwrap().contains(") t ") {
            assert!(Instant::now() < deadline, "the interrupt never landed");
            std::thread::sleep(Duration::from_millis(1));
        }
        let early = crate::run::poll_exit(&mut child).unwrap();
        drop(release_tx);
        tracer.join().unwrap();
        // Not `wait`: the thread is joined before the kernel has detached it, so the stop can still be there.
        let status = loop {
            if let Some(status) = crate::run::poll_exit(&mut child).unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "the child never exited");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(early.is_none(), "a ptrace stop was taken for the exit: {early:?}");
        assert!(status.success(), "{status:?}");
    }
}
