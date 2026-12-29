//! The run's process tree as a Job Object: the Windows counterpart of the process group
//! (`kill(-pid)`), `PR_SET_PDEATHSIG`, the cgroup's memory cap and `SIGTERM`.
//!
//! - **Tree kill**: `TerminateJobObject` ends the child and everything it started, however it
//!   was started (a launcher's daemon, a shell's background job).
//! - **Die with the soak**: `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; the soak holds the only handle,
//!   so a soak that is killed takes its child down (the Linux `PDEATHSIG` and the flock story).
//! - **Hard memory ceiling**: `JOB_OBJECT_LIMIT_JOB_MEMORY` bounds the job's *commit*, not its
//!   working set. The soak's own `--max-rss` check (on the proportional working set) stays the
//!   graceful gate; this is the backstop when polling is too slow, so it is set above it.
//! - **Graceful stop**: the child is created in its own console process group, so
//!   `GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid)` reaches it alone (the `SIGTERM` analogue:
//!   the default action ends it, a console handler can write its caches first). A child may
//!   instead wait on the named manual-reset event in `VICTORY_SOAK_STOP_EVENT`, set first.
//! - The child starts `CREATE_SUSPENDED` and is resumed after it is in the job, so no grandchild
//!   can be born outside it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::process::{Child, Command};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, GenerateConsoleCtrlEvent};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation, SetInformationJobObject, TerminateJobObject,
};
use windows_sys::Win32::System::Threading::{CREATE_NEW_PROCESS_GROUP, CREATE_SUSPENDED, CreateEventW, SetEvent};

use super::{Handle, threads, wide};

/// The environment variable that names the stop event a child may wait on.
pub const STOP_EVENT_VAR: &str = "VICTORY_SOAK_STOP_EVENT";

/// The headroom of the hard job limit over `--max-rss`, in percent (commit is >= working set).
const HARD_LIMIT_PERCENT: u64 = 150;

struct Job {
    job: Handle,
    stop: Option<Handle>,
}

static JOBS: OnceLock<Mutex<HashMap<u32, Job>>> = OnceLock::new();
static NEXT: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// The stop-event name `prepare` chose for the spawn that follows on this thread.
    static PENDING: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn jobs() -> &'static Mutex<HashMap<u32, Job>> {
    JOBS.get_or_init(Mutex::default)
}

/// Makes `cmd` a child the soak can own: its own console process group (so Ctrl-Break reaches it
/// alone), started suspended (so [`adopt`] puts it in its job before it runs), told the stop
/// event's name. Call right before `cmd.spawn()` on the same thread, then [`adopt`].
pub fn prepare(cmd: &mut Command) {
    prepare_with(cmd, 0);
}

/// [`prepare`] with more process creation flags (`IDLE_PRIORITY_CLASS` for the Windows `nice 19`).
pub fn prepare_with(cmd: &mut Command, extra_flags: u32) {
    let name = format!("Local\\victory-soak-stop-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
    cmd.env(STOP_EVENT_VAR, &name);
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED | extra_flags);
    PENDING.with(|p| *p.borrow_mut() = Some(name));
}

/// Puts the just-spawned `child` into a new Job Object (kill-on-close, and a hard memory limit of
/// 150 % of `max_rss_bytes` when that is non-zero), creates its stop event and resumes it.
/// On failure the child is killed: a child that cannot be owned must not run unwatched.
pub fn adopt(child: &Child, max_rss_bytes: u64) -> std::io::Result<()> {
    let result = adopt_inner(child, max_rss_bytes);
    if result.is_err() {
        // SAFETY: the child's own handle, still owned by `Child`.
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(child.as_raw_handle(), 1) };
    }
    result
}

fn adopt_inner(child: &Child, max_rss_bytes: u64) -> std::io::Result<()> {
    let pid = child.id();
    let last = std::io::Error::last_os_error;
    // SAFETY: plain syscall; checked by `Handle::new`.
    let job = Handle::new(unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) }).ok_or_else(last)?;
    // SAFETY: zeroed plain-data struct.
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if max_rss_bytes > 0 {
        info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
        info.JobMemoryLimit = (max_rss_bytes / 100 * HARD_LIMIT_PERCENT) as usize;
    }
    // SAFETY: valid job handle; `info` is the struct the class names, size passed.
    let set = unsafe {
        SetInformationJobObject(
            job.raw(),
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if set == 0 {
        return Err(last());
    }
    // SAFETY: valid job and the child's process handle.
    if unsafe { AssignProcessToJobObject(job.raw(), child.as_raw_handle()) } == 0 {
        return Err(last());
    }
    let stop = PENDING.with(|p| p.borrow_mut().take()).and_then(|name| {
        let w = wide(&name);
        // SAFETY: manual-reset, unsignalled, named; the name is NUL-terminated.
        Handle::new(unsafe { CreateEventW(std::ptr::null(), 1, 0, w.as_ptr()) })
    });
    jobs().lock().insert(pid, Job { job, stop });
    if !threads::resume_all(pid) {
        return Err(std::io::Error::other("the suspended child had no thread to resume"));
    }
    Ok(())
}

/// Ends `pid` and everything in its job. `false` when `pid` has no job (the caller kills it directly).
pub fn kill_tree(pid: u32) -> bool {
    let jobs = jobs().lock();
    // SAFETY: valid job handle.
    jobs.get(&pid).is_some_and(|j| unsafe { TerminateJobObject(j.job.raw(), 1) } != 0)
}

/// Sets the child's stop event. `false` when there is none.
pub fn signal_event(pid: u32) -> bool {
    let jobs = jobs().lock();
    // SAFETY: valid event handle.
    jobs.get(&pid).and_then(|j| j.stop.as_ref()).is_some_and(|e| unsafe { SetEvent(e.raw()) } != 0)
}

/// Ctrl-Break to the child's process group (it was made a group of its own by [`prepare`]).
/// `false` when the soak has no console to send it from or the group is gone.
pub fn ctrl_break(pid: u32) -> bool {
    // SAFETY: plain syscall; `pid` is a non-zero group id (0 would signal our own group).
    pid != 0 && unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) } != 0
}

/// Processes still alive in `pid`'s job.
#[cfg(test)]
pub fn active_processes(pid: u32) -> Option<u32> {
    use windows_sys::Win32::System::JobObjects::{JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JobObjectBasicAccountingInformation, QueryInformationJobObject};
    let jobs = jobs().lock();
    let j = jobs.get(&pid)?;
    // SAFETY: zeroed plain-data struct.
    let mut acct: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid handle, the struct the class names.
    let ok = unsafe {
        QueryInformationJobObject(
            j.job.raw(),
            JobObjectBasicAccountingInformation,
            (&raw mut acct).cast(),
            size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(acct.ActiveProcesses)
}

/// The job's memory limit in bytes, 0 when none.
#[cfg(test)]
pub fn memory_limit(pid: u32) -> Option<u64> {
    use windows_sys::Win32::System::JobObjects::QueryInformationJobObject;
    let jobs = jobs().lock();
    let j = jobs.get(&pid)?;
    // SAFETY: zeroed plain-data struct.
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid handle, the struct the class names.
    let ok = unsafe {
        QueryInformationJobObject(
            j.job.raw(),
            JobObjectExtendedLimitInformation,
            (&raw mut info).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(if info.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 {
        info.JobMemoryLimit as u64
    } else {
        0
    })
}

/// Drops `pid`'s job: with kill-on-close this also ends anything the child left behind.
pub fn release(pid: u32) {
    jobs().lock().remove(&pid);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    fn pinger(secs: u32) -> Command {
        let mut c = Command::new("cmd");
        c.args(["/c", &format!("ping -n {secs} 127.0.0.1 >nul")]).stdout(Stdio::null()).stderr(Stdio::null());
        c
    }

    fn wait_until(mut done: impl FnMut() -> bool) -> bool {
        let until = Instant::now() + Duration::from_secs(10);
        while Instant::now() < until {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[test]
    fn a_child_runs_only_after_adoption_and_its_whole_tree_dies_with_the_job() {
        let mut cmd = pinger(60);
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        adopt(&child, 4 << 30).unwrap();
        let pid = child.id();
        // cmd starts ping: two processes in the job.
        assert!(wait_until(|| active_processes(pid) == Some(2)), "{:?}", active_processes(pid));
        let limit = memory_limit(pid).unwrap();
        assert!(limit.abs_diff((4u64 << 30) / 100 * 150) < 4096, "page-rounded: {limit}");
        assert!(child.try_wait().unwrap().is_none());
        assert!(kill_tree(pid));
        assert!(wait_until(|| active_processes(pid) == Some(0)), "the grandchild survived the job kill");
        assert!(child.wait().is_ok());
        release(pid);
        assert_eq!(active_processes(pid), None);
    }

    #[test]
    fn the_stop_event_the_child_is_told_about_is_a_real_named_event() {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{EVENT_ALL_ACCESS, OpenEventW, WaitForSingleObject};
        let mut cmd = pinger(60);
        prepare(&mut cmd);
        let name = cmd.get_envs().find(|(k, _)| *k == STOP_EVENT_VAR).and_then(|(_, v)| v.map(|v| v.to_string_lossy().into_owned())).unwrap();
        let mut child = cmd.spawn().unwrap();
        adopt(&child, 0).unwrap();
        let w = wide(&name);
        // SAFETY: name is NUL-terminated.
        let ev = Handle::new(unsafe { OpenEventW(EVENT_ALL_ACCESS, 0, w.as_ptr()) }).expect("the event exists");
        // SAFETY: valid event handle.
        assert_ne!(unsafe { WaitForSingleObject(ev.raw(), 0) }, WAIT_OBJECT_0, "unset until asked");
        assert!(signal_event(child.id()));
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(ev.raw(), 0) }, WAIT_OBJECT_0);
        assert_eq!(memory_limit(child.id()), Some(0));
        assert!(kill_tree(child.id()));
        let _ = child.wait();
        release(child.id());
    }

    #[test]
    fn dropping_the_job_kills_what_the_child_left_behind() {
        let mut cmd = pinger(60);
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        adopt(&child, 0).unwrap();
        let pid = child.id();
        std::thread::sleep(Duration::from_millis(200));
        release(pid);
        assert!(wait_until(|| child.try_wait().ok().flatten().is_some()), "kill-on-close did not end the child");
    }
}
