//! Where a thread is, without a debugger: suspend it, read its registers, scan its stack for
//! return addresses, resume it. The Windows counterpart of `PTRACE_SEIZE` + `PTRACE_INTERRUPT` +
//! `PTRACE_GETREGS` + `PTRACE_DETACH`, used by `--profile-threads` and by the stall report.
//!
//! The scan is the same one the Linux side does (`ptrace_frames::scan`): every stack word that
//! points into a loaded module right after a call instruction, so a stale return address can
//! appear. Frames are named `module+0xoffset`; a Windows build has no DWARF to name them
//! further (`ptrace_frames::Namer` falls back to the offset).
//!
//! Cost is measured by the caller (`profiler`: it times each sample as "stopped"); a suspended
//! thread is stopped from `SuspendThread` to `ResumeThread`, about the same ~100 us as ptrace.
//! One hazard ptrace does not have: a thread suspended while it holds a lock the *soak* needs
//! would stall the soak, but the soak only reads memory (`ReadProcessMemory`) while a thread
//! is stopped and allocates nothing in the child.

use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE, TH32CS_SNAPMODULE32,
};
use windows_sys::Win32::System::Threading::{
    OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

use super::proc::ProcMem;
use super::{Handle, from_wide, threads};
use crate::ptrace_frames::{Exec, Namer, frame_lines, scan};

/// `CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER`: rip, rsp, rbp and the general registers.
const CONTEXT_WANTED: u32 = 0x0010_0000 | 0x1 | 0x2;

/// The loaded modules of `pid` as executable ranges (a module's whole image: the call-site
/// check in `scan` is what filters data words out).
pub fn modules(pid: u32) -> Vec<Exec> {
    let mut out = Vec::new();
    // SAFETY: plain syscall; the handle is closed by `Handle`.
    let Some(snap) = Handle::new(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid) }) else {
        return out;
    };
    // SAFETY: zeroed plain-data struct with `dwSize` set, as the API requires.
    let mut e: MODULEENTRY32W = unsafe { std::mem::zeroed() };
    e.dwSize = size_of::<MODULEENTRY32W>() as u32;
    // SAFETY: valid snapshot and entry.
    let mut more = unsafe { Module32FirstW(snap.raw(), &raw mut e) } != 0;
    while more {
        let base = e.modBaseAddr as usize as u64;
        out.push(Exec { start: base, end: base + u64::from(e.modBaseSize), base, path: from_wide(&e.szExePath) });
        // SAFETY: as above.
        more = unsafe { Module32NextW(snap.raw(), &raw mut e) } != 0;
    }
    out
}

/// One stopped moment of a thread.
#[derive(Clone, Debug, PartialEq)]
pub struct Regs {
    pub rip: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rets: Vec<u64>,
}

/// Suspends `tid`, reads `rip`/`rsp`/`rbp` and the return-address candidates on its stack, and
/// resumes it. `None` when the thread cannot be opened, suspended or read (it exited, or it is
/// not ours). The thread is resumed on every path that suspended it.
#[cfg(target_arch = "x86_64")]
pub fn sample_thread(mem: &ProcMem, execs: &[Exec], tid: u32) -> Option<Regs> {
    let access = THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION;
    // SAFETY: plain syscall; checked by `Handle::new`.
    let thread = Handle::new(unsafe { OpenThread(access, 0, tid) })?;
    // SAFETY: valid handle with the suspend right. `u32::MAX` = failed.
    if unsafe { SuspendThread(thread.raw()) } == u32::MAX {
        return None;
    }
    // SAFETY: zeroed plain-data (16-aligned by the type) struct with the flags set.
    let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
    ctx.ContextFlags = CONTEXT_WANTED;
    // SAFETY: valid, suspended thread; `ctx` is the struct the call fills.
    let got = unsafe { GetThreadContext(thread.raw(), &raw mut ctx) } != 0;
    let regs = got.then(|| Regs { rip: ctx.Rip, rsp: ctx.Rsp, rbp: ctx.Rbp, rets: scan(mem, execs, ctx.Rsp) });
    // SAFETY: we suspended it above; resumed exactly once.
    unsafe { ResumeThread(thread.raw()) };
    regs
}

#[cfg(not(target_arch = "x86_64"))]
pub fn sample_thread(_: &ProcMem, _: &[Exec], _: u32) -> Option<Regs> {
    None
}

/// `module+0xoffset`-style location of `address` in `execs`, or `?`.
fn module_of(execs: &[Exec], address: u64) -> String {
    execs
        .iter()
        .find(|e| (e.start..e.end).contains(&address))
        .map_or_else(|| "?".to_owned(), |e| e.path.rsplit('\\').next().unwrap_or(&e.path).to_owned())
}

/// The stall report's per-thread stacks of `pid`: a header per thread then its frames, in the
/// same shape as the Linux `ptrace thread` lines. Each thread is suspended only long enough to
/// read it; naming (which can be slow) happens after every thread is running again.
pub fn stall_stacks(pid: u32) -> Vec<String> {
    let Some(mem) = ProcMem::open(pid) else {
        return vec![format!("suspend scan: process {pid} could not be opened for reading")];
    };
    let execs = modules(pid);
    let mut stopped: Vec<(String, u64, Vec<u64>)> = Vec::new();
    for info in threads::snapshot(pid) {
        let Some(r) = sample_thread(&mem, &execs, info.tid) else { continue };
        let header = format!(
            "suspend thread {} \"{}\" rip={:#x} ({}) rsp={:#x} rbp={:#x}",
            info.tid,
            info.name,
            r.rip,
            module_of(&execs, r.rip),
            r.rsp,
            r.rbp
        );
        stopped.push((header, r.rip, r.rets));
    }
    let mut namer = Namer::default();
    let mut out = vec![
        "(Windows: no in-process SIGUSR2 dumper; host-side suspend and stack scan only, frames are module+offset)".to_owned(),
    ];
    for (header, rip, rets) in stopped {
        out.push(header);
        out.extend(frame_lines(&execs, &mut namer, rip, &rets));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    #[test]
    fn a_waiting_childs_threads_are_sampled_named_and_left_running() {
        let mut child = Command::new("cmd").args(["/c", "ping -n 4 127.0.0.1 >nul"]).stdout(Stdio::null()).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(400));
        // `cmd` waits for `ping`, so its own threads are parked: they have stacks to scan.
        let lines = stall_stacks(child.id());
        let alive = child.try_wait().unwrap().is_none();
        let _ = child.kill();
        let _ = child.wait();
        let text = lines.join("\n");
        eprintln!("{text}");
        assert!(alive, "sampling must not stop or kill the child");
        assert!(text.contains("suspend thread"), "{text}");
        assert!(text.to_lowercase().contains("ntdll.dll+0x"), "a parked thread is in ntdll: {text}");
    }

    #[test]
    fn modules_name_the_exe_and_ntdll_and_our_own_stack_scans() {
        let me = std::process::id();
        let execs = modules(me);
        assert!(execs.iter().any(|e| e.path.to_lowercase().ends_with("ntdll.dll")), "{execs:?}");
        let mem = ProcMem::open(me).unwrap();
        // A stack read of our own process must go through: scan a fresh frame of this thread.
        let here = 0u64;
        let rets = scan(&mem, &execs, (&raw const here) as usize as u64);
        assert!(!rets.is_empty(), "this thread's own stack holds return addresses");
    }

    #[test]
    fn a_thread_that_does_not_exist_is_none_not_a_hang() {
        let mem = ProcMem::open(std::process::id()).unwrap();
        assert_eq!(sample_thread(&mem, &[], 0xFFFF_FFF0), None);
    }
}
