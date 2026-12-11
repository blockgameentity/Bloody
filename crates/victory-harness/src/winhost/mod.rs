//! The Windows halves of the soak's monitoring: what `/proc`, `ptrace`, signals and
//! `journalctl` give a Linux run, answered through Win32 so the same report fields fill.
//!
//! Every function here has a Linux twin of the same name in its Linux module
//! (`procfs`, `sample`, `thread_cpu`, `run`, `interrupt`, `profiler`); callers are identical on
//! both hosts and a figure's *meaning* is what differs, which `report.txt` says (see
//! [`MEMORY_NOTE`]). The whole module is `cfg(windows)`.
//!
//! - [`proc`]: memory (working set, proportional working set, commit), CPU, I/O, `VirtualQueryEx`,
//!   `ReadProcessMemory`, the process tree, host RAM.
//! - [`threads`]: Toolhelp thread snapshot, `GetThreadTimes`, `GetThreadDescription` names.
//! - [`job`]: Job Objects (kill the whole tree, a hard memory ceiling), the graceful-stop
//!   event and Ctrl-Break, and the console handler that makes Ctrl-C a request, not a death.
//! - [`stacks`]: the suspend / `GetThreadContext` / stack-scan sampler, the counterpart of
//!   `PTRACE_SEIZE`+`INTERRUPT`.

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

pub mod job;
pub mod proc;
pub mod stacks;
pub mod threads;

/// What the Windows memory figures are, printed once in `report.txt` so nobody reads them as
/// Linux numbers.
pub const MEMORY_NOTE: &str = "memory        Windows figures: rss = working set (K32GetProcessMemoryInfo), pss = private working set + shared pages divided by their ShareCount (QueryWorkingSet; not Linux PSS: ShareCount saturates at 7 and views of one section inside one process count as shared), commit = PrivateUsage";

/// An owned Win32 handle, closed on drop.
pub struct Handle(HANDLE);

// SAFETY: a kernel handle is a process-wide index, usable from any thread.
unsafe impl Send for Handle {}
// SAFETY: as above; every call made through it is thread-safe in the kernel.
unsafe impl Sync for Handle {}

impl Handle {
    /// Wraps `raw`, or `None` for null / `INVALID_HANDLE_VALUE` (the two ways Win32 says "no").
    pub fn new(raw: HANDLE) -> Option<Handle> {
        (!raw.is_null() && raw != INVALID_HANDLE_VALUE).then_some(Handle(raw))
    }

    pub fn raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle is owned by this value and closed exactly once.
        unsafe { CloseHandle(self.0) };
    }
}

/// UTF-16 with a terminating NUL, for the `W` APIs.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A NUL-terminated UTF-16 buffer as a `String`.
pub fn from_wide(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}
