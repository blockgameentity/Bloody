//! Where probe and watchpoint lines go: stderr, and with
//! `VICTORY_LOG_FILE` set, whole into `<VICTORY_LOG_FILE>.probes` after the
//! wall-clock time and the thread (what the Linux half writes too), because
//! stderr reaches a soak's report only as its last few dozen lines.

use std::io::Write as _;
use std::sync::OnceLock;

use parking_lot::Mutex;
use windows_sys::Win32::System::SystemInformation::GetLocalTime;
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();

/// Opens the hits file once, for probes and watchpoints alike.
pub(crate) fn ensure_file() {
    FILE.get_or_init(|| {
        let mut path = std::env::var_os("VICTORY_LOG_FILE")?;
        path.push(".probes");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;
        eprintln!(
            "VIctory: probe hits are written to {}",
            std::path::Path::new(&path).display()
        );
        Some(Mutex::new(file))
    });
}

/// Writes a finished `VIctory: ...` line (no newline) to stderr and the hits
/// file.
pub(crate) fn emit(line: &str) {
    eprintln!("{line}");
    let Some(Some(file)) = FILE.get() else { return };
    // SAFETY: plain queries.
    let (now, tid) = unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        (t, GetCurrentThreadId())
    };
    let body = line.strip_prefix("VIctory: ").unwrap_or(line);
    // A hit on a thread that holds this lock would wait on itself: give up
    // on the file for that line rather than hang the title.
    if let Some(mut f) = file.try_lock() {
        let _ = writeln!(
            f,
            "{:02}:{:02}:{:02}.{:06} tid={tid} {body}",
            now.wHour,
            now.wMinute,
            now.wSecond,
            u32::from(now.wMilliseconds) * 1000
        );
    }
}

/// A status line (armed, refused) beside the hits it explains.
pub(crate) fn note(args: std::fmt::Arguments<'_>) {
    emit(&format!("VIctory: {args}"));
}

/// Fault-safe read of a word of this process's memory: `None` where it would
/// fault, instead of a second exception inside the handler.
pub(crate) fn read64(address: u64) -> Option<u64> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut value = 0u64;
    let mut done = 0usize;
    // SAFETY: reads into our own local; the kernel checks the source.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as usize as *const _,
            (&raw mut value).cast(),
            8,
            &mut done,
        )
    };
    (ok != 0 && done == 8).then_some(value)
}
