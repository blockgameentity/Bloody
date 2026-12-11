//! Threads of a process: Toolhelp enumeration, `GetThreadTimes`, `GetThreadDescription` names.

use windows_sys::Win32::Foundation::{FILETIME, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetThreadDescription, GetThreadTimes, OpenThread, ResumeThread, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use super::{Handle, from_wide, proc::filetime_100ns};

/// Thread ids of `pid`, ascending.
pub fn tids(pid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    // SAFETY: plain syscall; the handle is closed by `Handle`.
    let Some(snap) = Handle::new(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) }) else {
        return out;
    };
    // SAFETY: zeroed plain-data struct with `dwSize` set, as the API requires.
    let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
    e.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: valid snapshot and entry.
    let mut more = unsafe { Thread32First(snap.raw(), &raw mut e) } != 0;
    while more {
        if e.th32OwnerProcessID == pid {
            out.push(e.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snap.raw(), &raw mut e) } != 0;
    }
    out.sort_unstable();
    out
}

/// `GetThreadDescription` (what `std::thread::Builder::name` sets), or `None` when unnamed.
pub fn name_of(thread: &Handle) -> Option<String> {
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: valid handle; on success `p` is a LocalAlloc'd NUL-terminated string.
    let hr = unsafe { GetThreadDescription(thread.raw(), &raw mut p) };
    if hr < 0 || p.is_null() {
        return None;
    }
    let mut len = 0;
    // SAFETY: the string is NUL-terminated per the API; the scan stops at the NUL.
    while unsafe { *p.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` characters were just read from the allocation.
    let name = from_wide(unsafe { std::slice::from_raw_parts(p, len) });
    // SAFETY: the buffer is ours to free with `LocalFree`.
    unsafe { LocalFree(p.cast()) };
    (!name.is_empty()).then_some(name)
}

/// `kernel + user` time of one thread in 100 ns units.
pub fn cpu_100ns(thread: &Handle) -> Option<u64> {
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: valid handle, four writable FILETIMEs.
    let ok = unsafe { GetThreadTimes(thread.raw(), &raw mut c, &raw mut e, &raw mut k, &raw mut u) };
    (ok != 0).then(|| filetime_100ns(k) + filetime_100ns(u))
}

/// One thread at one moment.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub tid: u32,
    /// Its description, else `thread-<tid>`.
    pub name: String,
    pub cpu_100ns: u64,
}

/// Every readable thread of `pid` with its name and CPU time.
pub fn snapshot(pid: u32) -> Vec<Info> {
    tids(pid)
        .into_iter()
        .filter_map(|tid| {
            // SAFETY: plain syscall; checked by `Handle::new`.
            let h = Handle::new(unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) })?;
            Some(Info { tid, name: name_of(&h).unwrap_or_else(|| format!("thread-{tid}")), cpu_100ns: cpu_100ns(&h)? })
        })
        .collect()
}

/// Resumes every thread of `pid` (the initial thread of a `CREATE_SUSPENDED` child). `true` when
/// at least one thread was resumed.
pub fn resume_all(pid: u32) -> bool {
    let mut any = false;
    for tid in tids(pid) {
        // SAFETY: plain syscall; checked by `Handle::new`.
        if let Some(h) = Handle::new(unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, tid) }) {
            // SAFETY: valid handle with the resume right.
            any |= unsafe { ResumeThread(h.raw()) } != u32::MAX;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_thread_of_this_process_is_listed_with_its_name_and_cpu() {
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let (up_tx, up_rx) = std::sync::mpsc::channel::<()>();
        let t = std::thread::Builder::new()
            .name("winhost-probe".into())
            .spawn(move || {
                let _ = up_tx.send(());
                let _ = stop_rx.recv();
            })
            .unwrap();
        up_rx.recv().unwrap();
        let snap = snapshot(std::process::id());
        let _ = stop_tx.send(());
        t.join().unwrap();
        assert!(snap.len() >= 2, "{snap:?}");
        assert!(snap.iter().any(|i| i.name == "winhost-probe"), "{snap:?}");
    }
}
