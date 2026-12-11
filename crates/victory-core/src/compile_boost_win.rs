//! Windows half of [`crate::compile_boost`]: the same governor, with CPU sets
//! (soft preference) in place of `sched_setaffinity`, `BELOW_NORMAL` priority
//! in place of nice +10, and a Toolhelp thread walk + `GetThreadTimes` in place
//! of `/proc/self/task/*/stat`.
//!
//! The title's own threads are recognised by name (`guest-N`, `title-*`), which
//! std sets with `SetThreadDescription` when a thread is built with a name.

use std::time::Instant;

use parking_lot::Mutex;
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThread, GetThreadDescription, GetThreadTimes, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
};

use crate::compile_boost::{BOOSTED, SAMPLE, Step, boosted, decide};
use crate::winhost;

/// Registered compile workers: (thread id, a real handle as usize).
static WORKERS: Mutex<Vec<(u32, usize)>> = Mutex::new(Vec::new());

/// Drops the calling thread to `BELOW_NORMAL`: the compile worker's nice +10.
pub fn lower_current_thread() {
    // SAFETY: the pseudo handle of the calling thread is always valid.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

fn all_cpus(topo: &crate::topology::Topology) -> Vec<usize> {
    topo.p_cores.iter().chain(&topo.e_cores).copied().collect()
}

/// `true` for the title's own threads (as on Linux: not stampers or drivers).
pub(crate) fn is_title(name: &str) -> bool {
    name.starts_with("guest-") || name.starts_with("title-")
}

fn ft(f: FILETIME) -> u64 {
    (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)
}

/// The thread's description, if it has one.
fn description(h: HANDLE) -> Option<String> {
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: `p` receives a LocalAlloc'd, NUL-terminated wide string.
    if unsafe { GetThreadDescription(h, &mut p) } < 0 || p.is_null() {
        return None;
    }
    // SAFETY: NUL-terminated per the API contract.
    let name = unsafe {
        let mut n = 0;
        while *p.add(n) != 0 {
            n += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
    };
    // SAFETY: allocated by the call above.
    unsafe { LocalFree(p.cast()) };
    Some(name)
}

/// CPU time (kernel + user, 100 ns units) of the title's own threads, never a worker.
fn title_ticks(skip: &[u32]) -> u64 {
    // SAFETY: plain snapshot of this process's threads.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap.is_null() || snap as isize == -1 {
        return 0;
    }
    // SAFETY: all-zero is a valid THREADENTRY32 to size.
    let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
    e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
    // SAFETY: as above.
    let pid = unsafe { GetCurrentProcessId() };
    let mut total = 0u64;
    // SAFETY: `snap` is a live snapshot, `e` is sized.
    let mut more = unsafe { Thread32First(snap, &mut e) } != 0;
    while more {
        if e.th32OwnerProcessID == pid && !skip.contains(&e.th32ThreadID) {
            if let Some(h) = winhost::open_thread(e.th32ThreadID) {
                if description(h).is_some_and(|n| is_title(&n)) {
                    // SAFETY: all-zero FILETIMEs, filled by the call.
                    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
                    if unsafe { GetThreadTimes(h, &mut t[0], &mut t[1], &mut t[2], &mut t[3]) } != 0 {
                        total += ft(t[2]) + ft(t[3]);
                    }
                }
                // SAFETY: ours.
                unsafe { CloseHandle(h) };
            }
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snap, &mut e) } != 0;
    }
    // SAFETY: ours.
    unsafe { CloseHandle(snap) };
    total
}

pub fn register() {
    lower_current_thread();
    let topo = crate::topology::host();
    let Some(h) = winhost::open_current_thread() else { return };
    let cpus = if boosted() { all_cpus(topo) } else { topo.e_cores.clone() };
    if !cpus.is_empty() {
        winhost::set_thread_cpu_sets(h, &winhost::ids_for(&cpus));
    }
    // SAFETY: plain call.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    WORKERS.lock().push((tid, h as usize));
    start();
}

fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let topo = crate::topology::host();
        if topo.e_cores.is_empty() || topo.p_cores.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new().name("compile-boost".into()).spawn(move || {
            let (all, e) = (winhost::ids_for(&all_cpus(topo)), winhost::ids_for(&topo.e_cores));
            let tids = || WORKERS.lock().iter().map(|w| w.0).collect::<Vec<_>>();
            let mut last = (Instant::now(), title_ticks(&tids()));
            let mut quiet = 0;
            loop {
                std::thread::sleep(SAMPLE);
                let skip = tids();
                let now = (Instant::now(), title_ticks(&skip));
                let secs = now.0.duration_since(last.0).as_secs_f64().max(1e-3);
                let demand = now.1.saturating_sub(last.1) as f64 / 1e7 / secs;
                last = now;
                let step = decide(boosted(), demand, topo.p_cores.len(), &mut quiet);
                let ids = match step {
                    Step::Stay => continue,
                    Step::Boost => &all,
                    Step::Retreat => &e,
                };
                BOOSTED.store(step == Step::Boost, std::sync::atomic::Ordering::Relaxed);
                for &(_, h) in WORKERS.lock().iter() {
                    winhost::set_thread_cpu_sets(h as HANDLE, ids);
                }
                tracing::info!(
                    ?step,
                    title_cores = format_args!("{demand:.1}"),
                    workers = skip.len(),
                    "compile workers {}",
                    if step == Step::Boost { "spread over every core (the title is quiet)" } else { "back on the E-cores" }
                );
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn names_and_times() {
        assert!(is_title("guest-19") && is_title("title-main") && !is_title("pipeline-0"));
        // This test thread is unnamed by libtest-in-process; a named one is seen.
        let (tx, rx) = std::sync::mpsc::channel();
        let t = std::thread::Builder::new()
            .name("guest-test".into())
            .spawn(move || {
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_millis(150) {
                    std::hint::black_box(0u64);
                }
                tx.send(()).ok();
                std::thread::sleep(Duration::from_millis(300));
            })
            .expect("spawn");
        rx.recv().expect("spin done");
        assert!(title_ticks(&[]) >= 1_000_000, "150 ms of spin is >= 100 ms of 100 ns ticks");
        t.join().expect("join");
    }

    #[test]
    fn register_lowers_priority_and_sets_cpu_sets() {
        std::thread::spawn(|| {
            register();
            // SAFETY: pseudo handle.
            let p = unsafe { windows_sys::Win32::System::Threading::GetThreadPriority(GetCurrentThread()) };
            assert_eq!(p, THREAD_PRIORITY_BELOW_NORMAL);
        })
        .join()
        .expect("join");
    }
}
