//! The two host services the Vulkan path asks of the OS and that differ in
//! spelling only: thread priority for background workers, and reading this
//! process's own memory without faulting.

/// The calling thread at the lowest scheduling class there is, so it only runs
/// when the title's threads leave a core idle (compile workers, the background
/// precompile): `SCHED_IDLE` on Linux; on Windows `THREAD_MODE_BACKGROUND_BEGIN`,
/// which also lowers the thread's I/O and memory priority. Failure (a container,
/// a policy) is ignored: the thread simply keeps its normal priority.
pub(crate) fn idle_priority() {
    #[cfg(target_os = "linux")]
    {
        let param = libc::sched_param { sched_priority: 0 };
        // SAFETY: `pid = 0` configures the calling thread only.
        unsafe {
            let _ = libc::sched_setscheduler(0, libc::SCHED_IDLE, &param);
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
        // SAFETY: the pseudo handle of the calling thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        }
    }
}

/// The calling thread's own CPU time in microseconds (user + system; 0 where the host has no per-thread
/// CPU clock): what a thread spent, as against the wall time it was alive.
pub(crate) fn thread_cpu_us() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid out-pointer; `CLOCK_THREAD_CPUTIME_ID` exists on every Linux.
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0 {
            return ts.tv_sec as u64 * 1_000_000 + ts.tv_nsec as u64 / 1_000;
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: the pseudo handle of the calling thread and four valid out-pointers.
        if unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) } != 0 {
            let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)) / 10;
            return ticks(kernel) + ticks(user);
        }
    }
    0
}

/// The calling thread niced to the lowest priority of the normal class (the
/// frame-capture thread: the title comes first, but it must still make
/// progress): `nice 19` on Linux, `THREAD_PRIORITY_LOWEST` on Windows.
pub(crate) fn lowest_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: `who` 0 is the calling thread on Linux; this only lowers its priority.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
        // SAFETY: the pseudo handle of the calling thread.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
    }
}

/// Fills `buf` from this process's memory at `at`; false if any of it is
/// unreadable. Neither host faults: Linux asks `process_vm_readv`, Windows
/// `ReadProcessMemory` on its own handle, and both report a missing page.
pub(crate) fn read_own_memory(at: u64, buf: &mut [u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::ProcessVm);
        let local = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() };
        let remote = libc::iovec { iov_base: at as *mut libc::c_void, iov_len: buf.len() };
        // SAFETY: both iovecs describe `buf.len()` bytes; the kernel validates the remote one.
        let got = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        got >= 0 && got as usize == buf.len()
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut got = 0usize;
        // SAFETY: `buf` is a live buffer of the length passed; the source is only read by the kernel.
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, buf.as_mut_ptr().cast(), buf.len(), &mut got) };
        ok != 0 && got == buf.len()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (at, buf);
        false
    }
}

/// Writes `bytes` into this process's memory at `at`; false if any of it is
/// not writable (unmapped, read-only, or a `PROT_NONE` view): the write is then
/// partial or absent, and the host never faults. Linux asks
/// `process_vm_writev` (no `FOLL_FORCE`, so page protection holds), Windows
/// `WriteProcessMemory` on its own handle.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn write_own_memory(at: u64, bytes: &[u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        let _census = victory_core::mmap_census::enter_if_none(victory_core::mmap_census::Op::ProcessVm);
        if let Some(done) = crate::host_write::write_small(at, bytes) {
            return done;
        }
        let local = libc::iovec { iov_base: bytes.as_ptr() as *mut libc::c_void, iov_len: bytes.len() };
        let remote = libc::iovec { iov_base: at as *mut libc::c_void, iov_len: bytes.len() };
        // SAFETY: both iovecs describe `bytes.len()` bytes; the local one is only read, the kernel
        // validates the remote one.
        let put = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
        put >= 0 && put as usize == bytes.len()
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut put = 0usize;
        // SAFETY: `bytes` is a live buffer of the length passed; the kernel validates the target.
        let ok = unsafe { WriteProcessMemory(GetCurrentProcess(), at as *const _, bytes.as_ptr().cast(), bytes.len(), &mut put) };
        ok != 0 && put == bytes.len()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (at, bytes);
        false
    }
}

/// This process's proportional set size in MiB (`/proc/self/smaps_rollup` `Pss:`), the number the
/// soak's `--max-rss` ceiling judges; `None` off Linux or when unreadable.
pub(crate) fn own_pss_mib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Some(bytes) = victory_core::job_memory::proportional(std::process::id()) {
            return Some(bytes >> 20);
        }
        let text = std::fs::read_to_string("/proc/self/smaps_rollup").ok()?;
        let kib = text.lines().find_map(|l| l.strip_prefix("Pss:"))?.trim().trim_end_matches("kB").trim().parse::<u64>().ok()?;
        Some(kib / 1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// `(available, total)` physical memory in MiB: `MemAvailable` and `MemTotal` of
/// `/proc/meminfo` on Linux, `GlobalMemoryStatusEx` on Windows (`ullAvailPhys`
/// counts the standby list as available, as `MemAvailable` counts reclaimable
/// page cache). `None` where neither is known.
pub(crate) fn memory_mib() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |key: &str| -> Option<u64> {
            let kib: u64 = text.lines().find_map(|l| l.strip_prefix(key))?.trim().trim_end_matches("kB").trim().parse().ok()?;
            Some(kib / 1024)
        };
        Some((field("MemAvailable:")?, field("MemTotal:")?))
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: `dwLength` is set as the call requires; it fills the rest.
        let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        s.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
            return None;
        }
        Some((s.ullAvailPhys >> 20, s.ullTotalPhys >> 20))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// Commit headroom in MiB: what the system can still promise before an allocation fails
/// (`ullAvailPageFile` of `GlobalMemoryStatusEx` = commit limit minus charge). The Windows analogue
/// of a cgroup's `memory.max - memory.current`: pagefile-backed sections (the title's physical
/// pages) are charged to it when created. `None` off Windows.
pub(crate) fn commit_headroom_mib() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: `dwLength` is set as the call requires; it fills the rest.
        let mut s: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        s.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
            return None;
        }
        Some(s.ullAvailPageFile >> 20)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Whether the system's low-memory resource notification is signalled (Windows:
/// `CreateMemoryResourceNotification(LowMemoryResourceNotification)`, the analogue of Linux's
/// `/proc/pressure/memory` stalls). `false` where unknown.
pub(crate) fn low_memory_signalled() -> bool {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        use windows_sys::Win32::System::Memory::{CreateMemoryResourceNotification, LowMemoryResourceNotification, QueryMemoryResourceNotification};
        // The handle lives for the process; stored as usize so the static is Send/Sync.
        static HANDLE: OnceLock<usize> = OnceLock::new();
        // SAFETY: creates a notification handle; 0 = failed.
        let h = *HANDLE.get_or_init(|| unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) } as usize);
        if h == 0 {
            return false;
        }
        let mut state = 0i32;
        // SAFETY: a valid notification handle and an out parameter.
        unsafe { QueryMemoryResourceNotification(h as _, &mut state) != 0 && state != 0 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// This process's resident and peak resident memory in MiB (`VmRSS`/`VmHWM` on
/// Linux, the working set and its peak on Windows).
pub(crate) fn own_resident_mib() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let rss = crate::pipeline::giant_permit::status_mib(&status, "VmRSS")?;
        Some((rss, crate::pipeline::giant_permit::status_mib(&status, "VmHWM").unwrap_or(rss)))
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: `cb` is set as the call requires; it fills the rest.
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
            return None;
        }
        Some(((c.WorkingSetSize >> 20) as u64, (c.PeakWorkingSetSize >> 20) as u64))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// Drops the resident pages of a read-only file mapping that a linear scan just
/// touched (they come back from the page cache when read again): `MADV_DONTNEED`
/// on Linux; on Windows `VirtualUnlock` on a range that was never locked removes
/// it from the process's working set, which is the same effect on its residency.
pub(crate) fn release_mapped_pages(map: &memmap2::Mmap) {
    #[cfg(unix)]
    {
        // SAFETY: an immutable read-only file mapping, so `MADV_DONTNEED` cannot
        // discard dirty writes; it only drops PTEs.
        let _ = unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        // SAFETY: only trims the working set of a mapping we own; the call is
        // documented to fail (ERROR_NOT_LOCKED) after doing the trim.
        unsafe { VirtualUnlock(map.as_ptr().cast_mut().cast(), map.len()) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn own_memory_reads_back_and_refuses_the_unmapped() {
        let _serial = crate::test_serial::lock();
        let data = [7u8, 8, 9, 10];
        let mut out = [0u8; 4];
        assert!(super::read_own_memory(data.as_ptr() as u64, &mut out));
        assert_eq!(out, data);
        assert!(!super::read_own_memory(8, &mut out), "page zero is not mapped");
    }

    #[test]
    fn priorities_can_be_lowered_on_a_throwaway_thread() {
        let _serial = crate::test_serial::lock();
        std::thread::spawn(|| {
            super::lowest_priority();
            super::idle_priority();
        })
        .join()
        .unwrap();
    }
}
