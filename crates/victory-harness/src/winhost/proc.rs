//! Per-process numbers: CPU, I/O, memory, address-space queries, the process tree, host RAM.

use std::collections::HashSet;

use windows_sys::Win32::Foundation::{FILETIME, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, K32QueryWorkingSet, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Threading::{
    GetProcessIoCounters, GetProcessTimes, IO_COUNTERS, OpenProcess, PROCESS_QUERY_INFORMATION,
    PROCESS_VM_READ,
};

use super::Handle;
use crate::ptrace_frames::ReadMem;

/// `QueryWorkingSet` needs the full `PROCESS_QUERY_INFORMATION` (the limited right is refused) plus
/// `VM_READ`; the same pair covers `GetProcessMemoryInfo`, `VirtualQueryEx` and `ReadProcessMemory`.
const READ_ACCESS: u32 = PROCESS_QUERY_INFORMATION | PROCESS_VM_READ;

/// Opens `pid` for the queries below, or `None` (gone, or no access).
pub fn open(pid: u32) -> Option<Handle> {
    // SAFETY: plain syscall; the result is checked by `Handle::new`.
    Handle::new(unsafe { OpenProcess(READ_ACCESS, 0, pid) })
}

/// 100 ns units of a FILETIME-style duration.
pub fn filetime_100ns(ft: FILETIME) -> u64 {
    (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)
}

/// 100 ns units to the 10 ms "clock ticks" the Linux side counts in.
pub fn to_ticks(units_100ns: u64) -> u64 {
    units_100ns / 100_000
}

/// `kernel + user` CPU time of `pid`, in 100 ns units.
pub fn cpu_100ns(process: &Handle) -> Option<u64> {
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut kernel, mut user) = (z, z);
    let (mut c, mut e) = (z, z);
    // SAFETY: valid handle, four writable FILETIMEs.
    let ok = unsafe { GetProcessTimes(process.raw(), &raw mut c, &raw mut e, &raw mut kernel, &raw mut user) };
    (ok != 0).then(|| filetime_100ns(kernel) + filetime_100ns(user))
}

/// Bytes read and written by `pid` through every I/O API, not only the disk: pipes and the
/// console count too (`/proc/<pid>/io` `read_bytes`/`write_bytes` count the block layer only).
pub fn io_bytes(process: &Handle) -> Option<(u64, u64)> {
    // SAFETY: zeroed plain-data struct, valid handle.
    let mut io: IO_COUNTERS = unsafe { std::mem::zeroed() };
    // SAFETY: valid handle and out pointer.
    let ok = unsafe { GetProcessIoCounters(process.raw(), &raw mut io) };
    (ok != 0).then_some((io.ReadTransferCount, io.WriteTransferCount))
}

/// The process memory counters: working set, peak working set, commit (`PrivateUsage`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemInfo {
    pub working_set: u64,
    pub peak_working_set: u64,
    pub commit: u64,
}

pub fn mem_info(process: &Handle) -> Option<MemInfo> {
    // SAFETY: zeroed plain-data struct, `cb` set to its size, valid handle.
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: `PROCESS_MEMORY_COUNTERS_EX` begins with `PROCESS_MEMORY_COUNTERS`; `cb` says so.
    let ok = unsafe { K32GetProcessMemoryInfo(process.raw(), (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(), c.cb) };
    (ok != 0).then_some(MemInfo {
        working_set: c.WorkingSetSize as u64,
        peak_working_set: c.PeakWorkingSetSize as u64,
        commit: c.PrivateUsage as u64,
    })
}

/// Bytes of the working set counted as: private pages in full, shared pages split by their
/// `ShareCount` (3 bits: 0..=7, so a page shared by more than 7 is counted as 1/7). The
/// Windows counterpart of PSS, not the same number.
pub fn proportional_ws(entries: &[usize]) -> u64 {
    // Entry layout on x64: Protection:5, ShareCount:3, Shared:1, Reserved:3, VirtualPage:52.
    let mut sixtieths = 0u64; // 1/420 of a page, so 1/1..1/7 are all integers
    for &flags in entries {
        let shared = (flags >> 8) & 1 == 1;
        let count = ((flags >> 5) & 7).max(1) as u64;
        sixtieths += if shared { 420 / count } else { 420 };
    }
    sixtieths * 4096 / 420
}

/// The proportional working set of `process`, by `QueryWorkingSet` (one entry per resident page,
/// 8 bytes each: a 16 GiB working set is a 32 MiB buffer).
pub fn proportional_working_set(process: &Handle) -> Option<u64> {
    let mut words = vec![0usize; 1 << 16];
    for _ in 0..8 {
        // SAFETY: the buffer is `words.len() * 8` bytes; the call fills the count and entries.
        let ok = unsafe { K32QueryWorkingSet(process.raw(), words.as_mut_ptr().cast(), (words.len() * 8) as u32) };
        let n = words[0];
        if ok != 0 && n < words.len() {
            return Some(proportional_ws(&words[1..=n]));
        }
        // ERROR_BAD_LENGTH still reports the entry count: grow past it (the set moves meanwhile).
        let want = if n >= words.len() { n + n / 8 + 1024 } else { words.len() * 2 };
        words = vec![0usize; want];
    }
    None
}

/// Whether `address` is in a committed or reserved region of `process`, as `base-end prot kind`.
pub fn mapping_of(process: &Handle, address: u64) -> Option<String> {
    // SAFETY: zeroed plain-data struct, valid handle, size passed.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid handle; `info` is `size_of` bytes.
    let got = unsafe { VirtualQueryEx(process.raw(), address as usize as *const _, &raw mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if got == 0 || info.State & (MEM_COMMIT | MEM_RESERVE) == 0 {
        return None;
    }
    let lo = info.BaseAddress as usize as u64;
    let kind = match info.Type {
        MEM_IMAGE => "image",
        MEM_MAPPED => "mapped",
        _ => "private",
    };
    let state = if info.State & MEM_COMMIT != 0 { "commit" } else { "reserve" };
    Some(format!("{lo:x}-{:x} protect={:#x} {kind} {state}", lo + info.RegionSize as u64, info.Protect))
}

/// `ReadProcessMemory` as a [`ReadMem`], the Windows `/proc/<pid>/mem`.
pub struct ProcMem(Handle);

impl ProcMem {
    pub fn open(pid: u32) -> Option<ProcMem> {
        open(pid).map(ProcMem)
    }
}

impl ReadMem for ProcMem {
    fn read_at(&self, buf: &mut [u8], address: u64) -> std::io::Result<usize> {
        read(self.0.raw(), address, buf)
    }
}

fn read(process: HANDLE, address: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut got = 0usize;
    // SAFETY: `buf` is writable for its length; `got` receives the byte count.
    let ok = unsafe { ReadProcessMemory(process, address as usize as *const _, buf.as_mut_ptr().cast(), buf.len(), &raw mut got) };
    // A read that crosses into an unreadable page fails with a partial count: keep the part.
    if ok != 0 || got > 0 { Ok(got) } else { Err(std::io::Error::last_os_error()) }
}

/// `pid` and every process descended from it (Toolhelp's parent ids; a reused parent id can add
/// a stranger, which only widens a VRAM attribution).
pub fn tree_of(pid: u32) -> HashSet<u32> {
    let mut parents: Vec<(u32, u32)> = Vec::new();
    // SAFETY: plain syscall; the handle is closed by `Handle`.
    if let Some(snap) = Handle::new(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) {
        // SAFETY: zeroed plain-data struct with `dwSize` set, as the API requires.
        let mut e: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
        e.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        // SAFETY: valid snapshot and entry.
        let mut more = unsafe { Process32FirstW(snap.raw(), &raw mut e) } != 0;
        while more {
            parents.push((e.th32ProcessID, e.th32ParentProcessID));
            // SAFETY: as above.
            more = unsafe { Process32NextW(snap.raw(), &raw mut e) } != 0;
        }
    }
    let mut tree = HashSet::from([pid]);
    loop {
        let before = tree.len();
        for &(child, parent) in &parents {
            if tree.contains(&parent) && child != parent {
                tree.insert(child);
            }
        }
        if tree.len() == before {
            return tree;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_pages_count_whole_and_shared_ones_by_share_count() {
        // 2 private pages, one shared by 2, one by 4 (flags: ShareCount << 5, Shared << 8).
        let shared = |n: usize| (n << 5) | (1 << 8);
        assert_eq!(proportional_ws(&[0, 0, shared(2), shared(4)]), 2 * 4096 + 2048 + 1024);
        // ShareCount 0 on a shared page reads as 1, not a division by zero.
        assert_eq!(proportional_ws(&[shared(0)]), 4096);
        assert_eq!(proportional_ws(&[]), 0);
    }

    #[test]
    fn this_process_reports_memory_cpu_and_io() {
        let me = open(std::process::id()).expect("our own process opens");
        let m = mem_info(&me).expect("memory counters");
        assert!(m.working_set > (1 << 20) && m.peak_working_set >= m.working_set && m.commit > 0, "{m:?}");
        let pws = proportional_working_set(&me).expect("QueryWorkingSet");
        assert!(pws > (1 << 20) && pws <= m.working_set + (64 << 20), "{pws} vs {}", m.working_set);
        assert!(cpu_100ns(&me).is_some() && io_bytes(&me).is_some());
        let here = mapping_of(&me, mapping_of as *const () as usize as u64).expect("our own code is mapped");
        assert!(here.contains("image"), "{here}");
        assert!(mapping_of(&me, 8).is_none(), "the null page is free");
    }

    #[test]
    fn our_own_memory_reads_back_through_read_process_memory() {
        let mem = ProcMem::open(std::process::id()).expect("open");
        let word = 0x1122_3344_5566_7788u64;
        let mut buf = [0u8; 8];
        assert_eq!(mem.read_at(&mut buf, (&raw const word) as usize as u64).unwrap(), 8);
        assert_eq!(u64::from_le_bytes(buf), word);
        assert!(mem.read_at(&mut buf, 8).is_err());
    }

    #[test]
    fn the_tree_holds_this_process() {
        assert!(tree_of(std::process::id()).contains(&std::process::id()));
    }
}
