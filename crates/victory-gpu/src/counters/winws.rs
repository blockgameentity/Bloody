//! The Windows footprint sample: what `/proc/self/smaps` gives on Linux, from a `VirtualQuery` walk
//! plus `QueryWorkingSetEx` over the committed regions, shaped as [`smaps::Vma`] so the same
//! attribution (title reservation classes x backing) applies.
//!
//! Mapping of owners to the names `smaps::attribute` knows: a `MEM_MAPPED` region is a section
//! view (the title's XMem physical pages, and our own chunk views of the same sections: a page in
//! both is shared, so its PSS is split) -> `memfd_xmem`; `MEM_IMAGE` -> a file; `MEM_PRIVATE` ->
//! anonymous (title heaps, our heaps, driver). PSS counts a shared page as `1 / ShareCount`
//! (the 3-bit count of the working-set entry saturates at 7, which is fine for two views).

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::ProcessStatus::{PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::smaps::Vma;

const PAGE: usize = 4096;
/// Pages per `QueryWorkingSetEx` call.
const BATCH: usize = 16384;

/// `(valid pages, pss in 1/8 pages)` of `[start, end)`.
fn working_set(start: usize, end: usize) -> (u64, u64) {
    let mut valid = 0u64;
    let mut pss8 = 0u64;
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::new();
    let mut at = start;
    while at < end {
        let n = ((end - at).div_ceil(PAGE)).min(BATCH);
        info.clear();
        info.extend((0..n).map(|i| PSAPI_WORKING_SET_EX_INFORMATION {
            VirtualAddress: (at + i * PAGE) as *mut _,
            // SAFETY: a plain-integer union; zero is a valid value.
            VirtualAttributes: unsafe { std::mem::zeroed() },
        }));
        // SAFETY: `info` holds `n` entries, as many as the byte size says.
        let ok = unsafe {
            QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32)
        };
        if ok == 0 {
            break;
        }
        for e in &info {
            // SAFETY: reading the union's integer view.
            let flags = unsafe { e.VirtualAttributes.Flags } as u64;
            if flags & 1 == 0 {
                continue;
            }
            valid += 1;
            let shared = flags & (1 << 15) != 0;
            let count = (flags >> 1) & 7;
            pss8 += if shared && count > 1 { 8 / count } else { 8 };
        }
        at += n * PAGE;
    }
    (valid, pss8)
}

/// The process's committed regions with their working-set sizes, in kB (`rss`, `pss`).
pub fn vmas() -> Vec<Vma> {
    let mut out = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: an out structure of the size we pass.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, size) = (mbi.BaseAddress as usize, mbi.RegionSize);
        if mbi.State == MEM_COMMIT && size > 0 {
            let (valid, pss8) = working_set(base, base + size);
            if valid > 0 {
                let path = match mbi.Type {
                    MEM_MAPPED => "/memfd:victory-xmem",
                    MEM_IMAGE => "/image",
                    _ => "",
                };
                out.push(Vma {
                    start: base as u64,
                    end: (base + size) as u64,
                    path: path.to_owned(),
                    rss: valid * (PAGE as u64 / 1024),
                    pss: pss8 * (PAGE as u64 / 1024) / 8,
                    huge: 0,
                    swap: 0,
                    // No glibc heaps on Windows: nothing is told apart as an arena.
                    writable: false,
                    inaccessible: false,
                });
            }
        }
        match base.checked_add(size) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    out
}

/// Seconds since this process was created.
pub fn process_age() -> Option<f64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
    use windows_sys::Win32::System::Threading::GetProcessTimes;
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut a, mut b, mut c) = (zero, zero, zero, zero);
    // SAFETY: out parameters of the right type.
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut a, &mut b, &mut c) } == 0 {
        return None;
    }
    let mut now = zero;
    // SAFETY: an out parameter.
    unsafe { GetSystemTimeAsFileTime(&mut now) };
    let ticks = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    Some(ticks(now).saturating_sub(ticks(created)) as f64 / 1e7)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_walk_sees_a_touched_private_allocation_and_the_process_age_is_small() {
        let _serial = crate::test_serial::lock();
        let mut v = vec![0u8; 8 << 20];
        for i in (0..v.len()).step_by(4096) {
            v[i] = 1;
        }
        let vmas = super::vmas();
        let at = v.as_ptr() as u64;
        let own: u64 = vmas.iter().filter(|m| m.start <= at && at < m.end).map(|m| m.rss).sum();
        assert!(own >= 8 << 10, "the touched 8 MiB is in a region's working set ({own} kB)");
        assert!(vmas.iter().any(|m| m.path == "/image"), "the exe image");
        assert!(super::process_age().is_some_and(|a| (0.0..3600.0).contains(&a)));
        drop(v);
    }
}
