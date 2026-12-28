//! Windows host plumbing shared by the CPU topology, the compile governor and
//! `victory-windows::tune`: the system's CPU sets and soft per-thread placement.
//!
//! Linux reads `/sys` and calls `sched_setaffinity`; Windows has *CPU sets*
//! (`GetSystemCpuSetInformation`, `SetThreadSelectedCpuSets`): the same "run
//! this thread on these cores" request, but a hint the scheduler may widen when
//! the set is oversubscribed, instead of a hard mask. That is the right tool for
//! P/E placement: a compile worker asked onto the E-cores is not starved when
//! they are busy, and the title never hits the "affinity mask empties" failure.
//!
//! `EfficiencyClass` separates the cores on a hybrid part (the 14700K reports 1
//! for P-cores and 0 for E-cores; higher is faster). All CPUs sharing one class
//! mean a homogeneous part: no E-cores.

use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, OpenThread, SetThreadSelectedCpuSets, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SET_LIMITED_INFORMATION,
};

/// One logical processor as the CPU-set API names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSet {
    /// What `SetThreadSelectedCpuSets` takes (not the logical index).
    pub id: u32,
    /// Group * 64 + the processor's number inside its group.
    pub index: usize,
    /// Physical core (SMT siblings share it).
    pub core: u8,
    /// Higher is faster; equal everywhere on a homogeneous part.
    pub class: u8,
}

/// Every CPU set the process may use, in logical-index order (empty if the API
/// fails). Cached: the machine does not change under a run.
pub fn cpu_sets() -> &'static [CpuSet] {
    static SETS: OnceLock<Vec<CpuSet>> = OnceLock::new();
    SETS.get_or_init(query_cpu_sets)
}

fn query_cpu_sets() -> Vec<CpuSet> {
    let mut len = 0u32;
    // SAFETY: the sizing call; a null buffer with length 0 returns the needed size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, GetCurrentProcess(), 0) };
    if len == 0 {
        return Vec::new();
    }
    // Records are variable-length but 8-byte aligned; a u64 buffer keeps alignment.
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: `buf` holds at least `len` bytes.
    let ok = unsafe {
        GetSystemCpuSetInformation(buf.as_mut_ptr().cast::<SYSTEM_CPU_SET_INFORMATION>(), len, &mut len, GetCurrentProcess(), 0)
    };
    if ok == 0 {
        return Vec::new();
    }
    let base = buf.as_ptr().cast::<u8>();
    let (mut off, mut out) = (0usize, Vec::new());
    while off + 8 <= len as usize {
        // SAFETY: `off` is inside the filled buffer and at a record start.
        let rec = unsafe { &*(base.add(off).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if rec.Size == 0 {
            break;
        }
        if rec.Type == 0 {
            // SAFETY: Type 0 (CpuSetInformation) selects the `CpuSet` arm.
            let c = unsafe { rec.Anonymous.CpuSet };
            out.push(CpuSet {
                id: c.Id,
                index: usize::from(c.Group) * 64 + usize::from(c.LogicalProcessorIndex),
                core: c.CoreIndex,
                class: c.EfficiencyClass,
            });
        }
        off += rec.Size as usize;
    }
    out.sort_by_key(|c| c.index);
    out
}

/// CPU-set ids of the given logical indices (unknown indices are dropped).
pub fn ids_for(indices: &[usize]) -> Vec<u32> {
    cpu_sets().iter().filter(|c| indices.contains(&c.index)).map(|c| c.id).collect()
}

/// A real handle to a thread of this process (not the pseudo handle, so another
/// thread can use it); `None` if the thread is gone. Close with `CloseHandle`.
pub fn open_thread(tid: u32) -> Option<HANDLE> {
    // SAFETY: plain call.
    let h = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
    (!h.is_null()).then_some(h)
}

/// A handle to the calling thread (see [`open_thread`]).
pub fn open_current_thread() -> Option<HANDLE> {
    // SAFETY: no preconditions.
    open_thread(unsafe { GetCurrentThreadId() })
}

/// Asks the scheduler to prefer `ids` for `thread`; an empty slice clears the
/// selection. Returns whether Windows accepted it.
// `HANDLE` is an opaque Win32 kernel handle, not a dereferenced memory pointer.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn set_thread_cpu_sets(thread: HANDLE, ids: &[u32]) -> bool {
    let ptr = if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() };
    // SAFETY: `ids` is valid for `len` u32s; a null pointer with 0 clears.
    unsafe { SetThreadSelectedCpuSets(thread, ptr, ids.len() as u32) != 0 }
}

/// [`set_thread_cpu_sets`] on the calling thread.
pub fn set_current_cpu_sets(ids: &[u32]) -> bool {
    open_current_thread().is_some_and(|h| {
        let ok = set_thread_cpu_sets(h, ids);
        // SAFETY: `h` is ours.
        unsafe { CloseHandle(h) };
        ok
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_sets_are_listed_and_a_thread_can_be_placed() {
        let sets = cpu_sets();
        assert!(!sets.is_empty());
        let first = sets[0].id;
        assert!(set_current_cpu_sets(&[first]));
        assert!(set_current_cpu_sets(&[]), "clearing is accepted");
    }
}
