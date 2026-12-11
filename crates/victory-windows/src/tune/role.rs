//! Thread roles: priority, CPU-set placement, MMCSS and a name, in one call.
//!
//! The policy mirrors Linux (`victory_core::topology`): on a hybrid part the
//! latency-critical threads (title main, render, present) prefer the P-cores and
//! background work (compile, DirectStorage, texture workers) the E-cores; every
//! other thread is left to the scheduler. Placement is `SetThreadSelectedCpuSets`,
//! a soft preference, never a hard affinity mask. On a homogeneous CPU, or with
//! `VICTORY_PIN_CORES=0`, only priority, name and MMCSS apply.
//!
//! Switch `VICTORY_THREAD_ROLES` (default on) turns the whole thing off.

use victory_core::{topology, winhost};
use windows_sys::Win32::Foundation::{HANDLE, LocalFree};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetThreadDescription, GetThreadPriority, GetThreadSelectedCpuSets, SetThreadDescription, SetThreadPriority,
    THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
};

use super::mmcss::{MmcssGuard, enter_mmcss};
use super::power::thread_throttling_off;
use super::{Status, switch_on};

/// What a thread does for the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The guest's main thread (`title-main`).
    TitleMain,
    /// The recording/submission thread (`guest-*` that records command lists).
    Render,
    /// The thread that presents to the swapchain.
    Present,
    /// Audio engine and mixer threads.
    Audio,
    /// General job threads: left where the scheduler puts them.
    Worker,
    /// Compile, DirectStorage, texture and stamping workers.
    Background,
}

/// Where a role prefers to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuPref {
    Performance,
    Efficiency,
    Any,
}

/// The decisions for one role (pure, so they are testable without a thread).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub priority: i32,
    pub cpus: CpuPref,
    pub mmcss: Option<&'static str>,
    /// Opt the thread out of EcoQoS.
    pub eco_off: bool,
}

pub fn plan(role: Role) -> Plan {
    let p = |priority, cpus, mmcss, eco_off| Plan { priority, cpus, mmcss, eco_off };
    match role {
        Role::TitleMain => p(THREAD_PRIORITY_ABOVE_NORMAL, CpuPref::Performance, None, true),
        Role::Render => p(THREAD_PRIORITY_ABOVE_NORMAL, CpuPref::Performance, Some("Games"), true),
        Role::Present => p(THREAD_PRIORITY_ABOVE_NORMAL, CpuPref::Performance, Some("Games"), true),
        Role::Audio => p(THREAD_PRIORITY_ABOVE_NORMAL, CpuPref::Any, None, true),
        Role::Worker => p(THREAD_PRIORITY_NORMAL, CpuPref::Any, None, false),
        Role::Background => p(THREAD_PRIORITY_BELOW_NORMAL, CpuPref::Efficiency, None, false),
    }
}

/// A role applied to the calling thread. Keep it for the thread's life: it
/// holds the MMCSS registration (and is `!Send` for that reason).
#[derive(Debug)]
pub struct Applied {
    pub status: Status,
    _mmcss: Option<MmcssGuard>,
}

/// Applies `role` to the calling thread, naming it `name` when given. The
/// status line lists what changed, e.g. `role render: prio 1, cpus P(16), mmcss Games`.
pub fn apply_role(role: Role, name: Option<&str>) -> Applied {
    const SWITCH: &str = "VICTORY_THREAD_ROLES";
    if !switch_on(SWITCH, true) {
        return Applied { status: Status::off("role", SWITCH), _mmcss: None };
    }
    let plan = plan(role);
    let mut parts = Vec::new();
    let mut ok = true;
    if let Some(n) = name {
        let wide: Vec<u16> = n.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: NUL-terminated, pseudo handle of this thread.
        ok &= unsafe { SetThreadDescription(GetCurrentThread(), wide.as_ptr()) } >= 0;
        parts.push(format!("name {n:?}"));
    }
    // SAFETY: pseudo handle of this thread.
    ok &= unsafe { SetThreadPriority(GetCurrentThread(), plan.priority) } != 0;
    parts.push(format!("prio {}", plan.priority));
    let topo = topology::host();
    let want: Option<(&str, &[usize])> = match plan.cpus {
        CpuPref::Performance if topology::enabled() && !topo.e_cores.is_empty() => Some(("P", &topo.p_cores)),
        CpuPref::Efficiency if topology::enabled() && !topo.e_cores.is_empty() => Some(("E", &topo.e_cores)),
        _ => None,
    };
    if let Some((kind, cpus)) = want {
        let placed = winhost::set_current_cpu_sets(&winhost::ids_for(cpus));
        ok &= placed;
        parts.push(format!("cpus {kind}({})", cpus.len()));
    }
    if plan.eco_off {
        let s = thread_throttling_off();
        ok &= !s.enabled || s.applied;
        parts.push("ecoqos off".into());
    }
    let mmcss = plan.mmcss.and_then(|task| {
        let (g, s) = enter_mmcss(task);
        ok &= !s.enabled || s.applied;
        parts.push(format!("mmcss {task}"));
        g
    });
    let status = Status::done("role", ok, format!("{role:?}: {}", parts.join(", ")));
    Applied { status, _mmcss: mmcss }
}

/// The calling thread's priority, as Windows reports it.
pub fn current_priority() -> i32 {
    // SAFETY: pseudo handle.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

/// The CPU-set ids selected for the calling thread (empty = none selected).
pub fn current_cpu_sets() -> Vec<u32> {
    let mut need = 0u32;
    let mut ids = vec![0u32; 256];
    // SAFETY: `ids` holds `len` u32s; `need` is written.
    let ok = unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), ids.as_mut_ptr(), ids.len() as u32, &mut need) };
    if ok == 0 {
        return Vec::new();
    }
    ids.truncate(need as usize);
    ids.sort_unstable();
    ids
}

/// The calling thread's description (name).
pub fn current_name() -> Option<String> {
    let h: HANDLE = unsafe { GetCurrentThread() };
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: `p` receives a LocalAlloc'd NUL-terminated string.
    if unsafe { GetThreadDescription(h, &mut p) } < 0 || p.is_null() {
        return None;
    }
    // SAFETY: NUL-terminated per the API contract; freed once.
    let s = unsafe {
        let n = (0..).take_while(|&i| *p.add(i) != 0).count();
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
        LocalFree(p.cast());
        s
    };
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(cpus: &[usize]) -> Vec<u32> {
        let mut v = winhost::ids_for(cpus);
        v.sort_unstable();
        v
    }

    #[test]
    fn the_policy_table() {
        assert_eq!(plan(Role::Render).mmcss, Some("Games"));
        assert_eq!(plan(Role::Present).cpus, CpuPref::Performance);
        assert_eq!(plan(Role::Background).cpus, CpuPref::Efficiency);
        assert!(plan(Role::Background).priority < plan(Role::Worker).priority);
        assert_eq!(plan(Role::Worker).cpus, CpuPref::Any);
    }

    #[test]
    fn background_goes_below_normal_on_the_e_cores() {
        std::thread::spawn(|| {
            let a = apply_role(Role::Background, Some("bg-test"));
            assert!(a.status.applied, "{}", a.status);
            assert_eq!(current_priority(), THREAD_PRIORITY_BELOW_NORMAL);
            assert_eq!(current_name().as_deref(), Some("bg-test"));
            let topo = topology::host();
            if topology::enabled() && !topo.e_cores.is_empty() {
                assert_eq!(current_cpu_sets(), ids(&topo.e_cores));
            }
        })
        .join()
        .expect("join");
    }

    #[test]
    fn render_goes_above_normal_on_the_p_cores_with_mmcss() {
        std::thread::spawn(|| {
            let a = apply_role(Role::Render, Some("render-test"));
            assert!(a.status.applied, "{}", a.status);
            // MMCSS may raise the thread further; it is never below the request.
            assert!(current_priority() >= THREAD_PRIORITY_ABOVE_NORMAL);
            let topo = topology::host();
            if topology::enabled() && !topo.e_cores.is_empty() {
                assert_eq!(current_cpu_sets(), ids(&topo.p_cores));
            }
            assert!(a.status.detail.contains("mmcss Games"));
        })
        .join()
        .expect("join");
    }

    #[test]
    fn worker_leaves_placement_alone() {
        std::thread::spawn(|| {
            let a = apply_role(Role::Worker, None);
            assert!(a.status.applied);
            assert_eq!(current_priority(), THREAD_PRIORITY_NORMAL);
            assert!(current_cpu_sets().is_empty());
        })
        .join()
        .expect("join");
    }
}
