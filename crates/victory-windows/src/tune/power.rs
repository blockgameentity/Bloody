//! EcoQoS (power throttling) off, for the process and for latency-critical threads.
//!
//! Windows 11 may put a process or thread it thinks is "background" on efficiency
//! cores at low clocks (`PROCESS_POWER_THROTTLING_EXECUTION_SPEED`) and stop
//! honouring `timeBeginPeriod` (`..._IGNORE_TIMER_RESOLUTION`): a windowed game
//! that is occluded or whose input is idle gets slow Sleeps and E-core frames.
//! Setting the control bit with a clear state bit is an explicit opt-out.
//! Switch `VICTORY_POWER_THROTTLE_OFF` (default on).

use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetProcessInformation, GetThreadInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
    ProcessPowerThrottling, SetProcessInformation, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
    THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
};

use super::{Status, switch_on};

const SWITCH: &str = "VICTORY_POWER_THROTTLE_OFF";
const PROCESS_BITS: u32 = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;

/// Opts the whole process out of execution-speed throttling and out of the
/// timer-resolution being ignored. Read back with `GetProcessInformation`.
pub fn process_throttling_off() -> Status {
    if !switch_on(SWITCH, true) {
        return Status::off("ecoqos-process", SWITCH);
    }
    let want = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_BITS,
        StateMask: 0,
    };
    // SAFETY: `want` is the struct the class expects, with its exact size.
    let set = unsafe {
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, (&raw const want).cast(), size_of_val(&want) as u32)
    };
    let got = process_state();
    let applied = set != 0 && got.is_some_and(|s| s.ControlMask & PROCESS_BITS == PROCESS_BITS && s.StateMask & PROCESS_BITS == 0);
    Status::done(
        "ecoqos-process",
        applied,
        match got {
            Some(s) => format!("control {:#x} state {:#x} (state 0 = never throttled)", s.ControlMask, s.StateMask),
            None => "read-back failed".into(),
        },
    )
}

/// The process's current throttling state, as Windows reports it.
pub fn process_state() -> Option<PROCESS_POWER_THROTTLING_STATE> {
    let mut s = PROCESS_POWER_THROTTLING_STATE { Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION, ..Default::default() };
    // SAFETY: `s` is the struct the class fills, with its exact size.
    let ok = unsafe {
        GetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, (&raw mut s).cast(), size_of_val(&s) as u32)
    };
    (ok != 0).then_some(s)
}

/// Opts the calling thread out of execution-speed throttling (for the present,
/// render and title-main threads; the process-wide opt-out covers them on
/// Windows 11, but a later `SetThreadInformation` elsewhere could undo it).
pub fn thread_throttling_off() -> Status {
    if !switch_on(SWITCH, true) {
        return Status::off("ecoqos-thread", SWITCH);
    }
    let want = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: as for the process call, on the calling thread's pseudo handle.
    let set = unsafe {
        SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, (&raw const want).cast(), size_of_val(&want) as u32)
    };
    let got = thread_state();
    let applied = set != 0 && got.is_some_and(|s| s.ControlMask & 1 == 1 && s.StateMask & 1 == 0);
    Status::done(
        "ecoqos-thread",
        applied,
        match got {
            Some(s) => format!("control {:#x} state {:#x}", s.ControlMask, s.StateMask),
            None => "read-back failed".into(),
        },
    )
}

/// The calling thread's current throttling state.
pub fn thread_state() -> Option<THREAD_POWER_THROTTLING_STATE> {
    let mut s = THREAD_POWER_THROTTLING_STATE { Version: THREAD_POWER_THROTTLING_CURRENT_VERSION, ..Default::default() };
    // SAFETY: as in `process_state`.
    let ok = unsafe {
        GetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, (&raw mut s).cast(), size_of_val(&s) as u32)
    };
    (ok != 0).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_opt_out_reads_back() {
        let s = process_throttling_off();
        assert!(s.applied, "{s}");
        let st = process_state().expect("state");
        assert_eq!(st.ControlMask & PROCESS_BITS, PROCESS_BITS);
        assert_eq!(st.StateMask & PROCESS_BITS, 0);
    }

    #[test]
    fn thread_opt_out_reads_back_on_this_thread_only() {
        let s = thread_throttling_off();
        assert!(s.applied, "{s}");
        // A fresh thread has not been touched.
        let other = std::thread::spawn(|| thread_state().map(|s| s.ControlMask & 1)).join().expect("join");
        assert_eq!(other, Some(0));
    }
}
