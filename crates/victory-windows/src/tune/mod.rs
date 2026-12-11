//! Windows process and thread tuning: what Linux gets from the kernel's
//! defaults or from our Linux-only code, as small pieces with one switch each.
//!
//! Every piece returns a [`Status`] the caller logs in one line (`{status}`),
//! so a run's log says what the host did instead of leaving it to guesswork.
//! Nothing here is called yet: wiring is listed in `docs/windows-tuning.md`.
//!
//! | piece | switch | default | Linux counterpart |
//! |---|---|---|---|
//! | [`power`] EcoQoS off (process, latency threads) | `VICTORY_POWER_THROTTLE_OFF` | on | none needed: no EcoQoS |
//! | [`timer`] `precise_sleep` (high-resolution waitable timer) | `VICTORY_PRECISE_SLEEP` | on | `clock_nanosleep` is precise |
//! | [`timer`] `timeBeginPeriod(1)` | `VICTORY_TIMER_RESOLUTION` | `auto`: only when no high-resolution timer exists | none |
//! | [`mmcss`] "Games" for present/render threads | `VICTORY_MMCSS` | on | `SCHED_*`/nice of the soak |
//! | [`role`] priority + CPU sets + thread name | `VICTORY_THREAD_ROLES` (placement also `VICTORY_PIN_CORES=0`) | on | `topology::pin_background_worker`, `tune::preferred_cpus` |
//! | [`memory`] large-page probe | `VICTORY_LARGE_PAGE_PROBE` | on (report only) | THP / hugetlbfs |
//!
//! Memory rule (AGENTS.md): nothing here pins or trims the title's memory;
//! `SetProcessWorkingSetSizeEx` is deliberately absent, and the large-page probe
//! reports what *could* be done without allocating anything.

use std::fmt;

pub mod memory;
pub mod mmcss;
pub mod power;
pub mod role;
pub mod timer;

pub use memory::{LargePages, large_pages};
pub use mmcss::{MmcssGuard, enter_mmcss};
pub use power::{process_throttling_off, thread_throttling_off};
pub use role::{Role, apply_role};
pub use timer::{TimerResolution, precise_sleep};

/// What one tuning step did, for a one-line log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub name: &'static str,
    /// The switch allowed it to run.
    pub enabled: bool,
    /// Windows accepted it and a read-back agreed (where Windows can be asked).
    pub applied: bool,
    pub detail: String,
}

impl Status {
    pub(crate) fn off(name: &'static str, switch: &str) -> Self {
        Status { name, enabled: false, applied: false, detail: format!("off ({switch}=0)") }
    }
    pub(crate) fn done(name: &'static str, applied: bool, detail: impl Into<String>) -> Self {
        Status { name, enabled: true, applied, detail: detail.into() }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = if !self.enabled {
            "disabled"
        } else if self.applied {
            "ok"
        } else {
            "not applied"
        };
        write!(f, "tune {}: {state}: {}", self.name, self.detail)
    }
}

/// `VAR` is on unless it is `0`, `off`, `false` or `no` (case-insensitive).
pub(crate) fn switch_on(var: &str, default: bool) -> bool {
    match std::env::var(var) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => false,
            "" => default,
            _ => true,
        },
        Err(_) => default,
    }
}

/// Process-wide steps, once, early in `main` (before the title's threads exist):
/// EcoQoS off, then the timer-resolution fallback if no precise timer exists.
/// Returns the statuses (and the resolution guard, to keep alive for the run).
pub fn init_process() -> (Vec<Status>, Option<TimerResolution>) {
    let mut out = vec![process_throttling_off()];
    let (guard, status) = timer::begin_resolution_if_needed();
    out.push(status);
    out.push(large_pages().status());
    for s in &out {
        tracing::info!("{s}");
    }
    (out, guard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse() {
        // Names no other test touches.
        assert!(switch_on("VICTORY_TUNE_TEST_UNSET", true));
        assert!(!switch_on("VICTORY_TUNE_TEST_UNSET", false));
        // SAFETY: single-purpose variable, set and read on this thread only.
        unsafe { std::env::set_var("VICTORY_TUNE_TEST_SW", "off") };
        assert!(!switch_on("VICTORY_TUNE_TEST_SW", true));
        unsafe { std::env::set_var("VICTORY_TUNE_TEST_SW", "1") };
        assert!(switch_on("VICTORY_TUNE_TEST_SW", false));
    }

    #[test]
    fn status_is_one_line() {
        let s = Status::done("x", true, "y").to_string();
        assert!(!s.contains('\n') && s.contains("ok"));
        assert!(Status::off("x", "V").to_string().contains("disabled"));
    }
}
