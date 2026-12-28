//! The process model's counters: the lock-free copy of [`Stats`] and the `xqueue.*` rows.

use super::*;

pub(super) struct AtomicStats {
    pub(super) signals: AtomicU64,
    pub(super) waits: AtomicU64,
    pub(super) wait_before_signal: AtomicU64,
    pub(super) holds: AtomicU64,
    pub(super) held_items: AtomicU64,
    pub(super) resolved_by_signal: AtomicU64,
    pub(super) resolved_by_cpu: AtomicU64,
    pub(super) resolved_by_force: AtomicU64,
    pub(super) unheld_waits: AtomicU64,
    pub(super) cross_waits: AtomicU64,
    pub(super) waits_elided: AtomicU64,
    pub(super) value_waits: AtomicU64,
    pub(super) dropped_items: AtomicU64,
}

impl AtomicStats {
    pub(super) const fn new() -> Self {
        Self {
            signals: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_before_signal: AtomicU64::new(0),
            holds: AtomicU64::new(0),
            held_items: AtomicU64::new(0),
            resolved_by_signal: AtomicU64::new(0),
            resolved_by_cpu: AtomicU64::new(0),
            resolved_by_force: AtomicU64::new(0),
            unheld_waits: AtomicU64::new(0),
            cross_waits: AtomicU64::new(0),
            waits_elided: AtomicU64::new(0),
            value_waits: AtomicU64::new(0),
            dropped_items: AtomicU64::new(0),
        }
    }

    pub(super) fn store(&self, s: Stats) {
        self.signals.store(s.signals, Relaxed);
        self.waits.store(s.waits, Relaxed);
        self.wait_before_signal.store(s.wait_before_signal, Relaxed);
        self.holds.store(s.holds, Relaxed);
        self.held_items.store(s.held_items, Relaxed);
        self.resolved_by_signal.store(s.resolved_by_signal, Relaxed);
        self.resolved_by_cpu.store(s.resolved_by_cpu, Relaxed);
        self.resolved_by_force.store(s.resolved_by_force, Relaxed);
        self.unheld_waits.store(s.unheld_waits, Relaxed);
        self.cross_waits.store(s.cross_waits, Relaxed);
        self.waits_elided.store(s.waits_elided, Relaxed);
        self.value_waits.store(s.value_waits, Relaxed);
        self.dropped_items.store(s.dropped_items, Relaxed);
    }

    pub(super) fn load(&self) -> Stats {
        Stats {
            signals: self.signals.load(Relaxed),
            waits: self.waits.load(Relaxed),
            wait_before_signal: self.wait_before_signal.load(Relaxed),
            holds: self.holds.load(Relaxed),
            held_items: self.held_items.load(Relaxed),
            resolved_by_signal: self.resolved_by_signal.load(Relaxed),
            resolved_by_cpu: self.resolved_by_cpu.load(Relaxed),
            resolved_by_force: self.resolved_by_force.load(Relaxed),
            unheld_waits: self.unheld_waits.load(Relaxed),
            cross_waits: self.cross_waits.load(Relaxed),
            waits_elided: self.waits_elided.load(Relaxed),
            value_waits: self.value_waits.load(Relaxed),
            dropped_items: self.dropped_items.load(Relaxed),
        }
    }
}

pub(super) static STATS: AtomicStats = AtomicStats::new();

/// The counters (`xqueue.*` in `counters-*.json`).
pub fn counts() -> Vec<(&'static str, u64)> {
    let s = STATS.load();
    vec![
        ("signals", s.signals),
        ("waits", s.waits),
        ("wait_before_signal", s.wait_before_signal),
        ("holds", s.holds),
        ("held_items", s.held_items),
        ("copy_submits_coalesced", COALESCED.load(Relaxed)),
        ("submits_merged", MERGED.load(Relaxed)),
        ("submit_lists_merged", MERGED_LISTS.load(Relaxed)),
        ("resolved_by_signal", s.resolved_by_signal),
        ("resolved_by_cpu", s.resolved_by_cpu),
        ("resolved_by_force", s.resolved_by_force),
        ("unheld_waits", s.unheld_waits),
        ("cross_waits", s.cross_waits),
        ("waits_elided", s.waits_elided),
        ("value_waits", s.value_waits),
        ("dropped_items", s.dropped_items),
        ("holding_now", HOLDING.load(Relaxed)),
        ("max_hold_us", MAX_HOLD_US.load(Relaxed)),
        ("present_waits", PRESENT_WAITS.load(Relaxed)),
        ("present_timeouts", PRESENT_TIMEOUTS.load(Relaxed)),
        ("async_submits", ASYNC_SUBMITS.load(Relaxed)),
        ("async_admit_blocks", ASYNC_BLOCKS.load(Relaxed)),
        ("async_admit_block_us", ASYNC_BLOCK_US.load(Relaxed)),
        ("async_admit_timeouts", ASYNC_TIMEOUTS.load(Relaxed)),
        ("async_max_unissued", ASYNC_MAX_UNISSUED.load(Relaxed)),
        ("async_max_unissued_slices", ASYNC_MAX_WEIGHT.load(Relaxed)),
        ("async_runs", ASYNC_RUNS.load(Relaxed)),
        ("label_points", LABEL_POINTS.load(Relaxed)),
        ("label_released", LABEL_RELEASED.load(Relaxed)),
        ("label_joined", LABEL_JOINED.load(Relaxed)),
        ("poll_resolved", POLL_RESOLVED.load(Relaxed)),
        ("poll_resolved_age_us", POLL_AGE_US.load(Relaxed)),
        ("present_wait_us", PRESENT_WAIT_US.load(Relaxed)),
        ("present_wait_max_us", PRESENT_WAIT_MAX_US.load(Relaxed)),
    ]
    .into_iter()
    .chain(present::counts())
    .chain(labels::counts())
    .chain(release::counts())
    .chain(hold_clock::counts())
    .chain(dual::counts())
    .chain(super::super::drain::counts())
    .collect()
}
