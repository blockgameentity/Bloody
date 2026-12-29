//! Adaptive soft cap and reopen-thrash guard of the read-only texture cap (`readonly_cap`).

use rustc_hash::FxHashMap;

use super::*;

/// Computes the ceiling for adaptive soft-cap growth without exceeding either
/// `max_cap` or `MAX_ADAPTIVE_BUDGET_PCT` of reported device-local VRAM budget.
/// Never lowers the ceiling below `base_cap`.
pub(super) fn adaptive_ceiling(base_cap: u64, max_cap: u64, vram_budget: Option<u64>) -> u64 {
    let hard_max = max_cap.max(base_cap);
    match vram_budget.filter(|&b| b > 0) {
        Some(budget) => hard_max
            .min(budget.saturating_mul(MAX_ADAPTIVE_BUDGET_PCT) / 100)
            .max(base_cap),
        None => hard_max,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SweepDecision {
    Allow {
        effective_cap_bytes: u64,
        reopen_pct: u64,
    },
    Backoff {
        effective_cap_bytes: u64,
        reopen_pct: u64,
        backoff_until_frame: u64,
        thrash_triggered: bool,
        cap_raised: bool,
    },
}

/// Tracks recently evicted read-only placed textures vs textures subsequently
/// recreated by `made::note_shown` so active bindless textures never
/// cycle in an evict-reopen thrash loop.
#[derive(Default)]
pub(super) struct ThrashGuard {
    evicted_at: FxHashMap<usize, u64>,
    reopen_strikes: FxHashMap<usize, (u64, u32)>,
    window_evicted: u64,
    window_reopened: u64,
    window_start_frame: u64,
    effective_cap_bytes: u64,
    last_cap_bump_frame: u64,
    backoff_until_frame: u64,
    consecutive_thrash: u32,
    last_thrash_reopen_pct: u64,
    quiet_sweeps: u32,
    thrash_events: u64,
    reopened_total: u64,
}

impl ThrashGuard {
    fn pin_for(strikes: u32) -> u64 {
        REOPEN_PIN_BASE_FRAMES << strikes.saturating_sub(1).min(4)
    }

    pub(super) fn pending_evicted(&self) -> usize {
        self.evicted_at.len()
    }

    pub(super) fn effective_cap(&self, base_cap: u64) -> u64 {
        self.effective_cap_bytes.max(base_cap)
    }

    pub(super) fn note_evicted(&mut self, key: usize, frame: u64) {
        self.evicted_at.insert(key, frame);
        self.window_evicted = self.window_evicted.saturating_add(1);
        if self.evicted_at.len() > MAX_TRACKED_KEYS {
            self.evicted_at
                .retain(|_, &mut f| frame.saturating_sub(f) <= REOPEN_WINDOW_FRAMES);
        }
    }

    /// Records that `key` was recreated via `made::note_shown`.
    /// Returns `true` if `key` had been evicted by `readonly_cap` within `REOPEN_WINDOW_FRAMES`.
    pub(super) fn note_reopened(&mut self, key: usize, frame: u64) -> bool {
        let Some(evicted_frame) = self.evicted_at.remove(&key) else {
            return false;
        };
        if frame.saturating_sub(evicted_frame) > REOPEN_WINDOW_FRAMES {
            return false;
        }
        // Always pin and count live reopened textures, even if they were
        // evicted before the current measurement window started.
        self.reopened_total = self.reopened_total.saturating_add(1);
        if evicted_frame >= self.window_start_frame {
            self.window_reopened = self.window_reopened.saturating_add(1);
        }
        let entry = self.reopen_strikes.entry(key).or_insert((frame, 0));
        if frame.saturating_sub(entry.0) > Self::pin_for(entry.1).saturating_mul(4) {
            entry.1 = 0;
        }
        *entry = (frame, entry.1.saturating_add(1));
        if self.reopen_strikes.len() > MAX_TRACKED_KEYS {
            self.reopen_strikes
                .retain(|_, &mut (f, c)| frame.saturating_sub(f) <= Self::pin_for(c).saturating_mul(4));
        }
        true
    }

    pub(super) fn is_pinned(&self, key: usize, frame: u64) -> bool {
        self.reopen_strikes
            .get(&key)
            .is_some_and(|&(f, c)| frame < f.saturating_add(Self::pin_for(c)))
    }

    pub(super) fn evaluate(
        &mut self,
        frame: u64,
        base_cap: u64,
        max_cap: u64,
        vram_budget: Option<u64>,
    ) -> SweepDecision {
        let ceiling = adaptive_ceiling(base_cap, max_cap, vram_budget);
        if self.effective_cap_bytes < base_cap {
            self.effective_cap_bytes = base_cap;
        } else if self.effective_cap_bytes > ceiling {
            self.effective_cap_bytes = ceiling;
        }
        if !self.evicted_at.is_empty() && frame >= REOPEN_WINDOW_FRAMES {
            self.evicted_at
                .retain(|_, &mut f| frame.saturating_sub(f) <= REOPEN_WINDOW_FRAMES);
        }

        let reopen_pct = if self.window_evicted > 0 {
            self.window_reopened
                .saturating_mul(100)
                .checked_div(self.window_evicted)
                .unwrap_or(0)
        } else if self.window_reopened > 0 {
            100
        } else {
            0
        };

        // Respect active backoff before re-evaluating thrash so a single
        // early discovery batch cannot double-trigger during its own backoff.
        if frame < self.backoff_until_frame {
            return SweepDecision::Backoff {
                effective_cap_bytes: self.effective_cap_bytes,
                reopen_pct,
                backoff_until_frame: self.backoff_until_frame,
                thrash_triggered: false,
                cap_raised: false,
            };
        }

        let enough_samples =
            self.window_evicted >= MIN_SAMPLE_EVICTIONS || self.window_reopened >= MIN_SAMPLE_REOPENS;
        if enough_samples && reopen_pct >= THRASH_HIGH_PCT {
            self.thrash_events = self.thrash_events.saturating_add(1);
            self.consecutive_thrash = self.consecutive_thrash.saturating_add(1);
            self.quiet_sweeps = 0;
            // Let pinning absorb the first sweep that discovers live bindless
            // textures with stale `last_used_frame`; only raise the adaptive
            // cap on sustained thrash across 2+ windows with bump cooldown.
            let cooldown_ready = self.last_cap_bump_frame == 0
                || frame >= self.last_cap_bump_frame.saturating_add(CAP_BUMP_COOLDOWN_FRAMES);
            let old_cap = self.effective_cap_bytes;
            let mut cap_raised = false;
            if self.consecutive_thrash >= THRASH_SWEEPS_TO_RAISE && cooldown_ready {
                let next_cap = old_cap.saturating_add(CAP_STEP_BYTES).min(ceiling);
                if next_cap > old_cap {
                    self.effective_cap_bytes = next_cap;
                    self.last_cap_bump_frame = frame;
                    cap_raised = true;
                }
            }
            let backoff = BACKOFF_BASE_FRAMES << self.consecutive_thrash.saturating_sub(1).min(3);
            self.backoff_until_frame = frame.saturating_add(backoff);
            self.last_thrash_reopen_pct = reopen_pct;
            self.window_evicted = 0;
            self.window_reopened = 0;
            self.window_start_frame = frame;
            return SweepDecision::Backoff {
                effective_cap_bytes: self.effective_cap_bytes,
                reopen_pct,
                backoff_until_frame: self.backoff_until_frame,
                thrash_triggered: true,
                cap_raised,
            };
        }

        if self.window_evicted >= MIN_SAMPLE_EVICTIONS && reopen_pct <= THRASH_LOW_PCT {
            self.quiet_sweeps = self.quiet_sweeps.saturating_add(1);
            self.window_evicted = 0;
            self.window_reopened = 0;
            self.window_start_frame = frame;
            if self.quiet_sweeps >= QUIET_SWEEPS_TO_DECAY {
                self.quiet_sweeps = 0;
                self.consecutive_thrash = 0;
                self.last_thrash_reopen_pct = 0;
                self.effective_cap_bytes = self
                    .effective_cap_bytes
                    .saturating_sub(CAP_DECAY_BYTES)
                    .max(base_cap);
            }
        }

        // Preserve the recent thrash reopen % across the backoff reset so the
        // first sweep after backoff expires does not snap `effective_min_age`
        // down to 120 frames and immediately trigger another reopen storm.
        let effective_reopen_pct = if self.consecutive_thrash > 0 {
            reopen_pct.max(self.last_thrash_reopen_pct)
        } else {
            reopen_pct
        };
        SweepDecision::Allow {
            effective_cap_bytes: self.effective_cap_bytes,
            reopen_pct: effective_reopen_pct,
        }
    }
}

