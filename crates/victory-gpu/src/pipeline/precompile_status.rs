//! Lock-free background shader precompilation progress state shared between
//! the background precompile worker ([`super::bg_precompile`]) and the
//! windowed overlay HUD (`apps/victory/src/hud.rs`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Point-in-time snapshot of background shader precompilation progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrecompileSnapshot {
    pub done: u64,
    pub total: u64,
    pub active: bool,
}

impl PrecompileSnapshot {
    /// Completion percentage in `0..=100` (`0` when `total == 0`).
    pub fn percent(&self) -> u64 {
        percent(self.done, self.total)
    }

    /// Whether the status HUD badge should be visible: active with work
    /// remaining (`total > 0 && done < total`). Hides automatically once
    /// `done >= total`.
    pub fn is_visible(&self) -> bool {
        self.active && self.total > 0 && self.done < self.total
    }

    /// Formatted HUD label while active and incomplete, or `None` when hidden.
    pub fn label(&self) -> Option<String> {
        self.is_visible().then(|| format_label(self.done, self.total))
    }
}

/// Computes integer percentage `(done * 100 / total).min(100)`, or `0` when `total == 0`.
pub fn percent(done: u64, total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    (done.saturating_mul(100) / total).min(100)
}

/// Formats `"Precompiling {done} of {total} shaders | {pct}%"`.
pub fn format_label(done: u64, total: u64) -> String {
    let pct = percent(done, total);
    format!("Precompiling {done} of {total} shaders | {pct}%")
}

/// Lock-free atomic progress tracker for background shader precompilation.
pub struct PrecompileStatus {
    done: AtomicU64,
    total: AtomicU64,
    active: AtomicBool,
    stop: AtomicBool,
}

impl PrecompileStatus {
    pub const fn new() -> Self {
        Self {
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
            active: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        }
    }

    /// Starts a precompilation pass over `total` shaders.
    pub fn begin(&self, total: u64) {
        self.stop.store(false, Ordering::Release);
        self.done.store(0, Ordering::Release);
        self.total.store(total, Ordering::Release);
        self.active.store(total > 0, Ordering::Release);
    }

    /// Advances the completed count by `delta`, returning the new `done` value.
    /// Automatically clears `active` once `done >= total`.
    pub fn advance(&self, delta: u64) -> u64 {
        let new_done = self.done.fetch_add(delta, Ordering::AcqRel).saturating_add(delta);
        let total = self.total.load(Ordering::Acquire);
        if total > 0 && new_done >= total {
            self.active.store(false, Ordering::Release);
        }
        new_done
    }

    /// Marks the pass finished (hides the HUD).
    pub fn finish(&self) {
        self.active.store(false, Ordering::Release);
    }

    /// Signals background workers to stop cleanly and hides the HUD.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.active.store(false, Ordering::Release);
    }

    /// Whether shutdown has been requested.
    pub fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Reads a consistent-enough lock-free snapshot for per-frame HUD rendering.
    pub fn snapshot(&self) -> PrecompileSnapshot {
        let active = self.active.load(Ordering::Acquire);
        let total = self.total.load(Ordering::Acquire);
        let done = self.done.load(Ordering::Acquire).min(total);
        PrecompileSnapshot { done, total, active }
    }

    /// Returns the current HUD label if precompilation is active and incomplete.
    pub fn current_label(&self) -> Option<String> {
        self.snapshot().label()
    }
}

impl Default for PrecompileStatus {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL: PrecompileStatus = PrecompileStatus::new();

/// Process-wide background shader precompilation status.
pub fn global() -> &'static PrecompileStatus {
    &GLOBAL
}

/// Lock-free snapshot of the process-wide precompilation status.
pub fn snapshot() -> PrecompileSnapshot {
    GLOBAL.snapshot()
}

/// Current HUD label if precompilation is active and incomplete, else `None`.
pub fn current_label() -> Option<String> {
    GLOBAL.current_label()
}

/// Requests clean shutdown of the process-wide background precompiler.
pub fn request_stop() {
    GLOBAL.request_stop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_label_handles_zero_mid_complete_and_overflow() {
        let _serial = crate::test_serial::lock();
        assert_eq!(format_label(0, 0), "Precompiling 0 of 0 shaders | 0%");
        assert_eq!(
            format_label(2, 24_291),
            "Precompiling 2 of 24291 shaders | 0%"
        );
        assert_eq!(
            format_label(243, 24_291),
            "Precompiling 243 of 24291 shaders | 1%"
        );
        assert_eq!(
            format_label(12_146, 24_291),
            "Precompiling 12146 of 24291 shaders | 50%"
        );
        assert_eq!(
            format_label(24_291, 24_291),
            "Precompiling 24291 of 24291 shaders | 100%"
        );
        assert_eq!(
            format_label(30_000, 24_291),
            "Precompiling 30000 of 24291 shaders | 100%"
        );
    }

    #[test]
    fn status_transitions_show_while_incomplete_and_hide_on_completion_or_stop() {
        let _serial = crate::test_serial::lock();
        let status = PrecompileStatus::new();
        assert!(!status.snapshot().is_visible());
        assert_eq!(status.current_label(), None);

        // Zero total stays hidden.
        status.begin(0);
        assert!(!status.snapshot().is_visible());
        assert_eq!(status.current_label(), None);

        // Active pass shows progress and updates atomically.
        status.begin(200);
        assert!(status.snapshot().is_visible());
        assert_eq!(
            status.current_label().as_deref(),
            Some("Precompiling 0 of 200 shaders | 0%")
        );

        assert_eq!(status.advance(50), 50);
        assert_eq!(
            status.current_label().as_deref(),
            Some("Precompiling 50 of 200 shaders | 25%")
        );

        // Reaching total hides automatically.
        assert_eq!(status.advance(150), 200);
        assert!(!status.snapshot().is_visible());
        assert_eq!(status.current_label(), None);

        // Restarting then requesting stop hides immediately and sets stop flag.
        status.begin(100);
        assert!(status.snapshot().is_visible());
        assert!(!status.stop_requested());
        status.request_stop();
        assert!(status.stop_requested());
        assert!(!status.snapshot().is_visible());
        assert_eq!(status.current_label(), None);
    }
}
