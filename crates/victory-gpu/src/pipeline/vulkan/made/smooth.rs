//! `VICTORY_PIPELINE_SMOOTH=1` (off): a bind that finds another thread in the middle of the same pipeline's *first* bind waits for it.
//!
//! The first bind of a prelinked pipeline publishes it on the binding thread (`super::super::prelink::consume`), some 12 us between
//! [`Slot::begin`] and [`Slot::set_result`]. A second recording thread in between used to record a bind of no pipeline, start a worker job for
//! the plain twin of a quad-masked one, and open a `pipeline-wait` of 0 ms (13 to 19 of the 14 to 20 waits of `r200-base`, `r200-rt-all`).
//! Now it waits at most [`LIMIT`], and only while the first thread serves the pipeline itself: once that hands the build to a worker
//! ([`Slot::hand_over`]) everybody goes on as before.
//!
//! It also keeps a pipeline a bind asked for, made by a worker and not bound since, as long as one that was bound (`cold_evict`), instead of
//! the short time of a speculative one. It is not pinned.
//!
//! Counters `pipeline_smooth.{waited,served,handed,late,longest_us,kept_asked}`.

use std::sync::atomic::{AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use victory_vulkan::stream::Command;

use super::super::super::cold_evict::Policy;
use super::Slot;

/// Longer than an inline link takes while it is allowed (a mean under 1 ms); a thread that lost its core for longer is not waited for.
const LIMIT: Duration = Duration::from_millis(2);

static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const NAMES: [&str; 6] = ["waited", "served", "handed", "late", "longest_us", "kept_asked"];

fn asked(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "off" | "false"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var("VICTORY_PIPELINE_SMOOTH").ok().as_deref());
        if on {
            crate::counters::register_provider(|out| {
                for (name, v) in NAMES.iter().zip(&COUNTS) {
                    out.push((format!("pipeline_smooth.{name}"), v.load(Relaxed)));
                }
            });
        }
        on
    })
}

impl Slot {
    /// The thread that began the build leaves it to a worker: nobody waits for that thread any more.
    pub(in super::super) fn hand_over(&self) {
        let _done = self.done.lock();
        self.handed.store(true, Ordering::Release);
        self.finished.notify_all();
    }

    /// For a bind that lost [`Slot::begin`]: the bind command once the winner has published it (`Some(None)` = refused).
    /// `None`: a worker has the build, it took too long, or the switch is off.
    pub(in super::super) fn join_first_bind(&self) -> Option<Option<Command>> {
        if !enabled() {
            return None;
        }
        self.join_within(LIMIT);
        self.ready_command()
    }

    /// Waits until the slot is made or handed over; `true` when it is made.
    pub(super) fn join_within(&self, limit: Duration) -> bool {
        // Not started: a refusal waits out its backoff, and nobody is at it.
        if self.is_finished() || self.handed.load(Ordering::Acquire) || !self.started.load(Ordering::Acquire) {
            return self.is_finished();
        }
        COUNTS[0].fetch_add(1, Relaxed);
        let began = Instant::now();
        let mut done = self.done.lock();
        let mut late = false;
        while !*done && !late && !self.is_finished() && !self.handed.load(Ordering::Acquire) {
            late = self.finished.wait_until(&mut done, began + limit).timed_out();
        }
        let made = self.is_finished();
        let handed = self.handed.load(Ordering::Acquire);
        if !made && !handed && late {
            // Once a build: the binds of later draws do not pay it again.
            self.handed.store(true, Ordering::Release);
        }
        drop(done);
        COUNTS[if made { 1 } else if handed { 2 } else { 3 }].fetch_add(1, Relaxed);
        COUNTS[4].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
        made
    }

    /// `Policy::is_cold_with_backoff` for this slot's pipeline.
    pub(super) fn is_cold(&self, policy: Policy) -> bool {
        self.is_cold_when(policy, enabled())
    }

    pub(super) fn is_cold_when(&self, policy: Policy, smooth: bool) -> bool {
        let (frame, ms) = (self.last_used_frame.load(Ordering::Acquire), self.last_used_ms.load(Ordering::Acquire));
        let (bound, reloads) = (self.ever_bound.load(Ordering::Acquire), self.reload_count.load(Ordering::Acquire));
        if !policy.is_cold_with_backoff(frame, ms, bound, reloads) {
            return false;
        }
        // Both rules: only the never-bound one counts from the first world frame.
        if smooth && !bound && !policy.is_cold_with_backoff(frame, ms, true, reloads) {
            COUNTS[5].fetch_add(1, Relaxed);
            return false;
        }
        true
    }
}

/// Drop guard that releases [`Slot::wait`] callers when a compile finishes or unwinds.
pub(in super::super) struct Complete(pub(super) Arc<Slot>);

impl Drop for Complete {
    fn drop(&mut self) {
        let mut done = self.0.done.lock();
        *done = true;
        self.0.open.end();
        self.0.finished.notify_all();
    }
}

#[cfg(test)]
#[path = "smooth_tests.rs"]
mod tests;
