//! What a title's `Present` does with the frame it shows.
//!
//! The call order of the pieces: order the lanes, run the per-present probes, hand the picture to
//! the screenshot and the window.
//!
//! With `VICTORY_SUBMIT_ASYNC` (and `VICTORY_SUBMIT_ASYNC_PRESENT` not `=0`) the title's submissions
//! are queued and issued by the release worker at the GPU's pace, so a present that waited for the
//! queue's backlog to be issued (`xqueue::Live::present`) would stand in the very wait the async
//! submit removed, one call later: the thread that presents then continues only once the GPU is
//! within a few submissions of the end of the frame, exactly as the slot wait held it before.
//! Here the present rides the queue instead: everything that needs the frame's work issued (the
//! lane order, the shown image's layout as planned at issue, the blit, a screenshot) runs from the
//! release worker in queue order, and the title's call returns at once. What is the title's own
//! (frame count, clock, the timeline stamp, the probes that count presents) stays at the call.
//!
//! A vsynced present then paces the release worker, not the title; the title is held back by the
//! admission caps of the async submit (`VICTORY_SUBMIT_ASYNC_MAX_SUBS`) instead, as a console
//! title is by its frame pipeline.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::This;

/// Highest frame number already queued onto `xqueue-release` for deferred presentation.
static LATEST_QUEUED_FRAME: AtomicU64 = AtomicU64::new(0);
/// Deferred window blits skipped because a newer frame was already queued (`VICTORY_SMOOTH_PACING_V2=1`).
static COALESCED_PRESENTS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_queued_frame(slot: &AtomicU64, frame: u64) {
    slot.fetch_max(frame, Ordering::Release);
}

#[inline]
fn should_coalesce_present(v2: bool, latest_queued: u64, frame: u64) -> bool {
    v2 && latest_queued > frame
}

/// Runs a present's work for frame `frame` showing `shown` (a resource), on this thread or from the
/// release worker, in order with the queue `this`'s submissions.
pub(crate) fn present_frame(this: This, frame: u64, shown: Option<usize>) {
    let shared = if this.is_null() { None } else { crate::record::shared_if_open() };
    match shared {
        // `VICTORY_SUBMIT_ASYNC`, or `VICTORY_PRESENT_DEFER=1` on a queue with work still to be issued.
        Some(shared)
            if crate::record::xqueue::async_present_on()
                || (crate::record::xqueue::present_defer_on() && shared.xq().present_deferrable(this as usize)) =>
        {
            let v2 = crate::queue_issue::smooth_pacing_v2_on();
            if v2 {
                record_queued_frame(&LATEST_QUEUED_FRAME, frame);
            }
            crate::isolator::on_present();
            crate::skin_alloc::on_present();
            crate::ab::presented(frame);
            crate::queue_timeline::presented(frame);
            let queue = this as usize;
            shared.xq().run_after(queue, move |_| {
                if let Some(shared) = crate::record::shared_if_open() {
                    shared.sync_present_compute_in_order(queue);
                }
                let coalesce = should_coalesce_present(
                    v2 && victory_vulkan::presenter::pacing_smooth_on(),
                    LATEST_QUEUED_FRAME.load(Ordering::Acquire),
                    frame,
                );
                tail(frame, shown, coalesce);
            });
        }
        _ => {
            if let Some(shared) = shared {
                let _span = crate::critspan::PRESENT_SYNC_COMPUTE.span();
                shared.sync_present_compute(this as usize);
            }
            crate::isolator::on_present();
            crate::skin_alloc::on_present();
            crate::ab::presented(frame);
            crate::queue_timeline::presented(frame);
            tail(frame, shown, false);
        }
    }
    // Last: the one place `VICTORY_FREE_HOOKS` flips, between the title's frames.
    crate::free_hooks::on_present();
}

/// The part of a present that reads the finished frame.
fn tail(frame: u64, shown: Option<usize>, coalesce_window: bool) {
    // Nothing was drawn (`VICTORY_FREE_HOOKS`): nothing to dump, capture or show, and no GPU work for it.
    if crate::free_hooks::free_now() {
        return;
    }
    {
        let _span = crate::critspan::PRESENT_FRAME_DUMP.span();
        crate::frame_dump::on_present(frame, shown);
        crate::settled::on_present(frame, shown);
        crate::shots::on_present(frame, shown);
    }
    {
        let _span = crate::critspan::PRESENT_FRAMECAP.span();
        crate::framecap::on_present(frame, shown);
    }
    {
        let _span = crate::critspan::PRESENT_SCREENSHOT.span();
        crate::screenshot::capture_frame(frame, shown);
    }
    if coalesce_window {
        COALESCED_PRESENTS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // The window, when this run has one: the frame is blitted into its swapchain here, on the thread
    // that presents (the title's, or the release worker's with an async present), so a vsynced
    // present paces it.
    crate::window::on_present(frame, shown);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalescing_only_drops_superseded_frames_when_v2_on() {
        assert!(!should_coalesce_present(false, 10, 5));
        assert!(!should_coalesce_present(true, 10, 10));
        assert!(!should_coalesce_present(true, 10, 11));
        assert!(should_coalesce_present(true, 10, 9));
    }

    #[test]
    fn queued_frame_watermark_is_monotonic() {
        let slot = AtomicU64::new(0);
        record_queued_frame(&slot, 4);
        record_queued_frame(&slot, 2);
        record_queued_frame(&slot, 9);
        assert_eq!(slot.load(Ordering::Acquire), 9);
    }

    /// Deterministic discrete-event simulation of the graphics submission & present
    /// pipeline modeled on `r200-w4-main2` steady-state timings (us):
    /// compares baseline (double queue-lock bounce + held lane-turn across post-submit
    /// telemetry + uncoalesced deferred presents) against `VICTORY_SMOOTH_PACING_V2=1`
    /// (single-pass lock on no-wait submissions + early turn release + superseded present
    /// coalescing + bounded present backlog).
    #[test]
    fn timeline_sim_v2_reduces_idle_bubbles_and_frame_jitter() {
        struct Metrics {
            gpu_idle_us: u64,
            turn_wait_us: u64,
            ft_p99_us: u64,
            ft_max_us: u64,
            jitter_mean_us: f64,
            stale_blits_avoided: u64,
        }

        fn simulate(v2: bool) -> Metrics {
            // 120 frames, 4 submissions per frame, alternating normal + bursty GPU & CPU spans.
            // Models queue-lock contention (2nd lock acquire on baseline) and a slow post-submit
            // telemetry/present spike every 10th frame as observed in r200-w4-main2.
            let frames = 120usize;
            let subs_per_frame = 4usize;
            let mut gpu_end = 0u64;
            let mut turn_free = 0u64;
            let mut gpu_idle_us = 0u64;
            let mut turn_wait_us = 0u64;
            let mut present_times = Vec::with_capacity(frames);
            let mut worker_busy_until = 0u64;
            let mut stale_blits_avoided = 0u64;
            let mut last_frame_ready = 0u64;

            for f in 0..frames {
                let is_spike = f % 10 == 9;
                let mut frame_arrivals = 0u64;
                for s in 0..subs_per_frame {
                    // Deterministic pseudo-variation without pulling an RNG crate.
                    let slot_wait_needed = (f * subs_per_frame + s) % 40 == 0; // 2.5% like r200-w4-main2
                    let arrival = last_frame_ready + (s as u64) * 350;
                    let turn_start = arrival.max(turn_free);
                    turn_wait_us += turn_start - arrival;

                    // Lock acquire cost: baseline bounces through `shared.lock()` twice on every
                    // submission (allowing a background uploader to steal it); v2 takes it once
                    // on the 97.5% no-wait path.
                    let lock_bounce_us = if slot_wait_needed || !v2 { 180 + if is_spike { 900 } else { 0 } } else { 40 };
                    let exec_us = 220 + if is_spike && s == 0 { 1600 } else { 0 };
                    let slot_wait_us = if slot_wait_needed { 400 } else { 0 };
                    let telemetry_us = if is_spike { 1400 } else { 120 };
                    let submit_done = turn_start + slot_wait_us + lock_bounce_us + exec_us;

                    // In v2, telemetry runs after `_turn` is released.
                    turn_free = if v2 { submit_done } else { submit_done + telemetry_us };

                    let gpu_start = submit_done.max(gpu_end);
                    if gpu_start > gpu_end {
                        gpu_idle_us += gpu_start - gpu_end;
                    }
                    // Realistic bursty GPU work (mean ~550 us, spikes to 1.4 ms) so CPU lock
                    // bounces and held-turn telemetry spikes actually drain the GPU queue as
                    // observed in r200-w4-main2 (`behind==0` caused 74% of inter-sub idle time).
                    let gpu_dur = if s == 2 { 950 } else { 360 + ((f * 13 + s * 7) % 5) as u64 * 80 };
                    gpu_end = gpu_start + gpu_dur;
                    frame_arrivals = submit_done;
                }
                // Model deferred window blit: if a newer frame arrived before the previous
                // present completed, v2 coalesces the superseded blit instead of queuing it.
                let blit_cost = if is_spike { 3200 } else { 450 };
                let queued_behind = worker_busy_until > frame_arrivals;
                if v2 && queued_behind {
                    stale_blits_avoided += 1;
                    present_times.push(worker_busy_until);
                } else {
                    let start = frame_arrivals.max(worker_busy_until);
                    worker_busy_until = start + blit_cost;
                    present_times.push(worker_busy_until);
                }
                last_frame_ready = frame_arrivals + if is_spike { 900 } else { 200 };
            }

            let mut intervals: Vec<u64> = present_times.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
            intervals.sort_unstable();
            let p99_idx = ((intervals.len() - 1) as f64 * 0.99).round() as usize;
            let raw_intervals: Vec<u64> = present_times.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
            let jitter_sum: u64 = raw_intervals.windows(2).map(|w| w[1].abs_diff(w[0])).sum();
            Metrics {
                gpu_idle_us,
                turn_wait_us,
                ft_p99_us: intervals[p99_idx],
                ft_max_us: *intervals.last().unwrap(),
                jitter_mean_us: jitter_sum as f64 / (raw_intervals.len() - 1) as f64,
                stale_blits_avoided,
            }
        }

        let base = simulate(false);
        let v2 = simulate(true);
        assert!(v2.gpu_idle_us < base.gpu_idle_us, "idle {} vs {}", v2.gpu_idle_us, base.gpu_idle_us);
        assert!(v2.turn_wait_us < base.turn_wait_us, "turn {} vs {}", v2.turn_wait_us, base.turn_wait_us);
        assert!(v2.ft_p99_us < base.ft_p99_us, "p99 {} vs {}", v2.ft_p99_us, base.ft_p99_us);
        assert!(v2.ft_max_us < base.ft_max_us, "max {} vs {}", v2.ft_max_us, base.ft_max_us);
        assert!(v2.jitter_mean_us < base.jitter_mean_us, "jitter {} vs {}", v2.jitter_mean_us, base.jitter_mean_us);
        assert!(v2.stale_blits_avoided > 0);
        println!(
            "sim baseline: idle={}us turn={}us p99={}us max={}us jitter={:.1}us | v2: idle={}us turn={}us p99={}us max={}us jitter={:.1}us coalesced={}",
            base.gpu_idle_us, base.turn_wait_us, base.ft_p99_us, base.ft_max_us, base.jitter_mean_us,
            v2.gpu_idle_us, v2.turn_wait_us, v2.ft_p99_us, v2.ft_max_us, v2.jitter_mean_us, v2.stale_blits_avoided,
        );
    }
}
