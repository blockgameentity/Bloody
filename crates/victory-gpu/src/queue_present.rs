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

use crate::object::This;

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
            crate::isolator::on_present();
            crate::skin_alloc::on_present();
            crate::ab::presented(frame);
            crate::queue_timeline::presented(frame);
            let queue = this as usize;
            shared.xq().run_after(queue, move |_| {
                if let Some(shared) = crate::record::shared_if_open() {
                    shared.sync_present_compute_in_order(queue);
                }
                tail(frame, shown);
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
            tail(frame, shown);
        }
    }
    // Last: the one place `VICTORY_FREE_HOOKS` flips, between the title's frames.
    crate::free_hooks::on_present();
}

/// The part of a present that reads the finished frame.
fn tail(frame: u64, shown: Option<usize>) {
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
    // The window, when this run has one: the frame is blitted into its swapchain here, on the thread
    // that presents (the title's, or the release worker's with an async present), so a vsynced
    // present paces it.
    crate::window::on_present(frame, shown);
}
