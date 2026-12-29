//! The title's queues on one or two Vulkan lanes, ordered by its fences.
//!
//! The title submits on its own graphics and compute queues and orders them
//! with `Signal`/`Wait` on fences. With `VICTORY_ASYNC_COMPUTE=1` (off by
//! default) and a device with a second queue (a compute-only family, or a
//! second queue of the graphics family), eligible compute-queue submissions
//! run on the compute lane (`submit2::select_lane`); everything else, and every
//! device with one queue, stays on today's single graphics lane.
//!
//! [`model`] is the whole ordering logic, with no device in it: per-lane
//! timeline points, a title `Wait` mapped to a GPU timeline wait on the lane
//! that will run the work before the matching `Signal`, and a `Wait` whose
//! `Signal` has not been made yet *holding* that queue's later calls in a
//! backlog (never blocking a title thread) until the `Signal` or a CPU set
//! comes. [`live`] drives it for the process: the title's calls in, a release
//! worker issuing backlogs, polls of the held fences, counters.
//!
//! Gaps of the old bridge and where each is closed:
//! - **Wait before Signal**: held ([`model`]); the old bridge clamped the wait
//!   to whatever the other lane had issued, so work ran before its dependency.
//! - **Fence completion across both queues**: a `Signal` records a point on
//!   both lanes; with the compute lane on, the fence is told when the GPU has
//!   passed that point (`crate::fence_async`, `VICTORY_FENCE_ASYNC=0` = at the
//!   call), not at the call, because the slot wait no longer bounds what is in
//!   flight to one submission across both lanes.
//! - **Ring and slot reuse**: command buffer rings are per lane (their own
//!   timeline); the shared root-parameter ring stamps each slice with the lane
//!   and value of the submission that carried it, at issue
//!   (`victory_vulkan::slice_carry`, `crate::list::roots::carry`), skips
//!   slices whose carrier is still held, and waits on both lanes otherwise;
//!   `crate::remap` frees nothing a held list may name before the backlog has
//!   been issued ([`gate`], [`passed`]).
//! - **Image layouts and ownership**: images and the shared buffers are made
//!   `CONCURRENT` over the graphics and compute families when they differ
//!   (`victory_vulkan::image::description::image_sharing_families`,
//!   `Device::compute_sharing_families`), so no ownership transfer is ever
//!   needed (Pascal and RDNA alike); a second queue of the graphics family
//!   needs none either. Layouts are planned in issue order, and issue order is
//!   a linear extension of the GPU order the title's fences ask for (a
//!   dependent submission is held until its signal is issued), so a layout
//!   handed between lanes is planned in the order it runs. A compute-lane
//!   stream may only change the layout of images it writes (copies, clears:
//!   the title fences writes); `CopyImageToBuffer`, a read that moves its
//!   source to `GENERAL`, keeps a submission on the graphics lane.

mod batch;
mod drain;
mod dump_gate;
mod fuse;
mod live;
pub mod model;

pub(crate) use drain::{coalesce_live as drain_coalesce, wanted as drain_coalesce_wanted};
pub(crate) use fuse::{
    coalesce_live as fuse_coalesce, counts as fuse_counts, enabled as fuse_enabled,
    note_empty_skipped as note_fuse_empty_skipped, wanted as fuse_wanted,
};
pub use live::{Live, Publishing, async_on, async_present_on, batch_labels_on, counts, gate, holding, label_join_on, label_points_on, label_wait_on, oldest, passed, present_defer_on};
pub(crate) use live::{note_async_fast_empty, note_label_joined};

#[cfg(test)]
mod backlog_tests;
#[cfg(test)]
mod capture_tests;
#[cfg(test)]
mod drain_tests;
#[cfg(test)]
mod dual_tests;
#[cfg(test)]
mod fuse_tests;
#[cfg(test)]
mod label_join_tests;
#[cfg(test)]
mod label_tests;
#[cfg(test)]
mod look_ahead_tests;
#[cfg(test)]
mod merge_tests;
#[cfg(test)]
mod poll_tests;
#[cfg(test)]
mod sim;
#[cfg(test)]
mod sim_tests;

/// Whether queue `Wait`s may hold (`VICTORY_QUEUE_HOLDS`): on with the compute
/// lane (where it is needed for correctness), off on one lane unless asked for
/// (`=1`); `=0` forces them off everywhere (an A/B only).
pub fn holds_wanted(compute_lane: bool) -> bool {
    match std::env::var("VICTORY_QUEUE_HOLDS").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => compute_lane || crate::list::value_wait_hold(),
    }
}
