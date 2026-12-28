//! A whole-frame dependency graph over recorded command streams, and the
//! stream-level savings it proves (`VICTORY_BARRIER_ELIDE`). CPU-only: built
//! from a frame capture or a recorded [`crate::stream::Stream`], no device.
//!
//! - [`graph`]: passes, dispatches, copies and clears with the images each
//!   reads and writes (shader images through [`graph::Shaders`]).
//! - [`capture_shaders`]: shader images from a capture's root tables and slot
//!   tables (an approximation, stated there).
//! - [`analysis`]: dead work, layout round trips, compute free to overlap
//!   graphics, L2-sized producer -> consumer handoffs.
//! - [`stages`]: stage/access masks as sets, and the stages a command runs in.
//! - [`elide`]: title barriers an earlier barrier already provides
//!   (`VICTORY_BARRIER_ELIDE=1`, used by `Stream::record`).
//! - [`spirv_scan`]: whether a module can touch an image at all.
//!
//! The bs3 numbers: `VICTORY_GRAPH_CAPTURE=<frame.vcap> cargo nextest run -p
//! victory-vulkan frame_graph::capture_tests --run-ignored all --no-capture`.

#[cfg(test)]
mod barrier_census;
pub mod analysis;
mod batch;
pub mod capture_shaders;
pub mod elide;
mod elide_blood;
pub mod graph;
pub mod spirv_scan;
pub mod stages;
pub mod verify;

#[cfg(test)]
mod capture_tests;
#[cfg(test)]
mod tests;
