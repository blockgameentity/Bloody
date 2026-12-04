//! Shared plumbing for every VIctory crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`tune`]: hardware detection and the gate that keeps a tune on the
//!   hardware it was measured for.
//! * [`publish`]: writing a derived file into a shared cache without two
//!   copies of the runner truncating each other.
//! * [`arena`]: the glibc malloc-arena cap a run can ask for
//!   (`VICTORY_ARENA_MAX`, PLAN §16 P10).

/// `VICTORY_ARENA_MAX`: how many glibc malloc arenas this process may make.
pub mod arena;
pub mod config;
/// The title clock locked to presents (`VICTORY_FRAME_STEP`).
pub mod frame_clock;
pub mod hash;
pub mod logging;
pub mod profile;
/// A recorded session of inputs, and the mutations that reach a scenario
/// nobody wrote: the format a soak harness records and a title's input layer
/// replays.
pub mod scenario;
pub mod policy;
pub mod publish;
pub mod tune;

pub use config::Config;
pub use arena::limit_arenas;
pub use policy::{PolicyError, ensure_outside_repo};
