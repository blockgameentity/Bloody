//! The Linux platform layer's portable core.
//!
//! The internals stay platform-independent: `victory-loader` and
//! `victory-hle` are the Windows platform under title code, and nothing here
//! is compiled into them. What lives in this crate is the part of a Linux
//! layer that is not itself a syscall — where a reservation may start, which
//! pages are committed, how far a run of like pages extends, what a fault
//! says, which blocks the GPU side guarded — so it is decided once, tested on
//! any host, and the syscall wrappers in [`sys`] only carry it out.
//!
//! * [`blob`]: a cache entry stored compressed, with the length checked
//!   before it is decoded.
//! * [`region`]: the table behind `VirtualAlloc`, `VirtualFree`,
//!   `VirtualProtect` and `VirtualQuery`.
//! * [`fault`]: faults from a signal handler to an exception, and the blocks
//!   a copy of title memory was made read-only in.
//! * [`map`]: a file mapped read-only instead of copied.
//! * [`image`]: a PE header read straight out of such a mapping.
//! * [`timing`]: frame and fault latencies as percentiles.
//! * [`scratch`]: per-program scratch with no per-object free.
//! * [`sys`]: the Linux bindings themselves, absent on other hosts.

pub mod blob;
pub mod fault;
pub mod image;
pub mod map;
pub mod region;
pub mod scratch;
pub mod timing;

#[cfg(target_os = "linux")]
pub mod sys;

pub use blob::{Blob, BlobError};
pub use fault::{Fault, Guards};
pub use map::Mapped;
pub use region::{BasicInformation, RegionError, Table};
pub use scratch::Scratch;
pub use timing::FrameTimes;
