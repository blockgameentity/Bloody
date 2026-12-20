//! The platform under title code on Linux: what the Windows loader and
//! kernel give a title on Windows. See `docs/linux.md`.
//!
//! - [`image`]: mapping PE images, binding imports, entry points.
//! - [`teb`]: each thread's TEB at its GS base, the PEB, last error.
//! - [`thread`]: guest threads.
//! - [`fp_state`]: the floating-point state a guest thread starts in.
//! - [`tls`]: static TLS.
//! - [`seh`]: exception dispatch and unwinding ([`context`] the structures,
//!   [`signals`] faults to exceptions).
//! - [`vm`]: the region table behind `VirtualAlloc` and friends.
//! - [`watch`]: write watching for the GPU side's copies of title memory.
//! - [`watchpoints`]: `VICTORY_WATCH_WRITE` hardware write watchpoints (diagnostics).
//! - `stacks`: `VICTORY_STACKS` (diagnostics builds).

pub(crate) mod asm;
pub mod context;
mod emulate;
mod emulate_patch;
pub(crate) mod fault_dump;
mod fault_frames;
pub mod fp_state;
pub mod image;
pub mod probes;
pub mod seh;
pub mod signals;
pub mod stacks;
pub mod teb;
pub mod tee;
pub mod thread;
pub mod tls;
/// The x64 unwinder: the function-table registry and `RtlVirtualUnwind`,
/// which is what a title's own stack walk and its `throw` both use.
pub mod unwind;
pub mod vm;
pub mod devtrap;
pub mod vm_range;
pub mod watch;
pub mod watchpoints;
