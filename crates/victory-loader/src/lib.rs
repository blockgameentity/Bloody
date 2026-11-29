//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2 CPU, so
//! the machine code needs no translation. What differs is the platform
//! underneath, and this crate is the *portable* half of it:
//!
//! 1. [`prepare()`] a lightly patched copy of the image: mark it as a DLL,
//!    remove its entry point and import directory, detach its TLS callbacks, so
//!    a platform loader maps it and relocates it but runs none of its code;
//! 2. [`resolve`] every import ourselves, against our runtime (`victory-hle`),
//!    the host, or the title's own DLLs;
//! 3. [`frame_rate`] patches for the title's own limiter, and [`publish`] for
//!    derived files.
//!
//! The platform half — loading that copy as a real module so debuggers and
//! crash dumps see it, catching the title's faults, watching its threads,
//! giving its static TLS somewhere to live, emulating the console's own
//! instructions — is `victory-windows` on Windows and `victory-linux` on Linux.
//! Neither is a dependency of this crate, so this compiles and tests on any
//! host.

pub mod frame_rate;
pub mod prepare;
pub mod resolve;

pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
