#![cfg(windows)]
//! Everything that only makes sense on Windows.
//!
//! `victory-loader` is the portable half of running a title: a prepared copy of
//! its image, the import binding, the resolver. This crate is the half that
//! talks to Windows — loading that copy as a real module so debuggers and crash
//! dumps see it, catching the title's faults and naming the code, watching its
//! threads, giving its static TLS somewhere to live, and emulating the
//! instructions only the console's CPU has.
//!
//! Splitting them is what keeps the internals platform-independent: the
//! portable crates build and test on any host, and the two platform crates are
//! the only ones that cannot. A Linux run supplies its own platform crate —
//! `victory-linux` — and nothing above it changes.
//!
//! The graphics stack is not here. A title's shaders are translated to SPIR-V
//! and drawn through Vulkan on both Windows and Linux, so there is one shader
//! path and it lives in `victory-shaders` and `victory-vulkan`. What is
//! Windows-only is the platform under the title's code, not what it draws with.

pub mod console_insn;
pub mod crash;
pub mod devtrap;
pub(crate) mod hits;
#[cfg(feature = "diagnostics")]
pub mod profile;
#[cfg(feature = "diagnostics")]
pub mod stacks;
pub mod probes;
pub mod threads;
pub mod tune;
pub mod tls;
pub mod windows;
pub mod watchpoints;
pub mod write_sites;

#[cfg(feature = "diagnostics")]
pub use crash::save_on_crash;
pub use crash::{locate, report_crashes, report_unhandled};
pub use victory_loader::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, UnimplementedPolicy, log_crash, log_crashes_to,
    note_title_output, unimplemented_call_count,
};
#[cfg(feature = "diagnostics")]
pub use profile::profile_on_schedule;
#[cfg(feature = "diagnostics")]
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
pub use threads::disable_thread_calls;
pub use windows::{
    BindReport, LoadedImage, MissingImport, WithTitleDlls, load, load_title_dll, load_title_dlls,
};
