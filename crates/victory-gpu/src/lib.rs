//! The console's D3D12.X command streams and GPU memory, recorded onto Vulkan.
//!
//! There is one host graphics target — Vulkan, with SPIR-V shaders — on every
//! host (decision 0004). This crate is the half that faces the *title*: it
//! implements the D3D12.X objects and methods a console title calls, and what
//! it does with them is record Vulkan. The D3D12 names here are the title's
//! API, not a host backend, which is why most of this crate is portable and
//! why none of it should end up calling into host D3D12.
//!
//! That is what the `#[cfg(windows)]` still marks, and it is a statement about
//! the *port's progress*, not about Windows: those modules call the host
//! D3D12 that `victory-vulkan` has not replaced yet. They are Windows-gated
//! only because a D3D12 call cannot be linked anywhere else — the target is for
//! them to be deleted, not ported to Windows. A module that grows a
//! `victory_vulkan` call in place of its `ID3D12*` one leaves the gate.
//!
//! **Vulkan is first.** The D3D12.X command stream itself (`descriptor`,
//! `device`, `list`, `queue`, `resource`, `root`, `signature`, `pipeline`) is
//! the console's model and stays; what goes away is *host D3D12* underneath it.
//! The replacement is `victory-vulkan`, which takes the same stream and records
//! it as Vulkan commands. So this crate is a reference for that port and the
//! thing a Windows run uses meanwhile — not a second backend anyone has to
//! maintain forever.
//!
//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod held;
mod fence_serial;
mod buffer_dump;
mod gpu_time;
mod import_dedup;
mod isolator;
mod maps;
pub use maps::{Probe as ReadableProbe, set_title_memory_readable};
#[cfg(target_os = "linux")]
mod phys;
#[cfg(target_os = "linux")]
pub use phys::{PhysRun, prewarm_physical_backing, set_title_memory_runs};
pub mod alloc_probe;
pub mod counters;
pub mod console;
pub mod descriptor;
pub mod device;
#[cfg(target_arch = "x86_64")]
pub mod dxr;
#[cfg(target_arch = "x86_64")]
mod dxr_bounds;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod hazard;
pub(crate) mod frame_dump;
pub(crate) mod shader_traits;
pub(crate) mod indirect_audit;
mod taint;
mod devmem;
// Not gated: this is bookkeeping about which round of the heaps' records a
// submission needs — two atomics and a thread-local — and it does not call
// the host at all. It was gated because its neighbours were.
mod heap_marks;
// The real host layer on Windows; anywhere else a stub that reports "no host
// device", so the portable half of this crate compiles and its tests run.
#[path = "host/absent.rs"]
mod host;
/// Whether the portable overlay settings menu is open: the title gets no
/// keyboard or gamepad input while shown (read by `victory-hle`).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
mod mesh_fallback;
pub mod list;
pub mod object;
pub mod pipeline;
// The console's command stream recorded onto Vulkan: a list is a stream of
// commands, and a queue replays it into a `victory_vulkan` command buffer.
// Not gated: nothing in it calls host D3D12, which is the point of it.
pub mod record;
mod framecap;
mod table_watch;
pub mod framereplay;
// Deliberately not `cfg(windows)`: this is byte arithmetic on the title's own
// vertex data, with no host API in it, so it compiles and its tests run on
// every target. It is the first module of this crate to leave the Windows
// gate, and the shape the rest follow — pure work out, host work stays.
mod primitive;
pub mod query;
pub mod queue;
// The switch and the device seam of a NaN/Inf range probe
// (`VICTORY_RANGE_PROBE`); the classification and the report it feeds are
// portable and live in `victory_formats::range_probe`. Nothing calls it.
pub mod range_probe;
pub mod resource;
pub mod root;
// A title texture on this target's Vulkan device: the image a native
// rendering pass will name. Not gated: it is `victory_vulkan`'s device and
// `victory_shader`'s translation, neither of which is host D3D12.
pub mod screenshot;
mod settled;
pub mod target;
pub mod window;
mod root_portable;
#[cfg(test)]
mod mesh_probe_tests;
pub mod signature;

/// The portable half of [`streamline`]: which DLSS mode a render and output
/// size call for, and the FidelityFX mode of the same ratio. Nothing here
/// calls NVIDIA's library, so it is what a host that will never load it can
/// still name — the app's 1440p patch writes a title's renderer from it.
#[path = "streamline/mod_portable.rs"]
pub mod streamline;
pub mod ngx;
mod switch;
// The D3D12 state translation checked against the console's own tables: tests
// only, no code.
#[cfg(test)]
mod state_conformance;
pub mod remap;
mod args_snap;
mod texcopy;
pub mod present_timeline;
pub mod screen;
pub mod timeline;

pub use host::{log_defrag_counters, on_failure};





/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Returns `true` once 3D world rendering pipelines have started compiling
/// (distinguishing front-end / title screens from live 3D gameplay with zero overhead).
pub fn world_frames_active() -> bool {
    pipeline::vulkan::made_count() >= 64
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Which screen the title's last presented frames showed (start screen, escape
/// menu, or neither): see [`screen`].
pub fn current_screen() -> screen::Screen {
    screen::current()
}

static WORLD_DRAWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A mesh-shader pipeline (the world's indirect draws) has been bound: the
/// first 3D-world frame is being recorded. Front-end screens never bind one.
pub fn world_drawn() -> bool {
    WORLD_DRAWN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Registers the title memory manager's answer to "every address that shows the
/// pages of `va..va+len`" (`VICTORY_DEVMEM`, which must protect every view).
pub fn set_title_memory_views(f: fn(u64, u64) -> Vec<(u64, u64)>) {
    devmem::set_views(f);
}

/// The SIGSEGV hook for `VICTORY_DEVMEM` (register with
/// `victory_loader::linux::devtrap::set`): `true` = the page is accessible again.
pub fn devmem_fault(address: u64) -> bool {
    devmem::fault(address)
}
