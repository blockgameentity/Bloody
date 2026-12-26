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

/// Paired A/B measurements inside one game load.
pub mod ab;
/// `VICTORY_ARENA_MAX`: how many glibc malloc arenas this process may make.
pub mod arena;
pub mod heap_sample;
/// `VICTORY_HUGE_TABLES=1`: hot tables on 2 MiB pages.
pub mod huge;
pub mod thp;
/// Resident, free and never-touched bytes of the allocator, from its page list and the kernel's.
pub mod heap_walk;
/// `VICTORY_HOST_SLIM` (default on): the cuts of our own host memory.
pub mod slim;
pub mod config;
/// `VICTORY_CRIT_PATH=1`: the critical-path event recorder and its file format.
pub mod critpath;
/// `VICTORY_MMAP_CENSUS=1`: who holds the address-space lock while the others queue.
pub mod mmap_census;
/// The title clock locked to presents (`VICTORY_FRAME_STEP`).
pub mod frame_clock;
/// The same from the first world frame on (`VICTORY_FRAME_CLOCK`).
pub mod world_clock;
/// `--shots` and `--dump-at w:`: moments after the first world frame.
pub mod shots;
pub mod guest_pin;
pub mod hash;
/// `VICTORY_HOOK_PMC=1`: hardware counters around sampled record hooks.
pub mod hook_pmc;
pub mod helper_cpus;
/// A job's memory from its cgroup, without holding its address-space lock.
pub mod job_memory;
pub mod logging;
/// O4: AVX2 non-temporal streaming copy for bulk staging/DirectStorage writes.
pub mod nt_copy;
/// Page-cache drops of read-once data and the cgroup memory charge (`VICTORY_DROP_READ_CACHE`).
pub mod pagecache;
/// `VICTORY_OUTPUT=WxH`: the output size asked for, and the one `WxH` parser.
pub mod output;
/// O0.2: Lock-free Perfetto / Chrome Trace Event exporter (`VICTORY_TRACE_EXPORT`).
pub mod perfetto;
pub mod policy;
pub mod profile;
pub mod publish;
/// A recorded session of inputs, and the mutations that reach a scenario
/// nobody wrote: the format a soak harness records and a title's input layer
/// replays.
pub mod scenario;
/// O3: Hybrid P-core / E-core topology detection and background worker pinning.
pub mod compile_boost;
#[cfg(windows)]
mod compile_boost_win;
pub mod topology;
pub mod tune;
/// Windows CPU sets and soft thread placement (the host half of `topology`).
#[cfg(windows)]
pub mod winhost;

pub use arena::limit_arenas;
pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
