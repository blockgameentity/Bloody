//! Where a soak writes its screenshot and reads its own RSS: the small pure
//! helpers `soak_run` ends with, kept apart so the run engine stays under the
//! file cap.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::cli::Options;

/// The directory a `--screenshot` writes into: `--screenshot-dir` when given,
/// and the run's own `--out` otherwise.
pub(crate) fn screenshot_dir(options: &Options) -> std::ffi::OsString {
    options
        .screenshot_dir
        .clone()
        .map(std::ffi::OsString::from)
        .unwrap_or_else(|| options.out.clone().into_os_string())
}

/// The file a `--screenshot` wrote, from the flag and the directory it was
/// given: the child names it `current.png`, in `--screenshot-dir` or beside the
/// report (`VICTORY_SCREENSHOT_DIR` default).
pub(crate) fn screenshot_file(options: &Options) -> Option<PathBuf> {
    options.screenshot.as_ref()?;
    let path = PathBuf::from(screenshot_dir(options)).join("current.png");
    path.exists().then_some(path)
}


pub(crate) fn resident() -> u64 {
    memory_stats::memory_stats()
        .map(|stats| stats.physical_mem as u64)
        .unwrap_or(0)
}


/// Every per-run file a soak writes, so two runs of one `--repeat` never share
/// one (the child appends, and the run is ended with SIGKILL: a file left by an
/// earlier run would make two runs one file).
pub(crate) struct RunPaths {
    pub(crate) pipeline_stats: PathBuf,
    pub(crate) gpu_stats: PathBuf,
    pub(crate) counters: PathBuf,
    pub(crate) window_stats: PathBuf,
    pub(crate) device_fault: PathBuf,
    /// The range probe's pass list (`VICTORY_RANGE_PROBE`): the child's frame
    /// dump records a frame's passes, so the switch carries a path and the
    /// report renders the table. No reduction runs -- no device half answers --
    /// and every row of that table therefore reads `not probed`.
    pub(crate) range_probe: Option<PathBuf>,
    /// The title's own deltas (`--trace-dt`, PLAN §24 Physics): one
    /// `<frame> <dt_ns>` line per frame the title derived its frame time from.
    /// The per-run path is what the run's report reads back, like
    /// `VICTORY_FRAME_DUMP`, so two runs of one `--repeat` never share a file.
    ///
    /// TODO(PLAN §24 Physics, child half): nothing writes this file yet. The
    /// emission belongs where the title's frame delta is derived -- the title
    /// clock that `VICTORY_FRAME_STEP` overrides (`victory_core::frame_clock`,
    /// read through `apps/victory/src/run.rs`) -- and it must write
    /// `"<frame> <dt_ns>\n"` per frame to the path in `VICTORY_TRACE_DT`, or do
    /// nothing when that variable is unset. Do not infer its shape from here:
    /// this half only reads what that code will write.
    pub(crate) trace_dt: Option<PathBuf>,
}

impl RunPaths {
    /// The paths for one run, each cleared so nothing from an earlier run into
    /// the same `--out` is read as this one's.
    pub(crate) fn new(options: &Options, attempt_id: u64, seq: u64) -> RunPaths {
        let fresh = |name: &str| {
            let path = options.out.join(name);
            let _ = std::fs::remove_file(&path);
            path
        };
        RunPaths {
            pipeline_stats: fresh(&format!("pipelines-{attempt_id}-{seq}.json")),
            gpu_stats: fresh(&format!("gpu-stats-{attempt_id}-{seq}.json")),
            counters: fresh(&format!("counters-{attempt_id}-{seq}.json")),
            window_stats: fresh(&format!("window-stats-{attempt_id}-{seq}.json")),
            device_fault: fresh(&format!("device-fault-{attempt_id}-{seq}.txt")),
            range_probe: crate::report_range_probe::asked()
                .then(|| fresh(&format!("range-probe-{attempt_id}-{seq}.txt"))),
            trace_dt: options
                .trace_dt
                .then(|| fresh(&format!("trace-dt-{attempt_id}-{seq}.txt"))),
        }
    }
}
