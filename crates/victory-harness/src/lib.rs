//! The soak harness as a library: the same modules the `victory-soak`
//! binary is built from, so a benchmark links the reader the soak really
//! uses instead of a copy of it (`benches/reader.rs`).

// `main.rs` keeps its own list: a binary reads as the CLI it is, and the two
// lists are the same module files either way.
pub mod bisect_blank;
pub mod bisect_hidden;
pub mod gpu_bisect;
pub mod gpu_guard;
pub mod gpu_strikes;
pub mod revision_bisect;
pub mod budget;
pub mod cli;
pub mod collector;
pub mod data_dir;
pub mod env_banner;
pub mod gpu_lines;
pub mod soak_paths;
pub mod kernel_fault;
pub mod revision;
pub mod procfs;
pub mod repeat;
pub mod report;
pub mod report_extra;
pub mod report_counters;
pub mod report_gpu;
pub mod report_window;
pub mod report_pipelines;
pub mod report_range_probe;
pub mod report_trace_dt;
pub mod run;
pub mod sample;
pub mod picture;
pub mod picture_diff;
pub mod picture_stats;
pub mod report_diff;
pub mod screenshot;
pub mod soak;
pub mod soak_run;
pub mod stacks_at;
pub mod stall_fmt;
pub mod vram;
pub mod vram_proc;
/// The headless setting to give a child (`1` by default unless caller exported
/// `VICTORY_HEADLESS`).
pub fn headless_setting() -> Option<String> {
    match std::env::var_os("VICTORY_HEADLESS") {
        Some(value) => Some(value.to_string_lossy().into_owned()),
        None => Some("1".to_owned()),
    }
}

/// Whether this process is running under the harness in headless mode.
#[allow(dead_code)]
pub fn headless() -> bool {
    std::env::var_os("VICTORY_HEADLESS").is_some_and(|v| v != "0")
}
