//! The soak harness as a library: the same modules the `victory-soak`
//! binary is built from, so a benchmark links the reader the soak really
//! uses instead of a copy of it (`benches/reader.rs`).

// `main.rs` keeps its own list: a binary reads as the CLI it is, and the two
// lists are the same module files either way.
pub mod ab_live;
pub mod ab_fixed_work;
pub mod ab_report;
pub mod ab_sides;
pub mod bisect_blank;
pub mod bisect_hidden;
pub mod bisect_world;
pub mod budget;
pub mod cli;
pub mod frame_capture;
pub mod frame_dump_digest;
pub mod collector;
pub mod contact_sheet;
pub mod data_dir;
pub mod draw_stats;
pub mod warm_parts;
pub mod env_banner;
pub mod gpu_bisect;
pub mod gpu_guard;
pub mod gpu_lines;
pub mod gpu_strikes;
pub mod hot_pipelines;
pub mod inrun;
pub mod inrun_base;
pub mod inrun_report;
pub mod inrun_total;
pub mod host_notes;
pub mod hot_shaders;
pub mod idle_probe;
pub mod lit_clock;
pub mod pending_at;
pub mod recent_book;
pub mod report_waits;
pub mod profile_fold;
pub mod guest_images;
pub mod profiler;
pub mod vram_watch;
pub mod gpu_clocks;
pub mod ab_misses;
pub mod milestones;
pub mod null_binds;
pub mod milestones_report;
pub mod kernel_events;
pub mod kernel_fault;
pub mod footprint;
pub mod footprint_driver;
pub mod footprint_vram;
pub mod free_hooks;
pub mod lit_shown;
pub mod lit_world;
pub mod pass_channels;
pub mod srv_mapping;
pub mod rereport;
pub mod rereport_perf;
pub mod history;
pub mod pipe_key;
pub mod placement;
pub mod placement_used;
pub mod placement_views;
pub mod report_score;
pub mod cache_state;
pub mod critpath;
pub mod score_valid;
pub mod scoreboard;
pub mod tax;
pub mod tax_find;
pub mod tax_native;
pub mod tax_spirv;
pub mod perf;
pub mod perf_frame;
pub mod perf_host;
pub mod perf_memory;
pub mod perf_pmc;
pub mod perf_log;
pub mod perf_mode;
pub mod perf_tail;
pub mod perf_world;
pub mod queue_timeline;
pub mod scene;
pub mod thread_cpu;
pub mod picture;
pub mod picture_diff;
pub mod picture_stats;
pub mod shown_dumps;
pub mod world_clock;
pub mod procfs;
pub mod pss_clock;
pub mod ptrace_frames;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod ptrace_stop;
pub mod repeat;
pub mod report;
pub mod report_text;
pub mod report_gates;
pub mod report_json;
pub mod report_header;
pub mod report_counters;
pub mod report_hazards;
pub mod report_dxr;
pub mod report_work;
pub mod report_diff;
pub mod report_extra;
pub mod report_gpu;
pub mod report_pipelines;
pub mod shader_times;
pub mod report_progress;
pub mod report_range_probe;
pub mod report_stuck;
pub mod report_trace_dt;
pub mod report_triage;
pub mod report_window;
pub mod revision;
pub mod revision_bisect;
pub mod run;
pub mod sample;
pub mod screenshot;
pub mod soak;
pub mod soak_paths;
pub mod soak_run;
pub mod soak_setup;
pub mod stacks_at;
pub mod stall_fmt;
pub mod vram;
pub mod vram_proc;
pub mod warm;
#[cfg(windows)]
pub mod winhost;
pub mod zero_pass_triage;
pub mod blocker;
pub mod blocker_parse;
pub mod warm_auto;
pub mod warm_stall;
pub mod interrupt;
pub mod gpu_lock;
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
#[cfg(test)]
mod milestones_tests;
