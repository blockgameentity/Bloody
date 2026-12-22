//! Single-run reports, diagnosis hints, progression metrics, and JSON output.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;

use crate::gpu_lines::GpuSummary;
use crate::sample;
#[path = "report_refusals.rs"]
mod report_refusals;
pub use report_refusals::Refusals;

pub use crate::report_text::{contains_uncoloured, json_list, json_quoted, strip_ansi, strip_ansi_into};

/// What a single `--watch` target observed while the child ran.
#[derive(Clone, Debug)]
pub struct WatchReport {
    pub spec: String,
    pub address: Option<u64>,
    pub mapping: Option<String>,
    pub words: Vec<u64>,
}

/// Bring-up progression counters extracted from the child's output and trace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub imports_bound: u64,
    pub tls_callbacks: u64,
    pub hle_calls: u64,
    pub time_to_fault_ms: Option<u64>,
}

impl Progress {
    pub fn from_output(
        tail: &VecDeque<String>,
        log: Option<&Path>,
        trace_file: Option<&Path>,
        ran: Duration,
        crashed: bool,
    ) -> Self {
        let mut imports_bound = 0u64;
        let mut logged_imports = 0u64;
        let mut tls_callbacks = 0u64;
        for raw in tail {
            let line = strip_ansi(raw);
            let trimmed = line.trim();
            if let Some(n) = crate::report_extra::imports_on_line(trimmed) {
                logged_imports += n;
            }
            if let Some(rest) = trimmed.strip_prefix("bound ") {
                if let Some((_, counts)) = rest.split_once(':') {
                    for part in counts.split(',') {
                        let mut toks = part.split_whitespace();
                        if let (Some(num), Some(kind)) = (toks.next(), toks.next())
                            && matches!(kind, "hle" | "host" | "title")
                            && let Ok(n) = num.parse::<u64>()
                        {
                            imports_bound += n;
                        }
                    }
                }
            }
            if trimmed.contains("tls callback") && trimmed.contains("returned") {
                tls_callbacks += 1;
            }
        }
        // The `bound <image>: N hle, N host, N title` lines (stdout) are the
        // whole count; once a noisy run pushed them out of the 2,000-line
        // tail the report said 0. Then the loader's `imports bound hle= host=`
        // lines stand in, from the whole log (title-to-title imports are
        // not in those).
        if imports_bound == 0 {
            imports_bound = match log {
                Some(path) => crate::report_extra::imports_in_log(path),
                None => logged_imports,
            };
        }
        let hle_calls = trace_file
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|text| text.lines().filter(|l| !l.trim().is_empty()).count() as u64)
            .unwrap_or(0);
        let time_to_fault_ms = if crashed {
            Some(ran.as_millis() as u64)
        } else {
            None
        };
        Progress {
            imports_bound,
            tls_callbacks,
            hle_calls,
            time_to_fault_ms,
        }
    }
}

/// What the harness saw in one run.
pub struct Report {
    pub ran: Duration,
    pub status: Option<std::process::ExitStatus>,
    pub crashed: bool,
    pub tail: VecDeque<String>,
    pub stalled: bool,
    pub stall_kind: String,
    pub waiting_in: String,
    pub waiting_threads: Vec<String>,
    pub stall_stacks: Vec<String>,
    /// `--stacks-at`: the dumps and which title threads did not move.
    pub stacks_at: Vec<String>,
    pub stopped: Option<&'static str>,
    pub passed_early: bool,
    pub rss_start: u64,
    pub rss_end: u64,
    pub rss_peak: u64,
    pub pss_start: u64,
    pub pss_end: u64,
    pub pss_peak: u64,
    /// The run's own VRAM, sampled from `nvidia-smi` (`None`: not measured).
    pub vram: Option<crate::vram_proc::ProcessVram>,
    pub cost: sample::Sample,
    pub frames: sample::Frames,
    pub gpu: Option<GpuSummary>,
    pub signal: Option<i32>,
    pub watches: Vec<WatchReport>,
    pub progress: Progress,
    pub trace_file: Option<PathBuf>,
    /// The device losses the run reported, with the frame the first began at:
    /// a lost device is the one failure every other number here hides.
    pub lost: crate::picture::Losses,
    /// The picture a `--screenshot` wrote, read back and described. `None` when
    /// the run asked for none, or when none could be written.
    pub picture: Option<crate::picture::Picture>,
    /// What the capture itself cost the run: the `--screenshot` flag as given,
    /// how many frames were written and how many refused.
    pub capture: (Option<String>, usize, usize),
    /// Active `VICTORY_*` probes, Vulkan layers, and non-default harness flags.
    pub overrides: Vec<String>,
    /// One-frame pass/draw table from `--frame-dump`, when requested.
    pub frame_dump: Vec<String>,
    /// The pipeline key counters (`VICTORY_PIPELINE_STATS`) and null binds.
    pub pipelines: Option<crate::report_pipelines::PipelineStats>,
    /// The GPU-side counters (`VICTORY_GPU_STATS`): slot reuse, slice wrap, barriers.
    pub gpu_stats: Option<crate::report_gpu::GpuStats>,
    /// The highest `frame=` of the run's `frame presented` lines in its whole
    /// log (`VICTORY_LOG_FILE`): the tail alone misses them once a run stops
    /// presenting long before it ends.
    pub presented_log: u64,
    pub refusals: Refusals,
    /// The first non-empty submission a timeline wait named in the whole log:
    /// the 2000-line tail has lost it by the time a long run ends.
    pub stuck_log: Option<String>,
    /// The always-on counters (`VICTORY_COUNTERS`): per-texture stage times, memory by cache class.
    pub counters: Option<crate::report_counters::Counters>,
    /// The window's present statistics (`VICTORY_WINDOW_STATS`), for a `--window` run.
    pub window: Option<crate::report_window::WindowStats>,
    /// The range probe's pass table (`VICTORY_RANGE_PROBE`): `None` when the
    /// run did not ask for it, which is every run by default.
    pub range_probe: Option<crate::report_range_probe::RangeProbe>,
    /// The deltas the title derived its frame times from (`--trace-dt`):
    /// `None` when the run did not ask for the trace, which is every run by
    /// default, and when it asked and the child wrote nothing to read.
    pub trace_dt: Option<crate::report_trace_dt::TraceDt>,
    /// `VK_EXT_device_fault` lines the child wrote when the device was lost.
    pub device_fault: Vec<String>,
    /// Top 10 slowest GPU shaders and null/uncompiled pipeline triage (`run-*.log`).
    pub triage: Option<crate::report_triage::PipelineTriage>,
    /// Why each `0.00%` render pass drew nothing (`passes.md` + `frame-dump.txt` + log).
    pub zero_pass: Option<crate::zero_pass_triage::ZeroPassTriage>,
    /// Resource hazard detector findings (`hazard.*` counters and `run-*.log` examples).
    pub hazards: Option<crate::report_hazards::Hazards>,
    /// Load milestones read from the run's whole log.
    pub milestones: Option<crate::milestones::Milestones>,
    /// Deduplicated Vulkan validation error VUIDs from `run-*.log`.
    pub vuids: crate::report_progress::VuidSummary,
    /// Optional 3-line `--vs <dir|latest>` delta scoreboard.
    pub vs_lines: Vec<String>,
    /// Comparison of the captured `shown.png` against `--golden <ref.png>`.
    pub golden: Option<crate::picture_diff::GoldenDiff>,
    /// The frame capture `--capture` asked for: where it is and whether it replays.
    pub frame_capture: Option<crate::frame_capture::FrameCapture>,
    /// Why the world frame is black: the chain of frame-sized targets, the first empty one and why.
    pub blocker: Option<crate::blocker::Blocker>,
    /// What the compile queue still owed at the capture or dump.
    pub pending_at: Option<crate::pending_at::PendingAt>,
    /// Pipelines the frames waited on (`report_waits`).
    pub waits: Option<crate::report_waits::Waits>,
    pub shader_times: Option<crate::shader_times::Times>,
    /// `--profile-threads` result.
    pub profile: Option<crate::profiler::Profile>,
    /// How long `scripts/gpu` made this run wait for the GPU lock.
    pub gpu_lock: Option<crate::gpu_lock::GpuLock>,
    /// The automatic pipeline warm that ran before the child.
    pub warm: Option<crate::warm_auto::Summary>,
    /// fps, GPU ms/frame, CPU ms/frame per thread, top pipelines (steady window).
    pub perf: Option<crate::perf::Perf>,
    /// The FPS race in two lines (`scoreboard`), from `perf`.
    pub score: Option<crate::scoreboard::Scoreboard>,
    /// Translation tax of the top GPU pipelines (`tax`), read after the run.
    pub tax: Option<crate::tax::Tax>,
    pub placement: Option<crate::placement::Placement>, // `placement`: views over PCIe, after the run
    pub inrun: Option<crate::inrun_report::Section>, // the in-run A/B (`ab` lines)
    /// Non-zero % of the priority passes, by shader-family name (`passes.md`).
    pub lit_world: Option<crate::lit_world::LitWorld>,
    /// SRVs asking for a component mapping, counted from the log (`srv_mapping`).
    pub srv_mapping: Option<crate::srv_mapping::SrvMapping>,
    /// Host PSS by owner and the VRAM ledger against the budgets.
    pub footprint: Option<crate::footprint::Footprint>,
    pub revision: crate::revision::Revision,
    /// What this host cannot do that the Linux soak can (`host_notes`): empty on Linux.
    pub host_notes: Vec<String>,
}

impl Report {
    /// An empty report, for tests that need one field.
    #[cfg(test)]
    pub fn empty_for_tests() -> Report {
        Report {
            ran: std::time::Duration::ZERO,
            status: None,
            crashed: false,
            tail: std::collections::VecDeque::new(),
            stalled: false,
            stall_kind: String::new(),
            waiting_in: String::new(),
            waiting_threads: Vec::new(),
            stall_stacks: Vec::new(),
            stacks_at: Vec::new(),
            stopped: None,
            passed_early: false,
            rss_start: 0,
            rss_end: 0,
            rss_peak: 0,
            pss_start: 0,
            pss_end: 0,
            pss_peak: 0,
            vram: None,
            cost: crate::sample::Sample::default(),
            frames: crate::sample::Frames::default(),
            gpu: None,
            signal: None,
            watches: Vec::new(),
            progress: Progress::default(),
            trace_file: None,
            lost: crate::picture::Losses::default(),
            picture: None,
            capture: (None, 0, 0),
            overrides: Vec::new(),
            frame_dump: Vec::new(),
            pipelines: None,
            gpu_stats: None,
            counters: None,
            presented_log: 0,
            refusals: Refusals::default(),
            stuck_log: None,
            window: None,
            range_probe: None,
            trace_dt: None,
            device_fault: Vec::new(),
            triage: None,
            zero_pass: None,
            hazards: None,
            milestones: None,
            vuids: crate::report_progress::VuidSummary::default(),
            vs_lines: Vec::new(),
            golden: None,
            frame_capture: None,
            blocker: None,
            pending_at: None,
            shader_times: None,
            waits: None,
            profile: None,
            gpu_lock: None,
            warm: None,
            perf: None,
            score: None,
            tax: None,
            placement: None,
            inrun: None,
            lit_world: None,
            srv_mapping: None,
            footprint: None,
            revision: crate::revision::Revision::default(),
            host_notes: Vec::new(),
        }
    }

    pub fn stop_reason(&self) -> &'static str {
        if let Some(reason) = self.stopped {
            return reason;
        }
        if self.crashed {
            return "faulted";
        }
        if self.stalled {
            return "stalled";
        }
        "exited"
    }

    /// Normalized fault site from the first `VIctory: first chance` or
    /// `VIctory: unhandled exception` line in `tail`, if any.
    pub fn fault_site(&self) -> Option<String> {
        self.tail.iter().find_map(|raw| {
            let line = strip_ansi(raw);
            let trimmed = line.trim();
            let (_, rest) = trimmed.split_once("VIctory: ")?;
            let rest = rest.trim();
            if rest.starts_with("first chance ") || rest.starts_with("unhandled exception ") {
                Some(rest.to_owned())
            } else {
                None
            }
        })
    }

    /// [`kernel_xid`] over this run: its length plus a margin, read when the
    /// report is written, right after the run.
    pub fn kernel_xid(&self) -> Option<String> {
        kernel_xid(self.ran + Duration::from_secs(5))
    }


    pub fn lines(&self) -> Vec<String> {
        let mut lines = self.header_lines(false);
        // Collapsed by shape (numbers dropped), the last 40 distinct ones: a
        // probe that logs at 800 frames a second was the whole of this
        // section (5,552 of 6,471 lines one of two shapes), and the line that
        // said what the run was doing was not in it. The whole log is beside
        // the report (`run-*.log`).
        if let Some(submission) = self.stuck_submission() {
            lines.extend(crate::report_stuck::section(&submission));
        }
        lines.extend(crate::report_stuck::crumbs_in(self.tail.iter().map(String::as_str)));
        if !self.tail.is_empty() {
            let clean: Vec<String> = self
                .tail
                .iter()
                .map(|l| strip_ansi(l))
                .filter(|l| !crate::report_extra::is_startup_noise(l))
                .collect();
            let (kept, collapsed) = crate::report_extra::dedup_tail(&clean, 40);
            lines.push(format!(
                "last output ({} distinct, {collapsed} repeats and earlier lines collapsed; whole log in run-*.log):",
                kept.len()
            ));
            for line in kept {
                lines.push(format!("  {line}"));
            }
        }
        lines
    }

    /// The first non-empty submission named by a timeline wait.
    pub fn stuck_submission(&self) -> Option<String> {
        crate::report_stuck::first_in(self.tail.iter().map(String::as_str))
            .or_else(|| self.stuck_log.clone())
    }
}

/// The frames presented according to `lines`: the highest `frame=<N>` of a
/// `frame presented` line (it is throttled to 1/s), or the count of such lines.
pub fn presented_in<'a>(all: impl Iterator<Item = &'a str>) -> u64 {
    {
        let mut max_frame = 0u64;
        let mut lines = 0u64;
        for raw in all {
            let line = strip_ansi(raw);
            if !line.contains("frame presented") {
                continue;
            }
            lines += 1;
            if let Some((_, rest)) = line.split_once("frame=") {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                if let Ok(n) = digits.parse::<u64>() {
                    max_frame = max_frame.max(n);
                }
            }
        }
        max_frame.max(lines)
    }
}

pub fn write_report(
    out: &Path,
    report: &Report,
    disasm: &[String],
    calls: &[String],
) -> Result<()> {
    let lines = report.lines();
    let mut text = std::fs::File::create(out.join("report.txt"))?;
    for line in &lines {
        writeln!(text, "{line}")?;
    }
    if !disasm.is_empty() {
        writeln!(text, "fault disasm:")?;
        for line in disasm {
            writeln!(text, "  {line}")?;
        }
    }
    if !calls.is_empty() {
        writeln!(text, "last {} traced calls:", calls.len())?;
        for call in calls {
            writeln!(text, "  {call}")?;
        }
    }
    // The same warning tens of thousands of times is one fact; collapsing the
    // tail into shapes is what makes a 4000-line report readable.
    let classes = crate::picture::classes(lines.iter().chain(report.tail.iter()));
    if !classes.is_empty() {
        writeln!(text, "message classes (most repeated first):")?;
        for class in classes.iter().take(24) {
            let count = class.count;
            writeln!(text, "  {count:>7}x {}", class.shape)?;
            let span = match (class.first.is_empty(), class.last.is_empty()) {
                (false, false) if class.first != class.last => {
                    format!("{} .. {}", class.first, class.last)
                }
                (false, _) => class.first.clone(),
                _ => String::new(),
            };
            if !span.is_empty() {
                writeln!(text, "           {span}")?;
            }
        }
    }
    text.flush()?;
    std::fs::write(out.join("report.json"), report.json(&lines, disasm, calls))?;
    // One row per run in the repository's `history.tsv` (a run without a steady fps adds none).
    #[cfg(not(test))]
    if let Err(why) = crate::history::record(out) {
        tracing::debug!(%why, "no history row");
    }
    Ok(())
}

/// The most recent NVIDIA Xid line of the last `within` (the run's own
/// time), when this user may read the kernel log. Without the window, every
/// report quoted the last Xid the machine ever had: an Xid 109 from 01:36,
/// another process, headed each run of the next hour.
///
/// Windows: the System event log's `nvlddmkm` / Display-TDR records (`kernel_events`), worded
/// as the Windows event they are; the Xid number is not invented for them.
#[cfg(windows)]
pub fn kernel_xid(within: Duration) -> Option<String> {
    crate::kernel_events::query(within).map(|l| crate::kernel_fault::with_page(&l))
}

#[cfg(not(windows))]
pub fn kernel_xid(within: Duration) -> Option<String> {
    let since = format!("-{}s", within.as_secs().max(1));
    let output = std::process::Command::new("journalctl")
        .args(["-k", "--since", &since, "--no-pager", "-q"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .rev()
        .find(|line| line.contains("NVRM: Xid"))
        // An MMU fault's address is a *page* index, and a reader who takes it
        // for a byte address searches 16 MiB per index away from the word
        // (`kernel_fault`). Spelled out here, beside the driver's own digits.
        .map(crate::kernel_fault::with_page)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_parses_bound_imports_and_tls() {
        let mut tail = VecDeque::new();
        tail.push_back("bound          game.exe: 378 hle, 0 host, 12 title, 0 missing".into());
        tail.push_back("tls callback 0 returned".into());
        let p = Progress::from_output(&tail, None, None, Duration::from_millis(180), true);
        assert_eq!(p.imports_bound, 390);
        assert_eq!(p.tls_callbacks, 1);
        assert_eq!(p.time_to_fault_ms, Some(180));
    }

    /// `VICTORY_RANGE_PROBE` unset has to leave `report.txt`/`report.json`
    /// byte-identical: no heading, no table, no JSON field where there was
    /// none. The switch names a file, so "unset" is "no such file to render".
    #[test]
    fn an_unset_range_probe_switch_leaves_the_report_byte_identical() {
        let mut plain = Report::empty_for_tests();
        let mut unasked = Report::empty_for_tests();
        unasked.range_probe =
            crate::report_range_probe::RangeProbe::load(Path::new("/nonexistent/range-probe.txt"));
        assert!(unasked.range_probe.is_none());
        let (a, b) = (plain.lines(), unasked.lines());
        assert_eq!(a, b);
        assert_eq!(plain.json(&a, &[], &[]), unasked.json(&b, &[], &[]));
        assert!(!b.iter().any(|l| l.contains("range probe")), "{b:?}");

        // Asked for, the same report gains exactly the section and nothing else.
        plain.range_probe = Some(crate::report_range_probe::RangeProbe::parse(
            "0|PS_A|8|8|26\n",
        ));
        let on = plain.lines();
        // A heading, the table's header and its one row: the section and
        // nothing else.
        assert_eq!(on.len(), a.len() + 3, "{on:?}");
        assert!(on.iter().any(|l| l.contains("range probe")), "{on:?}");
        // The row admits the gap rather than printing a number nothing measured.
        assert!(
            on.iter()
                .any(|l| l.contains("PS_A") && l.contains("not probed")),
            "{on:?}"
        );
        assert!(plain.json(&on, &[], &[]).contains("\"range_probe\":{"));
    }

    /// `--trace-dt` unset has to leave `report.txt`/`report.json`
    /// byte-identical: the switch names a file, so unset is "no such file to
    /// render", exactly as the range probe's does.
    #[test]
    fn an_unset_trace_dt_leaves_the_report_byte_identical() {
        let mut plain = Report::empty_for_tests();
        let mut unasked = Report::empty_for_tests();
        unasked.trace_dt =
            crate::report_trace_dt::TraceDt::load(Path::new("/nonexistent/trace-dt.txt"));
        assert!(unasked.trace_dt.is_none());
        let (a, b) = (plain.lines(), unasked.lines());
        assert_eq!(a, b);
        assert_eq!(plain.json(&a, &[], &[]), unasked.json(&b, &[], &[]));
        assert!(!b.iter().any(|l| l.contains("trace dt")), "{b:?}");

        // Asked for and present, the same report gains exactly the section.
        plain.trace_dt = Some(crate::report_trace_dt::TraceDt::parse("0 16666667\n"));
        let on = plain.lines();
        assert_eq!(on.len(), a.len() + 2, "{on:?}");
        assert!(on.iter().any(|l| l.contains("1 frames")), "{on:?}");
        let json = plain.json(&on, &[], &[]);
        assert!(json.contains("\"trace_dt\":{"), "{json}");
    }

    #[test]
    fn strip_ansi_removes_sgr_sequences() {
        assert_eq!(
            strip_ansi("the title called _exit \x1b[3mcode\x1b[0m=-1"),
            "the title called _exit code=-1"
        );
    }

    /// The milestone's VUID answer must not count the known-gap warning: only
    /// a `Validation Error` line is a validation error, as `--fail-on-vuid`
    /// already counts them.
    #[test]
    fn the_vuid_milestone_ignores_the_known_gap_warning() {
        let mut report = Report::empty_for_tests();
        report.tail.push_back(
            "WARN victory_vulkan::device::create: every VUID-VkShaderModuleCreateInfo-pCode-08742 is expected"
                .into(),
        );
        assert_eq!(report.first_validation_error(), "never");
        assert_eq!(report.validation_errors(), 0);
        report
            .tail
            .push_back("Validation Error: [ VUID-vkCmdDraw-None-08114 ]".into());
        assert_eq!(report.first_validation_error(), "yes");
        assert_eq!(report.validation_errors(), 1);
    }

    #[test]
    fn pss_and_rss_both_appear_in_lines_and_json() {
        let mut report = Report::empty_for_tests();
        report.rss_start = 100 << 20;
        report.rss_end = 200 << 20;
        report.rss_peak = 300 << 20;
        report.pss_start = 50 << 20;
        report.pss_end = 120 << 20;
        report.pss_peak = 150 << 20;
        let lines = report.lines();
        assert!(
            lines
                .iter()
                .any(|l| l == "rss           100 MiB at start, 200 MiB at end, 300 MiB peak"),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l == "pss           50 MiB at start, 120 MiB at end, 150 MiB peak"),
            "{lines:?}"
        );
        let json = report.json(&lines, &[], &[]);
        assert!(
            json.contains("\"rss_start\":104857600,\"rss_end\":209715200,\"rss_peak\":314572800,"),
            "{json}"
        );
        assert!(
            json.contains("\"pss_start\":52428800,\"pss_end\":125829120,\"pss_peak\":157286400,"),
            "{json}"
        );
    }
}
