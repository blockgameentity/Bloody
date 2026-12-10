//! Single-run reports, diagnosis hints, progression metrics, and JSON output.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;

use crate::gpu_lines::GpuSummary;
use crate::sample;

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
    /// How long `scripts/gpu` made this run wait for the GPU lock.
    pub gpu_lock: Option<crate::gpu_lock::GpuLock>,
    /// The automatic pipeline warm that ran before the child.
    pub warm: Option<crate::warm_auto::Summary>,
    /// fps, GPU ms/frame, CPU ms/frame per thread, top pipelines (steady window).
    pub perf: Option<crate::perf::Perf>,
    /// Non-zero % of the priority passes, by shader-family name (`passes.md`).
    pub lit_world: Option<crate::lit_world::LitWorld>,
    /// Host PSS by owner and the VRAM ledger against the budgets.
    pub footprint: Option<crate::footprint::Footprint>,
    pub revision: crate::revision::Revision,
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
            gpu_lock: None,
            warm: None,
            perf: None,
            lit_world: None,
            footprint: None,
            revision: crate::revision::Revision::default(),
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

    pub fn header_lines(&self, compact_threads: bool) -> Vec<String> {
        let mut lines = self.vs_lines.clone();
        if let Some(m) = &self.milestones {
            lines.extend(m.lines());
        }
        lines.extend([
            crate::env_banner::line(&self.overrides),
            format!(
                "revision      {}{}",
                self.revision.commit.as_deref().unwrap_or("unknown"),
                if self.revision.dirty { " (dirty)" } else { "" },
            ),
            crate::gpu_lock::line_or_unknown(self.gpu_lock.as_ref()),
            crate::warm_auto::line_or_none(self.warm.as_ref()),
            format!(
                "kernel Xid    {}",
                self.kernel_xid()
                    .as_deref()
                    .unwrap_or("none during the run")
            ),
            format!("ran           {:.3}s", self.ran.as_secs_f64()),
            match (self.status, self.signal) {
                (Some(status), _) => format!("exit          {status}"),
                (None, Some(signal)) => format!("signal        {signal}"),
                (None, None) => "exit          still running".to_owned(),
            },
            format!(
                "rss           {} MiB at start, {} MiB at end, {} MiB peak",
                self.rss_start >> 20,
                self.rss_end >> 20,
                self.rss_peak >> 20
            ),
            format!(
                "pss           {} MiB at start, {} MiB at end, {} MiB peak",
                self.pss_start >> 20,
                self.pss_end >> 20,
                self.pss_peak >> 20
            ),
            crate::vram_proc::ProcessVram::line(self.vram.as_ref()),
        ]);
        lines.extend(self.cost.report_lines());
        if self.progress.imports_bound > 0
            || self.progress.tls_callbacks > 0
            || self.progress.hle_calls > 0
        {
            lines.push(format!(
                "progress      {} imports bound, {} tls callbacks, {} traced calls",
                self.progress.imports_bound, self.progress.tls_callbacks, self.progress.hle_calls
            ));
            lines.push(format!(
                "milestones    first draw {} · first capture {} · first VUID {} · {} presented",
                self.first_of("frame", "drawn=", "drawn=0"),
                self.first_of("a screenshot was written", "", ""),
                self.first_validation_error(),
                self.presented(),
            ));
            let (pipelines, refusals, timeouts) = (
                self.pipelines_built(),
                self.shader_refusals(),
                self.readback_timeouts(),
            );
            if pipelines > 0 || refusals > 0 || timeouts > 0 {
                lines.push(format!(
                    "shaders       {pipelines} pipelines built · {refusals} translation refusals · {timeouts} readback timeouts"
                ));
            }
        }
        if let Some(frames) = sample::frame_line(&self.frames) {
            lines.push(format!("frames        {frames}"));
        }
        if let Some(gpu) = &self.gpu {
            lines.push(format!("gpu           {}", gpu.line()));
        }
        for line in &self.device_fault {
            lines.push(line.clone());
        }
        if let Some(lost) = self.lost.line() {
            lines.push(lost);
        }
        if let Some(picture) = &self.picture {
            lines.push(picture.line());
            if picture.stats.total_pixels > 0 {
                lines.push(picture.stats.line());
            }
        }
        if let Some(golden) = &self.golden {
            lines.push(golden.line());
        }
        if let Some(c) = &self.frame_capture {
            lines.push(c.line());
        }
        if let Some(note) =
            crate::picture::capture_note(self.capture.0.as_deref(), self.capture.1, self.capture.2)
        {
            lines.push(note);
        }
        if let Some(pipelines) = &self.pipelines {
            lines.extend(pipelines.lines());
        }
        if let Some(gpu) = &self.gpu_stats {
            lines.extend(gpu.lines());
        }
        if let Some(counters) = &self.counters {
            lines.extend(counters.lines());
        }
        if let Some(lit) = &self.lit_world {
            lines.extend(lit.lines());
        }
        if let Some(perf) = &self.perf {
            lines.extend(perf.lines());
        }
        if let Some(fp) = &self.footprint {
            lines.extend(fp.lines());
        }
        if let Some(window) = &self.window {
            lines.extend(window.lines());
        }
        // The probe's table sits with the counters: both say what the run's own
        // device work measured, in the same one-line-per-fact shape.
        if let Some(probe) = &self.range_probe {
            lines.extend(probe.lines());
        }
        // The title's own clock, beside the host-side counters: a delta the
        // title did not advance on is not a slow frame, it is a stopped clock.
        if let Some(trace) = &self.trace_dt {
            lines.extend(trace.lines());
        }
        if let Some(triage) = &self.triage {
            lines.extend(triage.lines());
        }
        if let Some(zero_pass) = &self.zero_pass {
            lines.extend(zero_pass.lines());
        }
        if let Some(blocker) = &self.blocker {
            lines.extend(blocker.lines());
        }
        // Always present: "hazards: none" is an answer.
        match &self.hazards {
            Some(h) => lines.extend(h.lines()),
            None => lines.push("hazards: none recorded (no counters file, no log)".to_owned()),
        }
        lines.extend(self.vuids.lines());
        if !self.frame_dump.is_empty() {
            lines.push("frame dump:".to_owned());
            for line in &self.frame_dump {
                lines.push(format!("  {line}"));
            }
        }
        if self.stalled {
            if self.stall_kind.is_empty() {
                lines.push(format!(
                    "stalled       no output for {:.1}s",
                    self.ran.as_secs_f64()
                ));
            } else {
                lines.push(format!(
                    "stalled       {} (no output for {:.1}s)",
                    self.stall_kind,
                    self.ran.as_secs_f64()
                ));
            }
            if !self.waiting_in.is_empty() {
                lines.push(format!("waiting in    {}", self.waiting_in));
            }
            if compact_threads && !self.waiting_threads.is_empty() {
                lines.push(format!(
                    "threads       {}",
                    crate::stall_fmt::summarize_waiting_threads(&self.waiting_threads)
                ));
            } else {
                for thread in &self.waiting_threads {
                    lines.push(format!("  thread      {thread}"));
                }
            }
            if !self.stall_stacks.is_empty() {
                lines.push("stall stacks:".to_owned());
                for s in &self.stall_stacks {
                    lines.push(format!("  {}", strip_ansi(s)));
                }
            }
        }
        if !self.stacks_at.is_empty() {
            lines.extend(self.stacks_at.iter().map(|s| strip_ansi(s)));
        }
        if let Some(reason) = self.stopped {
            lines.push(format!("stopped       {reason}"));
        }
        for w in &self.watches {
            let label = match w.address {
                Some(addr) if w.spec.starts_with('+') => format!("{} ({addr:#x})", w.spec),
                Some(addr) => format!("{addr:#x}"),
                None => format!("{} (unresolved)", w.spec),
            };
            lines.push(format!(
                "mapping       {label} -> {}",
                w.mapping.as_deref().unwrap_or("not mapped")
            ));
            if !w.words.is_empty() {
                let words: Vec<String> = w.words.iter().map(|v| format!("{v:#x}")).collect();
                lines.push(format!("word          {label} was {}", words.join(" -> ")));
            }
        }
        if self.crashed {
            let calls: Vec<&String> = self
                .tail
                .iter()
                .filter(|l| l.trim().contains('!') && !l.trim().starts_with("last output"))
                .collect();
            if !calls.is_empty() {
                lines.push("runtime calls  (oldest first)".to_owned());
                for call in calls.iter().rev().take(8).rev() {
                    lines.push(format!("  {}", strip_ansi(call.trim())));
                }
            }
            lines.push("verdict       CRASHED".to_owned());
        } else if self.passed_early {
            lines.push("verdict       PASSED (reached --stop-on)".to_owned());
        } else if self.stalled {
            lines.push("verdict       STALLED".to_owned());
        } else if self.lost.any() {
            // A device that is gone is a dead run whatever `--for` says: every
            // frame after it is a submission that failed, so `ran past --for`
            // is the harness's reason and not the run's state.
            lines.push(format!(
                "verdict       BLIND (the device was lost {}x)",
                self.lost.count
            ));
        } else if let Some(reason) = self.stopped {
            lines.push(format!("verdict       STOPPED ({reason})"));
        } else {
            lines.push("verdict       ran".to_owned());
        }
        lines.extend(self.diagnosis());
        lines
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

    pub fn json(&self, lines: &[String], disasm: &[String], calls: &[String]) -> String {
        let mut hints: Vec<String> = lines
            .iter()
            .filter_map(|l| l.strip_prefix("hint          "))
            .map(strip_ansi)
            .collect();
        for extra in crate::report_extra::extra_diagnosis(self, disasm, calls) {
            if let Some(h) = extra.strip_prefix("hint          ") {
                hints.push(h.to_owned());
            }
        }
        let probes = crate::report_extra::probe_lines(self);
        let mut lines = lines.to_vec();
        let fault = lines
            .iter()
            .find_map(|l| l.strip_prefix("fault at      "))
            .map(strip_ansi)
            .or_else(|| self.fault_site());
        if let Some(submission) = self.stuck_submission() {
            lines.push(format!("stuck         {submission}"));
        }
        let gpu_json = self
            .gpu
            .as_ref()
            .map(GpuSummary::json)
            .unwrap_or_else(|| "null".to_owned());
        format!(
            "{{\"verdict\":{},\"stopped\":{},\"passed_early\":{},\"fault\":{},\"hints\":{},\"probes\":{},\"disasm\":{},\"calls_tail\":{},\"stall_kind\":{},\"stall_stacks\":{},\
             \"progress\":{{\"imports_bound\":{},\"tls_callbacks\":{},\"hle_calls\":{},\"time_to_fault_ms\":{}}},\
             \"revision\":{{\"commit\":{},\"dirty\":{}}},\"kernel_xid\":{},\"stuck_submission\":{},\"gpu\":{},\"lines\":{},\"ran_s\":{:.3},\"exit\":{},\"signal\":{},\"crashed\":{},\"stalled\":{},\
             \"rss_start\":{},\"rss_end\":{},\"rss_peak\":{},\"pss_start\":{},\"pss_end\":{},\"pss_peak\":{},\"cpu_s\":{:.3},{}}}",
            json_quoted(self.stop_reason()),
            json_quoted(self.stopped.unwrap_or("")),
            self.passed_early,
            fault.map_or_else(|| "null".to_owned(), |f| json_quoted(&f)),
            json_list(&hints),
            json_list(&probes),
            json_list(disasm),
            json_list(calls),
            json_quoted(&self.stall_kind),
            json_list(&self.stall_stacks),
            self.progress.imports_bound,
            self.progress.tls_callbacks,
            self.progress.hle_calls,
            self.progress
                .time_to_fault_ms
                .map(|m| m.to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.revision
                .commit
                .as_deref()
                .map_or_else(|| "null".to_owned(), json_quoted),
            self.revision.dirty,
            self.kernel_xid()
                .as_deref()
                .map_or_else(|| "null".to_owned(), json_quoted),
            self.stuck_submission()
                .as_deref()
                .map_or_else(|| "null".to_owned(), json_quoted),
            gpu_json,
            json_list(&lines),
            self.ran.as_secs_f64(),
            self.status
                .map(|s| s.code().unwrap_or(-1).to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.signal
                .map(|s| s.to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.crashed,
            self.stalled,
            self.rss_start,
            self.rss_end,
            self.rss_peak,
            self.pss_start,
            self.pss_end,
            self.pss_peak,
            self.cost.cpu_ticks as f64 / 100.0,
            self.extra_json(),
        )
    }

    /// The facts this report learned last: a lost device, the picture a capture
    /// made, and what the capture itself cost the run.
    ///
    /// Kept out of the format string above so the additions read as one object:
    /// `device_lost` is `{count, from_frame, first}`, `picture` is `null` or
    /// `{width, height, colours, sampled, black, blank, fully_black, common}`,
    /// and `capture` is `{asked, wrote, refused, note}`.
    fn extra_json(&self) -> String {
        let picture = match &self.picture {
            Some(p) => format!(
                "{{\"width\":{},\"height\":{},\"colours\":{},\"sampled\":{},\"black\":{},\"blank\":{},\"fully_black\":{},\"common\":\"#{:02x}{:02x}{:02x}{:02x}\",{}}}",
                p.width,
                p.height,
                p.colours,
                p.sampled,
                p.black,
                p.blank(),
                p.fully_black(),
                p.common[0],
                p.common[1],
                p.common[2],
                p.common[3],
                p.stats.json_fields(),
            ),
            None => "null".to_owned(),
        };
        let note =
            crate::picture::capture_note(self.capture.0.as_deref(), self.capture.1, self.capture.2);
        format!(
            "\"overrides\":{},\"frame_dump\":{},\"frames_presented\":{},\"pipelines_built\":{},\"shader_refusals\":{},\"readback_timeouts\":{},\"device_lost\":{{\"count\":{},\"from_frame\":{},\"first\":{}}},\"picture\":{picture},\"golden\":{},\"frame_capture\":{},\"capture\":{{\"asked\":{},\"wrote\":{},\"refused\":{},\"note\":{}}},\"vram\":{},\"pipelines\":{},\"gpu_stats\":{},\"triage\":{},\"counters\":{},\"window\":{},\"range_probe\":{},\"trace_dt\":{},\"device_fault\":{},\"vuids\":{},\"zero_pass\":{},\"milestones\":{},\"hazards\":{},\"blocker\":{},\"gpu_lock\":{},\"warm\":{},\"perf\":{},\"lit_world\":{},\"footprint\":{}",
            json_list(&self.overrides),
            json_list(&self.frame_dump),
            self.presented(),
            self.pipelines_built(),
            self.shader_refusals(),
            self.readback_timeouts(),
            self.lost.count,
            self.lost
                .from_frame
                .map(|f| f.to_string())
                .unwrap_or_else(|| "null".to_owned()),
            json_quoted(&self.lost.first),
            self.golden
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::picture_diff::GoldenDiff::json),
            self.frame_capture
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::frame_capture::FrameCapture::json),
            self.capture
                .0
                .as_deref()
                .map_or_else(|| "null".to_owned(), json_quoted),
            self.capture.1,
            self.capture.2,
            note.map_or_else(|| "null".to_owned(), |n| json_quoted(&n)),
            crate::vram_proc::ProcessVram::json(self.vram.as_ref()),
            self.pipelines.as_ref().map_or_else(
                || "null".to_owned(),
                crate::report_pipelines::PipelineStats::json
            ),
            self.gpu_stats
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::report_gpu::GpuStats::json),
            self.triage
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::report_triage::PipelineTriage::json),
            self.counters
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::report_counters::Counters::json),
            self.window.as_ref().map_or_else(
                || "null".to_owned(),
                crate::report_window::WindowStats::json
            ),
            self.range_probe.as_ref().map_or_else(
                || "null".to_owned(),
                crate::report_range_probe::RangeProbe::json
            ),
            self.trace_dt
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::report_trace_dt::TraceDt::json),
            json_list(&self.device_fault),
            self.vuids.json(),
            self.zero_pass
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::zero_pass_triage::ZeroPassTriage::json),
            self.milestones
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::milestones::Milestones::json),
            self.hazards
                .as_ref()
                .map_or_else(|| "null".to_owned(), crate::report_hazards::Hazards::json),
            self.blocker.as_ref().map_or_else(|| "null".to_owned(), crate::blocker::Blocker::json),
            self.gpu_lock.as_ref().map_or_else(|| "null".to_owned(), crate::gpu_lock::GpuLock::json),
            self.warm.as_ref().map_or_else(|| "null".to_owned(), crate::warm_auto::Summary::json),
            self.perf.as_ref().map_or_else(|| "null".to_owned(), crate::perf::Perf::json),
            self.lit_world.as_ref().map_or_else(|| "null".to_owned(), crate::lit_world::LitWorld::json),
            self.footprint.as_ref().map_or_else(|| "null".to_owned(), crate::footprint::Footprint::json),
        )
    }

    /// The first non-empty submission named by a timeline wait.
    pub fn stuck_submission(&self) -> Option<String> {
        crate::report_stuck::first_in(self.tail.iter().map(String::as_str))
            .or_else(|| self.stuck_log.clone())
    }

    /// The gates `--assert-picture`, `--fail-on-vuid` and `--min-frames` put
    /// on this run, and whether it passed them.
    ///
    /// A measurement a run cannot fail is a measurement nobody acts on: this is
    /// the bring-up goal — a picture that is not one flat colour — as a verdict
    /// rather than a line a reader has to interpret.
    pub fn gates(&self, options: &crate::cli::Options) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(want) = options.assert_picture.as_deref() {
            let (ok, what) = match (want.trim(), &self.picture) {
                ("drawn", Some(p)) => (
                    p.drawn(),
                    format!(
                        "{} colours{}",
                        p.colours,
                        if p.two_colour() {
                            " — excluded: 2-colour placeholder, need >= 3"
                        } else {
                            ""
                        }
                    ),
                ),
                ("not-blank", Some(p)) => (!p.blank(), format!("{} colours", p.colours)),
                (spec, Some(p)) if spec.starts_with("min:") => {
                    match spec["min:".len()..].parse::<usize>() {
                        Ok(min) => (
                            p.colours >= min,
                            format!("{} colours (need >= {min})", p.colours),
                        ),
                        Err(_) => (false, format!("invalid --assert-picture spec {spec:?}")),
                    }
                }
                (_, Some(p)) => (p.drawn(), format!("{want}: {} colours", p.colours)),
                (_, None) => (false, "no picture was captured".to_owned()),
            };
            out.push(format!(
                "gate          --assert-picture {want}: {} ({what})",
                if ok { "PASSED" } else { "FAILED" }
            ));
        }
        if options.fail_on_vuid {
            let vuids = self.validation_errors();
            out.push(format!(
                "gate          --fail-on-vuid: {} ({vuids} validation error line(s))",
                if vuids == 0 { "PASSED" } else { "FAILED" }
            ));
        }
        if let Some(min) = options.min_frames {
            // The presented frames come from the run's own `frame presented`
            // lines, not the timing timeline (which a run stopped by the stall
            // timer never closes).
            let presented = self.presented();
            out.push(format!(
                "gate          --min-frames {min}: {} ({presented} presented)",
                if presented >= min {
                    "PASSED"
                } else {
                    "INCONCLUSIVE"
                }
            ));
        }
        out
    }

    /// Whether every gate this run was given passed.
    pub fn gates_passed(&self, options: &crate::cli::Options) -> bool {
        self.gates(options)
            .iter()
            .all(|line| line.contains("PASSED"))
    }

    /// The milestone's VUID answer, by the same rule as
    /// [`validation_errors`]: a `VUID-` mention is a reference, not an error.
    /// The known-gap warning ("every VUID-... is expected") used to make this
    /// read `yes` on a run with no validation error at all.
    fn first_validation_error(&self) -> String {
        if self.vuids.total_errors > 0
            || self
                .tail
                .iter()
                .any(|line| strip_ansi(line).contains("Validation Error"))
        {
            return "yes".to_owned();
        }
        "never".to_owned()
    }

    /// The first line of the run that contains `needle`, not `without`, and not
    /// `and_not`, as the frame it names or `yes`/`never`.
    ///
    /// The three numbers a bring-up is argued with -- when the first draw
    /// issued, when a picture first landed, when a VUID first appeared -- are
    /// all "the first line matching this", and a reader counting them out of a
    /// 4000-line tail is the person this line exists for.
    pub fn first_of(&self, needle: &str, without: &str, and_not: &str) -> String {
        for line in &self.tail {
            let line = strip_ansi(line);
            if !line.contains(needle)
                || (!without.is_empty() && line.contains(without))
                || (!and_not.is_empty() && line.contains(and_not))
            {
                continue;
            }
            if let Some(at) = line.find("frame=") {
                let digits: String = line[at + 6..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                if !digits.is_empty() {
                    return format!("frame {digits}");
                }
            }
            return "yes".to_owned();
        }
        "never".to_owned()
    }

    /// How many frames the run presented, from its own `frame presented`
    /// lines: takes the highest `frame=<N>` reported (since the log line is
    /// throttled to 1/s), falling back to the count of matching lines.
    pub fn presented(&self) -> u64 {
        presented_in(self.tail.iter().map(String::as_str)).max(self.presented_log)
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

impl Report {
    /// Highest `pipelines=<N>` reported by `victory_gpu::pipeline::vulkan`.
    pub fn pipelines_built(&self) -> u64 {
        // The child's own count is exact; the log's is a power of two or less.
        if let Some(pipelines) = &self.pipelines {
            return pipelines.made();
        }
        let mut max_p = 0u64;
        for raw in &self.tail {
            let line = strip_ansi(raw);
            if !line.contains("a title pipeline is now a Vulkan pipeline") {
                continue;
            }
            if let Some((_, rest)) = line.split_once("pipelines=") {
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                if let Ok(n) = digits.parse::<u64>() {
                    max_p = max_p.max(n);
                }
            }
        }
        max_p
    }

    /// Count of shader translation refusals (`not translated:` or `no Vulkan pipeline`).
    pub fn shader_refusals(&self) -> u64 {
        self.tail
            .iter()
            .filter(|raw| {
                let line = strip_ansi(raw);
                line.contains("not translated:") || line.contains("no Vulkan pipeline for a title")
            })
            .count() as u64
    }

    /// Count of GPU readback timeouts (`the readback's submission has not finished`).
    pub fn readback_timeouts(&self) -> u64 {
        self.tail
            .iter()
            .filter(|raw| strip_ansi(raw).contains("the readback's submission has not finished"))
            .count() as u64
    }

    /// The validation layer's error lines in this run's output: one per VUID a
    /// run reintroduced, which is what `--fail-on-vuid` is for.
    ///
    /// Only `Validation Error` counts. Every `VUID-` mention is a *reference* --
    /// the driver's own "this adapter does not offer VK_EXT_buffer_device_address
    /// ... every VUID-VkShaderModuleCreateInfo-pCode-08742 is expected" is a
    /// warning about a known gap, and counting it made this gate fail on a run
    /// with no validation error at all. Measured: `--fail-on-vuid` said
    /// `FAILED (1 validation error line(s))` on a clean run before this.
    pub fn validation_errors(&self) -> usize {
        let tail_count = self
            .tail
            .iter()
            .filter(|l| strip_ansi(l).contains("Validation Error"))
            .count();
        self.vuids.total_errors.max(tail_count)
    }

    pub fn diagnosis(&self) -> Vec<String> {
        let all = strip_ansi(&self.tail.iter().cloned().collect::<Vec<_>>().join("\n"));
        let mut out = Vec::new();
        if let Some(site) = all.lines().find_map(|l| {
            l.split_once("unhandled exception ")
                .map(|(_, rest)| rest.to_owned())
        }) {
            out.push(format!("fault at      {site}"));
        }
        if all.contains("0xc00000fd") {
            out.push(
                "hint          stack overflow: an unbounded recursion, not a bad pointer -- \
                 the frames above repeat, or a traced import recursed into itself"
                    .to_owned(),
            );
            out.push(
                "hint          if this build has VICTORY_TRACE_CALLS=1 set, re-run it with \
                 `VICTORY_TRACE_CALLS=0`: the trampoline is in every import's path"
                    .to_owned(),
            );
        }
        if all.contains("(read 0x0)") {
            out.push(
                "hint          a read at address 0: the callee dereferenced a null it was \
                 handed. The trace's argument column names which one"
                    .to_owned(),
            );
        }
        if all.contains("the readback's submission has not finished") {
            out.push(
                "hint          readback timed out: the GPU queue hung on an earlier draw; \
                 check for null PhysicalStorageBuffer dereferences or infinite shader loops"
                    .to_owned(),
            );
        }
        if all.contains("0x80000003") {
            out.push(
                "hint          an int3: the title's own __debugbreak. Its assert condition is \
                 what to find, not the break at this pc"
                    .to_owned(),
            );
        }
        if all.contains("unimplemented import") {
            out.push(
                "hint          an unimplemented import was called: that name is the work to do"
                    .to_owned(),
            );
        }
        if let Some(code) = all.lines().find_map(|l| {
            l.split_once("the title called _exit code=")
                .and_then(|(_, rest)| rest.trim().parse::<i64>().ok())
        }) {
            let status = code as u32;
            out.push(format!(
                "hint          the title exited deliberately with {status:#010x} ({}), \
                 not a fault",
                status_name(status)
            ));
        }
        if all.contains("(in ") {
            out.push(
                "hint          an export was resolved for a frame: that name is where to look"
                    .to_owned(),
            );
        }
        if let Some(signal) = self.signal
            && (signal == 9 || signal == 15)
        {
            out.push(format!(
                "hint          signal {signal}: the harness stopped it (stall or timeout), \
                 so the exit is not the title's own"
            ));
        }
        out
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
    Ok(())
}

/// The most recent NVIDIA Xid line of the last `within` (the run's own
/// time), when this user may read the kernel log. Without the window, every
/// report quoted the last Xid the machine ever had: an Xid 109 from 01:36,
/// another process, headed each run of the next hour.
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

pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    strip_ansi_into(text, &mut out);
    out
}

/// `strip_ansi` into a buffer that keeps its capacity.
///
/// A soak strips the colour from every line it matches `--stop-on` against, and
/// a 200k-line run is 200k `String`s: one buffer, cleared and reused, is the
/// same text with none of the allocation.
pub fn strip_ansi_into(text: &str, out: &mut String) {
    out.clear();
    if !text.as_bytes().contains(&0x1b) {
        out.push_str(text);
        return;
    }
    out.reserve(text.len());
    // Copied in runs: an escape sequence is ASCII, so a run starts and ends on
    // a char boundary and one `push_str` per run replaces one `push` per char.
    let bytes = text.as_bytes();
    let mut run = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != 0x1b {
            i += 1;
            continue;
        }
        out.push_str(&text[run..i]);
        i += 1;
        if i < bytes.len() && bytes[i] == b'[' {
            i += 1;
            while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            // The final byte of the sequence, or one past the end of the text.
            i += 1;
        }
        run = i.min(bytes.len());
    }
    out.push_str(&text[run..]);
}

/// Whether `haystack` contains `needle` once escape sequences are taken out,
/// without building the stripped copy.
///
/// The collector asks this of every line the child prints (the `--stop-on`
/// needle, `mapped at`, `frame`) and only the lines that pass are worth a
/// stripped `String`: a 200k-line run is 200k lines and a handful of hits.
pub fn contains_uncoloured(haystack: &str, needle: &str) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    let bytes = haystack.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == n[0] {
            let mut k = 0;
            let mut j = i;
            while j < bytes.len() {
                if bytes[j] == 0x1b {
                    j = skip_escape(bytes, j);
                    continue;
                }
                if bytes[j] != n[k] {
                    break;
                }
                j += 1;
                k += 1;
                if k == n.len() {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// The index just past the escape sequence starting at `at` (which holds the
/// ESC byte): past the sequence's final byte, or past the end of the text.
fn skip_escape(bytes: &[u8], at: usize) -> usize {
    let mut i = at + 1;
    if i < bytes.len() && bytes[i] == b'[' {
        i += 1;
        while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
            i += 1;
        }
        i += 1;
    }
    i.min(bytes.len())
}

pub fn json_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn json_list(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|i| json_quoted(i)).collect();
    format!("[{}]", quoted.join(","))
}

fn status_name(status: u32) -> &'static str {
    match status {
        0xC000_0005 => "access violation",
        0xC000_000D => "invalid parameter",
        0xC000_001D => "illegal instruction",
        0xC000_0094 => "integer divide by zero",
        0xC000_00FD => "stack overflow",
        0xC000_013A => "control-C exit",
        0xC000_0409 => "no memory",
        0x8000_0003 => "breakpoint / __debugbreak, which the title turned into _exit",
        0x8000_0004 => "single step",
        _ => "unrecognised status",
    }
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
