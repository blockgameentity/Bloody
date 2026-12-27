//! Report header lines (verdict, banners, timings). Moved out of `report.rs`.


use crate::sample;
use crate::report::{Report, strip_ansi};

impl Report {
    pub fn header_lines(&self, compact_threads: bool) -> Vec<String> {
        // The FPS race first: what a reader of any report wants before anything else.
        let mut lines = self.score.as_ref().map(crate::scoreboard::Scoreboard::lines).unwrap_or_default();
        lines.extend(self.vs_lines.iter().cloned());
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
        // The figures above are not Linux's: say what they are.
        #[cfg(windows)]
        lines.push(crate::winhost::MEMORY_NOTE.to_owned());
        lines.extend(self.host_notes.iter().map(|n| format!("not on {n}")));
        if let Some(w) = &self.warm {
            lines.extend(w.slow_lines());
        }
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
        lines.extend(self.refusals.lines());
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
        if let Some(srv) = &self.srv_mapping {
            lines.extend(srv.lines());
        }
        if let Some(lit) = &self.lit_world {
            lines.extend(lit.lines());
        }
        if let Some(w) = &self.world_clock {
            lines.extend(w.lines());
        }
        if let Some(perf) = &self.perf {
            lines.extend(perf.lines());
        }
        lines.extend(self.warm_parts.iter().chain(&self.draw_stats).cloned());
        if let Some(tax) = &self.tax {
            lines.extend(tax.lines());
        }
        if let Some(ab) = &self.inrun {
            lines.extend(ab.lines());
        }
        if let Some(placement) = &self.placement {
            lines.extend(placement.lines());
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
        if let Some(c) = &self.counters
            && c.get("store_prefetch.prelinked") != 0
        {
            lines.push(format!(
                "prelink       {} graphics pipelines ready before first use, {} reused, {} of {} entries checked{}",
                c.get("store_prefetch.prelinked"), c.get("store_prefetch.reused"),
                c.get("store_prefetch.done"), c.get("store_prefetch.planned"),
                if c.get("store_prefetch.stopped") != 0 { " (memory limit)" } else { "" },
            ));
        }
        if let Some(w) = self.counters.as_ref().and_then(|c| crate::report_work::Work::from(c, self.gpu_stats.as_ref())) {
            lines.extend(w.lines());
        } else if let Some(c) = &self.counters
            && c.get("taint.dropped_dispatches") != 0
        {
            lines.push(format!(
                "compute       {} direct drops across the run ({} by policy), {} additional cascaded skips",
                c.get("taint.dropped_dispatches"), c.get("taint.dropped_by_policy"), c.get("taint.cascaded_dispatches"),
            ));
        }
        if let Some(p) = &self.pending_at {
            lines.push(p.line(self.blocker.as_ref().map(|b| b.unbound_dispatches)));
        }
        if let Some(t) = &self.shader_times {
            lines.extend(t.lines(5));
        }
        if let Some(w) = &self.waits {
            lines.extend(w.lines());
        }
        if let Some(p) = &self.profile {
            lines.extend(p.lines());
        }
        if let Some(blocker) = &self.blocker {
            lines.extend(blocker.lines());
        }
        if let Some(dxr) = self.counters.as_ref().and_then(crate::report_dxr::Dxr::from) {
            lines.push(dxr.line());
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
}
