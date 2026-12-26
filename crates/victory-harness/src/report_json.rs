//! `report.json` assembly. Moved out of `report.rs`.


use crate::gpu_lines::GpuSummary;
use crate::report::{Report, json_list, json_quoted, strip_ansi};

impl Report {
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
            format!(
                "{},\"score\":{},\"cache\":{},\"tax\":{},\"placement\":{},\"ab\":{}",
                self.extra_json(),
                self.score.as_ref().map_or_else(|| "null".to_owned(), crate::scoreboard::Scoreboard::json),
                self.score.as_ref().and_then(|s| s.cache.as_ref()).map_or_else(|| "null".to_owned(), |c| c.json().to_string()),
                self.tax.as_ref().map_or_else(|| "null".to_owned(), crate::tax::Tax::json),
                self.placement.as_ref().map_or_else(|| "null".to_owned(), crate::placement::Placement::json),
                self.inrun.as_ref().map_or_else(|| "null".to_owned(), |s| s.json().to_string())
            ),
        )
    }

    /// The facts this report learned last: a lost device, the picture a capture
    /// made, and what the capture itself cost the run.
    ///
    /// Kept out of the format string above so the additions read as one object:
    /// `device_lost` is `{count, from_frame, first}`, `picture` is `null` or
    /// `{width, height, colours, sampled, black, blank, fully_black, common}`,
    /// and `capture` is `{asked, wrote, refused, note}`.
    pub(crate) fn extra_json(&self) -> String {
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
            "\"overrides\":{},\"frame_dump\":{},\"frames_presented\":{},\"pipelines_built\":{},\"shader_refusals\":{},\"shader_refusal_examples\":{},\"readback_timeouts\":{},\"device_lost\":{{\"count\":{},\"from_frame\":{},\"first\":{}}},\"picture\":{picture},\"golden\":{},\"frame_capture\":{},\"capture\":{{\"asked\":{},\"wrote\":{},\"refused\":{},\"note\":{}}},\"vram\":{},\"pipelines\":{},\"gpu_stats\":{},\"triage\":{},\"counters\":{},\"window\":{},\"range_probe\":{},\"trace_dt\":{},\"device_fault\":{},\"vuids\":{},\"zero_pass\":{},\"milestones\":{},\"hazards\":{},\"dxr\":{},\"work\":{},\"blocker\":{},\"gpu_lock\":{},\"warm\":{},\"perf\":{},\"lit_world\":{},\"srv_mapping\":{},\"footprint\":{},\"pending_at\":{},\"shader_times\":{},\"waits\":{},\"profile\":{},\"host_notes\":{},\"scene_clock\":{}",
            json_list(&self.overrides),
            json_list(&self.frame_dump),
            self.presented(),
            self.pipelines_built(),
            self.shader_refusals(),
            json_list(&self.refusals.examples()),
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
            self.counters.as_ref().and_then(crate::report_dxr::Dxr::from).map_or_else(|| "null".to_owned(), |d| d.json()),
            self.counters
                .as_ref()
                .and_then(|c| crate::report_work::Work::from(c, self.gpu_stats.as_ref()))
                .map_or_else(|| "null".to_owned(), |w| w.json()),
            self.blocker.as_ref().map_or_else(|| "null".to_owned(), crate::blocker::Blocker::json),
            self.gpu_lock.as_ref().map_or_else(|| "null".to_owned(), crate::gpu_lock::GpuLock::json),
            self.warm.as_ref().map_or_else(|| "null".to_owned(), crate::warm_auto::Summary::json),
            self.perf.as_ref().map_or_else(|| "null".to_owned(), crate::perf::Perf::json),
            self.lit_world.as_ref().map_or_else(|| "null".to_owned(), crate::lit_world::LitWorld::json),
            self.srv_mapping.as_ref().map_or_else(|| "null".to_owned(), crate::srv_mapping::SrvMapping::json),
            self.footprint.as_ref().map_or_else(|| "null".to_owned(), crate::footprint::Footprint::json),
            self.pending_at.as_ref().map_or_else(|| "null".to_owned(), |p| p.json(self.blocker.as_ref().map(|b| b.unbound_dispatches))),
            self.shader_times.as_ref().map_or_else(|| "null".to_owned(), |t| t.json(usize::MAX).to_string()),
            self.waits.as_ref().map_or_else(|| "null".to_owned(), crate::report_waits::Waits::json),
            self.profile.as_ref().map_or_else(|| "null".to_owned(), crate::profiler::Profile::json),
            json_list(&self.host_notes),
            self.world_clock.as_ref().map_or_else(|| "null".to_owned(), crate::world_clock::WorldClock::json),
        )
    }

}
