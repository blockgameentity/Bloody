//! The GPU-side counters of one run: what `victory-vulkan`'s `stats` module
//! wrote to `VICTORY_GPU_STATS` (rewritten every 200 ms at a submission, so
//! exact to within that whenever the run was killed).
//!
//! They answer the questions of `docs/vulkan-1.4.md` step 1: does a Set 1 slot
//! or a root-parameter slice get overwritten before the submission that reads
//! it has run, how large is a submission, and what the host copies and the
//! device memory budget come to.

use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct GpuStats {
    /// `name -> number`, in the order the child wrote them.
    pub fields: Vec<(String, u64)>,
}

impl GpuStats {
    /// Reads the counters file; `None` when the run wrote none (no queue).
    pub fn load(path: &Path) -> Option<GpuStats> {
        let text = std::fs::read_to_string(path).ok()?;
        let fields = crate::report_pipelines::parse(&text);
        (!fields.is_empty()).then_some(GpuStats { fields })
    }

    pub fn get(&self, name: &str) -> u64 {
        self.fields
            .iter()
            .find(|(n, _)| n == name)
            .map_or(0, |(_, v)| *v)
    }

    /// Lines for `report.txt`.
    pub fn lines(&self) -> Vec<String> {
        let g = |n| self.get(n);
        let secs = (g("uptime_ms") as f64 / 1000.0).max(0.001);
        let mib = |n| g(n) as f64 / (1024.0 * 1024.0);
        let subs = g("submissions").max(1);
        let mut out = vec![format!(
            "gpu stats     {} submissions in {secs:.1} s; {} slices ({} max per submission, ring {}), {} overwritten in flight",
            g("submissions"),
            g("slices_total"),
            g("slices_max_per_submission"),
            g("slice_ring"),
            g("slice_overwrites_inflight"),
        )];
        out.push(format!(
            "  set 1 slots   {} texture binds ({} max per submission), {} rebinds of a named slot, {} before the submission that named it ran",
            g("texture_binds"),
            g("texture_binds_max_per_submission"),
            g("slot_rebinds"),
            g("slot_reuse_inflight"),
        ));
        out.push(format!(
            "  per submission {:.1} barriers ({} max), {:.1} pass opens ({} max)",
            g("barriers_total") as f64 / subs as f64,
            g("barriers_max_per_submission"),
            g("passes_total") as f64 / subs as f64,
            g("passes_max_per_submission"),
        ));
        out.extend(self.barrier_lines());
        out.push(format!(
            "  host copies   {} copies, {:.1} MiB ({:.2} MiB/s)",
            g("host_copies"),
            mib("host_copy_bytes"),
            mib("host_copy_bytes") / secs,
        ));
        if g("pointer_table_publishes") > 0 {
            out.push(format!(
                "  ptr table     {} publish(es), {} range(s) the guard admits, {} access(es) refused (VICTORY_PTR_CHECK)",
                g("pointer_table_publishes"),
                g("pointer_table_entries"),
                g("pointer_refused"),
            ));
        }
        if g("descriptor_heaps_bound") > 0 {
            out.push(format!(
                "  desc heaps    {} bind(s) of the mirror heap (VICTORY_DESC_HEAP)",
                g("descriptor_heaps_bound"),
            ));
        }
        if g("staged_uploads") + g("staged_refreshes") > 0 {
            out.push(format!(
                "  staging       {} uploads + {} refreshes, {:.1} MiB; ring {:.0} MiB (high {:.0}), {} one-off, {} waits, {} refused",
                g("staged_uploads"),
                g("staged_refreshes"),
                mib("staged_bytes"),
                mib("staged_ring_bytes"),
                mib("staged_ring_high_bytes"),
                g("staged_overflows"),
                g("staged_ring_waits"),
                g("staged_refused"),
            ));
        }
        if g("budget_device_bytes") > 0 {
            out.push(format!(
                "  vram budget   {:.0} MiB budget, {:.0} MiB usage, peak {:.0} MiB",
                mib("budget_device_bytes"),
                mib("usage_device_bytes"),
                mib("budget_peak_usage_bytes"),
            ));
        }
        out
    }

    /// `barriers` lines: `vkCmdPipelineBarrier2` calls per frame, by scope and cause
    /// (`victory_vulkan::barrier_census`). A drain between two kernels is booked to the first one by
    /// the GPU timestamps, so this is the only place a run says how many there were.
    pub fn barrier_lines(&self) -> Vec<String> {
        let g = |n| self.get(n);
        let calls = g("barrier_calls");
        if calls == 0 {
            return Vec::new();
        }
        let frames = g("barrier_frames").max(1) as f64;
        let per = |n: u64| n as f64 / frames;
        let mut out = vec![format!(
            "  barriers      {:.0}/frame ({} calls over {} frames; last frame {}, max {}): {:.0} memory + {:.0} image entries/frame, {:.0} calls/frame wait on ALL_COMMANDS, {:.0} image-only",
            per(calls),
            calls,
            g("barrier_frames"),
            g("barrier_per_frame_last"),
            g("barrier_per_frame_max"),
            per(g("barrier_memory_entries")),
            per(g("barrier_image_entries")),
            per(g("barrier_drain_calls")),
            per(g("barrier_image_only_calls")),
        )];
        out.push(format!(
            "  barrier why   clamp pre {:.0}/frame full + {:.0} scoped + {:.0} none (VICTORY_CLAMP_PRE), clamp post {:.0}; images {:.0} to GENERAL, {:.0} to attachment, {:.0} same-layout, {:.0} other; passes closed early {:.0} (barrier {:.0}, dispatch {:.0}, clamp {:.0}, clear {:.0}); timestamp marks {:.0}/frame (profiling only; a mark stalls nothing, 0.04 us in gate G22)",
            per(g("barrier_clamp_pre_full")),
            per(g("barrier_clamp_pre_scoped")),
            per(g("barrier_clamp_pre_none")),
            per(g("barrier_clamp_post")),
            per(g("barrier_image_to_general")),
            per(g("barrier_image_to_attachment")),
            per(g("barrier_image_same_layout")),
            per(g("barrier_image_other")),
            per(g("barrier_pass_closed_barrier") + g("barrier_pass_closed_dispatch") + g("barrier_pass_closed_clamp") + g("barrier_pass_closed_clear")),
            per(g("barrier_pass_closed_barrier")),
            per(g("barrier_pass_closed_dispatch")),
            per(g("barrier_pass_closed_clamp")),
            per(g("barrier_pass_closed_clear")),
            per(g("barrier_timestamp_marks")),
        ));
        let mut scopes: Vec<(&str, u64)> = self
            .fields
            .iter()
            .filter_map(|(n, v)| Some((n.strip_prefix("barrier_mem_")?, *v)))
            .collect();
        scopes.sort_by_key(|(_, v)| std::cmp::Reverse(*v));
        if !scopes.is_empty() {
            let top: Vec<String> = scopes
                .iter()
                .take(8)
                .map(|(n, v)| format!("{} {:.0}", n.replace("_to_", "->"), per(*v)))
                .collect();
            out.push(format!("  barrier scopes memory entries/frame, src->dst class: {}", top.join(", ")));
        }
        out
    }

    /// The `"gpu_stats"` object for `report.json`.
    pub fn json(&self) -> String {
        let body: Vec<String> = self
            .fields
            .iter()
            .map(|(n, v)| format!("\"{n}\":{v}"))
            .collect();
        format!("{{{}}}", body.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_reads_back_and_prints() {
        let dir = std::env::temp_dir().join(format!("victory-gpustats-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gpu.json");
        std::fs::write(
            &path,
            "{\"uptime_ms\":2000,\"submissions\":10,\"slices_total\":50,\"slot_reuse_inflight\":3}",
        )
        .unwrap();
        let got = GpuStats::load(&path).unwrap();
        assert_eq!(got.get("slot_reuse_inflight"), 3);
        assert!(got.lines()[0].starts_with("gpu stats     10 submissions in 2.0 s"));
        assert!(got.lines()[2].contains("per submission"));
        assert!(got.json().contains("\"slices_total\":50"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod barrier_tests {
    use super::*;

    #[test]
    fn the_barrier_census_prints_per_frame_figures_and_the_top_scopes() {
        let stats = GpuStats {
            fields: [
                ("submissions", 10),
                ("barrier_frames", 2),
                ("barrier_calls", 3800),
                ("barrier_memory_entries", 3000),
                ("barrier_image_entries", 800),
                ("barrier_drain_calls", 1200),
                ("barrier_clamp_pre_full", 1200),
                ("barrier_clamp_post", 1200),
                ("barrier_mem_all_to_compute", 1200),
                ("barrier_mem_compute_to_graphics", 1000),
            ]
            .into_iter()
            .map(|(n, v)| (n.to_owned(), v))
            .collect(),
        };
        let lines = stats.barrier_lines();
        assert!(lines[0].contains("1900/frame") && lines[0].contains("600 calls/frame wait on ALL_COMMANDS"), "{lines:?}");
        assert!(lines[1].contains("clamp pre 600/frame full"), "{lines:?}");
        assert!(!lines[1].contains("drain"), "a mark is not a drain: {lines:?}");
        assert!(lines[2].contains("all->compute 600, compute->graphics 500"), "{lines:?}");
        assert!(GpuStats::default().barrier_lines().is_empty(), "no census, no lines");
    }
}
