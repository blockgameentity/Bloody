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
