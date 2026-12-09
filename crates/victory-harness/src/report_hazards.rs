//! The resource hazard detector's findings (`victory-gpu`'s `hazard.rs`):
//! the `hazard.*` counters of the run and the first logged `hazard:` examples
//! from `run-*.log`. Always in the report; "none" is an answer.

use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::report::{json_list, json_quoted};

/// Examples kept in the report (the child logs at most 24 per class).
const MAX_EXAMPLES: usize = 12;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hazards {
    /// `hazard.*` counters, in the order the child wrote them.
    pub counters: Vec<(String, u64)>,
    /// `hazard: ...` log lines, first ones only.
    pub examples: Vec<String>,
}

impl Hazards {
    /// Reads the counters' `hazard.*` fields and the log's examples. `None`
    /// when the run wrote neither (no counters file, no log).
    pub fn load(counters: Option<&crate::report_counters::Counters>, log: &Path) -> Option<Self> {
        let counters: Vec<(String, u64)> = counters
            .map(|c| c.fields.iter().filter(|(n, _)| n.starts_with("hazard.")).cloned().collect())
            .unwrap_or_default();
        let examples = std::fs::File::open(log)
            .ok()
            .map(|f| Self::examples_from(BufReader::new(f)))
            .unwrap_or_default();
        (!counters.is_empty() || !examples.is_empty()).then_some(Hazards { counters, examples })
    }

    pub fn examples_from(reader: impl BufRead) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for line in reader.lines().map_while(Result::ok) {
            if let Some(at) = line.rfind("hazard: ")
                && out.len() < MAX_EXAMPLES
                && !out.iter().any(|e| *e == line[at..])
            {
                out.push(line[at..].to_owned());
            }
        }
        out
    }

    pub fn get(&self, name: &str) -> u64 {
        self.counters.iter().find(|(n, _)| n == name).map_or(0, |(_, v)| *v)
    }

    /// Whether any hazard was counted.
    pub fn any(&self) -> bool {
        self.get("hazard.stale_image_read") + self.get("hazard.gpu_written_retired") > 0
    }

    /// Lines for `report.txt`.
    pub fn lines(&self) -> Vec<String> {
        let g = |n: &str| self.get(n);
        let mut out = vec![format!(
            "hazards: {} -- stale image read {} (srv after uav {}, uav after srv {}); GPU-written image retired {} (stale {}, desc changed {}, mip base {}, remap {}); stale kept {}; binds sampled {} storage {}; images {} ({} GPU-written)",
            if self.any() { "FOUND" } else { "none" },
            g("hazard.stale_image_read"),
            g("hazard.stale_image_read.srv_after_uav"),
            g("hazard.stale_image_read.uav_after_srv"),
            g("hazard.gpu_written_retired"),
            g("hazard.gpu_written_retired.stale"),
            g("hazard.gpu_written_retired.desc_changed"),
            g("hazard.gpu_written_retired.mip_base"),
            g("hazard.gpu_written_retired.remap"),
            g("hazard.gpu_written_stale_kept"),
            g("hazard.binds.sampled"),
            g("hazard.binds.storage"),
            g("hazard.images"),
            g("hazard.images_gpu_written"),
        )];
        out.extend(self.examples.iter().map(|e| format!("  {e}")));
        out
    }

    pub fn json(&self) -> String {
        let counters: Vec<String> = self.counters.iter().map(|(n, v)| format!("{}:{v}", json_quoted(n))).collect();
        format!("{{\"found\":{},\"counters\":{{{}}},\"examples\":{}}}", self.any(), counters.join(","), json_list(&self.examples))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_are_taken_from_the_log_without_the_prefix_noise() {
        let log = "INFO x\n2026 WARN victory_gpu::hazard: hazard: stale_image_read order=srv_after_uav this_key=0x1\nhazard: gpu_written_retired reason=remap key=0x2\nhazard: gpu_written_retired reason=remap key=0x2\n";
        let ex = Hazards::examples_from(log.as_bytes());
        assert_eq!(ex.len(), 2);
        assert!(ex[0].starts_with("hazard: stale_image_read"));
    }

    #[test]
    fn counters_decide_found_and_none() {
        let mut h = Hazards::default();
        assert!(h.lines()[0].starts_with("hazards: none"));
        h.counters.push(("hazard.stale_image_read".into(), 3));
        assert!(h.lines()[0].starts_with("hazards: FOUND"));
        assert!(h.json().starts_with("{\"found\":true"));
    }
}
