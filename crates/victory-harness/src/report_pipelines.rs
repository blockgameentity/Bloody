//! The pipeline counters of one run: what `victory-gpu` wrote to
//! `VICTORY_PIPELINE_STATS` (every new pipeline key, so exact whenever the run
//! was killed) and the null binds in the run's whole log.
//!
//! Neither can come from `Report::tail`: that keeps 2000 lines, a run logs far
//! more, and a count of lines in it is a count of the tail (a "1,995 null
//! binds" is that cap, not the run).

use std::io::{BufRead, BufReader};
use std::path::Path;

/// The line `victory-vulkan` logs for every bind of a null pipeline.
const NULL_BIND: &[u8] = b"a null host pipeline was bound";

#[derive(Clone, Debug, Default)]
pub struct PipelineStats {
    /// `name -> number`, in the order the child wrote them.
    pub fields: Vec<(String, u64)>,
    /// Binds of a null pipeline in the whole log (`None`: no log to read).
    pub null_binds: Option<u64>,
}

impl PipelineStats {
    /// Reads the counters file and counts null binds in `log`. `None` when the
    /// run wrote no counters (it built no pipeline, or is not this target).
    pub fn load(stats: &Path, log: Option<&Path>) -> Option<PipelineStats> {
        let text = std::fs::read_to_string(stats).ok()?;
        let fields = parse(&text);
        if fields.is_empty() {
            return None;
        }
        Some(PipelineStats {
            fields,
            null_binds: log.and_then(null_binds),
        })
    }

    pub fn get(&self, name: &str) -> u64 {
        self.fields
            .iter()
            .find(|(n, _)| n == name)
            .map_or(0, |(_, v)| *v)
    }

    /// Pipelines built: what `Report::pipelines_built` says when this exists.
    pub fn made(&self) -> u64 {
        self.get("made")
    }

    /// Lines for `report.txt`.
    pub fn lines(&self) -> Vec<String> {
        let g = |n| self.get(n);
        let mut out = vec![format!(
            "pipelines     {} keys ({} made, {} refused, {} binds held until their pass opened) from {} lookups; {} null binds, reasons in `work` below (queued: G={} GiantG={} C={} BigC={} GiantC={})",
            g("keys"),
            g("made"),
            g("refused"),
            g("waited_for_pass"),
            g("lookups"),
            self.null_binds
                .map_or_else(|| "?".to_owned(), |n| n.to_string()),
            g("queue_graphics"),
            g("queue_giant_graphics"),
            g("queue_compute"),
            g("queue_big_compute"),
            g("queue_giant_compute"),
        )];
        out.push(format!(
            "  shaders       {} vertex, {} pixel, {} (VS,PS) pairs, {} shader sets",
            g("vertex_shaders"),
            g("pixel_shaders"),
            g("vs_ps_pairs"),
            g("shader_sets"),
        ));
        out.push(format!(
            "  key fields    {} pass shapes ({} colour, {} depth), {} topologies, {} strides, {} blends, {} depth/stencils, {} element layouts",
            g("pass_shapes"),
            g("colour_formats"),
            g("depth_formats"),
            g("topologies"),
            g("strides"),
            g("blends"),
            g("depth_stencils"),
            g("element_layouts"),
        ));
        out.push(format!(
            "  if dynamic    {} keys with state dynamic, {} with the depth format too ({} VS x rect variants)",
            g("keys_if_state_dynamic"),
            g("keys_if_state_and_depth_dynamic"),
            g("vs_rect_variants"),
        ));
        out.push(format!(
            "  compile       {} ms in all, the slowest {} ms",
            g("pipeline_ms_total"),
            g("pipeline_ms_max"),
        ));
        if let Some(line) = self.libraries() {
            out.push(format!("  libraries     {line}"));
        }
        if let Some(line) = self.giants() {
            out.push(format!("  giants        {line}"));
        }
        out
    }

    /// The pipeline-library counters (the default, `VICTORY_GPL=0` off) in one line, `None`
    /// when the run made none.
    pub fn libraries(&self) -> Option<String> {
        let g = |n: &str| self.get(n);
        (g("gpl_link") + g("gpl_optimized") > 0).then(|| {
            format!(
                "{} pre-raster ({} cached), {} fragment ({} cached), {} output, {} fast links \
                 (slowest {} us), {} optimised (slowest {} ms)",
                g("gpl_pre_raster"),
                g("gpl_pre_raster_cached"),
                g("gpl_fragment"),
                g("gpl_fragment_cached"),
                g("gpl_output"),
                g("gpl_link"),
                g("gpl_link_us_max"),
                g("gpl_optimized"),
                g("gpl_optimized_us_max") / 1000,
            )
        })
    }

    /// The giant computes (> 1 MiB of SPIR-V) in one line, `None` for a run
    /// from before the cache-only probe. A giant still queued at the end was
    /// never compiled, so it is not in the cache for the next load either
    /// (gq-1: 188, an hour of cold compiles a load); one that missed was
    /// compiled in this run and saved with it. Nobody has to remember to warm
    /// them: the line names the command.
    pub fn giants(&self) -> Option<String> {
        if !self.fields.iter().any(|(n, _)| n == "giant_probe_hits") {
            return None;
        }
        let g = |n: &str| self.get(n);
        let uncached = g("queue_giant_compute");
        let mut line = format!(
            "{} from the cache, {} compiled cold in this run, {uncached} uncached",
            g("giant_probe_hits"),
            g("giant_probe_misses"),
        );
        if g("giant_probe_unsupported") > 0 {
            line.push_str(" (no cache-only create on this device: every giant compiles cold)");
        }
        if uncached > 0 {
            line.push_str(&format!(
                " -- {uncached} giants uncached (run victory precompile --giants --compute-from <this --out> <shaders.rpf>, \
                 under HEAVY_EXCLUSIVE=1 scripts/heavy nice -n 19)"
            ));
        }
        Some(line)
    }

    /// `"pipelines":{...}` for `report.json`: the counters and the null binds.
    pub fn json(&self) -> String {
        let mut body: Vec<String> = self
            .fields
            .iter()
            .map(|(n, v)| format!("\"{n}\":{v}"))
            .collect();
        body.push(format!(
            "\"null_binds\":{}",
            self.null_binds
                .map_or_else(|| "null".to_owned(), |n| n.to_string())
        ));
        format!("{{{}}}", body.join(","))
    }
}

/// `{"name":1,"other":2}` into pairs; anything else is skipped.
pub(crate) fn parse(text: &str) -> Vec<(String, u64)> {
    text.trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split(',')
        .filter_map(|pair| {
            let (name, value) = pair.split_once(':')?;
            Some((
                name.trim().trim_matches('"').to_owned(),
                value.trim().parse().ok()?,
            ))
        })
        .collect()
}

/// Null binds `log` reports (a rate-limited line counts every bind since the last, see
/// `crate::null_binds`), read in a stream: a log is hundreds of megabytes on a long run.
fn null_binds(log: &Path) -> Option<u64> {
    let mut reader = BufReader::new(std::fs::File::open(log).ok()?);
    let mut line = Vec::new();
    let mut tally = crate::null_binds::Tally::default();
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return Some(tally.total()),
            Ok(_) => {
                if line.windows(NULL_BIND.len()).any(|w| w == NULL_BIND) {
                    tally.add(&String::from_utf8_lossy(&line));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_object_of_numbers_reads_back() {
        let fields = parse("{\"lookups\":10,\"keys\":3,\"hits\":7}");
        assert_eq!(fields.len(), 3);
        assert_eq!(fields[1], ("keys".to_owned(), 3));
        assert!(parse("").is_empty());
    }

    #[test]
    fn null_binds_are_counted_in_the_whole_log() {
        let dir = std::env::temp_dir().join(format!("victory-nullbinds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("run.log");
        let stats = dir.join("stats.json");
        let line = "WARN victory_vulkan: a null host pipeline was bound: the bind is dropped\n";
        std::fs::write(&log, format!("{}x\n", line.repeat(3000))).unwrap();
        std::fs::write(&stats, "{\"keys\":2,\"made\":2}").unwrap();
        let got = PipelineStats::load(&stats, Some(&log)).unwrap();
        assert_eq!(got.null_binds, Some(3000));
        assert_eq!(got.made(), 2);
        assert!(got.json().ends_with("\"null_binds\":3000}"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn report_lines_show_live_giant_compute_queue_depth() {
        let stats = PipelineStats {
            fields: parse(
                "{\"keys\":10,\"made\":8,\"queue_graphics\":3,\"queue_giant_graphics\":1,\
                 \"queue_compute\":0,\"queue_big_compute\":2,\"queue_giant_compute\":0}",
            ),
            null_binds: Some(0),
        };
        let line = &stats.lines()[0];
        assert!(line.contains("(queued: G=3 GiantG=1 C=0 BigC=2 GiantC=0)"), "{line}");
    }

    /// gq-1 left 188 giants queued (never compiled, so not cached); gq2-1,
    /// after `precompile --giants`, took all 291 from the cache.
    #[test]
    fn giants_left_uncached_name_the_warm_that_builds_them() {
        let run = |text: &str| PipelineStats { fields: parse(text), null_binds: Some(0) };
        let gq1 = run("{\"keys\":1,\"giant_probe_hits\":94,\"giant_probe_misses\":197,\"giant_probe_unsupported\":0,\"queue_giant_compute\":188}");
        let line = gq1.giants().unwrap();
        assert!(line.starts_with("94 from the cache, 197 compiled cold in this run, 188 uncached"), "{line}");
        assert!(line.contains("188 giants uncached (run victory precompile --giants"), "{line}");
        assert!(gq1.lines().iter().any(|l| l.starts_with("  giants        94 from the cache")));

        let gq2 = run("{\"keys\":1,\"giant_probe_hits\":291,\"giant_probe_misses\":0,\"giant_probe_unsupported\":0,\"queue_giant_compute\":0}");
        let line = gq2.giants().unwrap();
        assert_eq!(line, "291 from the cache, 0 compiled cold in this run, 0 uncached");

        let old = run("{\"keys\":1,\"queue_giant_compute\":5}");
        assert!(old.giants().is_none(), "a run from before the probe has no giants line");
        assert!(!old.lines().iter().any(|l| l.contains("giants")));
    }
}
