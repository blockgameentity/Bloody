//! The always-on counters of one run: what `victory-gpu`'s `counters` module
//! wrote to `VICTORY_COUNTERS` (rewritten once a second, so exact to within
//! that whenever the run was killed).
//!
//! A flat object of integers whose dotted names say what they count
//! (`t.<stage>.<thread>.p99_us`, `read.<reader>.<class>.bytes`,
//! `smaps.t40.wc.memfd_xmem.pss_kb`). The report prints the tables the plan's
//! phase 0 asks for; `report.json` carries every field as it was written.

use std::path::Path;

const STAGES: [&str; 10] = [
    "import",
    "import_maps",
    "import_vulkan",
    "readable",
    "image_create",
    "image_view",
    "detile",
    "upload",
    "texture",
    "publish",
];
const CLASSES: [&str; 4] = ["wc", "uc", "cached", "other"];

#[derive(Clone, Debug, Default)]
pub struct Counters {
    /// `name -> number`, in the order the child wrote them.
    pub fields: Vec<(String, u64)>,
}

impl Counters {
    /// Reads the counters file; `None` when the run wrote none.
    pub fn load(path: &Path) -> Option<Counters> {
        let text = std::fs::read_to_string(path).ok()?;
        let fields = crate::report_pipelines::parse(&text);
        (!fields.is_empty()).then_some(Counters { fields })
    }

    pub fn get(&self, name: &str) -> u64 {
        self.fields
            .iter()
            .find(|(n, _)| n == name)
            .map_or(0, |(_, v)| *v)
    }

    fn has(&self, name: &str) -> bool {
        self.fields.iter().any(|(n, _)| n == name)
    }

    /// The thread names that timed `stage`, from the field names.
    fn threads(&self, stage: &str) -> Vec<String> {
        let prefix = format!("t.{stage}.");
        let mut out: Vec<String> = Vec::new();
        for (name, _) in &self.fields {
            if let Some(rest) = name.strip_prefix(&prefix)
                && let Some(thread) = rest.strip_suffix(".count")
                && thread != "all"
            {
                out.push(thread.to_owned());
            }
        }
        out
    }

    fn timing(&self, stage: &str, thread: &str) -> String {
        let g = |what: &str| self.get(&format!("t.{stage}.{thread}.{what}"));
        format!(
            "n {:>7}  sum {:>9.1} ms  p50 {:>7} us  p99 {:>8} us  max {:>9} us",
            g("count"),
            g("sum_us") as f64 / 1000.0,
            g("p50_us"),
            g("p99_us"),
            g("max_us"),
        )
    }

    /// Lines for `report.txt`.
    pub fn lines(&self) -> Vec<String> {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
        let mut out = vec![format!(
            "counters      {:.1} s of process time; per-stage time by thread (`victory-gpu` counters):",
            self.get("uptime_ms") as f64 / 1000.0
        )];
        for stage in STAGES {
            if !self.has(&format!("t.{stage}.all.count")) {
                continue;
            }
            out.push(format!("  {stage:<14} all   {}", self.timing(stage, "all")));
            for thread in self.threads(stage) {
                out.push(format!(
                    "    {thread:<14}   {}",
                    self.timing(stage, &thread)
                ));
            }
        }
        let g = |n: &str| self.get(n);
        out.push(format!(
            "  imports       {} made ({:.0} MiB), {} live ({:.0} MiB), {} asked for that were there already",
            g("import.made"),
            mib(g("import.made_bytes")),
            g("import.live"),
            mib(g("import.live_bytes")),
            g("import.hits"),
        ));
        out.push(format!(
            "  stamps        {} descriptor slots looked at (`stamp_slot` calls)",
            g("stamp.calls")
        ));
        out.push(format!(
            "  images        {} made ({:.0} MiB of mip 0), {} live ({:.0} MiB)",
            g("image.made"),
            mib(g("image.made_bytes")),
            g("image.live"),
            mib(g("image.live_bytes")),
        ));
        out.push(format!(
            "  slot rings    placed {} binds over {} slots = {} overwrites; sampled {} binds over {} = {}",
            g("ring.placed.binds"),
            g("ring.placed.size"),
            g("ring.placed.overwrites"),
            g("ring.sampled.binds"),
            g("ring.sampled.size"),
            g("ring.sampled.overwrites"),
        ));
        out.push(format!(
            "  heap          {} descriptors at {:#x}; highest written {}, highest non-zero {}",
            g("heap.count"),
            g("heap.start"),
            g("heap.written_high"),
            g("heap.nonzero_high"),
        ));
        self.memory_lines(&mut out, gib, mib);
        self.smaps_lines(&mut out);
        out
    }

    fn memory_lines(
        &self,
        out: &mut Vec<String>,
        gib: impl Fn(u64) -> f64,
        mib: impl Fn(u64) -> f64,
    ) {
        let g = |n: &str| self.get(n);
        let row = |label: &str, f: &dyn Fn(&str) -> String| {
            let cells: Vec<String> = CLASSES.iter().map(|c| format!("{c} {}", f(c))).collect();
            format!("  {label:<13} {}", cells.join("  |  "))
        };
        out.push(row("title virtual", &|c| {
            format!(
                "{:.2} GiB live ({} res.), {:.2} GiB ever",
                gib(g(&format!("mem.virtual_live.{c}.bytes"))),
                g(&format!("mem.virtual_live.{c}.count")),
                gib(g(&format!("mem.reserved.{c}.bytes")))
            )
        }));
        out.push(row("physical", &|c| {
            format!(
                "{:.2} GiB shown, {:.2} GiB mapped in all",
                gib(g(&format!("phys.shown.{c}.bytes"))),
                gib(g(&format!("mem.mapped.{c}.bytes")))
            )
        }));
        out.push(row("aliased", &|c| {
            format!(
                "{} pages ({} extra views, {} mixed-class)",
                g(&format!("phys.aliased.{c}.pages")),
                g(&format!("phys.aliased.{c}.extra_views")),
                g(&format!("phys.aliased.{c}.mixed_class_pages"))
            )
        }));
        let total: u64 = CLASSES
            .iter()
            .map(|c| g(&format!("tex.made.{c}.bytes")))
            .sum();
        out.push(row("textures made", &|c| {
            let b = g(&format!("tex.made.{c}.bytes"));
            format!(
                "{} ({:.0} MiB, {:.1} %)",
                g(&format!("tex.made.{c}.count")),
                mib(b),
                100.0 * b as f64 / total.max(1) as f64
            )
        }));
        for (kind, names) in [
            (
                "read",
                [
                    "descriptor",
                    "heap_scan",
                    "detile",
                    "upload",
                    "copy_rows",
                    "mapped_compare",
                ]
                .as_slice(),
            ),
            (
                "write",
                ["dstorage", "stamp", "copy_rows", "retile"].as_slice(),
            ),
        ] {
            for name in names {
                if CLASSES
                    .iter()
                    .all(|c| !self.has(&format!("{kind}.{name}.{c}.bytes")))
                {
                    continue;
                }
                out.push(row(&format!("{kind} {name}"), &|c| {
                    format!(
                        "{:.1} MiB in {}",
                        mib(g(&format!("{kind}.{name}.{c}.bytes"))),
                        g(&format!("{kind}.{name}.{c}.count"))
                    )
                }));
            }
        }
        let shapes: Vec<&str> = self
            .fields
            .iter()
            .filter_map(|(n, _)| n.strip_prefix("shape.")?.strip_suffix(".calls"))
            .collect();
        if !shapes.is_empty() {
            let cells: Vec<String> = shapes
                .iter()
                .map(|s| {
                    format!(
                        "prot/attrs {s}: {} x {:.0} MiB",
                        g(&format!("shape.{s}.calls")),
                        mib(g(&format!("shape.{s}.bytes")))
                    )
                })
                .collect();
            out.push(format!("  asked for     {}", cells.join("; ")));
        }
    }

    fn smaps_lines(&self, out: &mut Vec<String>) {
        let mut marks: Vec<u64> = self
            .fields
            .iter()
            .filter_map(|(n, _)| {
                n.strip_prefix("smaps.t")?
                    .strip_suffix(".pss_kb")?
                    .parse()
                    .ok()
            })
            .collect();
        marks.sort_unstable();
        marks.dedup();
        for t in marks {
            let p = |k: &str| format!("smaps.t{t}.{k}");
            let mut classes: Vec<String> = Vec::new();
            let mut seen: Vec<&str> = Vec::new();
            for (n, v) in &self.fields {
                if let Some(rest) = n
                    .strip_prefix(&format!("smaps.t{t}."))
                    .and_then(|r| r.strip_suffix(".pss_kb"))
                    && rest.contains('.')
                    && !seen.contains(&rest)
                {
                    seen.push(rest);
                    classes.push(format!("{rest} {} MiB", v / 1024));
                }
            }
            out.push(format!(
                "  smaps t={t:<3}   PSS {} MiB, RSS {} MiB, {} mappings (age {:.1} s); vram usage {} MiB; PSS by class.backing: {}",
                self.get(&p("pss_kb")) / 1024,
                self.get(&p("rss_kb")) / 1024,
                self.get(&p("mappings")),
                self.get(&p("age_ms")) as f64 / 1000.0,
                self.get(&p("usage_device_bytes")) / (1024 * 1024),
                classes.join(", "),
            ));
        }
    }

    /// The `"counters"` object for `report.json`.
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

    fn counters(text: &str) -> Counters {
        Counters {
            fields: crate::report_pipelines::parse(text),
        }
    }

    #[test]
    fn the_stage_table_lists_each_thread_after_the_total() {
        let c = counters(
            "{\"uptime_ms\":9000,\"t.upload.guest-23.count\":4,\"t.upload.guest-23.sum_us\":8000,\
             \"t.upload.guest-23.p50_us\":1500,\"t.upload.guest-23.p99_us\":3000,\"t.upload.guest-23.max_us\":3100,\
             \"t.upload.all.count\":4,\"t.upload.all.sum_us\":8000,\"t.upload.all.p50_us\":1500,\"t.upload.all.p99_us\":3000,\"t.upload.all.max_us\":3100}",
        );
        assert_eq!(c.threads("upload"), vec!["guest-23"]);
        let lines = c.lines();
        assert!(
            lines[1].contains("upload")
                && lines[1].contains("n       4")
                && lines[1].contains("p99     3000 us"),
            "{lines:?}"
        );
        assert!(lines[2].contains("guest-23"), "{lines:?}");
        assert!(
            !lines.iter().any(|l| l.contains("  detile")),
            "stages with no samples are left out"
        );
    }

    #[test]
    fn texture_bytes_are_given_as_a_share_by_class() {
        let c = counters(
            "{\"tex.made.wc.count\":3,\"tex.made.wc.bytes\":3145728,\"tex.made.cached.count\":1,\"tex.made.cached.bytes\":1048576}",
        );
        let text = c.lines().join("\n");
        assert!(
            text.contains("wc 3 (3 MiB, 75.0 %)") && text.contains("cached 1 (1 MiB, 25.0 %)"),
            "{text}"
        );
    }

    #[test]
    fn a_smaps_sample_prints_its_classes() {
        let c = counters(
            "{\"smaps.t40.pss_kb\":2097152,\"smaps.t40.rss_kb\":3145728,\"smaps.t40.mappings\":900,\"smaps.t40.age_ms\":40100,\"smaps.t40.wc.memfd_xmem.pss_kb\":1048576,\"smaps.t40.wc.memfd_xmem.rss_kb\":1048576}",
        );
        let text = c.lines().join("\n");
        assert!(
            text.contains("smaps t=40")
                && text.contains("PSS 2048 MiB")
                && text.contains("wc.memfd_xmem 1024 MiB"),
            "{text}"
        );
        assert!(c.json().contains("\"smaps.t40.mappings\":900"));
    }

    #[test]
    fn no_file_is_no_section() {
        assert!(Counters::load(Path::new("/nonexistent/counters.json")).is_none());
    }
}
