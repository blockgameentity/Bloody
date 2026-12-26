//! Progression telemetry for `victory-soak`:
//! - Deduplicated Vulkan validation error (`[ VUID-... ]`) summary (`report.txt` / `report.json`).
//! - Sibling directory resolver for `--warm-from latest` and `--vs latest`.
//! - Compact 3-line `--vs <dir|latest>` scoreboard (`PSS peak`, `VRAM peak`, Top-1 GPU shader, `VUIDs`, `verdict`).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::report::{Report, json_quoted, strip_ansi};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VuidSummary {
    pub total_errors: usize,
    pub entries: Vec<(String, u64)>,
}

impl VuidSummary {
    pub fn load(log: &Path) -> Self {
        let Ok(file) = std::fs::File::open(log) else {
            return Self::default();
        };
        Self::parse_reader(BufReader::new(file))
    }

    pub fn parse_reader(reader: impl BufRead) -> Self {
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        let mut total_errors = 0usize;
        for line in reader.lines().map_while(std::result::Result::ok) {
            let clean = strip_ansi(&line);
            if !clean.contains("Validation Error") {
                continue;
            }
            total_errors += 1;
            let name = extract_vuid(&clean).unwrap_or("(untagged)");
            *counts.entry(name.to_owned()).or_insert(0) += 1;
        }
        let mut entries: Vec<(String, u64)> = counts.into_iter().collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Self {
            total_errors,
            entries,
        }
    }

    pub fn lines(&self) -> Vec<String> {
        if self.total_errors == 0 && self.entries.is_empty() {
            return Vec::new();
        }
        let mut out = vec![format!(
            "vuids         {} unique ({} validation error line(s)):",
            self.entries.len(),
            self.total_errors
        )];
        for (name, count) in self.entries.iter().take(24) {
            out.push(format!("  {count:>7}x {name}"));
        }
        if self.entries.len() > 24 {
            out.push(format!("  ... and {} more", self.entries.len() - 24));
        }
        out
    }

    pub fn json(&self) -> String {
        let items: Vec<String> = self
            .entries
            .iter()
            .map(|(name, count)| format!("{{\"name\":{},\"count\":{count}}}", json_quoted(name)))
            .collect();
        format!(
            "{{\"total\":{},\"entries\":[{}]}}",
            self.total_errors,
            items.join(",")
        )
    }
}

fn extract_vuid(line: &str) -> Option<&str> {
    let at = line.find("VUID-")?;
    let rest = &line[at..];
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, ']' | ',' | ':' | ')' | '"'))
        .unwrap_or(rest.len());
    (end > "VUID-".len()).then_some(&rest[..end])
}

/// Finds the newest sibling directory under `out`'s parent (excluding `out`
/// itself) for which `stamp(dir)` returns `Some(mtime)`.
pub fn newest_sibling_dir(
    out: &Path,
    mut stamp: impl FnMut(&Path) -> Option<SystemTime>,
) -> Option<PathBuf> {
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let out_canon = std::fs::canonicalize(out).ok();
    let out_name = out.file_name();
    let entries = std::fs::read_dir(parent).ok()?;
    let mut best: Option<(SystemTime, String, PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let is_self = match (&out_canon, std::fs::canonicalize(&path).ok()) {
            (Some(a), Some(b)) => a == &b,
            _ => path == out || (out_name.is_some() && path.file_name() == out_name),
        };
        if is_self {
            continue;
        }
        let Some(mtime) = stamp(&path) else {
            continue;
        };
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let better = match &best {
            None => true,
            Some((bt, bn, _)) => (mtime, &name) > (*bt, bn),
        };
        if better {
            best = Some((mtime, name, path));
        }
    }
    best.map(|(_, _, p)| p)
}

/// Resolves `--vs <dir|latest>` and builds the compact 3-line progress
/// scoreboard for the top of `report.txt`.
pub fn vs_lines(vs: Option<&Path>, out: &Path, report: &Report) -> Vec<String> {
    let Some(spec) = vs else {
        return Vec::new();
    };
    let report_path = if spec == Path::new("latest") {
        let Some(dir) = newest_sibling_dir(out, |d| {
            std::fs::metadata(d.join("report.json"))
                .ok()
                .and_then(|m| m.modified().ok())
        }) else {
            let parent = out.parent().unwrap_or_else(|| Path::new("."));
            return vec![format!(
                "delta vs latest: no prior sibling report.json found under {}",
                parent.display()
            )];
        };
        dir.join("report.json")
    } else if spec.is_dir() {
        spec.join("report.json")
    } else {
        spec.to_path_buf()
    };
    let Ok(text) = std::fs::read_to_string(&report_path) else {
        return vec![format!(
            "delta vs {} : could not read report.json",
            report_path.display()
        )];
    };
    let prev_dir = report_path.parent().unwrap_or_else(|| Path::new("."));
    let prev_name = if report_path.file_name().and_then(|n| n.to_str()) == Some("report.json") {
        prev_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| report_path.display().to_string())
    } else {
        report_path.display().to_string()
    };
    score_lines(&prev_name, prev_dir, &text, out, report)
}

fn score_lines(
    prev_name: &str,
    prev_dir: &Path,
    prev_json: &str,
    cur_dir: &Path,
    report: &Report,
) -> Vec<String> {
    let prev_verdict = json_str(prev_json, "verdict").unwrap_or_else(|| "?".to_owned());
    let now_verdict = report.stop_reason();
    let prev_vuids = json_u64_after(prev_json, "\"vuids\":{", "\"total\":");
    let now_vuids = report.validation_errors() as u64;
    let vuid_str = match prev_vuids {
        Some(p) => format!("{p} -> {now_vuids}{}", signed_delta_i64(now_vuids as i64 - p as i64)),
        None => format!("? -> {now_vuids}"),
    };
    let prev_pss = json_u64(prev_json, "\"pss_peak\":").map(|b| b >> 20);
    let pss_str = fmt_mib_delta(prev_pss, Some(report.pss_peak >> 20));
    let prev_vram = json_u64_after(prev_json, "\"vram\":{", "\"peak_mib\":");
    let now_vram = report.vram.as_ref().map(|v| v.peak);
    let vram_str = fmt_mib_delta(prev_vram, now_vram);
    let prev_top1 = json_top1(prev_json);
    let now_top1 = report
        .triage
        .as_ref()
        .and_then(|t| t.top_shaders.first())
        .map(|s| (s.label.as_str(), s.ms_per_dispatch));
    let top1_str = match (prev_top1, now_top1) {
        (Some((_, p_ms)), Some((n_lbl, n_ms))) => {
            format!("{p_ms:.1} -> {n_ms:.1} ms/dispatch ({:+.1} ms) [{n_lbl}]", n_ms - p_ms)
        }
        (None, Some((n_lbl, n_ms))) => format!("? -> {n_ms:.1} ms/dispatch [{n_lbl}]"),
        (Some((p_lbl, p_ms)), None) => format!("{p_ms:.1} -> ? ms/dispatch [was {p_lbl}]"),
        (None, None) => "none".to_owned(),
    };
    let mut out = vec![
        format!("delta vs {prev_name}: verdict {prev_verdict} -> {now_verdict} | VUIDs {vuid_str}"),
        format!("delta mem    : PSS peak {pss_str} | VRAM peak {vram_str}"),
        format!("delta top-1  : {top1_str}"),
    ];
    if let Some(world_line) = world_delta_line(prev_dir, prev_json, cur_dir, report) {
        out.push(world_line);
    }
    if let Some(lit) = &report.lit_world
        && let Some(line) = crate::lit_world::vs_line(prev_json, lit)
    {
        out.push(line);
    }
    if let Some(perf) = &report.perf
        && let Some(line) = crate::perf::vs_line(prev_json, perf)
    {
        out.push(line);
    }
    if let Some(scene) = report.perf.as_ref().and_then(|p| p.scene.as_ref()) {
        out.extend(crate::scene::vs_lines(prev_dir, scene));
    }
    out.extend(crate::report_score::vs_lines(prev_json, prev_dir, report));
    out.extend(crate::score_valid::vs_line(prev_json, report));
    if let Some(now) = &report.milestones {
        let prev = crate::milestones::Milestones::previous(prev_json, prev_dir);
        out.extend(now.delta_lines(prev.as_ref(), "delta mile   : "));
    }
    out
}

fn world_delta_line(
    prev_dir: &Path,
    prev_json: &str,
    cur_dir: &Path,
    report: &Report,
) -> Option<String> {
    let prev_pipes = json_u64_after(prev_json, "\"pipelines\":{", "\"made\":")
        .zip(json_u64_after(prev_json, "\"pipelines\":{", "\"keys\":"));
    let cur_pipes = report
        .pipelines
        .as_ref()
        .map(|p| (p.get("made"), p.get("keys")));
    let prev_m = load_world_metrics(prev_dir);
    let cur_m = load_world_metrics(cur_dir);
    let prev_ind = indirect_nonzero_pct(prev_dir);
    let cur_ind = indirect_nonzero_pct(cur_dir);
    if prev_pipes.is_none()
        && cur_pipes.is_none()
        && prev_m.gbuffer_rt0_pct.is_none()
        && cur_m.gbuffer_rt0_pct.is_none()
        && prev_m.main_lighting_pct.is_none()
        && cur_m.main_lighting_pct.is_none()
        && prev_m.sky_pct.is_none()
        && cur_m.sky_pct.is_none()
        && prev_ind.is_none()
        && cur_ind.is_none()
    {
        return None;
    }
    let mut parts = Vec::new();
    if prev_pipes.is_some() || cur_pipes.is_some() {
        let p = match (prev_pipes, cur_pipes) {
            (Some((pm, pk)), Some((cm, ck))) => {
                format!("{pm}/{pk} -> {cm}/{ck}{}", signed_delta_i64(cm as i64 - pm as i64))
            }
            (None, Some((cm, ck))) => format!("? -> {cm}/{ck}"),
            (Some((pm, pk)), None) => format!("{pm}/{pk} -> ?"),
            (None, None) => "?".to_owned(),
        };
        parts.push(format!("pipes {p}"));
    }
    if prev_m.gbuffer_rt0_pct.is_some() || cur_m.gbuffer_rt0_pct.is_some() {
        parts.push(format!("GBuffer {}", fmt_pct_delta(prev_m.gbuffer_rt0_pct, cur_m.gbuffer_rt0_pct)));
    }
    if prev_m.main_lighting_pct.is_some() || cur_m.main_lighting_pct.is_some() {
        parts.push(format!("Light {}", fmt_pct_delta(prev_m.main_lighting_pct, cur_m.main_lighting_pct)));
    }
    if prev_m.sky_pct.is_some() || cur_m.sky_pct.is_some() {
        parts.push(format!("Sky {}", fmt_pct_delta(prev_m.sky_pct, cur_m.sky_pct)));
    }
    if prev_ind.is_some() || cur_ind.is_some() {
        parts.push(format!("Indirect {}", fmt_pct_delta(prev_ind, cur_ind)));
    }
    Some(format!("delta world  : {}", parts.join(" | ")))
}

fn load_world_metrics(dir: &Path) -> crate::contact_sheet::WorldPassMetrics {
    std::fs::read_to_string(dir.join("passes.md"))
        .map(|t| crate::contact_sheet::extract_world_metrics(&crate::contact_sheet::parse_passes_md(&t)))
        .unwrap_or_default()
}

fn fmt_pct_delta(prev: Option<f64>, now: Option<f64>) -> String {
    match (prev, now) {
        (Some(p), Some(n)) => {
            let d = n - p;
            if d.abs() < 0.005 {
                format!("{p:.2}% -> {n:.2}% (=)")
            } else {
                format!("{p:.2}% -> {n:.2}% ({d:+.2}%)")
            }
        }
        (None, Some(n)) => format!("? -> {n:.2}%"),
        (Some(p), None) => format!("{p:.2}% -> ?"),
        (None, None) => "?".to_owned(),
    }
}

/// Parses the latest `draw_mesh=NONZERO/TOTAL` indirect non-zero % from `run-*.log`.
fn indirect_nonzero_pct(dir: &Path) -> Option<f64> {
    let log = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("run-") && n.ends_with(".log"))
        })?;
    let text = std::fs::read_to_string(log).ok()?;
    let mut last = None;
    for line in text.lines() {
        if !line.contains("draw_mesh") {
            continue;
        }
        let clean = strip_ansi(line);
        if let Some(at) = clean.find("draw_mesh") {
            let rest = clean[at + "draw_mesh".len()..].trim_start_matches([' ', '=']);
            let mut parts = rest.split('/');
            let nz: Option<u64> = parts
                .next()
                .map(|s| s.chars().take_while(char::is_ascii_digit).collect::<String>())
                .and_then(|s| s.parse().ok());
            let tot: Option<u64> = parts
                .next()
                .map(|s| s.chars().take_while(char::is_ascii_digit).collect::<String>())
                .and_then(|s| s.parse().ok());
            if let (Some(n), Some(t)) = (nz, tot)
                && t > 0
            {
                last = Some(100.0 * n as f64 / t as f64);
            }
        }
    }
    last
}

fn signed_delta_i64(d: i64) -> String {
    if d == 0 {
        " (=)".to_owned()
    } else {
        format!(" ({d:+})")
    }
}

fn fmt_mib_delta(prev: Option<u64>, now: Option<u64>) -> String {
    match (prev, now) {
        (Some(p), Some(n)) => {
            let d = n as i64 - p as i64;
            format!(
                "{p} -> {n} MiB{}",
                if d == 0 { " (=)".to_owned() } else { format!(" ({d:+} MiB)") }
            )
        }
        (None, Some(n)) => format!("? -> {n} MiB"),
        (Some(p), None) => format!("{p} -> ? MiB"),
        (None, None) => "?".to_owned(),
    }
}

fn json_str(text: &str, key: &str) -> Option<String> {
    let marker = format!("\"{key}\":");
    let at = text.find(&marker)? + marker.len();
    let rest = text[at..].trim_start().strip_prefix('"')?;
    Some(rest.split('"').next()?.to_owned())
}

fn json_u64(text: &str, marker: &str) -> Option<u64> {
    let at = text.find(marker)? + marker.len();
    let digits: String = text[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn json_u64_after(text: &str, section: &str, marker: &str) -> Option<u64> {
    let at = text.find(section)? + section.len();
    json_u64(&text[at..], marker)
}

fn json_top1(text: &str) -> Option<(String, f64)> {
    let at = text.find("\"top_shaders\":[")? + "\"top_shaders\":[".len();
    let slice = &text[at..];
    if slice.starts_with(']') {
        return None;
    }
    let end = slice.find('}')?;
    let item = &slice[..end];
    let label = json_str(item, "label")?;
    let ms_at = item.find("\"ms_per_dispatch\":")? + "\"ms_per_dispatch\":".len();
    let ms_raw: String = item[ms_at..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let ms: f64 = ms_raw.parse().ok()?;
    Some((label, ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report_triage::{PipelineTriage, TopShader};
    use crate::vram_proc::ProcessVram;

    #[test]
    fn deduplicates_validation_errors_and_ignores_vuid_reference_warnings() {
        let log = "\
INFO victory_vulkan: warning: every VUID-VkShaderModuleCreateInfo-pCode-08742 is expected on this host\n\
\x1b[31mERROR\x1b[0m Validation Error: [ VUID-VkColorBlendEquationEXT-dualSrcBlend-07358 ] | MessageID = 0x123\n\
ERROR Validation Error: [ VUID-VkColorBlendEquationEXT-dualSrcBlend-07360 ] | MessageID = 0x456\n\
ERROR Validation Error: [ VUID-VkColorBlendEquationEXT-dualSrcBlend-07358 ] | MessageID = 0x123\n";
        let summary = VuidSummary::parse_reader(std::io::Cursor::new(log));
        assert_eq!(summary.total_errors, 3);
        assert_eq!(
            summary.entries,
            vec![
                ("VUID-VkColorBlendEquationEXT-dualSrcBlend-07358".to_owned(), 2),
                ("VUID-VkColorBlendEquationEXT-dualSrcBlend-07360".to_owned(), 1),
            ]
        );
        let lines = summary.lines().join("\n");
        assert!(lines.contains("2 unique (3 validation error line(s))"), "{lines}");
        assert!(lines.contains("2x VUID-VkColorBlendEquationEXT-dualSrcBlend-07358"), "{lines}");
        assert!(summary.json().contains("\"total\":3"), "{}", summary.json());
    }

    #[test]
    fn formats_three_line_vs_scoreboard_and_resolves_latest_sibling() {
        let base = std::env::temp_dir().join(format!("victory-vs-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let prev = base.join("world-rel-98");
        let cur = base.join("world-rel-99");
        std::fs::create_dir_all(&prev).unwrap();
        std::fs::create_dir_all(&cur).unwrap();
        std::fs::write(
            prev.join("report.json"),
            format!(
                r#"{{"verdict":"stalled","pss_peak":{},"vram":{{"peak_mib":8000}},"triage":{{"top_shaders":[{{"label":"PS_Slow","ms_per_dispatch":120.5,"total_ms":120.5,"dispatches":1}}]}},"vuids":{{"total":4,"entries":[]}}}}"#,
                18000u64 << 20
            ),
        )
        .unwrap();

        let mut report = Report::empty_for_tests();
        report.stopped = Some("ran past --for");
        report.pss_peak = 16500 << 20;
        report.vram = Some(ProcessVram {
            peak: 7500,
            ..ProcessVram::default()
        });
        report.vuids = VuidSummary {
            total_errors: 1,
            entries: vec![("VUID-test-0001".to_owned(), 1)],
        };
        report.triage = Some(PipelineTriage {
            top_shaders: vec![TopShader {
                label: "MS_Fast".to_owned(),
                ms_per_dispatch: 45.0,
                total_ms: 45.0,
                dispatches: 1,
            }],
            ..PipelineTriage::default()
        });

        let lines = vs_lines(Some(Path::new("latest")), &cur, &report);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(lines[0].contains("delta vs world-rel-98: verdict stalled -> ran past --for | VUIDs 4 -> 1 (-3)"), "{}", lines[0]);
        assert!(lines[1].contains("PSS peak 18000 -> 16500 MiB (-1500 MiB) | VRAM peak 8000 -> 7500 MiB (-500 MiB)"), "{}", lines[1]);
        assert!(lines[2].contains("120.5 -> 45.0 ms/dispatch (-75.5 ms) [MS_Fast]"), "{}", lines[2]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_and_vs_flags_parse_and_render_in_overrides_and_report() {
        let opts = crate::cli::parse(
            [
                "--validate",
                "--vs",
                "latest",
                "--warm-from",
                "latest",
                "--",
                "true",
            ]
            .into_iter()
            .map(std::ffi::OsString::from),
        )
        .unwrap();
        assert!(opts.validate);
        assert!(opts.fail_on_vuid);
        assert_eq!(opts.vs.as_deref(), Some(Path::new("latest")));
        assert_eq!(opts.warm_from.as_deref(), Some(Path::new("latest")));
        let overrides = crate::env_banner::collect_from(&opts, Vec::<(String, String)>::new());
        assert!(overrides.contains(&"--validate".to_owned()), "{overrides:?}");
        assert!(overrides.contains(&"--vs=latest".to_owned()), "{overrides:?}");

        let mut report = Report::empty_for_tests();
        report.vs_lines = vec![
            "delta vs prev: verdict stalled -> exited | VUIDs 2 -> 1 (-1)".to_owned(),
            "delta mem    : PSS peak 100 -> 90 MiB (-10 MiB) | VRAM peak ?".to_owned(),
            "delta top-1  : none".to_owned(),
        ];
        report.vuids = VuidSummary {
            total_errors: 1,
            entries: vec![("VUID-test-0001".to_owned(), 1)],
        };
        let text = report.lines().join("\n");
        assert!(text.starts_with("delta vs prev:"), "{text}");
        assert!(text.contains("vuids         1 unique (1 validation error line(s)):"), "{text}");
        let json = report.json(&[], &[], &[]);
        assert!(json.contains("\"vuids\":{\"total\":1,\"entries\":[{\"name\":\"VUID-test-0001\",\"count\":1}]}"), "{json}");
    }

    #[test]
    fn formats_world_scoreboard_with_pipelines_passes_and_indirect() {
        let base = std::env::temp_dir().join(format!("victory-world-vs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let prev = base.join("world-rel-107");
        let cur = base.join("world-rel-108");
        std::fs::create_dir_all(&prev).unwrap();
        std::fs::create_dir_all(&cur).unwrap();
        std::fs::write(
            prev.join("report.json"),
            r#"{"verdict":"ran past --for","pss_peak":0,"pipelines":{"keys":770,"made":284},"vuids":{"total":0,"entries":[]}}"#,
        )
        .unwrap();
        std::fs::write(
            prev.join("passes.md"),
            "| #4 | `0x1` | 128x128 | `R16G16B16A16_SFLOAT` | ps_sky | 0.78% | 0..1 | 0 | `p4.png` |\n\
             | #5 | `0x2` | 2560x1440 | `R8G8B8A8_SRGB` | MSNC_VS_Cable | 0.48% | 0..1 | 0 | `p5.png` |\n\
             | #27 | `0x3` | 2560x1440 | `R16G16B16A16_SFLOAT` | - | 0.00% | 0..0 | 0 | `p27.png` |\n",
        )
        .unwrap();
        std::fs::write(
            cur.join("passes.md"),
            "| #4 | `0x1` | 128x128 | `R16G16B16A16_SFLOAT` | ps_sky | 79.49% | 0..1 | 0 | `p4.png` |\n\
             | #5 | `0x2` | 2560x1440 | `R8G8B8A8_SRGB` | MSNC_VS_Cable | 0.31% | 0..1 | 0 | `p5.png` |\n\
             | #27 | `0x3` | 2560x1440 | `R16G16B16A16_SFLOAT` | - | 12.50% | 0..1 | 0 | `p27.png` |\n",
        )
        .unwrap();
        std::fs::write(prev.join("run-1-1.log"), "indirect_stats draw_mesh=300/1000\n").unwrap();
        std::fs::write(cur.join("run-1-1.log"), "indirect_stats draw_mesh=400/1000\n").unwrap();

        let report = Report::empty_for_tests();
        let lines = vs_lines(Some(&prev), &cur, &report);
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(lines[3].contains("GBuffer 0.48% -> 0.31% (-0.17%)"), "{}", lines[3]);
        assert!(lines[3].contains("Light 0.00% -> 12.50% (+12.50%)"), "{}", lines[3]);
        assert!(lines[3].contains("Sky 0.78% -> 79.49% (+78.71%)"), "{}", lines[3]);
        assert!(lines[3].contains("Indirect 30.00% -> 40.00% (+10.00%)"), "{}", lines[3]);
        let _ = std::fs::remove_dir_all(&base);
    }
}
