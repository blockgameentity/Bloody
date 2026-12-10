//! Instant pipeline & GPU shader triage parsed from `run-*.log`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct TopShader {
    pub label: String,
    pub ms_per_dispatch: f64,
    pub total_ms: f64,
    pub dispatches: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PipelineTriage {
    pub last_window_s: Option<f64>,
    pub last_gpu_ms: Option<u64>,
    pub last_busy_pct: Option<u64>,
    pub top_shaders: Vec<TopShader>,
    pub null_by_point: BTreeMap<String, u64>,
    pub uncompiled_compute: Vec<String>,
    pub async_compiling_binds: u64,
}

impl PipelineTriage {
    /// Parses `GPU time by pipeline:`, `null host pipeline`, and uncompiled
    /// shader telemetry by streaming `log`. Returns `None` when nothing relevant
    /// was logged.
    pub fn load(log: &Path) -> Option<Self> {
        let file = std::fs::File::open(log).ok()?;
        Self::parse_reader(BufReader::new(file))
    }

    pub fn parse_reader(reader: impl BufRead) -> Option<Self> {
        let mut by_label: BTreeMap<String, TopShader> = BTreeMap::new();
        let mut last_window_s = None;
        let mut last_gpu_ms = None;
        let mut last_busy_pct = None;
        let mut null_by_point: BTreeMap<String, u64> = BTreeMap::new();
        let mut compiling_compute: BTreeSet<String> = BTreeSet::new();
        let mut async_compiling_binds = 0u64;
        let mut in_gpu_block = false;

        for line in reader.lines().map_while(std::result::Result::ok) {
            if line.contains("GPU time by pipeline:") {
                in_gpu_block = true;
                continue;
            }
            if in_gpu_block {
                if let Some((entry, summary)) = parse_gpu_entry(&line) {
                    let slot = by_label.entry(entry.label.clone()).or_insert_with(|| entry.clone());
                    if entry.ms_per_dispatch > slot.ms_per_dispatch {
                        *slot = entry;
                    }
                    if let Some((w, g, b)) = summary {
                        last_window_s = Some(w);
                        last_gpu_ms = Some(g);
                        last_busy_pct = Some(b);
                        in_gpu_block = false;
                    }
                    continue;
                }
                in_gpu_block = false;
            }

            if line.contains("a null host pipeline was bound") {
                let point = extract_kv(&line, "bind_point=").unwrap_or("UNKNOWN").to_owned();
                *null_by_point.entry(point).or_insert(0) += 1;
            }
            if line.contains("why=\"still being made on a worker") {
                async_compiling_binds += 1;
            }
            if line.contains("a title compute pipeline is being compiled")
                && let Some(hash) = extract_kv(&line, "hash=")
            {
                compiling_compute.insert(hash.to_owned());
            } else if (line.contains("a title compute pipeline is now a Vulkan pipeline")
                || line.contains("does not translate")
                || line.contains("is not a module"))
                && let Some(hash) = extract_kv(&line, "hash=")
            {
                compiling_compute.remove(hash);
            }
        }

        let mut top_shaders: Vec<TopShader> = by_label.into_values().collect();
        top_shaders.sort_by(|a, b| {
            b.ms_per_dispatch
                .total_cmp(&a.ms_per_dispatch)
                .then_with(|| b.total_ms.total_cmp(&a.total_ms))
                .then_with(|| a.label.cmp(&b.label))
        });
        top_shaders.truncate(10);

        if top_shaders.is_empty()
            && null_by_point.is_empty()
            && compiling_compute.is_empty()
            && async_compiling_binds == 0
        {
            return None;
        }
        Some(PipelineTriage {
            last_window_s,
            last_gpu_ms,
            last_busy_pct,
            top_shaders,
            null_by_point,
            uncompiled_compute: compiling_compute.into_iter().collect(),
            async_compiling_binds,
        })
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.top_shaders.is_empty() {
            let suffix = match (self.last_busy_pct, self.last_gpu_ms, self.last_window_s) {
                (Some(busy), Some(ms), Some(ws)) => {
                    format!(" [last window {ws:.1}s: gpu_ms={ms} busy={busy}%]")
                }
                _ => String::new(),
            };
            out.push(format!(
                "gpu shaders   Top {} slowest GPU shaders (ms/dispatch){suffix}:",
                self.top_shaders.len()
            ));
            for (idx, s) in self.top_shaders.iter().enumerate() {
                out.push(format!(
                    "  #{:<2} {:7.2} ms/dispatch ({:6.1} ms x{:<4}) {}",
                    idx + 1,
                    s.ms_per_dispatch,
                    s.total_ms,
                    s.dispatches,
                    s.label
                ));
            }
        }
        let mut notes = Vec::new();
        if !self.null_by_point.is_empty() {
            let parts: Vec<String> = self
                .null_by_point
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            notes.push(format!("null binds ({})", parts.join(", ")));
        }
        if self.async_compiling_binds > 0 {
            notes.push(format!("async-compiling binds={}", self.async_compiling_binds));
        }
        if !self.uncompiled_compute.is_empty() {
            let preview: Vec<&str> = self
                .uncompiled_compute
                .iter()
                .take(8)
                .map(String::as_str)
                .collect();
            let extra = self.uncompiled_compute.len().saturating_sub(preview.len());
            let list = if extra > 0 {
                format!("{}, +{extra} more", preview.join(", "))
            } else {
                preview.join(", ")
            };
            notes.push(format!(
                "still compiling compute ({}): [{list}]",
                self.uncompiled_compute.len()
            ));
        }
        if !notes.is_empty() {
            out.push(format!("triage        {}", notes.join(" · ")));
        }
        out
    }

    pub fn json(&self) -> String {
        let top: Vec<String> = self
            .top_shaders
            .iter()
            .map(|s| {
                format!(
                    "{{\"label\":{},\"ms_per_dispatch\":{:.3},\"total_ms\":{:.3},\"dispatches\":{}}}",
                    crate::report::json_quoted(&s.label),
                    s.ms_per_dispatch,
                    s.total_ms,
                    s.dispatches,
                )
            })
            .collect();
        let nulls: Vec<String> = self
            .null_by_point
            .iter()
            .map(|(k, v)| format!("{}:{v}", crate::report::json_quoted(k)))
            .collect();
        let uncompiled: Vec<String> = self
            .uncompiled_compute
            .iter()
            .map(|h| crate::report::json_quoted(h))
            .collect();
        format!(
            "{{\"last_window_s\":{},\"last_gpu_ms\":{},\"last_busy_pct\":{},\"top_shaders\":[{}],\"null_by_point\":{{{}}},\"async_compiling_binds\":{},\"uncompiled_compute\":[{}]}}",
            self.last_window_s
                .map_or_else(|| "null".to_owned(), |v| format!("{v:.1}")),
            self.last_gpu_ms
                .map_or_else(|| "null".to_owned(), |v| v.to_string()),
            self.last_busy_pct
                .map_or_else(|| "null".to_owned(), |v| v.to_string()),
            top.join(","),
            nulls.join(","),
            self.async_compiling_binds,
            uncompiled.join(","),
        )
    }
}

pub(crate) fn parse_gpu_entry(line: &str) -> Option<(TopShader, Option<(f64, u64, u64)>)> {
    if !line.starts_with([' ', '\t']) {
        return None;
    }
    let trimmed = line.trim();
    let (ms_str, rest) = trimmed.split_once("ms")?;
    let total_ms: f64 = ms_str.trim().parse().ok()?;
    let rest = rest.trim_start();
    let (_, rest) = rest.split_once('%')?;
    let rest = rest.trim_start().strip_prefix('x')?;
    let mut parts = rest.split_whitespace();
    let dispatches: u64 = parts.next()?.parse().ok()?;
    let label_tokens: Vec<&str> = parts.collect();
    if label_tokens.is_empty() {
        return None;
    }
    let mut label = Vec::new();
    let mut window_s = None;
    let mut gpu_ms = None;
    let mut busy_pct = None;
    for tok in label_tokens {
        if let Some(v) = tok.strip_prefix("window_s=") {
            window_s = v.parse().ok();
        } else if let Some(v) = tok.strip_prefix("gpu_ms=") {
            gpu_ms = v.parse().ok();
        } else if let Some(v) = tok.strip_prefix("busy=") {
            busy_pct = v.trim_end_matches('%').parse().ok();
        } else if tok.starts_with("unmarked_binds=") {
            // Trailing summary field on last row.
        } else {
            label.push(tok);
        }
    }
    let label = label.join(" ");
    if label.is_empty() {
        return None;
    }
    let summary = window_s.zip(gpu_ms).zip(busy_pct).map(|((w, g), b)| (w, g, b));
    let shader = TopShader {
        label,
        ms_per_dispatch: total_ms / dispatches.max(1) as f64,
        total_ms,
        dispatches,
    };
    Some((shader, summary))
}

fn extract_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(key)? + key.len();
    line[start..].split_whitespace().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_top_shaders_and_null_or_uncompiled_triage_from_log() {
        let log = "\
INFO victory_gpu::pipeline::compute: a title compute pipeline is being compiled hash=1111111111111111 spirv_bytes=120000
INFO victory_gpu::pipeline::compute: a title compute pipeline is being compiled hash=2222222222222222 spirv_bytes=295000
INFO victory_gpu::pipeline::compute: a title compute pipeline is now a Vulkan pipeline hash=1111111111111111 ms=12.0
WARN victory_vulkan::command::record: a null host pipeline was bound: the bind is dropped bind_point=COMPUTE
WARN victory_vulkan::command::record: a null host pipeline was bound: the bind is dropped bind_point=COMPUTE
WARN victory_vulkan::command::record: a null host pipeline was bound: the bind is dropped bind_point=GRAPHICS
INFO victory_gpu::pipeline::unbound: a title pipeline binds as no pipeline site=\"set_pipeline\" why=\"still being made on a worker (async compiling)\" stages=[mesh 0eef6c957b18b114] distinct=1
INFO victory_gpu::gpu_time: GPU time by pipeline:
        239.0 ms   9.4% x5      compute:da346d083bdf49a1(CS_Light)
        165.9 ms   6.6% x52     compute:3476ab1802095759
         74.6 ms   2.9% x1      compute:ffdf73bddb63bc03 window_s=5.2 gpu_ms=2532 busy=49% unmarked_binds=0
";
        let triage = PipelineTriage::parse_reader(std::io::Cursor::new(log)).unwrap();
        assert_eq!(triage.top_shaders.len(), 3);
        assert_eq!(triage.top_shaders[0].label, "compute:ffdf73bddb63bc03");
        assert!((triage.top_shaders[0].ms_per_dispatch - 74.6).abs() < 1e-6);
        assert_eq!(triage.top_shaders[1].label, "compute:da346d083bdf49a1(CS_Light)");
        assert!((triage.top_shaders[1].ms_per_dispatch - 47.8).abs() < 1e-6);
        assert_eq!(triage.last_busy_pct, Some(49));
        assert_eq!(triage.null_by_point.get("COMPUTE"), Some(&2));
        assert_eq!(triage.null_by_point.get("GRAPHICS"), Some(&1));
        assert_eq!(triage.uncompiled_compute, vec!["2222222222222222"]);
        assert_eq!(triage.async_compiling_binds, 1);

        let lines = triage.lines().join("\n");
        assert!(lines.contains("Top 3 slowest GPU shaders (ms/dispatch)"), "{lines}");
        assert!(lines.contains("74.60 ms/dispatch"), "{lines}");
        assert!(lines.contains("COMPUTE=2, GRAPHICS=1"), "{lines}");
        assert!(lines.contains("2222222222222222"), "{lines}");
        let json = triage.json();
        assert!(json.contains("\"last_busy_pct\":49"), "{json}");
        assert!(json.contains("\"uncompiled_compute\":[\"2222222222222222\"]"), "{json}");
    }
}
