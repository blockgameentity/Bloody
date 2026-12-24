//! Printing the `placement` section, its JSON, the runtime counters it folds in, and the two entry points
//! (after a run, and offline for an old run directory).

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{Model, Placement, Row, Runtime, TOP, ViewRow, compute, mb};
use crate::placement_used::Access;
use crate::report_counters::Counters;

fn access_tag(a: Option<Access>) -> &'static str {
    match a {
        Some(Access::Read) => "R",
        Some(Access::Write) => "W",
        None => "?",
    }
}

impl Runtime {
    /// The `placement.*` counters of a run (`None`: the run predates them or no census frame ran).
    pub fn from_counters(c: &Counters) -> Option<Runtime> {
        let frames = c.get("placement.frames");
        if frames == 0 {
            return None;
        }
        let mut cells = Vec::new();
        let mut np = Vec::new();
        for (name, v) in &c.fields {
            let Some(rest) = name.strip_prefix("placement.") else { continue };
            let Some((access, rest)) = rest.split_once('.') else { continue };
            if access == "np" {
                if let Some((a, state)) = rest.split_once('.').and_then(|(a, s)| Some((a, s.strip_suffix("_bytes")?))) {
                    np.push((a.to_owned(), state.to_owned(), *v));
                }
                continue;
            }
            // `placement.skipped.<read|write>.<cell>`: views of dispatches a policy drops, never in the totals.
            if access == "skipped" {
                if let Some((a, cell)) = rest.strip_suffix("_bytes").and_then(|r| r.split_once('.')) {
                    cells.push((format!("skipped {a}"), cell.to_owned(), *v));
                }
                continue;
            }
            if let (true, Some(cell)) = (matches!(access, "read" | "write"), rest.strip_suffix("_bytes")) {
                cells.push((access.to_owned(), cell.to_owned(), *v));
            }
        }
        let stamps = ["tile_stamps", "tile_stamp_bytes", "host_stamps", "host_stamp_bytes"].map(|k| c.get(&format!("placement.stamp.{k}")));
        // `None`: a run from before the counter, whose totals hold an unknown share of raw pointers.
        let known = c.fields.iter().any(|(n, _)| n.starts_with("placement.unsized."));
        let unsized_host = known.then(|| ["read", "write"].map(|a| c.get(&format!("placement.unsized.{a}.host_bytes"))));
        Some(Runtime { frames, every: c.get("placement.every"), cells, stamps, np, unsized_host })
    }

    fn per_frame(&self, bytes: u64) -> f64 {
        mb(bytes) / self.frames.max(1) as f64
    }

    fn sum(&self, access: &str, host: bool) -> u64 {
        self.cells.iter().filter(|(a, c, _)| a == access && c.starts_with("host.") == host).map(|c| c.2).sum()
    }

    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "placement rt  {} census frames (1 in {}), per frame: host (PCIe) read {:.1} MB, written {:.1} MB | VRAM read {:.1} MB, written {:.1} MB | stamps: {} tile, {} host",
            self.frames,
            self.every,
            self.per_frame(self.sum("read", true)),
            self.per_frame(self.sum("write", true)),
            self.per_frame(self.sum("read", false)),
            self.per_frame(self.sum("write", false)),
            self.stamps[0],
            self.stamps[2],
        )];
        let (sr, sw) = (self.sum("skipped read", true), self.sum("skipped write", true));
        if sr + sw != 0 {
            out.push(format!(
                "placement rt  dispatches dropped by policy (the GPU never runs them; not in the figures above): host read {:.1} MB, written {:.1} MB",
                self.per_frame(sr),
                self.per_frame(sw),
            ));
        }
        if let Some([ur, uw]) = self.unsized_host {
            let sized = |access: &str, u: u64| self.per_frame(self.sum(access, true).saturating_sub(u));
            out.push(format!(
                "placement rt  host bytes of known size: read {:.1} MB, written {:.1} MB; the rest is raw pointers counted at 16 MiB each (read {:.1} MB, written {:.1} MB), not traffic",
                sized("read", ur),
                sized("write", uw),
                self.per_frame(ur),
                self.per_frame(uw),
            ));
        }
        for access in ["write", "read"] {
            let mut why: Vec<(&str, u64)> = self.cells.iter().filter(|(a, c, _)| a == access && c.starts_with("host.")).map(|(_, c, b)| (&c[5..], *b)).collect();
            why.sort_by_key(|w| std::cmp::Reverse(w.1));
            if !why.is_empty() {
                let list: Vec<String> = why.iter().map(|(w, b)| format!("{w} {:.1} MB", self.per_frame(*b))).collect();
                out.push(format!("placement rt  host {access} per frame by reason: {}", list.join(", ")));
            }
        }
        for access in ["write", "read"] {
            let mut st: Vec<(&str, u64)> = self.np.iter().filter(|(a, _, _)| a == access).map(|(_, s, b)| (s.as_str(), *b)).collect();
            st.sort_by_key(|w| std::cmp::Reverse(w.1));
            if !st.is_empty() {
                let list: Vec<String> = st.iter().map(|(w, b)| format!("{w} {:.1} MB", self.per_frame(*b))).collect();
                out.push(format!("placement rt  not_promoted {access} per frame by queue state (pending = waiting for the promoter): {}", list.join(", ")));
            }
        }
        out
    }

    pub fn json(&self) -> Value {
        serde_json::json!({
            "frames": self.frames, "every": self.every,
            "cells": self.cells.iter().map(|(a, c, b)| serde_json::json!({"access": a, "cell": c, "bytes": b})).collect::<Vec<_>>(),
            "stamps": self.stamps, "unsized_host": self.unsized_host,
        })
    }
}

fn view_line(v: &ViewRow) -> String {
    format!("{} table{}+{:#x} {:.2} MB", access_tag(v.access), v.table, v.offset, mb(v.bytes))
}

impl Row {
    fn line(&self, i: usize) -> String {
        let views: Vec<String> = self.top_views.iter().map(view_line).collect();
        format!(
            "placement #{:<2} {}  x{} | host R {:.2} W {:.2} MB | vram R {:.2} W {:.2} MB | est {:.1}..{:.1} of {:.1} ms{}{}",
            i + 1,
            crate::pipe_key::short(&self.label),
            self.dispatches,
            mb(self.host[0]),
            mb(self.host[1]),
            mb(self.vram[0]),
            mb(self.vram[1]),
            self.est_lo,
            self.est_hi,
            self.ms_frame,
            if self.access_known { "" } else { " | access unknown" },
            if views.is_empty() { String::new() } else { format!(" | {}", views.join("; ")) },
        )
    }
}

impl Placement {
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(rt) = &self.runtime {
            out.extend(rt.lines());
        }
        let with: Vec<&Row> = self.rows.iter().filter(|r| r.dispatches > 0).collect();
        if with.is_empty() {
            out.extend(self.notes.iter().map(|n| format!("placement     {n}")));
            if self.runtime.is_none() && self.rows.is_empty() {
                out.push("placement     nothing to report (no frame-dump views and no placement.* counters)".to_owned());
            }
            return out;
        }
        let (r, w, lo, hi, ms) = self.totals();
        out.push(format!(
            "placement     top {} GPU pipelines of one frame dump: host (PCIe) views read {:.1} MB, written {:.1} MB | recoverable by placement {lo:.1} .. {hi:.1} ms/frame (of {ms:.1} ms)",
            with.len(),
            mb(r),
            mb(w),
        ));
        if let Some(m) = &self.model {
            out.push(format!(
                "placement     model: {:.3} ms per MB of host views (g14 fa264909), up to {:.2} ms per written MB if byte-scattered (GatherCopy); each pipeline capped at its own ms/frame; view bytes are stamped lengths, an upper bound",
                m.read, m.scatter
            ));
        }
        let mut ranked: Vec<(usize, &Row)> = self.rows.iter().enumerate().filter(|(_, r)| r.dispatches > 0).collect();
        ranked.sort_by(|a, b| b.1.est_hi.total_cmp(&a.1.est_hi));
        out.extend(ranked.iter().take(15).map(|(i, r)| r.line(*i)));
        let without = self.rows.len() - with.len();
        if without > 0 {
            out.push(format!("placement     {without} of the top pipelines have no [VIEWS] block in the dump (VICTORY_DUMP_VIEWS=top dumps the busiest of the last GPU time window)"));
        }
        out.extend(self.notes.iter().map(|n| format!("placement     {n}")));
        out
    }

    pub fn json(&self) -> String {
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|r| {
                serde_json::json!({
                    "key": r.key, "label": r.label, "ms_frame": if r.ms_frame.is_finite() { r.ms_frame } else { 0.0 },
                    "dispatches": r.dispatches, "access_known": r.access_known,
                    "host_read_bytes": r.host[0], "host_write_bytes": r.host[1],
                    "vram_read_bytes": r.vram[0], "vram_write_bytes": r.vram[1],
                    "unnamed_bytes": r.unnamed, "est_lo_ms": r.est_lo, "est_hi_ms": r.est_hi,
                    "top_views": r.top_views.iter().map(|v| serde_json::json!({
                        "table": v.table, "offset": v.offset, "access": access_tag(v.access), "bytes": v.bytes,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        let (r, w, lo, hi, _) = self.totals();
        let model = self.model.map(|m| serde_json::json!({"read_ms_per_mb": m.read, "scatter_ms_per_mb": m.scatter}));
        let v = serde_json::json!({
            "model": model, "host_read_bytes": r, "host_write_bytes": w, "recoverable_lo_ms": lo, "recoverable_hi_ms": hi,
            "rows": rows, "runtime": self.runtime.as_ref().map(Runtime::json), "notes": self.notes,
        });
        v.to_string()
    }
}

/// The frame dump of a run directory: `frame-dump.txt`, else the newest `at-*/frame-dump.txt`.
pub fn dump_file(dir: &Path) -> Option<PathBuf> {
    let direct = dir.join("frame-dump.txt");
    if direct.exists() {
        return Some(direct);
    }
    let mut at: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("frame-dump.txt")))
        .filter(|p| p.exists())
        .collect();
    at.sort();
    at.pop()
}

fn build(pipes: &[crate::tax::Pipe], dir: &Path, counters: Option<&Counters>, facts: &crate::tax_find::LogFacts, cache_dir: Option<PathBuf>, top: usize) -> Option<Placement> {
    let runtime = counters.and_then(Runtime::from_counters);
    let dump = dump_file(dir).and_then(|p| std::fs::read_to_string(p).ok()).map(|t| crate::placement_views::parse(&t));
    if runtime.is_none() && dump.as_ref().is_none_or(|d| d.instances.is_empty()) {
        return None;
    }
    let (cache, rpf) = crate::tax::locations(facts, cache_dir);
    let mut notes = Vec::new();
    let used = match (rpf, cache) {
        (Some(r), Some(c)) if dump.is_some() => match crate::placement_used::table(&r, &crate::placement_used::cache_file(&c)) {
            Ok(t) => Some(t),
            Err(why) => {
                notes.push(format!("read/write unknown: {why:#}"));
                None
            }
        },
        _ => None,
    };
    let mut p = match &dump {
        Some(d) if !d.instances.is_empty() => compute(pipes, d, used.as_ref(), Model::from_env(), top),
        _ => Placement::default(),
    };
    p.notes.extend(notes);
    p.runtime = runtime;
    Some(p)
}

/// A run's placement after it ended (`SOAK_PLACEMENT=0`: none): its frame dump's views, its counters.
pub fn after_run(perf: Option<&crate::perf::Perf>, counters: Option<&Counters>, log: &Path) -> Option<Placement> {
    if std::env::var("SOAK_PLACEMENT").is_ok_and(|v| v == "0") {
        return None;
    }
    let pipes = perf.map(crate::tax::pipes_from_perf).unwrap_or_default();
    let facts = crate::tax_find::LogFacts::read(&std::fs::read_to_string(log).ok()?);
    build(&pipes, log.parent()?, counters, &facts, None, TOP)
}

/// `victory-soak --placement DIR [--top N] [--dump FILE]`: an old run's placement, written to
/// `DIR/placement.txt` and `DIR/placement.json`.
pub fn offline(dir: &Path, top: usize, dump: Option<&Path>) -> anyhow::Result<Vec<String>> {
    let root: Value = std::fs::read_to_string(dir.join("report.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| anyhow::anyhow!("no readable report.json in {}", dir.display()))?;
    let pipes = crate::tax::pipes_from_json(&root);
    let log = crate::rereport::newest_log(dir).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let facts = crate::tax_find::LogFacts::read(&log);
    let run_cache = root.get("overrides").and_then(Value::as_array).and_then(|l| {
        l.iter().filter_map(Value::as_str).find_map(|e| e.strip_prefix("VICTORY_CACHE_DIR=")).map(PathBuf::from)
    });
    let counters = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("counters-") && n.ends_with(".json")))
        .and_then(|p| Counters::load(&p));
    let mut p = match dump {
        // An explicit dump: put it where `build` looks.
        Some(file) => {
            let tmp = std::env::temp_dir().join(format!("placement-{}", std::process::id()));
            std::fs::create_dir_all(&tmp)?;
            std::fs::copy(file, tmp.join("frame-dump.txt"))?;
            let p = build(&pipes, &tmp, counters.as_ref(), &facts, run_cache, top);
            let _ = std::fs::remove_dir_all(&tmp);
            p
        }
        None => build(&pipes, dir, counters.as_ref(), &facts, run_cache, top),
    }
    .ok_or_else(|| anyhow::anyhow!("{} has neither [VIEWS] blocks in a frame dump nor placement.* counters", dir.display()))?;
    if pipes.is_empty() {
        p.notes.push("report.json has no perf table: no pipeline was ranked".to_owned());
    }
    let lines = p.lines();
    std::fs::write(dir.join("placement.json"), p.json())?;
    std::fs::write(dir.join("placement.txt"), lines.join("\n") + "\n")?;
    Ok(lines)
}
