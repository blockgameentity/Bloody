//! The `tax` section: what translation costs on the pipelines that cost the
//! frame. For the top pipelines of `perf gpu`, the console program's native
//! RDNA2 instruction count (`tax_native`) against the SPIR-V the run loaded
//! (`tax_spirv`), helper calls per iteration of the hottest loop, and the
//! driver's SASS statistics when the log has them (`VICTORY_SHADER_STATS=1`).
//!
//! All of it is read after the run (or offline, `victory-soak --tax DIR`), never
//! during it: the run's own cost is unchanged. `SOAK_TAX=0` leaves it out of a
//! run's report.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::report::json_quoted;
use crate::tax_find::{LogFacts, Sass};
use crate::tax_spirv::SpirvCost;

/// Pipelines measured.
pub const TOP: usize = 10;

/// A pipeline of the perf table: key, label, GPU ms per frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Pipe {
    pub key: String,
    pub label: String,
    pub ms_frame: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub key: String,
    pub label: String,
    pub ms_frame: f64,
    /// Native instructions and code bytes, summed over the stages found.
    pub native: Option<(u64, u64)>,
    /// SPIR-V cost summed over stages (`loop_*` = the hottest stage's).
    pub spirv: Option<SpirvCost>,
    pub sass: Option<Sass>,
    pub executables: Vec<crate::tax_find::Executable>,
    /// Stages a half is missing for (`native 7638ef47`, `spirv 0eef6c95`).
    pub missing: Vec<String>,
}

impl Row {
    pub fn ratio(&self) -> Option<f64> {
        let (n, _) = self.native?;
        let s = self.spirv.as_ref()?;
        (n > 0).then_some(s.insts as f64 / n as f64)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tax {
    pub rows: Vec<Row>,
    /// Where the SPIR-V came from (the folder the log named, or "newest entry before the run ended").
    pub source: String,
    pub notes: Vec<String>,
}

fn add(into: &mut SpirvCost, c: &SpirvCost) {
    into.bytes += c.bytes;
    into.insts += c.insts;
    into.functions += c.functions;
    into.loops += c.loops;
    into.calls += c.calls;
    into.dont_inline += c.dont_inline;
    into.guard += c.guard;
    into.resolve += c.resolve;
    if c.loop_calls > into.loop_calls || (c.loop_calls == into.loop_calls && c.loop_insts > into.loop_insts) {
        (into.loop_calls, into.loop_dont_inline, into.loop_insts) = (c.loop_calls, c.loop_dont_inline, c.loop_insts);
    }
}

/// The cache folder and the archive a report reads: the run's own `VICTORY_CACHE_DIR` when
/// known (an old run's overrides), else the config (env, `victory.toml`); the archive the log names.
pub fn locations(facts: &LogFacts, cache_dir: Option<PathBuf>) -> (Option<PathBuf>, Option<PathBuf>) {
    let cfg = victory_core::Config::load().ok();
    let cache = cache_dir.or_else(|| cfg.as_ref().map(|c| c.cache_dir.clone()));
    let rpf = facts.rpf.clone().filter(|p| p.exists()).or_else(|| {
        let c = cfg.as_ref()?;
        let roots: Vec<PathBuf> = c.game_dir.iter().chain(&c.test_titles).cloned().collect();
        victory_shaders::names::archive_under(&roots)
    });
    (cache, rpf)
}

/// The tax of the top `top` pipelines (those naming a shader) of `pipes`.
pub fn compute(pipes: &[Pipe], facts: &LogFacts, cache: Option<&Path>, rpf: Option<&Path>, top: usize) -> Tax {
    let mut tax = Tax {
        source: match &facts.spirv_dir {
            Some(d) => d.display().to_string(),
            None => "newest cache entry written before the run ended (the log names no SPIR-V folder)".to_owned(),
        },
        ..Tax::default()
    };
    let native = match (rpf, cache) {
        (Some(r), Some(c)) => match crate::tax_native::table(r, &crate::tax_native::cache_file(c)) {
            Ok(t) => Some(t),
            Err(why) => {
                tax.notes.push(format!("native sizes left out: {why:#}"));
                None
            }
        },
        _ => {
            tax.notes.push("native sizes left out: no shaders.rpf (log, VICTORY_GAME_DIR) or no cache dir".to_owned());
            None
        }
    };
    let mut ranked: Vec<_> = pipes.iter().collect();
    ranked.sort_by(|a, b| {
        let cost = |p: &Pipe| if p.ms_frame.is_finite() { p.ms_frame } else { f64::NEG_INFINITY };
        cost(b).total_cmp(&cost(a))
    });
    let mut resolved_dirs: Vec<PathBuf> = Vec::new();
    for p in ranked {
        if tax.rows.len() == top {
            break;
        }
        let components = crate::pipe_key::components(&p.key);
        if components.is_empty() {
            continue;
        }
        let mut row = Row { key: p.key.clone(), label: p.label.clone(), ms_frame: p.ms_frame, ..Row::default() };
        let (mut n, mut s) = (None::<(u64, u64)>, None::<SpirvCost>);
        for c in &components {
            match native.as_ref().and_then(|t| crate::tax_native::lookup(t, &c.kind, &c.hash)) {
                Some((i, b)) => n = Some(n.map_or((i, b), |(i0, b0)| (i0 + i, b0 + b))),
                None => row.missing.push(format!("native {}", &c.hash[..8])),
            }
            let found = cache.and_then(|d| crate::tax_find::spirv_file(facts, d, &c.hash));
            match found.as_ref().and_then(|f| crate::tax_find::spirv_cost(f)) {
                Some(cost) => {
                    if let Some(dir) = found.as_ref().and_then(|f| f.parent()).and_then(Path::parent)
                        && !resolved_dirs.iter().any(|d| d == dir)
                    {
                        resolved_dirs.push(dir.to_path_buf());
                    }
                    add(s.get_or_insert_with(SpirvCost::default), &cost);
                }
                None => row.missing.push(format!("spirv {}", &c.hash[..8])),
            }
        }
        row.native = n;
        row.spirv = s;
        let key = components.iter().map(|c| c.hash.as_str()).collect::<Vec<_>>().join("+");
        row.sass = facts.sass.get(&key).cloned();
        row.executables = facts.executables.get(&key).cloned().unwrap_or_default();
        tax.rows.push(row);
    }
    if resolved_dirs.len() > 1
        || (!resolved_dirs.is_empty() && facts.spirv_dir.as_ref() != Some(&resolved_dirs[0]))
    {
        tax.source = resolved_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ");
    }
    tax
}

fn n(v: Option<u64>) -> String {
    v.map_or_else(|| "?".to_owned(), |v| v.to_string())
}

impl Tax {
    pub fn lines(&self) -> Vec<String> {
        if self.rows.is_empty() {
            return vec!["tax           no pipeline with a shader in the perf table (VICTORY_GPU_TIMESTAMPS unset?)".to_owned()];
        }
        let native: u64 = self.rows.iter().filter_map(|r| r.native.map(|n| n.0)).sum();
        let both: Vec<&Row> = self.rows.iter().filter(|r| r.ratio().is_some()).collect();
        let (bn, bs) = both.iter().fold((0u64, 0u64), |a, r| (a.0 + r.native.unwrap().0, a.1 + r.spirv.as_ref().unwrap().insts));
        let spirv: u64 = self.rows.iter().filter_map(|r| r.spirv.as_ref().map(|s| s.insts)).sum();
        let ms: f64 = self.rows.iter().map(|r| r.ms_frame).sum();
        let loop_max = self.rows.iter().filter_map(|r| r.spirv.as_ref().map(|s| s.loop_calls)).max().unwrap_or(0);
        let ratio = if bn > 0 { format!("{:.1}x", bs as f64 / bn as f64) } else { "?".to_owned() };
        let mut out = vec![format!(
            "tax           top {} GPU pipelines, console RDNA2 vs our SPIR-V: native {native} | spirv {spirv} ({ratio}) | loop calls max {loop_max} | {ms:.1} ms/frame",
            self.rows.len()
        )];
        out.push(format!("tax           SPIR-V from {}", self.source));
        let covered = self.rows.iter().filter(|r| !r.executables.is_empty()).count();
        if covered < self.rows.len() {
            out.push(format!("tax           executable stats {covered}/{} pipelines | `victory shader-stats --top-from <run dir>` writes <run dir>/sass-stats.tsv (a device, no title), or capture with VICTORY_SHADER_STATS=1 VICTORY_GPL=0 VICTORY_GPU_TIMESTAMPS=1 on a driver supporting pipelineExecutableInfo", self.rows.len()));
        }
        for (i, r) in self.rows.iter().enumerate() {
            let s = r.spirv.as_ref();
            let ratio = r.ratio().map_or_else(|| "?".to_owned(), |x| format!("{x:.1}x"));
            let loops = match s {
                Some(s) if s.loop_dont_inline > 0 => format!("{} ({} DontInline)", s.loop_calls, s.loop_dont_inline),
                Some(s) => s.loop_calls.to_string(),
                None => "?".to_owned(),
            };
            let sass = r.sass.as_ref().map_or_else(
                || "?".to_owned(),
                |x| {
                    let insts = match (x.insts, r.native) {
                        (Some(i), Some((n, _))) if n > 0 => format!("{i} insts ({:.1}x native) ", i as f64 / n as f64),
                        (Some(i), _) => format!("{i} insts "),
                        _ => String::new(),
                    };
                    format!("{insts}{} regs {} spill {} KB", x.regs, x.spill, x.bytes.div_ceil(1024))
                },
            );
            let missing = if r.missing.is_empty() { String::new() } else { format!(" | missing {}", r.missing.join(", ")) };
            out.push(format!(
                "tax  #{:<2} {}  native {} | spirv {} ({ratio}) | loop calls {loops} | sass {sass} | {:.1} ms/frame{missing}",
                i + 1,
                crate::pipe_key::short(&r.label),
                n(r.native.map(|x| x.0)),
                n(s.map(|x| x.insts)),
                r.ms_frame,
            ));
            for e in &r.executables {
                out.push(format!("tax  #{:<2} peak {}", i + 1, e.summary()));
            }
        }
        out.extend(self.notes.iter().map(|n| format!("tax           {n}")));
        out
    }

    pub fn json(&self) -> String {
        let o = |v: Option<u64>| v.map_or_else(|| "null".to_owned(), |v| v.to_string());
        let rows: Vec<String> = self
            .rows
            .iter()
            .map(|r| {
                let s = r.spirv.as_ref();
                let x = r.sass.as_ref();
                let executables: Vec<_> = r.executables.iter().map(|e| serde_json::json!({
                    "name": e.name, "index": e.index, "subgroup": e.subgroup,
                    "regs": e.regs, "vgprs": e.vgprs, "sgprs": e.sgprs,
                    "spilled_vgprs": e.spilled_vgprs, "spilled_sgprs": e.spilled_sgprs,
                    "local_bytes": e.local, "scratch_bytes": e.scratch, "binary_bytes": e.binary,
                })).collect();
                format!(
                    "{{\"key\":{},\"label\":{},\"ms_frame\":{:.4},\"native_insts\":{},\"native_bytes\":{},\"spirv_insts\":{},\"spirv_bytes\":{},\"ratio\":{},\"loops\":{},\"loop_calls\":{},\"loop_dont_inline\":{},\"loop_insts\":{},\"calls\":{},\"dont_inline\":{},\"guard\":{},\"resolve\":{},\"sass_regs\":{},\"sass_spill\":{},\"sass_bytes\":{},\"sass_insts\":{},\"executable_peaks\":{}}}",
                    json_quoted(&r.key),
                    json_quoted(&r.label),
                    if r.ms_frame.is_finite() { r.ms_frame } else { 0.0 },
                    o(r.native.map(|n| n.0)),
                    o(r.native.map(|n| n.1)),
                    o(s.map(|s| s.insts)),
                    o(s.map(|s| s.bytes)),
                    r.ratio().map_or_else(|| "null".to_owned(), |x| format!("{x:.3}")),
                    o(s.map(|s| u64::from(s.loops))),
                    o(s.map(|s| u64::from(s.loop_calls))),
                    o(s.map(|s| u64::from(s.loop_dont_inline))),
                    o(s.map(|s| u64::from(s.loop_insts))),
                    o(s.map(|s| u64::from(s.calls))),
                    o(s.map(|s| u64::from(s.dont_inline))),
                    o(s.map(|s| u64::from(s.guard))),
                    o(s.map(|s| u64::from(s.resolve))),
                    o(x.map(|x| u64::from(x.regs))),
                    o(x.map(|x| x.spill)),
                    o(x.map(|x| x.bytes)),
                    o(x.and_then(|x| x.insts)),
                    Value::Array(executables),
                )
            })
            .collect();
        format!("{{\"source\":{},\"rows\":[{}]}}", json_quoted(&self.source), rows.join(","))
    }
}

/// `delta tax    :` against a previous report's (or `tax.json`'s) `tax`, over the pipelines both measured.
pub fn vs_line(prev: &Value, now: &Tax) -> Option<String> {
    let rows = prev.get("tax").unwrap_or(prev).get("rows")?.as_array()?;
    let u = |r: &Value, k: &str| r.get(k).and_then(Value::as_u64);
    let (mut pn, mut ps, mut nn, mut ns, mut pl, mut nl) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut moved = Vec::new();
    for r in &now.rows {
        let Some(p) = rows.iter().find(|p| p.get("key").and_then(Value::as_str) == Some(r.key.as_str())) else { continue };
        let (Some(s), Some((ni, _)), Some(pi), Some(psp)) = (r.spirv.as_ref(), r.native, u(p, "native_insts"), u(p, "spirv_insts")) else {
            continue;
        };
        let pc = u(p, "loop_calls").unwrap_or(0);
        (pn, ps, nn, ns, pl, nl) = (pn + pi, ps + psp, nn + ni, ns + s.insts, pl + pc, nl + u64::from(s.loop_calls));
        if (psp != s.insts || pc != u64::from(s.loop_calls)) && moved.len() < 3 {
            moved.push(format!("{} spirv {psp} -> {} loop {pc} -> {}", crate::pipe_key::short(&r.key), s.insts, s.loop_calls));
        }
    }
    if pn == 0 || nn == 0 {
        return None;
    }
    let mut line = format!(
        "delta tax    : spirv/native {:.2}x -> {:.2}x | loop calls {pl} -> {nl} (shared pipelines)",
        ps as f64 / pn as f64,
        ns as f64 / nn as f64
    );
    for m in moved {
        line.push_str(&format!(" | {m}"));
    }
    Some(line)
}

/// The perf table of a `report.json`.
pub fn pipes_from_json(root: &Value) -> Vec<Pipe> {
    let Some(list) = root.pointer("/perf/pipelines").and_then(Value::as_array) else { return Vec::new() };
    list.iter()
        .filter_map(|p| {
            Some(Pipe {
                key: p.get("key")?.as_str()?.to_owned(),
                label: p.get("label")?.as_str()?.to_owned(),
                ms_frame: p.get("ms_frame").and_then(Value::as_f64).unwrap_or(f64::NAN),
            })
        })
        .collect()
}

pub fn pipes_from_perf(p: &crate::perf::Perf) -> Vec<Pipe> {
    p.pipelines.iter().map(|c| Pipe { key: c.key.clone(), label: c.label.clone(), ms_frame: c.ms_frame }).collect()
}

/// A run's tax after it ended (`SOAK_TAX=0`: none).
pub fn after_run(perf: Option<&crate::perf::Perf>, log: &Path) -> Option<Tax> {
    if std::env::var("SOAK_TAX").is_ok_and(|v| v == "0") {
        return None;
    }
    let pipes = pipes_from_perf(perf?);
    if pipes.is_empty() {
        return None;
    }
    let mut facts = LogFacts::read(&std::fs::read_to_string(log).ok()?);
    // `victory shader-stats --top-from <run dir>` writes its statistics beside the log.
    if let Some(dir) = log.parent() {
        facts.merge_sass_dir(dir);
    }
    let (cache, rpf) = locations(&facts, None);
    Some(compute(&pipes, &facts, cache.as_deref(), rpf.as_deref(), TOP))
}

#[cfg(test)]
#[path = "tax_tests.rs"]
mod tests;
