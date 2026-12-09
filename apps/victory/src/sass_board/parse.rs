//! Parsing a run's `shader stats` lines (`VICTORY_GPL=0 VICTORY_SHADER_STATS=1`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

/// `Local Memory Size` carries this offset when nothing spilled.
pub const LOCAL_BASE: u64 = 1 << 36;

/// One stage of a pipeline name: `compute:<hash>(<name>)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comp {
    pub kind: String,
    pub hash: String,
    pub name: String,
}

/// One `shader stats` line: one executable of one pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Stat {
    pub pipeline: String,
    pub exec: String,
    pub regs: u32,
    pub sass: u64,
    pub spill: u64,
    pub shared: Option<u64>,
    /// Seconds since the epoch of the line's timestamp.
    pub ts: Option<f64>,
}

/// Everything one run's logs say.
#[derive(Debug, Default)]
pub struct Run {
    pub stats: Vec<Stat>,
    /// compute hash -> (first compile start timestamp, SPIR-V bytes).
    pub compiles: HashMap<String, (Option<f64>, u64)>,
}

/// Split `a:h(n)+b:h2(n2)` into its stages; parentheses may hold anything.
pub fn components(pipeline: &str) -> Vec<Comp> {
    let (mut parts, mut depth, mut cur) = (Vec::new(), 0i32, String::new());
    for c in pipeline.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '+' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    parts.push(cur);
    parts
        .iter()
        .filter_map(|p| {
            let (kind, rest) = p.split_once(':')?;
            let (hash, name) = match rest.split_once('(') {
                Some((h, n)) => (h, n.strip_suffix(')').unwrap_or(n)),
                None => (rest, ""),
            };
            Some(Comp {
                kind: kind.into(),
                hash: hash.into(),
                name: name.into(),
            })
        })
        .collect()
}

/// The stage of the pipeline an executable (CS, VS, FS, MS, GS) runs.
pub fn comp_for<'a>(comps: &'a [Comp], exec: &str) -> Option<&'a Comp> {
    let kinds: &[&str] = match exec {
        "CS" => &["compute"],
        "FS" => &["pixel"],
        "MS" => &["mesh"],
        _ => &["vertex", "mesh"],
    };
    kinds.iter().find_map(|k| comps.iter().find(|c| c.kind == *k))
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// `2026-12-09T02:57:08.964399Z` -> seconds.
pub fn timestamp(line: &str) -> Option<f64> {
    let t = line.split_whitespace().next()?;
    let (date, time) = t.split_once('T')?;
    let mut d = date.split('-').map(|x| x.parse::<i64>().ok());
    let (y, m, day) = (d.next()??, d.next()??, d.next()??);
    let mut p = time.trim_end_matches('Z').split(':');
    let h: f64 = p.next()?.parse().ok()?;
    let mi: f64 = p.next()?.parse().ok()?;
    let s: f64 = p.next()?.parse().ok()?;
    Some(days_from_civil(y, m, day) as f64 * 86400.0 + h * 3600.0 + mi * 60.0 + s)
}

fn field(stats: &str, key: &str) -> Option<u64> {
    let at = stats.find(key)? + key.len();
    let rest = &stats[at..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// One log line as a stat, if it is one.
pub fn parse_stat(line: &str) -> Option<Stat> {
    let at = line.find("shader stats pipeline=\"")? + "shader stats pipeline=\"".len();
    let rest = &line[at..];
    let q = rest.find('"')?;
    let pipeline = rest[..q].to_string();
    let rest = &rest[q..];
    let exec_at = rest.find("executable=")? + "executable=".len();
    let exec: String = rest[exec_at..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect();
    let stats = &rest[rest.find("stats=")?..];
    let local = field(stats, "Local Memory Size=").unwrap_or(LOCAL_BASE);
    Some(Stat {
        pipeline,
        exec,
        regs: field(stats, "Register Count=")? as u32,
        sass: field(stats, "Binary Size=")?,
        spill: local.saturating_sub(LOCAL_BASE),
        shared: field(stats, "Shared Memory Size="),
        ts: timestamp(line),
    })
}

/// `a title compute pipeline is being compiled hash=<h> spirv_bytes=<n>`.
pub fn parse_compile(line: &str) -> Option<(String, u64)> {
    let at = line.find("pipeline is being compiled hash=")? + "pipeline is being compiled hash=".len();
    let rest = &line[at..];
    let (hash, tail) = rest.split_once(' ')?;
    let bytes = field(tail, "spirv_bytes=")?;
    Some((hash.into(), bytes))
}

/// A log line without ANSI colour codes (`translate` logs to a terminal-style stream).
fn plain(line: &str) -> std::borrow::Cow<'_, str> {
    if !line.contains('\u{1b}') {
        return line.into();
    }
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for d in chars.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out.into()
}

pub fn parse_text(text: &str, run: &mut Run) {
    for line in text.lines() {
        let line = &*plain(line);
        if let Some(s) = parse_stat(line) {
            run.stats.push(s);
        } else if let Some((h, b)) = parse_compile(line) {
            run.compiles.entry(h).or_insert((timestamp(line), b));
        }
    }
}

/// A run directory (every `run-*.log` in it) or a single log file.
pub fn load(path: &Path) -> Result<Run> {
    let mut files = Vec::new();
    if path.is_dir() {
        for e in std::fs::read_dir(path).with_context(|| path.display().to_string())? {
            let p = e?.path();
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if n.starts_with("run-") && n.ends_with(".log") {
                files.push(p);
            }
        }
        files.sort();
    } else {
        files.push(path.to_path_buf());
    }
    anyhow::ensure!(!files.is_empty(), "no run-*.log in {}", path.display());
    let mut run = Run::default();
    for f in files {
        let bytes = std::fs::read(&f).with_context(|| f.display().to_string())?;
        parse_text(&String::from_utf8_lossy(&bytes), &mut run);
    }
    anyhow::ensure!(
        !run.stats.is_empty(),
        "{} has no `shader stats` lines (run with VICTORY_GPL=0 VICTORY_SHADER_STATS=1)",
        path.display()
    );
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CS: &str = r#"2026-12-09T02:57:08.964399Z  INFO victory_vulkan::shader_stats: shader stats pipeline="compute:bcf8b3f11c1c4990(alphaResolve:CS_A_Wrapped)" executable=CS stats=Register Count=36, Binary Size=5248, Stack Size=0, Local Memory Size=68719476736, Shared Memory Size=16"#;

    #[test]
    fn compute_line_has_no_spill_at_the_offset() {
        let s = parse_stat(CS).unwrap();
        assert_eq!((s.regs, s.sass, s.spill, s.shared), (36, 5248, 0, Some(16)));
        assert_eq!(s.exec, "CS");
        let c = components(&s.pipeline);
        assert_eq!(c[0].hash, "bcf8b3f11c1c4990");
        assert_eq!(c[0].name, "alphaResolve:CS_A_Wrapped");
    }

    #[test]
    fn spill_is_local_memory_above_the_offset() {
        let l = CS.replace("68719476736", &(LOCAL_BASE + 192).to_string());
        assert_eq!(parse_stat(&l).unwrap().spill, 192);
    }

    #[test]
    fn graphics_names_split_into_stages_and_executables_pick_theirs() {
        let p = "mesh:0eef(MS_A)+pixel:7638(PS_B)";
        let c = components(p);
        assert_eq!(c.len(), 2);
        assert_eq!(comp_for(&c, "MS").unwrap().hash, "0eef");
        assert_eq!(comp_for(&c, "FS").unwrap().name, "PS_B");
        let c = components("vertex:5fdf+pixel:a65d");
        assert_eq!(comp_for(&c, "GS").unwrap().hash, "5fdf");
        assert_eq!(comp_for(&c, "VS").unwrap().name, "");
    }

    #[test]
    fn compile_line_and_timestamps() {
        let l = "2026-12-09T02:57:08.404938Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is being compiled hash=bcf8 spirv_bytes=11780";
        assert_eq!(parse_compile(l), Some(("bcf8".into(), 11780)));
        let d = timestamp(CS).unwrap() - timestamp(l).unwrap();
        assert!((d - 0.559461).abs() < 1e-6);
        assert!(parse_stat("nothing here").is_none());
    }
}
