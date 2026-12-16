//! Rank measured shader work from a run or a captured warm log. Translation
//! belongs to one shader. Graphics build times belong to the entire stage set
//! and may include linking, so never add them to individual shader totals.
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

#[derive(Clone, Debug, Default)]
struct Row {
    translate: Option<f64>,
    legacy: Option<f64>,
    compile: Option<f64>,
    queue: Option<f64>,
    graphics: Option<f64>,
    bytes: Option<u64>,
    failures: usize,
    name: String,
}

fn add(field: &mut Option<f64>, ms: f64) {
    *field.get_or_insert(0.0) += ms;
}

impl Row {
    fn total(&self) -> f64 {
        self.translate.or(self.legacy).unwrap_or_default()
            + self.compile.unwrap_or_default()
            + self.graphics.unwrap_or_default()
    }

    fn json(&self, key: &str) -> Value {
        json!({
            "key": key, "name": self.name, "work_ms": self.total(),
            "translate_ms": self.translate.or(self.legacy),
            "rounded_translation": self.translate.is_none() && self.legacy.is_some(),
            "compile_ms": self.compile, "queue_ms": self.queue,
            "graphics_build_ms": self.graphics, "spirv_bytes": self.bytes,
            "failures": self.failures,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Times {
    rows: BTreeMap<String, Row>,
    cache: Option<PathBuf>,
}

fn hash(s: &str) -> Option<String> {
    let h = s.trim_matches('"');
    (h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| h.to_ascii_lowercase())
}

fn number(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0)
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_ascii_whitespace()
        .find_map(|s| s.strip_prefix(key))
}

impl Times {
    fn ingest(&mut self, line: &str) -> Option<()> {
        if line.contains("SPIR-V cache of this translator build") {
            self.cache = Path::new(field(line, "dir=")?).parent().map(Path::to_owned);
            return None;
        }
        if let Some((_, tail)) = line.split_once("slow translation ") {
            let (h, secs) = tail.split_once(" took ")?;
            let ms = number(secs.strip_suffix(" s")?)? * 1000.0;
            add(&mut self.rows.entry(hash(h)?).or_default().legacy, ms);
            return Some(());
        }
        let translate = line.contains("shader translation time ");
        let compute = line.contains("compute: driver compile time ");
        let graphics = line.contains("slow graphics pipeline compile (>");
        if !translate && !compute && !graphics {
            return None;
        }
        let key = if graphics {
            let stages = line.split_once("shaders=[")?.1.split_once(']')?.0;
            let mut keys = Vec::new();
            for stage in stages.split(',') {
                let (kind, id) = stage.trim().trim_matches('"').split_once(':')?;
                let id = hash(id.split('(').next()?)?;
                keys.push(format!("{kind}:{id}"));
            }
            keys.sort();
            keys.join("+")
        } else {
            hash(field(line, "hash=")?)?
        };
        let time = number(field(
            line,
            if translate {
                "translate_ms="
            } else if compute {
                "compile_ms="
            } else {
                "ms="
            },
        )?)?;
        let row = self.rows.entry(key).or_default();
        if translate {
            add(&mut row.translate, time);
        } else if compute {
            add(&mut row.compile, time);
            if let Some(wait) = field(line, "queued_ms=").and_then(number) {
                add(&mut row.queue, wait);
            }
        } else {
            add(&mut row.graphics, time);
        }
        row.failures += usize::from(field(line, "ok=") == Some("false"));
        row.bytes = row
            .bytes
            .max(field(line, "spirv_bytes=").and_then(|n| n.parse().ok()));
        Some(())
    }

    fn read(path: &Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut times = Self::default();
        let mut input = BufReader::new(file);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            if input.read_until(b'\n', &mut buf)? == 0 {
                break;
            }
            let line = String::from_utf8_lossy(&buf);
            if line.contains('\x1b') {
                times.ingest(crate::report_text::strip_ansi(&line).trim());
            } else {
                times.ingest(line.trim());
            }
        }
        if !times.rows.is_empty() {
            times.names();
        }
        Ok(times)
    }

    fn names(&mut self) {
        let cache = self
            .cache
            .clone()
            .or_else(|| victory_core::Config::load().ok().map(|c| c.cache_dir));
        let Some(cache) = cache else { return };
        let Ok(file) = std::fs::File::open(cache.join("shader-names/shaders.names")) else {
            return;
        };
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if let Some((h, name)) = line.split_once(' ')
                && let Some(row) = self.rows.get_mut(h)
            {
                row.name = name.trim_end_matches("_Wrapped").to_owned();
            }
        }
    }

    pub fn load(path: &Path) -> Option<Self> {
        Self::read(path).ok().filter(|t| !t.rows.is_empty())
    }

    fn ranked(&self, sort: &str) -> Vec<(&String, &Row)> {
        let metric = |r: &Row| match sort {
            "translate" => r.translate.or(r.legacy),
            "compile" => r.compile,
            "graphics" => r.graphics,
            "queue" => r.queue,
            _ => Some(r.total()),
        };
        let mut rows: Vec<_> = self
            .rows
            .iter()
            .filter(|(_, r)| metric(r).is_some())
            .collect();
        rows.sort_by(|a, b| metric(b.1).unwrap().total_cmp(&metric(a.1).unwrap()));
        rows
    }

    pub fn lines(&self, top: usize) -> Vec<String> {
        self.sorted_lines(top, "work")
    }

    fn sorted_lines(&self, top: usize, sort: &str) -> Vec<String> {
        let rows = self.ranked(sort);
        let mut lines = vec![format!("shader times  top {} of {} by {sort} (ms), work excludes queue, - means unmeasured", top.min(rows.len()), rows.len()),
            "       work  translate    compile   graphics      queue    KiB  shader or graphics stages".into()];
        let ms = |v: Option<f64>| v.map_or_else(|| "-".into(), |n| format!("{n:.1}"));
        for (key, r) in rows.into_iter().take(top) {
            let t = if r.translate.is_none() && r.legacy.is_some() {
                format!("~{}", ms(r.legacy))
            } else {
                ms(r.translate)
            };
            let size = r
                .bytes
                .map_or_else(|| "-".into(), |b| b.div_ceil(1024).to_string());
            let failed = if r.failures > 0 {
                format!(" failed={}", r.failures)
            } else {
                String::new()
            };
            lines.push(
                format!(
                    "{:11.1} {t:>10} {:>10} {:>10} {:>10} {size:>6}  {key} {}{failed}",
                    r.total(),
                    ms(r.compile),
                    ms(r.graphics),
                    ms(r.queue),
                    r.name
                )
                .trim_end()
                .to_owned(),
            );
        }
        lines
    }

    pub fn json(&self, top: usize) -> Value {
        self.sorted_json(top, "work")
    }

    fn sorted_json(&self, top: usize, sort: &str) -> Value {
        Value::Array(
            self.ranked(sort)
                .into_iter()
                .take(top)
                .map(|(key, row)| row.json(key))
                .collect(),
        )
    }
}

/// Keep warm diagnostics apart from the subsequent game run. An explicit
/// logging destination belongs to the caller.
pub fn warm_log(cmd: &mut std::process::Command, out: &Path) -> Option<PathBuf> {
    if std::env::var_os("VICTORY_LOG_FILE").is_some()
        || cmd.get_envs().any(|(k, _)| k == "VICTORY_LOG_FILE")
    {
        return None;
    }
    let path = out.join("warm-shader-times.log");
    if std::fs::create_dir_all(out).is_ok() && std::fs::File::create(&path).is_ok() {
        cmd.env("VICTORY_LOG_FILE", &path);
        return Some(path);
    }
    None
}

pub fn show_warm(path: Option<&Path>) {
    if let Some(path) = path
        && let Some(times) = Times::load(path)
    {
        println!("warm-up       {}", path.display());
        for line in times.lines(5) {
            println!("{line}");
        }
    }
}

pub fn offline(args: &[String]) -> Result<()> {
    let usage = "usage: victory-soak --shader-times LOG|DIR [--sort work|translate|compile|graphics|queue] [--top N] [--json]";
    let path = Path::new(args.get(1).context(usage)?);
    let mut args = args.iter().skip(2);
    let mut top = None;
    let mut sort = "work";
    let mut json = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--sort" => {
                sort = args.next().context(usage)?;
                ensure!(
                    matches!(
                        sort,
                        "work" | "translate" | "compile" | "graphics" | "queue"
                    ),
                    "{usage}"
                );
            }
            "--top" => {
                top = Some(
                    args.next()
                        .context(usage)?
                        .parse::<usize>()
                        .context(usage)?,
                )
            }
            "--json" => json = true,
            _ => anyhow::bail!("{usage}"),
        }
    }
    ensure!(top != Some(0), "{usage}");
    let log = if path.is_dir() {
        crate::rereport::newest_log(path)
            .or_else(|| {
                let warm = path.join("warm-shader-times.log");
                warm.is_file().then_some(warm)
            })
            .context("no run or warm log in directory")?
    } else {
        path.to_owned()
    };
    let times = Times::read(&log)?;
    if json {
        println!("{}", times.sorted_json(top.unwrap_or(usize::MAX), sort));
    } else if times.rows.is_empty() {
        println!(
            "shader times  no recorded translation or compilation timings in {}",
            log.display()
        );
    } else {
        for line in times.sorted_lines(top.unwrap_or(20), sort) {
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_work_without_queue_cache_or_legacy_duplicates() {
        let mut times = Times::default();
        for line in [
            "warm-up      slow translation 0123456789abcdef took 92 s",
            "shader translation time hash=0123456789abcdef translate_ms=34.5 spirv_bytes=1234 ok=true",
            "giant compute: driver compile time hash=0123456789abcdef queued_ms=50000 compile_ms=12 ok=true",
            "compute: driver compile time hash=0123456789abcdef queued_ms=10 compile_ms=5 ok=false",
            "a title compute pipeline is now a Vulkan pipeline hash=0123456789abcdef ms=987 cached=true",
            "warm-up      slow translation 1111111111111111 took 1 s",
            "shader translation time hash=2222222222222222 translate_ms=NaN",
            "shader translation time hash=bad translate_ms=10",
        ] {
            times.ingest(line);
        }
        let rows = times.json(20);
        assert_eq!(rows.as_array().unwrap().len(), 2);
        assert_eq!(rows[0]["work_ms"], 1000.0);
        assert_eq!(rows[1]["work_ms"], 51.5);
        assert_eq!(rows[1]["failures"], 1);
        assert_eq!(rows[1]["queue_ms"], 50010.0);
        assert_eq!(rows[1]["spirv_bytes"], 1234);
    }

    #[test]
    fn ranking_by_phase_ignores_missing_samples() {
        let mut times = Times::default();
        times.ingest("shader translation time hash=0123456789abcdef translate_ms=250.4 ok=true");
        times.ingest(
            "compute: driver compile time hash=1111111111111111 compile_ms=500 queued_ms=4",
        );
        times.ingest(
            "compute: driver compile time hash=0123456789abcdef compile_ms=5 queued_ms=8000",
        );
        assert_eq!(
            times.sorted_json(10, "translate").as_array().unwrap().len(),
            1
        );
        assert_eq!(times.sorted_json(1, "compile")[0]["compile_ms"], 500.0);
        assert_eq!(times.sorted_json(1, "queue")[0]["queue_ms"], 8000.0);
        assert_eq!(times.json(1)[0]["work_ms"], 500.0);
    }

    #[test]
    fn graphics_cost_stays_with_the_pair() {
        let mut times = Times::default();
        times.ingest(r#"slow graphics pipeline compile (> 500 ms) pipelines=361 shaders=["pixel:49522cc15972a035(PS_X)", "mesh:1c1dd638e23d78fd(MS_Y)"] spirv_bytes=37936 ms=829.266"#);
        let row = &times.json(1)[0].clone();
        assert_eq!(row["key"], "mesh:1c1dd638e23d78fd+pixel:49522cc15972a035");
        assert_eq!(row["graphics_build_ms"], 829.266);
        assert!(row["compile_ms"].is_null());
    }
}
