//! What `victory shader-stats` measures: the pipelines named on the command
//! line or the top of a run's perf table, and where their translated SPIR-V
//! is. Pure file and text handling; no device.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::sass_board::parse::{Comp, components};

/// One pipeline to measure.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    /// The stage hashes joined by `+`, as the soak's perf table keys it.
    pub key: String,
    pub label: String,
    pub parts: Vec<Comp>,
    /// GPU ms per frame in the run it came from.
    pub ms_frame: Option<f64>,
}

impl Target {
    pub fn is_compute(&self) -> bool {
        self.parts.len() == 1 && self.parts[0].kind == "compute"
    }

    fn new(label: &str, ms_frame: Option<f64>) -> Option<Target> {
        let parts = components(label);
        if parts.is_empty() {
            return None;
        }
        let key = parts.iter().map(|c| c.hash.as_str()).collect::<Vec<_>>().join("+");
        Some(Target { key, label: label.to_owned(), parts, ms_frame })
    }
}

/// The hashes typed on the command line: 16 hex digits, or a prefix of at
/// least 8 (resolved against the SPIR-V folder later). Their kind is not
/// known until the module is read, so it is `?` until then.
pub fn from_hashes(args: &[String]) -> Result<Vec<Target>, String> {
    args.iter()
        .map(|a| {
            let h = a.trim().to_ascii_lowercase();
            if h.len() < 8 || h.len() > 16 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(format!("{a}: a shader hash is 16 hex digits (or a prefix of at least 8)"));
            }
            Ok(Target {
                key: h.clone(),
                label: format!("?:{h}"),
                parts: vec![Comp { kind: "?".into(), hash: h, name: String::new() }],
                ms_frame: None,
            })
        })
        .collect()
}

/// The `top` most expensive pipelines of a `report.json`'s perf table
/// (`perf.pipelines[]`, by `ms_frame`), those that name a shader.
pub fn from_report(text: &str, top: usize) -> Result<Vec<Target>, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| format!("report.json: {e}"))?;
    let list = root
        .pointer("/perf/pipelines")
        .and_then(Value::as_array)
        .ok_or("report.json has no perf.pipelines (the run had no VICTORY_GPU_TIMESTAMPS=1?)")?;
    let mut targets: Vec<Target> = list
        .iter()
        .filter_map(|p| {
            let label = p.get("label").and_then(Value::as_str).or_else(|| p.get("key").and_then(Value::as_str))?;
            Target::new(label, p.get("ms_frame").and_then(Value::as_f64))
        })
        .collect();
    targets.sort_by(|a, b| b.ms_frame.unwrap_or(f64::NEG_INFINITY).total_cmp(&a.ms_frame.unwrap_or(f64::NEG_INFINITY)));
    targets.dedup_by(|a, b| a.key == b.key);
    targets.truncate(top);
    Ok(targets)
}

/// `the SPIR-V cache of this translator build dir=...` of a run log.
pub fn spirv_dir_from_log(log: &str) -> Option<PathBuf> {
    let line = log.lines().find(|l| l.contains("the SPIR-V cache of this translator build"))?;
    let rest = &line[line.find("dir=")? + 4..];
    let rest = rest.strip_prefix('"').unwrap_or(rest);
    let end = rest.find(['"', ' ']).unwrap_or(rest.len());
    Some(PathBuf::from(&rest[..end])).filter(|p| !p.as_os_str().is_empty())
}

/// The newest `run-*.log` of a run directory.
pub fn newest_log(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("run-") && n.ends_with(".log")
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .max()
        .map(|(_, p)| p)
}

fn spirv_folders(named: Option<&Path>, cache: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = named.map(Path::to_path_buf).into_iter().collect();
    if let Some(entries) = cache.and_then(|c| std::fs::read_dir(c).ok()) {
        dirs.extend(entries.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("spirv-")).map(|e| e.path()));
    }
    dirs
}

/// The 16-digit hash a prefix names among the entries of `dirs`; `None` when
/// none or several different hashes start with it.
fn full_hash(dirs: &[PathBuf], prefix: &str) -> Option<String> {
    if prefix.len() == 16 {
        return Some(prefix.to_owned());
    }
    let mut found = std::collections::BTreeSet::new();
    for d in dirs {
        let Ok(entries) = std::fs::read_dir(d.join(prefix.get(..2)?)) else { continue };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(full) = name.strip_suffix(".zst")
                && full.len() == 16
                && full.starts_with(prefix)
            {
                found.insert(full.to_owned());
            }
        }
    }
    (found.len() == 1).then(|| found.into_iter().next().unwrap_or_default())
}

/// The cached SPIR-V of `hash` (a prefix of 8+ digits resolves when it names
/// one hash): in `named` (the folder a run's log names, or `--spirv-dir`),
/// else the newest `spirv-*` folder of `cache` that holds it. Returns the
/// full hash too.
pub fn find_entry(named: Option<&Path>, cache: Option<&Path>, hash: &str) -> Option<(String, PathBuf)> {
    let dirs = spirv_folders(named, cache);
    let full = full_hash(&dirs, hash)?;
    let rel = Path::new(full.get(..2)?).join(format!("{full}.zst"));
    if let Some(p) = named.map(|d| d.join(&rel)).filter(|p| p.is_file()) {
        return Some((full, p));
    }
    dirs.iter()
        .filter_map(|d| {
            let p = d.join(&rel);
            Some((p.metadata().ok()?.modified().ok()?, p))
        })
        .max()
        .map(|(_, p)| (full, p))
}

/// `indexed by native program archive=/g/shaders.rpf` of a run log.
pub fn archive_from_log(log: &str) -> Option<PathBuf> {
    let line = log.lines().find(|l| l.contains("indexed by native program archive="))?;
    let rest = &line[line.find("archive=")? + 8..];
    let rest = rest.strip_prefix('"').unwrap_or(rest);
    let end = rest.find(['"', ' ']).unwrap_or(rest.len());
    Some(PathBuf::from(&rest[..end])).filter(|p| !p.as_os_str().is_empty())
}

/// The cache folder a run used (`VICTORY_CACHE_DIR=` in its `overrides` banner), when it set one.
pub fn cache_dir_from_report(text: &str) -> Option<PathBuf> {
    let root: Value = serde_json::from_str(text).ok()?;
    root.get("overrides")?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .find_map(|e| e.strip_prefix("VICTORY_CACHE_DIR="))
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPORT: &str = r#"{"perf":{"pipelines":[
        {"key":"compute:aaaaaaaaaaaaaaaa","label":"compute:aaaaaaaaaaaaaaaa(x:CS_Small)","ms_frame":1.5},
        {"key":"mesh:bbbbbbbbbbbbbbbb+pixel:cccccccccccccccc","label":"mesh:bbbbbbbbbbbbbbbb(MS_A)+pixel:cccccccccccccccc(PS_B)","ms_frame":3.25},
        {"key":"(no pipeline bound)","label":"(no pipeline bound)","ms_frame":9.0},
        {"key":"compute:dddddddddddddddd","label":"compute:dddddddddddddddd(y:CS_Big)","ms_frame":2.0}]}}"#;

    #[test]
    fn the_top_of_a_perf_table_by_cost() {
        let t = from_report(REPORT, 2).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].key, "bbbbbbbbbbbbbbbb+cccccccccccccccc");
        assert!(!t[0].is_compute() && t[0].parts[1].name == "PS_B");
        assert_eq!((t[1].key.as_str(), t[1].ms_frame), ("dddddddddddddddd", Some(2.0)));
        assert!(t[1].is_compute());
        assert_eq!(from_report(REPORT, 10).unwrap().len(), 3, "the unbound row names no shader");
        assert!(from_report("{}", 3).unwrap_err().contains("perf.pipelines"));
        assert!(from_report("nope", 3).is_err());
    }

    #[test]
    fn hashes_typed_by_hand() {
        let t = from_hashes(&["B2C93C42AEC7B260".into(), "b2c93c42".into()]).unwrap();
        assert_eq!((t[0].key.as_str(), t[1].key.as_str()), ("b2c93c42aec7b260", "b2c93c42"));
        assert!(!t[0].is_compute(), "kind unknown until the module is read");
        assert!(from_hashes(&["xyz".into()]).is_err());
        assert!(from_hashes(&["abc".into()]).is_err());
    }

    #[test]
    fn the_log_names_the_spirv_folder() {
        let log = "x\n2026-12-20T22:32:26.859899Z  INFO victory_shaders::fast_cache: the SPIR-V cache of this translator build dir=/c/spirv-fcdbb4bff6fb5354-w32-fc788-sf3f-il\ny";
        assert_eq!(spirv_dir_from_log(log).unwrap(), PathBuf::from("/c/spirv-fcdbb4bff6fb5354-w32-fc788-sf3f-il"));
        assert!(spirv_dir_from_log("nothing").is_none());
    }

    #[test]
    fn finds_an_entry_by_hash_prefix_and_folder() {
        let root = std::env::temp_dir().join(format!("shader-stats-select-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let a = root.join("spirv-aaaaaaaaaaaaaaaa-w32/b2");
        let b = root.join("spirv-bbbbbbbbbbbbbbbb-w32/b2");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("b2c93c42aec7b260.zst"), b"old").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(b.join("b2c93c42aec7b260.zst"), b"new").unwrap();
        std::fs::write(b.join("b2c93c42ffffffff.zst"), b"other").unwrap();
        // The named folder wins even when another is newer.
        let (h, p) = find_entry(Some(&root.join("spirv-aaaaaaaaaaaaaaaa-w32")), Some(&root), "b2c93c42aec7b260").unwrap();
        assert!(h == "b2c93c42aec7b260" && p.starts_with(root.join("spirv-aaaaaaaaaaaaaaaa-w32")));
        // Without it, the newest folder holding the entry.
        let (_, p) = find_entry(None, Some(&root), "b2c93c42aec7b260").unwrap();
        assert!(p.starts_with(root.join("spirv-bbbbbbbbbbbbbbbb-w32")));
        // A prefix resolves only when it is unique.
        assert_eq!(find_entry(None, Some(&root), "b2c93c42aec7").unwrap().0, "b2c93c42aec7b260");
        assert!(find_entry(None, Some(&root), "b2c93c42").is_none(), "two different hashes share the prefix");
        assert!(find_entry(None, Some(&root), "0000000000000000").is_none());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_archive_and_cache_a_run_used() {
        let log = "t INFO victory_gpu::pipeline::native_index: the shader archive is indexed by native program archive=/g/shaders.rpf programs=25321";
        assert_eq!(archive_from_log(log).unwrap(), PathBuf::from("/g/shaders.rpf"));
        assert!(archive_from_log("x").is_none());
        let report = r#"{"overrides":["VICTORY_PASS_TARGETS=1","VICTORY_CACHE_DIR=/home/u/gta6/cache"]}"#;
        assert_eq!(cache_dir_from_report(report).unwrap(), PathBuf::from("/home/u/gta6/cache"));
        assert!(cache_dir_from_report("{}").is_none());
    }

    #[test]
    fn the_newest_run_log() {
        let dir = std::env::temp_dir().join(format!("shader-stats-logs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("run-1-1.log"), "a").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("run-2-1.log"), "b").unwrap();
        std::fs::write(dir.join("report.txt"), "c").unwrap();
        assert_eq!(newest_log(&dir).unwrap(), dir.join("run-2-1.log"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
