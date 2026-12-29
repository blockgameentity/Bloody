//! What a `tax` report reads from a run besides its perf table: the run's log
//! (the SPIR-V cache folder it loaded, the host wave, the archive, its last
//! timestamp, the driver's `shader stats`), and the cached SPIR-V itself.

#[path = "tax_exec.rs"]
mod tax_exec;
pub use tax_exec::Executable;
#[path = "tax_sass_file.rs"]
mod tax_sass_file;
pub use tax_sass_file::FILE as SASS_FILE;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_shaders::fast_cache::{CachedSpirv, decode_zstd};

use crate::tax_spirv::{self, SpirvCost};

/// The driver's statistics of one pipeline (`VICTORY_SHADER_STATS=1`), over its executables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sass {
    /// Highest register count of any executable.
    pub regs: u32,
    /// Local-memory (spill) bytes, summed.
    pub spill: u64,
    /// Binary size, summed.
    pub bytes: u64,
    /// Instructions, summed over executables (counted from a listing, else binary size / 16: `victory shader-stats`).
    pub insts: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct LogFacts {
    /// `the SPIR-V cache of this translator build dir=...` (runs since this tool).
    pub spirv_dir: Option<PathBuf>,
    pub wave: Option<u32>,
    pub rpf: Option<PathBuf>,
    /// Seconds since the epoch of the log's last timestamped line.
    pub end: Option<f64>,
    /// `hash+hash` of a pipeline -> its driver statistics.
    pub executables: HashMap<String, Vec<Executable>>,
    pub sass: HashMap<String, Sass>,
}

fn field(text: &str, key: &str) -> Option<u64> {
    let rest = &text[text.find(key)? + key.len()..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn value_after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = &line[line.find(key)? + key.len()..];
    let rest = rest.strip_prefix('"').unwrap_or(rest);
    Some(&rest[..rest.find(['"', ' ']).unwrap_or(rest.len())])
}

fn aggregate(entries: &[Executable]) -> Option<Sass> {
    let mut total = Sass::default();
    for e in entries {
        total.regs = total.regs.max(e.regs?.try_into().ok()?);
        total.spill = total.spill.checked_add(e.local?)?;
        total.bytes = total.bytes.checked_add(e.binary?)?;
        total.insts = match (total.insts, e.insts) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
    }
    Some(total)
}

pub fn parse_sass(line: &str) -> Option<(String, Sass)> {
    let (label, e) = Executable::parse(line)?;
    Some((crate::pipe_key::hash_key(label), aggregate(&[e])?))
}

impl LogFacts {
    pub fn read(log: &str) -> LogFacts {
        let mut f = LogFacts::default();
        for line in log.lines() {
            if let Some((label, e)) = Executable::parse(line) {
                let key = crate::pipe_key::hash_key(label);
                if !key.is_empty() {
                    e.record(f.executables.entry(key).or_default());
                }
            } else if line.contains("the SPIR-V cache of this translator build") {
                f.spirv_dir = value_after(line, "dir=").map(PathBuf::from);
            } else if f.wave.is_none() && line.contains("host_max_wave=") {
                f.wave = field(line, "host_max_wave=").map(|w| w as u32);
            } else if f.rpf.is_none() && line.contains("indexed by native program archive=") {
                f.rpf = value_after(line, "archive=").map(PathBuf::from);
            }
        }
        for (key, entries) in &f.executables {
            if let Some(s) = aggregate(entries) {
                f.sass.insert(key.clone(), s);
            }
        }
        f.end = log.lines().rev().find_map(crate::perf_log::parse_ts);
        f
    }
}

fn mtime(p: &Path) -> Option<f64> {
    Some(std::fs::metadata(p).ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs_f64())
}

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Splits `spirv-<16hex><wave_form>[-p<16hex>]` into `(spirv-<16hex>, <wave_form>)`.
fn split_spirv_dir_name(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix("spirv-")?;
    if rest.len() < 16 || !is_hex16(&rest[..16]) {
        return None;
    }
    let build_prefix = name[.."spirv-".len() + 16].to_owned();
    let tail = &rest[16..];
    let wave_form = match tail.rfind("-p") {
        Some(pos) if is_hex16(&tail[pos + 2..]) => &tail[..pos],
        _ => tail,
    };
    Some((build_prefix, wave_form.to_owned()))
}

fn wave_matches(dir_wf: &str, wave_form: Option<&str>, wave_suffix: &str) -> bool {
    match wave_form {
        Some(wf) if !wf.is_empty() => dir_wf == wf,
        _ if wave_suffix.is_empty() => !dir_wf.starts_with("-w"),
        _ => dir_wf.starts_with(wave_suffix),
    }
}

/// True for a W9-01 final per-stage cache folder (`spirv-<eff16><wave_form>[-p<base16>]`
/// or `spirv-stage-<...>`).
fn is_stage_final_dir(name: &str, wave_form: Option<&str>, wave_suffix: &str) -> bool {
    if let Some(rest) = name.strip_prefix("spirv-stage-") {
        if rest.is_empty() {
            return false;
        }
        return match wave_form {
            Some(wf) if !wf.is_empty() => rest.contains(wf),
            _ if wave_suffix.is_empty() => !rest.contains("-w"),
            _ => rest.contains(wave_suffix),
        };
    }
    let Some((_, dir_wf)) = split_spirv_dir_name(name) else {
        return false;
    };
    wave_matches(&dir_wf, wave_form, wave_suffix)
}

/// True for a W9-01 base cache folder (`spirv-base-<core16>-<sw16><wave_form>`).
fn is_stage_base_dir(name: &str, wave_form: Option<&str>, wave_suffix: &str) -> bool {
    let Some(rest) = name.strip_prefix("spirv-base-") else {
        return false;
    };
    if rest.len() < 33 || !is_hex16(&rest[..16]) || rest.as_bytes()[16] != b'-' || !is_hex16(&rest[17..33]) {
        return false;
    }
    wave_matches(&rest[33..], wave_form, wave_suffix)
}

fn update_best(best: &mut Option<(f64, PathBuf)>, p: PathBuf, end: Option<f64>) {
    let Some(t) = mtime(&p) else { return };
    if end.is_some_and(|e| t > e + 1.0) {
        return;
    }
    if best.as_ref().is_none_or(|b| t > b.0) {
        *best = Some((t, p));
    }
}

/// Where a run's cached SPIR-V of `hash` is: in the folder the log names; for an
/// older log or a W9-01 two-stage `stage_cache` run (where the log names the
/// combined default folder while per-stage entries live in `spirv-<eff16>...` /
/// `spirv-stage-*` / `spirv-base-*`), the newest matching `<cache>/.../<xx>/<hash>.zst`
/// written before the run ended (a later build's entry is not what the run loaded).
pub fn spirv_file(facts: &LogFacts, cache_dir: &Path, hash: &str) -> Option<PathBuf> {
    let rel = Path::new(hash.get(..2)?).join(format!("{hash}.zst"));
    // The folder the log names, when it holds the entry. A log from a build that named the plain
    // `spirv-<build>` while the run used `spirv-<build>-w32-fc88` (wave and float-control suffixes)
    // falls through to the sibling search below, restricted to that build first.
    let mut build_only: Option<String> = None;
    let mut wave_form: Option<String> = None;
    if let Some(dir) = &facts.spirv_dir {
        let p = dir.join(&rel);
        if p.exists() {
            return Some(p);
        }
        let name = dir.file_name()?.to_string_lossy().into_owned();
        if let Some((b, wf)) = split_spirv_dir_name(&name) {
            build_only = Some(b);
            if !wf.is_empty() {
                wave_form = Some(wf);
            }
        } else {
            build_only = Some(name.get(.."spirv-".len() + 16)?.to_owned());
        }
    }
    let suffix = match facts.wave.unwrap_or(32) {
        w if w < 64 => format!("-w{w}"),
        _ => String::new(),
    };
    let entries: Vec<(String, PathBuf)> = std::fs::read_dir(cache_dir)
        .ok()?
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    let mut best: Option<(f64, PathBuf)> = None;
    for (name, path) in &entries {
        let Some(build) = name.strip_prefix("spirv-") else { continue };
        if let Some(b) = &build_only {
            // Same translator build as the log's folder, same host wave; any form/float-control suffix.
            let Some(tail) = name.strip_prefix(b.as_str()) else { continue };
            let wave_ok = if suffix.is_empty() { !tail.starts_with("-w") } else { tail.starts_with(&suffix) };
            if !wave_ok || tail.contains("-p") {
                continue;
            }
        } else if build.len() != 16 + suffix.len() || !build.ends_with(&suffix) {
            // `spirv-<16 hex><suffix>` exactly: probe (`-p..`) and form (`-mf`, `-f16`) folders are other runs'.
            continue;
        }
        update_best(&mut best, path.join(&rel), facts.end);
    }
    if best.is_some() {
        return best.map(|b| b.1);
    }
    // W9-01 two-stage cache: per-stage final folders (`spirv-<eff16><wf>[-p<base16>]` / `spirv-stage-*`).
    for (name, path) in &entries {
        if is_stage_final_dir(name, wave_form.as_deref(), &suffix) {
            update_best(&mut best, path.join(&rel), facts.end);
        }
    }
    if best.is_some() {
        return best.map(|b| b.1);
    }
    // Final fallback: W9-01 base cache (`spirv-base-<core16>-<sw16><wf>`).
    for (name, path) in &entries {
        if is_stage_base_dir(name, wave_form.as_deref(), &suffix) {
            update_best(&mut best, path.join(&rel), facts.end);
        }
    }
    best.map(|b| b.1)
}

/// The static cost of the module in a cache entry.
pub fn spirv_cost(path: &Path) -> Option<SpirvCost> {
    let entry: CachedSpirv = decode_zstd(&std::fs::read(path).ok()?).ok()?;
    tax_spirv::analyse(&tax_spirv::words(&entry.spirv)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = r#"2026-12-12T06:13:36.785865Z  INFO victory_gpu::pipeline::native_index: the shader archive is indexed by native program archive=/g/shaders.rpf programs=25321
2026-12-12T06:13:37.128627Z  INFO victory_gpu::record: host subgroup size reported to shader translator subgroup_size=32 host_max_wave=32
2026-12-12T06:13:37.200000Z  INFO victory_shaders::fast_cache: the SPIR-V cache of this translator build dir=/c/spirv-10ab2da09b199b7d-w32
2026-12-12T06:14:00.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="compute:3476ab1802095759(smh_sim_1:CS_X)" executable=CS stats=Register Count=96, Binary Size=43008, Stack Size=0, Local Memory Size=68719476736, Shared Memory Size=16
2026-12-12T06:14:01.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="mesh:0eef6c957b18b114(MS_A)+pixel:7638ef47ca974229(PS_B)" executable=MS stats=Register Count=40, Binary Size=1000, Local Memory Size=68719476992
2026-12-12T06:14:01.000000Z  INFO victory_vulkan::shader_stats: shader stats pipeline="mesh:0eef6c957b18b114(MS_A)+pixel:7638ef47ca974229(PS_B)" executable=FS stats=Register Count=64, Binary Size=2000, Local Memory Size=68719476736
2026-12-12T06:15:26.500000Z  INFO x: last line"#;

    #[test]
    fn reads_the_logs_facts() {
        let f = LogFacts::read(LOG);
        assert_eq!(f.wave, Some(32));
        assert_eq!(f.rpf.as_deref(), Some(Path::new("/g/shaders.rpf")));
        assert_eq!(f.spirv_dir.as_deref(), Some(Path::new("/c/spirv-10ab2da09b199b7d-w32")));
        assert_eq!(f.sass["3476ab1802095759"], Sass { regs: 96, spill: 0, bytes: 43008, insts: None });
        assert_eq!(f.sass["0eef6c957b18b114+7638ef47ca974229"], Sass { regs: 64, spill: 256, bytes: 3000, insts: None });
        let end = f.end.unwrap();
        assert!((end - crate::perf_log::parse_ts("2026-12-12T06:15:26.500000Z").unwrap()).abs() < 1e-6);
    }

    #[test]
    fn picks_the_entry_written_before_the_run_ended() {
        let root = std::env::temp_dir().join(format!("tax-find-{}", std::process::id()));
        let hash = "3476ab1802095759";
        for build in ["aaaaaaaaaaaaaaaa-w32", "bbbbbbbbbbbbbbbb-w32", "cccccccccccccccc-w32-p0123456789abcdef", "dddddddddddddddd"] {
            let d = root.join(format!("spirv-{build}")).join("34");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(format!("{hash}.zst")), b"x").unwrap();
        }
        let now = mtime(&root.join("spirv-aaaaaaaaaaaaaaaa-w32/34").join(format!("{hash}.zst"))).unwrap();
        let norm = |p: &Path| p.to_string_lossy().replace('\\', "/");
        // Both plain w32 entries are older than a run ending now + 10 s: either is a candidate.
        let facts = LogFacts { wave: Some(32), end: Some(now + 10.0), ..LogFacts::default() };
        let got = spirv_file(&facts, &root, hash).unwrap();
        let got_s = norm(&got);
        assert!(got_s.contains("-w32/") && !got_s.contains("-p"), "{got:?}");
        // A run that ended an hour before any entry was written loaded none of them.
        let early = LogFacts { wave: Some(32), end: Some(now - 3600.0), ..LogFacts::default() };
        assert!(spirv_file(&early, &root, hash).is_none());
        // Wave 64: the folder without a suffix.
        let w64 = LogFacts { wave: Some(64), ..LogFacts::default() };
        assert!(norm(&spirv_file(&w64, &root, hash).unwrap()).contains("spirv-dddddddddddddddd/"));
        // A named folder wins; a missing entry there falls back to the same build's suffixed folders.
        let named = LogFacts { spirv_dir: Some(root.join("spirv-bbbbbbbbbbbbbbbb-w32")), ..LogFacts::default() };
        assert!(spirv_file(&named, &root, hash).unwrap().starts_with(root.join("spirv-bbbbbbbbbbbbbbbb-w32")));
        assert!(spirv_file(&named, &root, "ffff000000000000").is_none());
        let fc = root.join("spirv-eeeeeeeeeeeeeeee-w32-fc88/34");
        std::fs::create_dir_all(&fc).unwrap();
        std::fs::write(fc.join(format!("{hash}.zst")), b"x").unwrap();
        let plain = LogFacts { wave: Some(32), spirv_dir: Some(root.join("spirv-eeeeeeeeeeeeeeee")), ..LogFacts::default() };
        assert!(norm(&spirv_file(&plain, &root, hash).unwrap()).contains("eeeeeeeeeeeeeeee-w32-fc88/"));
        assert!(spirv_cost(&got).is_none(), "not a cache entry");
        std::fs::remove_dir_all(&root).ok();
    }
}
