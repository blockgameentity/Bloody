//! The console side of a `tax` line: the native RDNA2 program of a container
//! in `shaders.rpf` (instruction count and code bytes, decoded by
//! `victory_shader::gfx10`), by the 16-hex hash a run names it by.
//!
//! The archive (~400 MB, ~26k containers) is scanned once, on every core, and
//! every container's sizes are kept in `<cache>/shader-tax/console.tsv`
//! (stamped with the archive's length and mtime), so later reports only read
//! that file. Same row shape as `victory sass-board --console-cache`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use victory_shader::{Container, FourCC, HwStage, native_programs};

/// container hash -> (stage tag, code bytes, instructions) of each native program.
pub type Table = HashMap<String, Vec<(String, u64, u64)>>;

pub(crate) fn tag(s: HwStage) -> &'static str {
    match s {
        HwStage::Ls => "ls",
        HwStage::Hs => "hs",
        HwStage::Es => "es",
        HwStage::Gs => "gs",
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Ms => "ms",
        HwStage::Cs => "cs",
    }
}

/// The native programs of one container's bytes.
pub fn measure(bytes: &[u8]) -> Vec<(String, u64, u64)> {
    let Ok(c) = Container::parse(bytes) else { return Vec::new() };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return Vec::new() };
    let Ok(programs) = native_programs(dxil.data) else { return Vec::new() };
    programs
        .iter()
        .map(|n| {
            let insts = victory_shader::gfx10::decode(&n.code).map_or(0, |i| i.len() as u64);
            (tag(n.stage).to_owned(), n.code.len() as u64, insts)
        })
        .collect()
}

/// `(length, mtime seconds)` of the archive: what the cache is valid for.
pub(crate) fn stamp(rpf: &Path) -> Option<(u64, u64)> {
    let m = std::fs::metadata(rpf).ok()?;
    let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    Some((m.len(), t))
}

fn header(s: (u64, u64)) -> String {
    format!("# shaders.rpf {} {}", s.0, s.1)
}

pub fn parse_cache(text: &str, want: Option<(u64, u64)>) -> Option<Table> {
    let mut lines = text.lines();
    if let Some(s) = want
        && lines.next()? != header(s)
    {
        return None;
    }
    let mut t = Table::new();
    for l in lines.filter(|l| !l.starts_with('#')) {
        if let [h, s, b, i] = l.split('\t').collect::<Vec<_>>()[..]
            && let (Ok(b), Ok(i)) = (b.parse(), i.parse())
        {
            let e = t.entry(h.to_owned()).or_default();
            if s != "-" {
                e.push((s.to_owned(), b, i));
            }
        }
    }
    Some(t)
}

pub fn render_cache(t: &Table, s: (u64, u64)) -> String {
    let mut out = header(s) + "\n";
    let mut keys: Vec<&String> = t.keys().collect();
    keys.sort();
    for k in keys {
        if t[k].is_empty() {
            out.push_str(&format!("{k}\t-\t0\t0\n"));
        }
        for (s, b, i) in &t[k] {
            out.push_str(&format!("{k}\t{s}\t{b}\t{i}\n"));
        }
    }
    out
}

/// Every container of the archive, measured on all cores.
fn scan(rpf: &Path) -> anyhow::Result<Table> {
    scan_with(rpf, measure)
}

/// [`scan`] with any per-container measure (`placement_used`): hash -> `measure(container bytes)`.
pub(crate) fn scan_with<T: Send>(rpf: &Path, measure: impl Fn(&[u8]) -> T + Sync) -> anyhow::Result<HashMap<String, T>> {
    let data = std::fs::read(rpf)?;
    let jobs = victory_shaders::sources::sources(&data);
    let next = AtomicUsize::new(0);
    let out = Mutex::new(HashMap::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(src) = jobs.get(k) else { break };
                    let Some(bytes) = src.bytes() else { continue };
                    let hash = victory_core::hash::hash(&bytes).to_hex();
                    mine.push((hash[..16].to_owned(), measure(&bytes)));
                }
                out.lock().extend(mine);
            });
        }
    });
    Ok(out.into_inner())
}

/// The table for `rpf`: from the cache when it was written for this archive, else a scan (saved).
pub fn table(rpf: &Path, cache: &Path) -> anyhow::Result<Table> {
    let s = stamp(rpf).ok_or_else(|| anyhow::anyhow!("{} cannot be read", rpf.display()))?;
    if let Some(t) = std::fs::read_to_string(cache).ok().and_then(|text| parse_cache(&text, Some(s))) {
        return Ok(t);
    }
    let t = scan(rpf)?;
    if let Some(dir) = cache.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = cache.with_extension(format!("tsv.{}", std::process::id()));
    if std::fs::write(&tmp, render_cache(&t, s)).is_ok() {
        let _ = std::fs::rename(&tmp, cache);
    }
    Ok(t)
}

/// The console program a stage of ours ran as: `(instructions, code bytes)`.
pub fn lookup(t: &Table, kind: &str, hash: &str) -> Option<(u64, u64)> {
    let progs = t.get(hash)?;
    let want: &[&str] = match kind {
        "compute" => &["cs"],
        "pixel" => &["ps"],
        "mesh" => &["ms", "gs"],
        _ => &["vs", "es", "ls"],
    };
    want.iter().find_map(|w| progs.iter().find(|p| p.0 == *w)).or(progs.first()).map(|p| (p.2, p.1))
}

/// Where the cache lives under a cache dir.
pub fn cache_file(cache_dir: &Path) -> PathBuf {
    cache_dir.join("shader-tax").join("console.tsv")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_roundtrips_and_is_stamped() {
        let mut t = Table::new();
        t.insert("3476ab1802095759".into(), vec![("cs".into(), 4936, 1234)]);
        t.insert("0eef6c957b18b114".into(), vec![("es".into(), 100, 20), ("gs".into(), 800, 190)]);
        t.insert("ffff000011112222".into(), Vec::new());
        let text = render_cache(&t, (10, 20));
        assert_eq!(parse_cache(&text, Some((10, 20))).unwrap(), t);
        assert!(parse_cache(&text, Some((10, 21))).is_none(), "another archive");
        assert_eq!(lookup(&t, "compute", "3476ab1802095759"), Some((1234, 4936)));
        assert_eq!(lookup(&t, "mesh", "0eef6c957b18b114"), Some((190, 800)));
        assert_eq!(lookup(&t, "vertex", "0eef6c957b18b114"), Some((20, 100)));
        assert_eq!(lookup(&t, "pixel", "ffff000011112222"), None);
        assert!(measure(b"not a container").is_empty());
    }
}
