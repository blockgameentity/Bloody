//! Console-side size of a shader: the native program's code bytes and
//! instruction count, from the container a log's hash names in `shaders.rpf`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;
use victory_shader::{Container, FourCC, HwStage, native_programs};
use victory_shaders::sources::sources;

use super::parse::Comp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub bytes: u64,
    pub insts: u64,
}

/// container hash (16 hex) -> (stage, size) of each native program in it.
pub type Table = HashMap<String, Vec<(HwStage, Size)>>;

fn stage_tag(s: HwStage) -> &'static str {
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

fn tag_stage(t: &str) -> Option<HwStage> {
    [
        HwStage::Ls,
        HwStage::Hs,
        HwStage::Es,
        HwStage::Gs,
        HwStage::Vs,
        HwStage::Ps,
        HwStage::Ms,
        HwStage::Cs,
    ]
    .into_iter()
    .find(|s| stage_tag(*s) == t)
}

/// Programs of one container's bytes.
fn measure(bytes: &[u8]) -> Vec<(HwStage, Size)> {
    let Ok(c) = Container::parse(bytes) else {
        return Vec::new();
    };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Vec::new();
    };
    let Ok(programs) = native_programs(dxil.data) else {
        return Vec::new();
    };
    programs
        .iter()
        .map(|n| {
            let insts = victory_shader::gfx10::decode(&n.code)
                .map(|i| i.len() as u64)
                .unwrap_or(0);
            (n.stage, Size { bytes: n.code.len() as u64, insts })
        })
        .collect()
}

/// Scan an archive for the wanted hashes only.
pub fn scan(rpf: &Path, wanted: &HashSet<String>) -> Result<Table> {
    let data = std::fs::read(rpf).with_context(|| rpf.display().to_string())?;
    let jobs = sources(&data);
    Ok(jobs
        .par_iter()
        .filter_map(|s| {
            let bytes = s.bytes()?;
            let hash = victory_core::hash::hash(&bytes).to_hex();
            let hash = &hash[..16];
            wanted.contains(hash).then(|| (hash.to_string(), measure(&bytes)))
        })
        .collect())
}

/// `hash\tstage\tbytes\tinsts` lines; a cache so a second board is instant.
pub fn load_cache(path: &Path) -> Table {
    let mut t = Table::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return t;
    };
    for l in text.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if let [h, s, b, i] = f[..]
            && let (Some(s), Ok(bytes), Ok(insts)) = (tag_stage(s), b.parse(), i.parse())
        {
            t.entry(h.into()).or_default().push((s, Size { bytes, insts }));
        }
    }
    t
}

pub fn save_cache(path: &Path, t: &Table) -> Result<()> {
    let mut out = String::new();
    let mut keys: Vec<_> = t.keys().collect();
    keys.sort();
    for k in keys {
        if t[k].is_empty() {
            out.push_str(&format!("{k}\t-\t0\t0\n"));
        }
        for (s, z) in &t[k] {
            out.push_str(&format!("{k}\t{}\t{}\t{}\n", stage_tag(*s), z.bytes, z.insts));
        }
    }
    std::fs::write(path, out).with_context(|| path.display().to_string())
}

/// The console program a component's executable ran as.
pub fn lookup(t: &Table, comp: &Comp, exec: &str) -> Option<Size> {
    let progs = t.get(&comp.hash)?;
    let want: &[HwStage] = match exec {
        "CS" => &[HwStage::Cs],
        "FS" => &[HwStage::Ps],
        "MS" => &[HwStage::Ms],
        "GS" => &[HwStage::Gs, HwStage::Es, HwStage::Vs],
        _ => &[HwStage::Vs, HwStage::Es, HwStage::Ls],
    };
    want.iter()
        .find_map(|w| progs.iter().find(|p| p.0 == *w))
        .or(progs.first())
        .map(|p| p.1)
}

/// The archive to read: the flag, else the configured game folder's.
pub fn find_rpf(flag: Option<PathBuf>) -> Option<PathBuf> {
    if flag.is_some() {
        return flag;
    }
    let cfg = victory_core::Config::load().ok()?;
    let roots: Vec<PathBuf> = cfg.game_dir.iter().chain(&cfg.test_titles).cloned().collect();
    victory_shaders::names::archive_under(&roots)
}
