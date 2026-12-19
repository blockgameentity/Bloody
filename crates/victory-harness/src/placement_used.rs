//! Which table slots a console program names (`UsedResource`: kind, root table, byte offset), and whether
//! it reads or writes them. Joins a `[VIEWS]` block (every view of the root tables) to what the kernel
//! really uses: an SRV or CBV is read, a UAV is written (and may be read).
//!
//! The whole archive is decoded once (`placement_used.tsv` beside `console.tsv`, stamped with the
//! archive's length and mtime), later reports only read the file. `scripts/kernel_views.py` did this per
//! hash through `victory shader-info --disasm`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_shader::native::{ResourceType, RootType};
use victory_shader::{Container, FourCC, native_programs};

/// How a program uses a descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    /// SRV or CBV.
    Read,
    /// UAV: written, possibly also read.
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Used {
    pub access: Access,
    /// Root table index (`UsedResource::slot`).
    pub table: u32,
    /// Byte offset of the descriptor in the table (`table_offset_dwords * 4`).
    pub offset: u32,
}

/// container hash -> (stage tag, used descriptors) per native program.
pub type Table = HashMap<String, Vec<(String, Vec<Used>)>>;

/// The descriptors of one container's programs.
pub fn measure(bytes: &[u8]) -> Vec<(String, Vec<Used>)> {
    let Ok(c) = Container::parse(bytes) else { return Vec::new() };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return Vec::new() };
    let Ok(programs) = native_programs(dxil.data) else { return Vec::new() };
    programs
        .iter()
        .map(|p| {
            let used = p
                .used
                .iter()
                .filter(|u| u.root == RootType::Table)
                .filter_map(|u| {
                    let access = match u.kind {
                        ResourceType::Srv | ResourceType::Cbv => Access::Read,
                        ResourceType::Uav => Access::Write,
                        _ => return None,
                    };
                    Some(Used { access, table: u32::from(u.slot), offset: u.table_offset_dwords * 4 })
                })
                .collect();
            (crate::tax_native::tag(p.stage).to_owned(), used)
        })
        .collect()
}

fn header(s: (u64, u64)) -> String {
    format!("# shaders.rpf {} {} used-v1", s.0, s.1)
}

pub fn render_cache(t: &Table, s: (u64, u64)) -> String {
    let mut out = header(s) + "\n";
    let mut keys: Vec<&String> = t.keys().collect();
    keys.sort();
    for k in keys {
        for (stage, used) in &t[k] {
            let items: Vec<String> = used.iter().map(|u| format!("{}{}:{}", if u.access == Access::Write { 'w' } else { 'r' }, u.table, u.offset)).collect();
            out.push_str(&format!("{k}\t{stage}\t{}\n", items.join(",")));
        }
    }
    out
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
        let [h, stage, items] = l.split('\t').collect::<Vec<_>>()[..] else { continue };
        let used = items
            .split(',')
            .filter_map(|i| {
                let (head, off) = i.split_once(':')?;
                let access = if head.starts_with('w') { Access::Write } else { Access::Read };
                Some(Used { access, table: head[1..].parse().ok()?, offset: off.parse().ok()? })
            })
            .collect();
        t.entry(h.to_owned()).or_default().push((stage.to_owned(), used));
    }
    Some(t)
}

pub fn cache_file(cache_dir: &Path) -> PathBuf {
    cache_dir.join("shader-tax").join("placement_used.tsv")
}

/// The table for `rpf`: from the cache when it was written for this archive, else a scan (saved).
pub fn table(rpf: &Path, cache: &Path) -> anyhow::Result<Table> {
    let s = crate::tax_native::stamp(rpf).ok_or_else(|| anyhow::anyhow!("{} cannot be read", rpf.display()))?;
    if let Some(t) = std::fs::read_to_string(cache).ok().and_then(|text| parse_cache(&text, Some(s))) {
        return Ok(t);
    }
    let t = crate::tax_native::scan_with(rpf, measure)?;
    if let Some(dir) = cache.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = cache.with_extension(format!("tsv.{}", std::process::id()));
    if std::fs::write(&tmp, render_cache(&t, s)).is_ok() {
        let _ = std::fs::rename(&tmp, cache);
    }
    Ok(t)
}

/// The descriptors a stage of `kind` (`compute`, `pixel`, `mesh`, `vertex`...) of container `hash` names.
pub fn lookup<'a>(t: &'a Table, kind: &str, hash: &str) -> Option<&'a [Used]> {
    let progs = t.get(hash)?;
    let want: &[&str] = match kind {
        "compute" => &["cs"],
        "pixel" => &["ps"],
        "mesh" => &["ms", "gs"],
        _ => &["vs", "es", "ls"],
    };
    want.iter().find_map(|w| progs.iter().find(|p| p.0 == *w)).or(progs.first()).map(|p| p.1.as_slice())
}
