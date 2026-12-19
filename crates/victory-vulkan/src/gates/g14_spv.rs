//! G14, the CPU half of the real-module mode: reading a translated module out of the SPIR-V cache and the
//! per-view description of a dispatch out of a frame dump. Nothing here needs a device.
//!
//! The cache entry (`<cache>/spirv-<translator>-w32-.../<xx>/<hash>.zst`) is `zstd(rkyv(CachedSpirv))`
//! (`victory-shaders::fast_cache`). `victory-shaders` depends on this crate, so the gate cannot decode it with
//! rkyv; it reads the one field it needs, `spirv: Vec<u8>`, by hand. rkyv 0.8 writes the fields' payloads first
//! and the root last; the root is six `ArchivedVec`s (`spirv`, `vertex_inputs`, `vertex_outputs`, `mesh_pull`,
//! `root_cbvs`, `root_srvs`), each a little-endian `i32` offset *relative to the vec's own position* and a `u32`
//! length. The first vec is the module (a test checks it against the real cache when it is there).

use std::path::{Path, PathBuf};

/// The cache folder of the translator build the gate was written against (`VICTORY_G14_SPV_CACHE` overrides).
pub(super) const DEFAULT_CACHE: &str = "/home/desu/.cache/victory/cache/spirv-6e16c59cb15f0c2d-w32-fc788-sf3f-il";

const ARCHIVED_VEC_BYTES: usize = 8;
const ARCHIVED_FIELDS: usize = 6;
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// The `spirv` bytes inside a decompressed `CachedSpirv` archive.
pub(super) fn archived_spirv(raw: &[u8]) -> Result<&[u8], String> {
    let root = raw
        .len()
        .checked_sub(ARCHIVED_VEC_BYTES * ARCHIVED_FIELDS)
        .ok_or_else(|| format!("{} bytes cannot hold an archive root", raw.len()))?;
    let off = i32::from_le_bytes(raw[root..root + 4].try_into().unwrap());
    let len = u32::from_le_bytes(raw[root + 4..root + 8].try_into().unwrap()) as usize;
    let start = usize::try_from(root as i64 + i64::from(off)).map_err(|_| format!("spirv offset {off} leaves the archive"))?;
    let bytes = raw.get(start..start + len).ok_or_else(|| format!("spirv {start}+{len} past the archive ({} bytes)", raw.len()))?;
    check_module(bytes)?;
    Ok(bytes)
}

/// Magic number, whole words, and an instruction walk that lands exactly on the end.
pub(super) fn check_module(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() % 4 != 0 || bytes.len() < 20 { return Err(format!("{} bytes is not a SPIR-V module", bytes.len())); }
    let w = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    if w(0) != SPIRV_MAGIC { return Err(format!("magic {:#x}, not SPIR-V", w(0))); }
    let (words, mut at) = (bytes.len() / 4, 5);
    while at < words {
        let count = (w(at) >> 16) as usize;
        if count == 0 || at + count > words { return Err(format!("instruction at word {at} has length {count}: not the module's end")); }
        at += count;
    }
    Ok(())
}

pub(super) fn cache_dir() -> PathBuf {
    std::env::var_os("VICTORY_G14_SPV_CACHE").map_or_else(|| PathBuf::from(DEFAULT_CACHE), PathBuf::from)
}

/// `<dir>/<hash[..2]>/<hash>.zst`
pub(super) fn entry_path(dir: &Path, hash: &str) -> PathBuf {
    dir.join(&hash[..2]).join(format!("{hash}.zst"))
}

/// A translated module: `VICTORY_G14_REAL_SPV_<hash>` (a `.spv` or a cache `.zst`) if set, else the cache
/// entry of `hash`. Returns the module and where it came from.
pub(super) fn load_real(hash: &str) -> Result<(Vec<u8>, String), String> {
    let path = std::env::var_os(format!("VICTORY_G14_REAL_SPV_{hash}")).map_or_else(|| entry_path(&cache_dir(), hash), PathBuf::from);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let module = if bytes.starts_with(&SPIRV_MAGIC.to_le_bytes()) { check_module(&bytes).map(|()| bytes) } else {
        let raw = zstd::decode_all(bytes.as_slice()).map_err(|e| format!("{}: zstd: {e}", path.display()))?;
        archived_spirv(&raw).map(<[u8]>::to_vec)
    }.map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((module, format!("file:{}", path.display())))
}

/// Every `OpConstant` of a 32-bit integer type (any `OpTypeInt`): the module's literals, for checking what
/// table layout the translation was made against.
pub(super) fn int_constants(bytes: &[u8]) -> std::collections::BTreeSet<u32> {
    let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut out, mut at) = (std::collections::BTreeSet::new(), 5);
    while at < w.len() {
        let (op, count) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        if count == 0 { break; }
        if op == 43 && count == 4 { out.insert(w[at + 3]); } // OpConstant, one-word literal
        at += count;
    }
    out
}

/// One row of a frame dump's `[VIEWS]` block: `table0+0xe0 slot 7: len=5990400 stride=4 dev=0x.. host=0x734dab6a10
/// pool=false tiled=false`. `stride` is the view record's word `+24` (stride in bits 0..24, the typed-format code
/// split around bit 27); `tiled` or `pool` = the run had it in VRAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DumpView { pub table: usize, pub slot: u32, pub len: u32, pub word24: u32, pub host_low12: u32, pub vram: bool }

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let at = line.find(&format!(" {key}="))? + key.len() + 2;
    line[at..].split_whitespace().next()
}

pub(super) fn parse_view_line(line: &str) -> Option<DumpView> {
    let rest = line.trim_start().strip_prefix("table")?;
    let (table, rest) = rest.split_once('+')?;
    let slot = rest.split_once(" slot ")?.1.split(':').next()?.trim().parse().ok()?;
    let hex = |k: &str| field(line, k).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    Some(DumpView {
        table: table.parse().ok()?,
        slot,
        len: field(line, "len")?.parse().ok()?,
        word24: field(line, "stride")?.parse().ok()?,
        host_low12: (hex("host").unwrap_or(0) & 0xfff) as u32,
        vram: field(line, "tiled") == Some("true") || field(line, "pool") == Some("true"),
    })
}

/// The first `[VIEWS]` block of program `hash` in a frame dump.
pub(super) fn dump_views(text: &str, hash: &str) -> Vec<DumpView> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        if line.contains("[VIEWS]") {
            if inside { break; }
            inside = line.contains(hash);
        } else if inside {
            if let Some(v) = parse_view_line(line) { out.push(v); } else if !line.trim_start().starts_with("table") { break; }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sanitize::{COUNT_AT, HOT_AT, MAX_ENTRIES};

    fn archive(spirv: &[u8]) -> Vec<u8> {
        let mut raw = spirv.to_vec();
        let root = raw.len();
        for i in 0..ARCHIVED_FIELDS {
            let at = root + i * ARCHIVED_VEC_BYTES;
            let (off, len) = if i == 0 { (-(root as i32), spirv.len() as u32) } else { (-(at as i32), 0) };
            raw.extend_from_slice(&off.to_le_bytes());
            raw.extend_from_slice(&len.to_le_bytes());
        }
        raw
    }

    fn tiny_module() -> Vec<u8> {
        // header + OpCapability Shader + OpMemoryModel Logical GLSL450
        [0x0723_0203u32, 0x0001_0500, 0, 1, 0, 0x0002_0011, 1, 0x0003_000e, 0, 1].iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn the_module_comes_out_of_an_archive_and_a_cut_one_is_refused() {
        let m = tiny_module();
        assert_eq!(archived_spirv(&archive(&m)).unwrap(), m.as_slice());
        assert!(archived_spirv(&archive(&m)[..m.len() + 20]).is_err());
        assert!(check_module(&m[..m.len() - 4]).is_err(), "a truncated instruction is not a module");
        let mut cut = m.clone();
        cut.extend_from_slice(&[0xdc, 0x9c, 0, 0]);
        assert!(check_module(&cut).is_err(), "trailing archive bytes are not a module");
    }

    #[test]
    fn a_dump_row_parses_and_the_block_is_the_programs_own() {
        let l = "      table0+0xe0 slot 7: len=5990400 stride=4 dev=0xda5b6a10 full=5990400 room=13735408 host=0x734dab6a10 pool=false tiled=false";
        assert_eq!(parse_view_line(l), Some(DumpView { table: 0, slot: 7, len: 5_990_400, word24: 4, host_low12: 0xa10, vram: false }));
        let t = "      table1+0x60 slot 3: len=6291456 stride=50331649 dev=0xd277920000 element_bytes=1 code=48 full=6291456 room=6291456 host=0x7379940000 pool=false tiled=true";
        assert_eq!((parse_view_line(t).unwrap().word24, parse_view_line(t).unwrap().vram), (0x0300_0001, true));
        assert_eq!(parse_view_line("      table0+0x100 slot 8: IMAGE srv dim=3"), None, "an image row has no len");
        let dump = format!("  #1 compute:aaaa\n    [VIEWS] compute:aaaa (block #1)\n{l}\n    [VIEWS] compute:bbbb (block #2)\n{t}\n");
        assert_eq!(dump_views(&dump, "aaaa").len(), 1);
        assert_eq!(dump_views(&dump, "bbbb")[0].table, 1);
        assert!(dump_views(&dump, "cccc").is_empty());
    }

    /// Needs the translator's cache on this machine; skips otherwise. The real modules must load, walk to the
    /// end exactly, and carry the table layout the host publishes (`sanitize`): a stale layout once made the
    /// GLSL guard refuse everything, and the real shaders read the same offsets.
    #[test]
    fn the_real_modules_load_and_read_the_hosts_table_layout() {
        for hash in ["fa264909039d99a6", "eed314cee7b7ecba"] {
            let Ok((m, from)) = load_real(hash) else { eprintln!("g14_spv: {hash} not in the cache, skipped"); continue; };
            let k = int_constants(&m);
            for want in [COUNT_AT as u32, (HOT_AT) as u32, (HOT_AT + 8) as u32, (HOT_AT + 16) as u32, (HOT_AT + 24) as u32, MAX_ENTRIES as u32, super::super::g14_host_vram::VIEW_TAG] {
                assert!(k.contains(&want), "{hash} ({from}) has no constant {want}: translated against another table layout");
            }
        }
    }
}
