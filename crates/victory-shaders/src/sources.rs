//! Where a title keeps its shader containers, as the runtime finds them.
//!
//! A container is either stored as is somewhere in a file (a loose `.cso`,
//! or one kept uncompressed inside the executable or an archive) or packed in
//! an SGD5 record (`victory_game::sgd5`, the shape of `shaders.rpf`, where
//! every container is deflated). One function finds both, so `victory
//! precompile` (which warms the Linux runtime's cache) and `cargo xtask
//! shaders` (the gate) cannot disagree about what a title's shaders are: the
//! gate used to accept only files that *begin* with a container, found none in
//! a title that packs all of them, and passed on zero.

use std::borrow::Cow;

use victory_game::sgd5;

/// Files above this size are skipped (they are read whole into memory).
pub const MAX_FILE: u64 = 2 << 30;

/// Skip known texture, media, and metadata packs that cannot contain shader containers.
pub fn may_hold_shaders(path: &std::path::Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => !matches!(
            ext.to_ascii_lowercase().as_str(),
            "ttpf"
                | "png"
                | "jpg"
                | "jpeg"
                | "dds"
                | "bik"
                | "bk2"
                | "wem"
                | "bnk"
                | "xml"
                | "pri"
                | "config"
                | "alignmentchunk"
        ),
    }
}

/// A shader container in a file: as is, or packed in an SGD5 record.
pub enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl<'a> Source<'a> {
    /// The container bytes; `None` if a packed record is corrupt.
    pub fn bytes(&self) -> Option<Cow<'a, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(*data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
pub fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    let raw = memchr::memmem::find_iter(data, b"DXBC").filter_map(|offset| {
        let tail = &data[offset..];
        // DXBC total size, validated below. The container alone, not the
        // rest of its carrier, so offline warming uses the runtime's key.
        let size = u32::from_le_bytes(tail.get(0x18..0x1c)?.try_into().ok()?) as usize;
        let data = tail.get(..size)?;
        victory_shader::Container::parse(data).ok()?;
        Some(Source::Raw { offset, data })
    });
    out.extend(raw);
    out
}

#[cfg(test)]
mod tests {
    use super::sources;

    #[test]
    fn embedded_containers_keep_runtime_hashes() {
        // A 32-byte DXBC with no parts; the scan should not add carrier bytes.
        let shader = b"DXBC\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x01\0\0\0\x20\0\0\0\0\0\0\0";
        let first = [b"MZ".as_slice(), shader, b"first suffix"].concat();
        let second = [b"PE header".as_slice(), shader, b"other suffix", b"DXBC"].concat();
        let runtime_hash = victory_core::hash::hash(shader);
        for (carrier, label) in [(&first, "@0x2"), (&second, "@0x9")] {
            let entries = sources(carrier);
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].label(), label);
            assert_eq!(
                victory_core::hash::hash(&entries[0].bytes().unwrap()),
                runtime_hash
            );
        }
    }
}

use std::collections::HashSet;
use std::path::{Path, PathBuf};
/// The executables and libraries beside the given files and directories (and
/// beside the game directory): the title and its DLLs carry shader containers
/// of their own that `shaders.rpf` does not (the ray-tracing structure
/// builder's compute programs, the upscaler, a few blit/clear pipelines of
/// the title), and a recorded pipeline may name one. Already-listed paths and
/// non-files are left out; the order of `paths` is kept, the additions follow.
pub fn with_binaries(paths: Vec<PathBuf>, game_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = game_dir.map(Path::to_path_buf).into_iter().collect();
    for p in &paths {
        let dir = if p.is_dir() { Some(p.as_path()) } else { p.parent() };
        if let Some(d) = dir.filter(|d| !d.as_os_str().is_empty()) {
            dirs.push(d.to_path_buf());
        }
    }
    let mut out = paths;
    let mut seen = HashSet::new();
    for dir in dirs {
        if !seen.insert(dir.clone()) {
            continue;
        }
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut found: Vec<_> = read
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_binary(p))
            .collect();
        found.sort();
        for f in found {
            if !out.contains(&f) && !out.iter().any(|o| f.starts_with(o) && o.is_dir()) {
                out.push(f);
            }
        }
    }
    out
}

fn is_binary(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "exe" | "dll"))
}

#[cfg(test)]
mod bin_tests {
    use super::*;

    #[test]
    fn binaries_beside_a_file_are_appended_once() {
        let d = std::env::temp_dir().join(format!("warm-bin-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for n in ["shaders.rpf", "game.exe", "Bvh.DLL", "readme.txt"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let rpf = d.join("shaders.rpf");
        let got = with_binaries(vec![rpf.clone()], Some(&d));
        assert_eq!(got, vec![rpf, d.join("Bvh.DLL"), d.join("game.exe")]);
        // a directory already covers its files
        let got = with_binaries(vec![d.clone()], None);
        assert_eq!(got, vec![d.clone()]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
