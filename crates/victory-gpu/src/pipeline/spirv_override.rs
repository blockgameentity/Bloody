//! `VICTORY_SPIRV_OVERRIDE=<dir>`: a hand-edited `<stage>-<hash>.spv` in that
//! folder replaces the module of that shader (dump with `VICTORY_SPIRV_DUMP`,
//! edit the `.spvasm`, `spirv-as` it, see what the picture does). Every path
//! that makes a module honours it: whole pipelines, GPL parts and compute.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The folder, read once; `None` when unset or empty.
fn dir() -> Option<&'static Path> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("VICTORY_SPIRV_OVERRIDE").filter(|v| !v.is_empty()).map(PathBuf::from))
        .as_deref()
}

/// The file an override of `stage`/`hash` would be read from.
pub(crate) fn path_in(dir: &Path, stage: &str, hash: &str) -> PathBuf {
    dir.join(format!("{stage}-{hash}.spv"))
}

/// `spirv`, or the override's bytes when `<stage>-<hash>.spv` exists in the
/// folder. A file that exists but is not a whole number of words is refused
/// loudly (and the original kept), not fed to the driver.
pub(crate) fn apply<'a>(stage: &str, hash: &str, spirv: &'a [u8]) -> Cow<'a, [u8]> {
    match dir() {
        Some(dir) => apply_in(dir, stage, hash, spirv),
        None => Cow::Borrowed(spirv),
    }
}

pub(crate) fn apply_in<'a>(dir: &Path, stage: &str, hash: &str, spirv: &'a [u8]) -> Cow<'a, [u8]> {
    let path = path_in(dir, stage, hash);
    let Ok(bytes) = std::fs::read(&path) else { return Cow::Borrowed(spirv) };
    if bytes.len() % 4 != 0 || bytes.len() < 20 {
        tracing::error!(path = %path.display(), len = bytes.len(), "VICTORY_SPIRV_OVERRIDE: not a SPIR-V module; the original is used");
        return Cow::Borrowed(spirv);
    }
    tracing::warn!(path = %path.display(), from = spirv.len(), to = bytes.len(), "VICTORY_SPIRV_OVERRIDE: module replaced");
    Cow::Owned(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_named_by_stage_and_hash_replaces_the_module() {
        let _serial = crate::test_serial::lock();
        let d = std::env::temp_dir().join(format!("spirv-ovr-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let new = [3u8; 32];
        std::fs::write(path_in(&d, "pixel", "ab12"), new).unwrap();
        let old = [1u8; 24];
        assert_eq!(apply_in(&d, "pixel", "ab12", &old).as_ref(), &new);
        assert_eq!(apply_in(&d, "vertex", "ab12", &old).as_ref(), &old, "other stage: untouched");
        std::fs::write(path_in(&d, "pixel", "cd"), [1u8; 7]).unwrap();
        assert_eq!(apply_in(&d, "pixel", "cd", &old).as_ref(), &old, "ragged file refused");
        let _ = std::fs::remove_dir_all(&d);
    }
}
