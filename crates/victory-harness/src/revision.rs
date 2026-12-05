//! Provenance and fault signatures for a single run.

use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Revision {
    pub commit: Option<String>,
    pub dirty: bool,
}

pub fn current() -> Revision {
    let Some(root) = root() else {
        return Revision::default();
    };
    let commit = git(&root, &["rev-parse", "HEAD"])
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty());
    let dirty = git(&root, &["status", "--porcelain"]).is_some_and(|text| !text.trim().is_empty());
    Revision { commit, dirty }
}

fn root() -> Option<PathBuf> {
    git(Path::new("."), &["rev-parse", "--show-toplevel"]).map(|text| PathBuf::from(text.trim()))
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_repository_is_not_a_revision() {
        let missing = Path::new("/definitely/not/a/repository");
        assert!(git(missing, &["rev-parse", "HEAD"]).is_none());
    }
}
