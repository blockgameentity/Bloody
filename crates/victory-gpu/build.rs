//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Files and directories of modules declared `#[cfg(test)]` (with an optional `#[path]`): they
/// never reach a shipped translator, so editing a test or an `archdiff` tool must not change the
/// fingerprint and force a re-warm of every cached translation.
fn test_only(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    let dir = path.parent().unwrap_or(Path::new("."));
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let child = if matches!(&*stem, "mod" | "lib" | "main") {
        dir.to_path_buf()
    } else {
        dir.join(&*stem)
    };
    let mut gated = false;
    let mut at = None::<String>;
    for line in text.lines().map(str::trim) {
        if line == "#[cfg(test)]" {
            gated = true;
            at = None;
            continue;
        }
        if !gated {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#[path = \"") {
            at = rest.strip_suffix("\"]").map(str::to_owned);
            continue;
        }
        if line.starts_with("#[") || line.starts_with("//") {
            continue;
        }
        let decl = line.trim_start_matches("pub(crate) ").trim_start_matches("pub ");
        if let Some(name) = decl.strip_prefix("mod ").and_then(|n| n.strip_suffix(';')) {
            match &at {
                Some(p) => out.push(dir.join(p)),
                None => {
                    out.push(child.join(format!("{name}.rs")));
                    out.push(child.join(name));
                }
            }
        }
        gated = false;
        at = None;
    }
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        crates.join("victory-spirv/Cargo.toml"),
        crates.join("victory-spirv-emit/Cargo.toml"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    for name in ["victory-shader", "victory-spirv", "victory-spirv-emit"] {
        let source = crates.join(name).join("src");
        println!("cargo:rerun-if-changed={}", source.display());
        files(&source, &mut all);
    }
    let mut skip = Vec::new();
    for path in &all {
        if path.extension().is_some_and(|e| e == "rs") {
            test_only(path, &mut skip);
        }
    }
    all.retain(|p| !skip.iter().any(|s| p.starts_with(s)));
    if std::env::var_os("VICTORY_TRANSLATOR_LIST").is_some() {
        for p in &all {
            println!("cargo:warning=translator file {}", p.display());
        }
    }
    all.sort();
    let mut hash = xxhash_rust::xxh3::Xxh3::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let bytes: Vec<u8> = std::fs::read(path)
            .unwrap_or_default()
            .into_iter()
            .filter(|&b| b != 13)
            .collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    // The build the F3 panel names: `VICTORY_BUILD_NAME` when set, else the
    // release tag it was built at (v2026.11.28.03), with the commits since
    // when it was built later (v2026.11.28.03-290), else the commit.
    println!("cargo:rerun-if-env-changed=VICTORY_BUILD_NAME");
    println!("cargo:rerun-if-env-changed=VICTORY_TRANSLATOR_LIST");
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(&here)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    for path in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"] {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let build = std::env::var("VICTORY_BUILD_NAME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| {
            match git(&["describe", "--tags", "--match", "v20*", "--long", "HEAD"]) {
                // tag-commits-gHASH
                Some(d) => {
                    let mut parts = d.rsplitn(3, '-');
                    let (_, since, tag) = (
                        parts.next(),
                        parts.next().unwrap_or("0"),
                        parts.next().unwrap_or(&d),
                    );
                    if since == "0" {
                        tag.to_owned()
                    } else {
                        format!("{tag}-{since}")
                    }
                }
                None => {
                    git(&["rev-parse", "--short=8", "HEAD"]).unwrap_or_else(|| "unknown".to_owned())
                }
            }
        });
    println!("cargo:rustc-env=VICTORY_BUILD={build}");
    println!(
        "cargo:rustc-env=VICTORY_TRANSLATOR={}",
        format_args!("{:032x}", hash.digest128())
    );
}
