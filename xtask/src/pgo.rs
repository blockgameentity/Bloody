//! `cargo xtask build-pgo`: the profile-guided build.
//!
//! The job threads' profile is flat (w279: no function above 1.3 %), which is what a compiler with a profile and the
//! whole program in sight is for; the plain release build is incremental, without LTO. Each stage has its own target
//! folder, so the plain build keeps its cache:
//!
//! 1. `--stage generate` -> `target/pgo-gen/release`; then one load:
//!    `LLVM_PROFILE_FILE=<dir>/%p.profraw LOAD_BIN=target/pgo-gen/release scripts/load <name> VICTORY_CRIT_PATH=0`
//! 2. `--stage merge` (`LLVM_PROFDATA` = an `llvm-profdata` of rustc's own LLVM major)
//! 3. `--stage use` -> `target/pgo/release` (thin LTO, one codegen unit a crate); `LOAD_BIN=target/pgo/release`.
//!
//! **Verdict (w281 against w282, 2026-12-25): no gain** (+8.9 % ms/frame at the same scene, one load a side; us per hook call
//! the same: `execute_indirect` 3.19 / 2.99, `dispatch` 5.81 / 5.81). The hooks wait for memory, not for instructions. The plain
//! build stays the one that loads use; the exact execution counts (`llvm-profdata show --counts --all-functions`) are the useful part.
//!
//! A profile outlives source edits: a function whose control flow changed is compiled without one.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};

/// The files a load wrote (`%p.profraw`); the `default_*` ones are build scripts and macros of the instrumented build.
fn raws(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|x| x == "profraw") && p.file_stem().is_some_and(|s| s.as_encoded_bytes().iter().all(u8::is_ascii_digit))).collect();
    v.sort();
    Ok(v)
}

pub fn run(root: &Path, stage: &str, dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let dir = dir.canonicalize()?;
    let merged = dir.join("merged.profdata");
    // The shell's own flags (the linker) stay: `RUSTFLAGS` replaces the ones of cargo's configuration files.
    let base = std::env::var("RUSTFLAGS").unwrap_or_default();
    let mut cargo = Command::new("cargo");
    cargo.args(["build", "--release", "-p", "victory", "-p", "victory-harness"]).current_dir(root).env("CARGO_PROFILE_RELEASE_INCREMENTAL", "false");
    match stage {
        "generate" => {
            cargo.env("CARGO_TARGET_DIR", root.join("target/pgo-gen"));
            cargo.env("RUSTFLAGS", format!("{base} -Cprofile-generate={} --cfg victory_pgo", dir.display()));
        }
        "merge" => {
            let raw = raws(&dir)?;
            ensure!(!raw.is_empty(), "no .profraw under {}", dir.display());
            let tool = std::env::var("LLVM_PROFDATA").unwrap_or_else(|_| "llvm-profdata".into());
            let ok = Command::new(&tool).args(["merge", "-o"]).arg(&merged).args(&raw).status().with_context(|| format!("running {tool}"))?;
            ensure!(ok.success(), "{tool} failed");
            println!("build-pgo: {} files -> {}", raw.len(), merged.display());
            return Ok(());
        }
        "use" => {
            ensure!(merged.exists(), "no {}; run `--stage merge` first", merged.display());
            cargo.env("CARGO_TARGET_DIR", root.join("target/pgo"));
            cargo.env("RUSTFLAGS", format!("{base} -Cprofile-use={}", merged.display()));
            // By profile settings, not by flags: cargo passes `embed-bitcode=no` otherwise, which rustc refuses beside LTO.
            cargo.env("CARGO_PROFILE_RELEASE_LTO", "thin").env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1");
        }
        other => anyhow::bail!("--stage is `generate`, `merge` or `use`, not `{other}`"),
    }
    let ok = cargo.status().context("running cargo")?;
    ensure!(ok.success(), "the {stage} build failed");
    Ok(())
}
