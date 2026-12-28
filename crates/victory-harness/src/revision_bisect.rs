//! First-bad-commit search in disposable worktrees (`--bisect <good-rev>`).
//!
//! The caller's checkout and binary are never changed. Every revision gets
//! its own target directory, command-line paths and report directory, so a
//! measured result cannot accidentally belong to a different revision.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use anyhow::{Context, Result, bail};

use crate::budget::Budget;
use crate::cli::Options;
use crate::gpu_bisect::failed;
use crate::report::{json_list, json_quoted};

pub fn run(options: &Options, budget: &Budget, good: &str, bad: &str) -> Result<()> {
    let root = workspace_root()?;
    ensure_clean(&root)?;
    let mut options = options.clone();
    if !options.out.is_absolute() {
        options.out = root.join(&options.out);
    }
    std::fs::create_dir_all(&options.out)?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let mut log = Vec::new();
    check_revision(
        &options,
        budget,
        &root,
        good,
        "known-good",
        true,
        now,
        &mut log,
    )?;
    let revisions = revisions(&root, good, bad)?;
    if revisions.is_empty() {
        bail!("--bisect {good}: there are no commits between it and HEAD");
    }
    let Some((last, rest)) = revisions.split_last() else {
        unreachable!()
    };
    if !check_revision(
        &options, budget, &root, last, "current", false, now, &mut log,
    )? {
        bail!("--bisect current HEAD {last} is not bad: there is no regression to find");
    }
    if rest.is_empty() {
        return finish(&options, &mut log, good, last);
    }
    let mut lower = 0usize;
    let mut upper = rest.len() - 1;
    while lower < upper {
        let middle = lower + (upper - lower) / 2;
        if check_revision(
            &options,
            budget,
            &root,
            &rest[middle],
            "candidate",
            false,
            now,
            &mut log,
        )? {
            upper = middle;
        } else {
            lower = middle + 1;
        }
    }
    let previous = if lower == 0 { good } else { &rest[lower - 1] };
    finish(&options, &mut log, previous, &rest[lower])
}

fn finish(options: &Options, log: &mut Vec<String>, good: &str, bad: &str) -> Result<()> {
    log.push(format!("first_bad     {bad}"));
    log.push(format!("verified_good {good}"));
    let text = log.join("\n") + "\n";
    print!("{text}");
    std::fs::write(options.out.join("revision-bisect.txt"), &text)?;
    std::fs::write(
        options.out.join("revision-bisect.json"),
        format!(
            "{{\"good\":{},\"first_bad\":{},\"steps\":{}}}",
            json_quoted(good),
            json_quoted(bad),
            json_list(log),
        ),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_revision(
    base: &Options,
    budget: &Budget,
    root: &Path,
    revision: &str,
    role: &str,
    expect_good: bool,
    now: u128,
    log: &mut Vec<String>,
) -> Result<bool> {
    let safe: String = revision
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let out = base.out.join(format!("{role}-{safe}-{now}"));
    let worktree = out.join("checkout");
    remove_worktree(root, &worktree)?;
    std::fs::create_dir_all(&out)?;
    git(root, &["worktree", "add", "--detach"])
        .arg(&worktree)
        .arg(revision)
        .output()
        .with_context(|| format!("adding worktree for {revision}"))
        .and_then(success)?;
    let mut options = base.clone();
    options.out = out.join("report");
    options.build = false;
    options.command = map_command(&base.command, root, &worktree);
    std::fs::create_dir_all(&options.out)?;
    options.cwd = Some(worktree.clone());
    let built = Command::new(worktree.join("scripts/shell"))
        .args(["cargo", "build", "-p", "victory", "-p", "victory-harness"])
        .current_dir(&worktree)
        .env("CARGO_TARGET_DIR", worktree.join("target"))
        .output()
        .context("building revision")?;
    std::fs::write(out.join("build.stdout"), &built.stdout)?;
    std::fs::write(out.join("build.stderr"), &built.stderr)?;
    let mut bad = !built.status.success();
    let mut verdict = if bad {
        "BUILD FAILED".to_owned()
    } else {
        String::new()
    };
    if !bad {
        match crate::soak_run::soak(&options, budget.max_rss << 20, 1) {
            Ok(report) => {
                bad = failed(&report, &options);
                verdict = report.stop_reason().to_owned();
                crate::report::write_report(&options.out, &report, &[], &[])?;
            }
            Err(why) => {
                bad = true;
                verdict = format!("RUN ERROR: {why:#}");
            }
        }
    }
    log.push(format!(
        "step          {revision} {verdict} ({})",
        if bad { "bad" } else { "good" }
    ));
    if worktree.join(".git").exists() {
        std::fs::remove_dir_all(worktree.join("target"))?;
    }
    remove_worktree(root, &worktree)?;
    if expect_good && bad {
        bail!(
            "--bisect good revision {revision} is not good: {verdict}; see {}",
            out.display()
        );
    }
    Ok(bad)
}

fn workspace_root() -> Result<PathBuf> {
    let output = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    success(output).map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim().to_owned()))
}

fn ensure_clean(root: &Path) -> Result<()> {
    let status = git(root, &["status", "--porcelain"]).output()?;
    if !status.stdout.is_empty() {
        bail!("--bisect needs a committed tree: commit or stash the current changes first");
    }
    Ok(())
}

fn revisions(root: &Path, good: &str, bad: &str) -> Result<Vec<String>> {
    let output = git(root, &["rev-list", "--reverse", &format!("{good}..{bad}")]).output()?;
    let output = success(output)?;
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect())
}

fn remove_worktree(root: &Path, path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    git(root, &["worktree", "remove", "--force"])
        .arg(path)
        .output()
        .map_err(anyhow::Error::from)
        .and_then(success)?;
    Ok(())
}

fn map_command(command: &[OsString], root: &Path, worktree: &Path) -> Vec<OsString> {
    command
        .iter()
        .map(|arg| map_arg(arg, root, worktree))
        .collect()
}

fn map_arg(arg: &OsStr, root: &Path, worktree: &Path) -> OsString {
    let path = Path::new(arg);
    if path.is_absolute() {
        if let Ok(relative) = path.strip_prefix(root) {
            return worktree.join(relative).into_os_string();
        }
    } else if path.components().count() > 1 {
        return worktree.join(path).into_os_string();
    }
    arg.to_os_string()
}

fn git(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new("git");
    command.args(args).current_dir(root);
    command
}

fn success(output: Output) -> Result<Output> {
    if output.status.success() {
        return Ok(output);
    }
    bail!("{}", String::from_utf8_lossy(&output.stderr).trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Unix path spelling (`/tmp/checkout` joined with `target/..`): the mapping itself is portable,
    // the literals are not.
    #[cfg(unix)]
    #[test]
    fn maps_workspace_binaries_and_leaves_title_data_alone() {
        let root = Path::new("/work/repo");
        let checkout = Path::new("/tmp/checkout");
        assert_eq!(
            map_arg(OsStr::new("target/debug/victory"), root, checkout),
            OsString::from("/tmp/checkout/target/debug/victory")
        );
        assert_eq!(
            map_arg(OsStr::new("victory"), root, checkout),
            OsString::from("victory")
        );
        assert_eq!(
            map_arg(OsStr::new("/data/game.exe"), root, checkout),
            OsString::from("/data/game.exe")
        );
        assert_eq!(
            map_arg(
                OsStr::new("/work/repo/target/debug/victory"),
                root,
                checkout
            ),
            OsString::from("/tmp/checkout/target/debug/victory")
        );
    }
}
