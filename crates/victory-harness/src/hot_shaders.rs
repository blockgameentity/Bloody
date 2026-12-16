//! Extracts hot shader hashes from soak logs and pre-warms the shader cache.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};

use crate::cli::Options;

/// Extracts unique 16-hex-digit shader hashes seen in `log` and writes them,
/// sorted one per line, to `out`.
pub fn extract_from_log(log: &Path, out: &Path) -> Result<usize> {
    let file = std::fs::File::open(log)
        .with_context(|| format!("opening {} for hot-shaders", log.display()))?;
    let hashes = extract_from_reader(BufReader::new(file));
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut body = String::new();
    for hash in &hashes {
        body.push_str(hash);
        body.push('\n');
    }
    std::fs::write(out, body)?;
    Ok(hashes.len())
}

pub fn extract_from_reader(reader: impl BufRead) -> BTreeSet<String> {
    let mut hashes = BTreeSet::new();
    for line in reader.lines().map_while(std::result::Result::ok) {
        collect_line_hashes(&line, &mut hashes);
    }
    hashes
}

fn collect_line_hashes(line: &str, out: &mut BTreeSet<String>) {
    let is_shader_line = line.contains("hash=")
        || line.contains("stages=[")
        || line.contains("compute:")
        || line.contains("graphics:")
        || line.contains("pipeline")
        || line.contains("shader");
    if !is_shader_line {
        return;
    }
    for (idx, token) in split_hex_tokens(line) {
        // Ignore 0x... guest pointers/addresses.
        if idx >= 2 && matches!(&line[idx - 2..idx], "0x" | "0X") {
            continue;
        }
        if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
            out.insert(token.to_ascii_lowercase());
        }
    }
}

fn split_hex_tokens(line: &str) -> impl Iterator<Item = (usize, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    std::iter::from_fn(move || {
        while i < bytes.len() && !bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        Some((start, &line[start..i]))
    })
}

/// Resolves `--warm-from <path>` (a `hot-shaders.txt` file, a `run-*.log`
/// file, or a previous soak output directory with `hot-shaders.txt` or `run-*.log`).
pub fn resolve_warm_file(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        let hot = path.join("hot-shaders.txt");
        if hot.is_file() {
            return Ok(hot);
        }
        let mut merged = BTreeSet::new();
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension().and_then(|e| e.to_str()) == Some("log")
                    && let Ok(file) = std::fs::File::open(&p)
                {
                    merged.extend(extract_from_reader(BufReader::new(file)));
                }
            }
        }
        anyhow::ensure!(
            !merged.is_empty(),
            "--warm-from: neither {} nor any shader hashes in *.log found under {}",
            hot.display(),
            path.display()
        );
        let body: String = merged.iter().map(|h| format!("{h}\n")).collect();
        if std::fs::write(&hot, &body).is_ok() {
            return Ok(hot);
        }
        let tmp = std::env::temp_dir().join(format!("victory-warm-{}.txt", std::process::id()));
        std::fs::write(&tmp, body)?;
        return Ok(tmp);
    }
    if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("log") {
        let tmp = std::env::temp_dir().join(format!("victory-warm-{}.txt", std::process::id()));
        let count = extract_from_log(path, &tmp)?;
        anyhow::ensure!(
            count > 0,
            "--warm-from: no shader hashes found in {}",
            path.display()
        );
        return Ok(tmp);
    }
    anyhow::ensure!(
        path.is_file(),
        "--warm-from: {} does not exist",
        path.display()
    );
    Ok(path.to_path_buf())
}

pub fn resolve_victory_bin(command: &[std::ffi::OsString]) -> PathBuf {
    if let Some(first) = command.first() {
        let p = Path::new(first);
        if p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("victory"))
        {
            return p.to_path_buf();
        }
    }
    for candidate in ["./target/release/victory", "./target/debug/victory"] {
        let p = Path::new(candidate);
        if p.exists() {
            return p.to_path_buf();
        }
    }
    PathBuf::from("victory")
}

pub fn find_shaders_rpf(command: &[std::ffi::OsString]) -> Option<PathBuf> {
    for arg in command.iter().skip(1) {
        let p = Path::new(arg);
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
            && let Some(dir) = p.parent()
        {
            for name in ["shaders.rpf", "shaders.rpf.bin"] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn warm_stamp(dir: &Path) -> Option<std::time::SystemTime> {
    let hot = dir.join("hot-shaders.txt");
    if let Ok(meta) = std::fs::metadata(&hot)
        && meta.is_file()
        && meta.len() > 0
    {
        return meta.modified().ok();
    }
    let mut newest: Option<std::time::SystemTime> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()) == Some("log")
            && let Ok(file) = std::fs::File::open(&p)
            && !extract_from_reader(BufReader::new(file)).is_empty()
            && let Ok(mtime) = entry.metadata().and_then(|m| m.modified())
        {
            newest = Some(newest.map_or(mtime, |cur| cur.max(mtime)));
        }
    }
    newest
}

/// Resolves `--warm-from <path|latest>` for a run writing to `out`.
pub fn resolve_warm_for_run(src: &Path, out: &Path) -> Result<PathBuf> {
    if src == Path::new("latest") {
        let sibling = crate::report_progress::newest_sibling_dir(out, warm_stamp).ok_or_else(
            || {
                let parent = out.parent().unwrap_or_else(|| Path::new("."));
                anyhow::anyhow!(
                    "--warm-from latest: no sibling dir with hot-shaders.txt or *.log hashes under {}",
                    parent.display()
                )
            },
        )?;
        return resolve_warm_file(&sibling);
    }
    resolve_warm_file(src)
}

/// Runs `victory translate --warm <hot-shaders.txt> --jobs <nproc> [<shaders.rpf>]`
/// across all CPU cores before launching the title when `--warm-from` is set.
pub fn warm_from(options: &Options) -> Result<()> {
    let Some(ref src) = options.warm_from else {
        return Ok(());
    };
    let hot_file = resolve_warm_for_run(src, &options.out)?;
    run_translate_warm(options, &hot_file)
}

/// Runs `victory translate --warm <hot_file>` across all CPU cores (also the
/// back end of `--warm-all-used`, which merges the pipeline book into the file).
pub fn run_translate_warm(options: &Options, hot_file: &Path) -> Result<()> {
    run_translate_warm_with(options, hot_file, crate::hot_pipelines::beside(hot_file))
}

/// [`run_translate_warm`] with the pipeline list named: after the shaders it
/// builds those pipelines into the Vulkan cache the run loads.
pub fn run_translate_warm_with(
    options: &Options,
    hot_file: &Path,
    pipelines: Option<PathBuf>,
) -> Result<()> {
    let bin = resolve_victory_bin(&options.command);
    let jobs = std::thread::available_parallelism()
        .map_or(8, |n| n.get())
        .to_string();
    let mut cmd = Command::new(&bin);
    cmd.arg("translate")
        .arg("--warm")
        .arg(&hot_file)
        .arg("--jobs")
        .arg(&jobs);
    if let Some(p) = &pipelines {
        cmd.arg("--warm-pipelines").arg(p);
    }
    if let Some(rpf) = find_shaders_rpf(&options.command) {
        cmd.arg(rpf);
    }
    if std::env::var_os("VICTORY_HOST_MAX_WAVE").is_none() {
        cmd.env("VICTORY_HOST_MAX_WAVE", "32");
    }
    if std::env::var_os("VICTORY_HOST_WAVE").is_none() {
        cmd.env("VICTORY_HOST_WAVE", "32");
    }
    // `translate --warm` must not outlive a soak killed during the warm: it
    // inherits `scripts/gpu`'s flock (fd 9) and would hold every later GPU run.
    // (Linux PDEATHSIG; Windows a kill-on-close Job Object, joined right after the spawn.)
    let timings = crate::shader_times::warm_log(&mut cmd, &options.out);
    crate::run::die_with_soak(&mut cmd, false);
    println!(
        "warm-from     {} ({jobs} threads via {})",
        hot_file.display(),
        bin.display()
    );
    let mut child = cmd
        .spawn()
        .with_context(|| format!("running {} translate --warm", bin.display()))?;
    crate::run::adopt(&child, 0).context("putting translate --warm in its Job Object")?;
    let status = child
        .wait()
        .with_context(|| format!("waiting for {} translate --warm", bin.display()))?;
    #[cfg(windows)]
    crate::winhost::job::release(child.id());
    crate::shader_times::show_warm(timings.as_deref());
    anyhow::ensure!(
        status.success(),
        "--warm-from failed ({status}) running {} translate --warm {}",
        bin.display(),
        hot_file.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_unique_shader_hashes_without_pointer_false_positives() {
        let log = "\
INFO victory_gpu::pipeline::compute: a title compute pipeline is being compiled hash=40e9956a6e4ab26a spirv_bytes=301912
INFO victory_gpu::pipeline::vulkan::made: stages=[vertex 5FDFC8D9993A7B3B, pixel a65d3d1c7388e353]
INFO victory_gpu::gpu_time: GPU time by pipeline:
        239.0 ms   9.4% x5      compute:da346d083bdf49a1
INFO victory_gpu::memory: mapped at 0x0000018137800000 hash=40e9956a6e4ab26a
";
        let got = extract_from_reader(std::io::Cursor::new(log));
        assert_eq!(
            got.into_iter().collect::<Vec<_>>(),
            vec![
                "40e9956a6e4ab26a",
                "5fdfc8d9993a7b3b",
                "a65d3d1c7388e353",
                "da346d083bdf49a1",
            ]
        );
    }

    #[test]
    fn resolves_dir_or_file_for_warm_from() {
        let dir = std::env::temp_dir().join(format!("victory-warm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("run-1-1.log");
        std::fs::write(
            &log,
            "INFO victory_gpu::pipeline::compute: hash=40e9956a6e4ab26a\n",
        )
        .unwrap();
        // Directory without hot-shaders.txt extracts from run-*.log automatically.
        let extracted = resolve_warm_file(&dir).unwrap();
        assert_eq!(extracted, dir.join("hot-shaders.txt"));
        assert_eq!(std::fs::read_to_string(&extracted).unwrap(), "40e9956a6e4ab26a\n");
        // Passing a .log file directly also works.
        assert!(resolve_warm_file(&log).is_ok());
        assert!(resolve_warm_file(&dir.join("missing.txt")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warm_from_latest_picks_newest_sibling_excluding_out() {
        let base = std::env::temp_dir().join(format!("victory-warm-latest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let older = base.join("world-rel-97");
        let newer = base.join("world-rel-98");
        let current = base.join("world-rel-99");
        std::fs::create_dir_all(&older).unwrap();
        std::fs::create_dir_all(&newer).unwrap();
        std::fs::create_dir_all(&current).unwrap();
        std::fs::write(older.join("hot-shaders.txt"), "1111222233334444\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(newer.join("hot-shaders.txt"), "aaaabbbbccccdddd\n").unwrap();
        // Even if current out dir already has a newer file, it must be skipped.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(current.join("hot-shaders.txt"), "deadbeefdeadbeef\n").unwrap();

        let got = resolve_warm_for_run(Path::new("latest"), &current).unwrap();
        assert_eq!(got, newer.join("hot-shaders.txt"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
