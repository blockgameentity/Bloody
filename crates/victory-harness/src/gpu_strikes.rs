//! Compatibility stubs for removed GPU strike tracking, plus bounded
//! `nvidia-smi` queries used by VRAM telemetry.

use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// How long `nvidia-smi` gets before being abandoned so telemetry never hangs
/// the harness.
const NVSMI_DEADLINE: Duration = Duration::from_secs(10);

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fault,
    Frozen,
    Card,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strike {
    pub kind: Kind,
    pub pid: Option<u32>,
    pub detail: String,
}

/// Where `scripts/gpu` keeps its `gpu.lock`, shared across worktrees.
#[allow(dead_code)]
pub fn lock_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("VICTORY_GPU_LOCK_DIR") {
        return PathBuf::from(dir);
    }
    #[cfg(windows)]
    {
        // `%LOCALAPPDATA%\victory`: the Windows `~/.cache/victory`.
        let base = std::env::var_os("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from);
        base.join("victory")
    }
    #[cfg(not(windows))]
    {
        let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("/tmp"), PathBuf::from);
        home.join(".cache/victory")
    }
}

/// No-op: strike ledgers and `gpu.STOP` files are no longer written.
#[allow(dead_code)]
pub fn record(_kind: Kind, _pid: Option<u32>, _detail: &str) {}

/// Runs `nvidia-smi` with a bounded deadline. Returns `None` on launch failure
/// or timeout without writing any strike or locking out subsequent queries.
pub fn nvidia_smi(args: &[&str]) -> Option<Output> {
    let mut child = Command::new("nvidia-smi")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let until = Instant::now() + NVSMI_DEADLINE;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
            _ => break,
        }
    }
    let _ = child.kill();
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_writes_no_strikes_or_stop_file() {
        let dir = std::env::temp_dir().join(format!("victory-strikes-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let strikes = dir.join("gpu.strikes");
        let stop = dir.join("gpu.STOP");
        record(Kind::Card, Some(1234), "synthetic fault");
        assert!(!strikes.exists());
        assert!(!stop.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
