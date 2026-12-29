//! The replay's host-memory guard: the GPU and the machine are shared with the
//! user's desktop, and a replay of a world frame holds ~10 GB. A replay does not
//! start while `MemAvailable` is under the floor, and one that is running ends
//! through its own SIGTERM path (pipeline caches written, a hung stream left with
//! `_exit`) when it falls under it, checked once a second.
//! `VICTORY_REPLAY_MIN_AVAIL_MIB` (default 6144; 0 = off) is the floor.

use std::time::Duration;

/// The floor in MiB, `None` when the guard is off.
fn floor_mib() -> Option<u64> {
    let mib = std::env::var("VICTORY_REPLAY_MIN_AVAIL_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6144);
    (mib > 0).then_some(mib)
}

/// `MemAvailable` of `/proc/meminfo` text, in MiB.
pub(crate) fn parse_available_mib(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024)
}

/// What the machine has available now, in MiB (`None` off Linux or unreadable).
fn available_mib() -> Option<u64> {
    crate::host_os::memory_mib().map(|(available, _)| available)
}

/// Refuses a start under the floor.
pub(crate) fn check_start() -> Result<(), String> {
    let (Some(floor), Some(now)) = (floor_mib(), available_mib()) else { return Ok(()) };
    if now < floor {
        return Err(format!(
            "refusing to replay: {now} MiB of host memory available, under the {floor} MiB floor (VICTORY_REPLAY_MIN_AVAIL_MIB; the desktop shares this machine)"
        ));
    }
    Ok(())
}

/// Watches the floor for the rest of the process; under it, the replay ends
/// through SIGTERM (its handler writes the caches, or leaves at once past a hung stream).
pub(crate) fn watch() {
    let Some(floor) = floor_mib() else { return };
    if available_mib().is_none() {
        return;
    }
    let _ = std::thread::Builder::new().name("replay-memguard".into()).spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(now) = available_mib() else { continue };
            if now < floor {
                tracing::error!(available_mib = now, floor_mib = floor, "host memory under the replay's floor: stopping the replay");
                eprintln!("STOPPED: host memory available {now} MiB, under the {floor} MiB floor (VICTORY_REPLAY_MIN_AVAIL_MIB)");
                #[cfg(unix)]
                {
                    // SAFETY: signalling our own process; the installed handler is async-signal-safe.
                    unsafe {
                        libc::kill(libc::getpid(), libc::SIGTERM);
                    }
                    return;
                }
                #[cfg(not(unix))]
                crate::pipeline::vk_cache_term::exit_now(4);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_mem_available() {
        let _serial = crate::test_serial::lock();
        let text = "MemTotal:       32768000 kB\nMemFree:  100 kB\nMemAvailable:   14680064 kB\n";
        assert_eq!(super::parse_available_mib(text), Some(14336));
        assert_eq!(super::parse_available_mib("MemTotal: 1 kB\n"), None);
    }
}
