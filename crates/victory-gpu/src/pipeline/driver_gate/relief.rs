//! How much file cache the gate asks the kernel to shed (`memory.reclaim` with
//! `swappiness=0`: no anonymous or shared page can answer it).
//!
//! The write is synchronous on a pipeline thread, and a request larger than
//! the cache there is makes the kernel scan until it gives up: 256 of 465
//! requests failed over `w312`..`w321` (caps of 18 and 20 GiB), whose cache
//! outside shared memory was 19-360 MiB at the end, against the 2 GiB asked.
//!
//! `VICTORY_RECLAIM_FIT=1` (default off = always ask for 2 GiB) asks for no
//! more than `file - shmem` of the limited cgroup, and for nothing below
//! [`WORTH`]. That figure is an upper bound (dirty, mapped and swap-cache pages
//! count in it), so a fitted request can still fail. Counters, one per look
//! and before the 500 ms rate limit in `pagecache::reclaim`:
//! `driver_gate.reclaim_fit.{full,clamped,skipped}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_core::pagecache::{self, Memcg};

/// Bytes asked of `memory.reclaim` when the cgroup is short of room.
const ASK: u64 = 2 << 30;
/// Less cache than this is not worth a synchronous request.
const WORTH: u64 = 64 << 20;

static FULL: AtomicU64 = AtomicU64::new(0);
static CLAMPED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("full", &FULL),
        ("clamped", &CLAMPED),
        ("skipped", &SKIPPED),
    ] {
        out.push((format!("driver_gate.reclaim_fit.{name}"), v.load(Relaxed)));
    }
}

/// `VICTORY_RECLAIM_FIT=1`; the first look that finds it on registers the counters.
fn fit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RECLAIM_FIT").is_some_and(|v| v == "1");
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

/// The part of `ask` file cache can satisfy, `None` when that is not worth a
/// request. A level whose `memory.stat` was not read (all zero) gets the whole `ask`.
fn fit(ask: u64, m: &Memcg) -> Option<u64> {
    if (m.anon, m.file, m.shmem) == (0, 0, 0) {
        return Some(ask);
    }
    let bytes = ask.min(m.file.saturating_sub(m.shmem));
    (bytes >= WORTH).then_some(bytes)
}

/// Asks the kernel to shed file cache. `seen` = the cgroup state the caller
/// already read, if any. Returns whether the kernel met the request.
pub(super) fn shed(seen: Option<Memcg>) -> bool {
    if !fit_on() {
        return pagecache::reclaim(ASK);
    }
    let bytes = match seen.or_else(pagecache::memcg) {
        Some(m) => fit(ASK, &m),
        None => Some(ASK),
    };
    let tally = match bytes {
        None => &SKIPPED,
        Some(ASK) => &FULL,
        Some(_) => &CLAMPED,
    };
    tally.fetch_add(1, Relaxed);
    bytes.is_some_and(pagecache::reclaim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(file: u64, shmem: u64) -> Memcg {
        Memcg {
            anon: 5 << 30,
            file,
            shmem,
            ..Memcg::default()
        }
    }

    #[test]
    fn a_request_is_cut_to_the_cache_outside_shared_memory() {
        // The end of `w316`: 129.8 MiB of cache against 2 GiB asked.
        let w316 = level(10_753_088 << 10, 10_620_160 << 10);
        assert_eq!(fit(ASK, &w316), Some(132_928 << 10));
        assert_eq!(
            fit(ASK, &level(13 << 30, 10 << 30)),
            Some(ASK),
            "never more than asked"
        );
    }

    #[test]
    fn too_little_cache_is_no_request() {
        // The end of `w320`: 21.8 MiB.
        assert_eq!(fit(ASK, &level(10_579_180 << 10, 10_556_960 << 10)), None);
        assert_eq!(fit(ASK, &level(WORTH, 0)), Some(WORTH));
        assert_eq!(fit(ASK, &level(WORTH - 1, 0)), None);
        assert_eq!(
            fit(ASK, &level(1 << 30, 2 << 30)),
            None,
            "shared memory above file"
        );
    }

    #[test]
    fn an_unread_stat_keeps_the_old_request() {
        let unread = Memcg {
            current: 19 << 30,
            max: 20 << 30,
            ..Memcg::default()
        };
        assert_eq!(fit(ASK, &unread), Some(ASK));
    }
}
