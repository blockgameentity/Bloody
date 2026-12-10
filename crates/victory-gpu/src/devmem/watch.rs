//! The CPU-write scan: every tick, the granules the GPU has written are checked for CPU
//! writes through every alias view (`victory_devmem::dirty`), the answer goes to the ledger
//! (`note_cpu`) and to a per-granule count of clean scans. Only granules that were clean
//! for `VICTORY_DEVMEM_WATCH_TICKS` (default 3) scans may be promoted. Without a working
//! scan nothing is ever promoted.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::dirty::{Dirty, Watch};
use victory_devmem::exec::Host;

use super::host::LinuxHost;

struct Scanner {
    dirty: Dirty,
    watch: Watch,
    need: u32,
    failed_views: u64,
    scanned_bytes: u64,
}

static SCANNER: OnceLock<Mutex<Scanner>> = OnceLock::new();

pub(crate) fn start() -> bool {
    match Dirty::new() {
        Ok(dirty) => {
            let need = std::env::var("VICTORY_DEVMEM_WATCH_TICKS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let _ = SCANNER.set(Mutex::new(Scanner { dirty, watch: Watch::default(), need, failed_views: 0, scanned_bytes: 0 }));
            true
        }
        Err(e) => {
            tracing::warn!("VICTORY_DEVMEM_EXEC: no CPU-write scan ({e}); nothing will be promoted");
            false
        }
    }
}

/// Scans `runs` (`(va, len)` of GPU-written granules) and returns the granules the CPU wrote.
pub(crate) fn scan(host: &LinuxHost, runs: &[(u64, u64)]) -> BTreeSet<u64> {
    let Some(s) = SCANNER.get() else { return BTreeSet::new() };
    let mut s = s.lock();
    let mut written = BTreeSet::new();
    for &(va, len) in runs {
        let views = host.views(va, len);
        let (dirty, failed) = s.dirty.written(va, &views);
        let granules = (va / GRANULE)..(va + len).div_ceil(GRANULE);
        s.scanned_bytes += len * views.len() as u64;
        if failed > 0 {
            s.failed_views += failed as u64;
            s.watch.lost(granules);
        } else {
            s.watch.observe(granules, &dirty);
        }
        written.extend(dirty);
    }
    written
}

/// Whether `g` may be promoted: it was watched and stayed clean.
pub(crate) fn ready(g: u64) -> bool {
    SCANNER.get().is_some_and(|s| {
        let s = s.lock();
        s.watch.ready(g, s.need)
    })
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let Some(s) = SCANNER.get() else {
        out.push(("devmem.watch.available".into(), 0));
        return;
    };
    let s = s.lock();
    out.push(("devmem.watch.available".into(), 1));
    out.push(("devmem.watch.granules".into(), s.watch.len() as u64));
    out.push(("devmem.watch.failed_views".into(), s.failed_views));
    out.push(("devmem.watch.scanned_mib".into(), s.scanned_bytes >> 20));
}
