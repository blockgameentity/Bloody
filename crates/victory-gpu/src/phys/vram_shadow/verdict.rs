//! What became of each shadow candidate: one line per distinct range and outcome, and the reason counters.
//!
//! w134 side 1 refused 127 candidates and logged 24 (`SAID` was one global cap, spent in the first seconds), so
//! `CS_Primary_GatherCopy`'s 6 MiB UAV at `0x73760bdf00` (page offset `0xdf00`, 97 granules) left no trace: not
//! a "served from VRAM", not a "no shadow for this range". Now every range of `VERDICT_MIN` bytes or more says
//! its outcome once per distinct outcome (up to [`MAX_LINES`] lines), a candidate that waited
//! [`unripe_after`] without reaching `_MIN_HITS` says that (hits, age), and `vram_shadow.refused.<why>` counts
//! every refusal. Grep `shadow-verdict|` in the run log; with `VICTORY_PLACEMENT_KERNELS` set, the
//! `placement-kernel|` line of the same address shows the class the census saw.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, OnceLock};
use std::time::Duration;

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use super::life::Why;

/// Ranges at least this large are said (a 6 MiB UAV, not a 3 KiB one).
const VERDICT_MIN: u64 = 256 << 10;
const MAX_LINES: usize = 512;

const KINDS: [&str; 14] = [
    "plan", "banned", "overlap", "budget", "excluded", "not_physical", "cpu_written", "aborted", "slow", "device", "standing", "created", "tiled", "unwatched",
];
static COUNTS: [AtomicU64; KINDS.len()] = [const { AtomicU64::new(0) }; KINDS.len()];
static UNRIPE: AtomicU64 = AtomicU64::new(0);
static SAID: LazyLock<Mutex<HashSet<(u64, u64, usize)>>> = LazyLock::new(Default::default);

fn kind(why: &Result<(), Why>) -> usize {
    match why {
        Err(Why::Plan(_)) => 0,
        Err(Why::Banned) => 1,
        Err(Why::Overlap) => 2,
        Err(Why::Budget) => 3,
        Err(Why::Excluded) => 4,
        Err(Why::NotPhysical) => 5,
        Err(Why::CpuWritten { .. }) => 6,
        Err(Why::Aborted | Why::Later) => 7,
        Err(Why::Slow) => 8,
        Err(Why::Device(_)) => 9,
        Err(Why::Standing) => 10,
        Ok(()) => 11,
        Err(Why::Tiled) => 12,
        Err(Why::Unwatched) => 13,
    }
}

/// How long a candidate may wait for its hits before it is said (`VICTORY_VRAM_SHADOW_UNRIPE_MS`, 8000).
pub(super) fn unripe_after() -> Duration {
    static V: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_UNRIPE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8000)))
}

/// Whether a range below [`VERDICT_MIN`] is said: only the small and medium ranges a `_SMALL_KERNELS` list asked for
/// (w137 could not tell whether `fa264909`'s 3 KiB and 183 KiB UAVs were ever tried), with a cap of their own.
fn wanted(len: u64) -> bool {
    len >= VERDICT_MIN || super::is_small_len(len) || super::is_medium_len(len) || len <= super::range_cfg().wide_max && len > super::small_max() || super::named::is_list_len(len)
}

const MAX_SMALL_LINES: usize = 128;

fn say(start: u64, len: u64, k: usize) -> bool {
    let mut said = SAID.lock();
    if len < VERDICT_MIN {
        let small = said.iter().filter(|(_, l, _)| *l < VERDICT_MIN).count();
        return small < MAX_SMALL_LINES && said.insert((start, len, k));
    }
    said.len() < MAX_LINES + MAX_SMALL_LINES && said.iter().filter(|(_, l, _)| *l >= VERDICT_MIN).count() < MAX_LINES && said.insert((start, len, k))
}

/// A creation was tried for `[start, start + len)` and ended as `result`.
pub(super) fn attempt(start: u64, len: u64, result: &Result<(), Why>) {
    let k = kind(result);
    COUNTS[k].fetch_add(1, Relaxed);
    if !wanted(len) || !say(start, len, k) {
        return;
    }
    if super::args::split::enabled() {
        let (gs, decision) = super::args::split::admit_against_args(start, len);
        super::args::split::note_verdict_classification(gs);
        tracing::info!(
            "shadow-verdict|{start:#x}+{len}|page_off={:#x}|{}|{result:?}|args_split={}|args_arena={}",
            start % GRANULE,
            KINDS[k],
            decision.label(),
            decision.args_arena_flag(),
        );
        return;
    }
    tracing::info!(
        "shadow-verdict|{start:#x}+{len}|page_off={:#x}|{}|{result:?}",
        start % GRANULE,
        KINDS[k]
    );
}

/// A candidate has waited [`unripe_after`] with `hits` of `_MIN_HITS`: no creation was ever tried.
pub(super) fn unripe(start: u64, len: u64, hits: u32) {
    UNRIPE.fetch_add(1, Relaxed);
    if wanted(len) && say(start, len, KINDS.len()) {
        tracing::info!("shadow-verdict|{start:#x}+{len}|page_off={:#x}|unripe|hits={hits} of {}", start % GRANULE, super::min_hits());
    }
}

#[cfg(test)]
pub(super) fn tried_not_physical() -> u64 {
    COUNTS[5].load(Relaxed)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, c) in KINDS.iter().zip(&COUNTS) {
        out.push((format!("vram_shadow.attempts.{n}"), c.load(Relaxed)));
    }
    super::cands::counts(out);
    out.push(("vram_shadow.unripe".into(), UNRIPE.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_outcome_has_its_own_counter_and_a_range_is_said_once_per_outcome() {
        assert_eq!(KINDS[kind(&Ok(()))], "created");
        assert_eq!(KINDS[kind(&Err(Why::Tiled))], "tiled");
        assert_eq!(KINDS[kind(&Err(Why::CpuWritten { granules: 1, excluded: 0, hostile: 1, collateral: 0 }))], "cpu_written");
        assert_eq!(KINDS[kind(&Err(Why::Aborted))], "aborted");
        assert_eq!(KINDS[kind(&Err(Why::Standing))], "standing");
        let base = 0x7a00_0000_0000u64;
        assert!(say(base, 6 << 20, 6));
        assert!(!say(base, 6 << 20, 6), "the same outcome is not said twice");
        assert!(say(base, 6 << 20, 11), "a different outcome is");
    }
}
