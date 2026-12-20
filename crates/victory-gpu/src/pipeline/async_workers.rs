//! `VICTORY_LANE_WORKERS=<lane>=<n>,...`: worker count per compile lane.
//!
//! Defaults: 20 foreground + warm workers, on the E-cores while the title is busy
//! and on every core while it is quiet (`victory_core::compile_boost`; before that, all pinned to the
//! E-cores by `pin_background_worker`: 12 of them on an i7-14700K, so a busy
//! world load oversubscribes them ~1.7x while the P-cores run the title).
//! This only makes the counts measurable; a change of default needs a soak
//! A/B (see the report of the change that added it). Lane names are the
//! lower-case variant names: `fast`, `lighting`, `graphics`, `giant`,
//! `compute`, `bigcompute`, `giantcompute`, `background`, `warm`, `link`.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Parses a spec; unknown lanes, zero counts and junk are ignored.
pub(crate) fn parse(spec: &str) -> HashMap<String, usize> {
    spec.split(',')
        .filter_map(|part| {
            let (name, n) = part.split_once('=')?;
            let n: usize = n.trim().parse().ok().filter(|n| (1..=64).contains(n))?;
            let name = name.trim().to_ascii_lowercase();
            const KNOWN: [&str; 10] = [
                "fast", "lighting", "graphics", "giant", "compute", "bigcompute",
                "giantcompute", "background", "warm", "link",
            ];
            KNOWN.contains(&name.as_str()).then_some((name, n))
        })
        .collect()
}

/// The configured count for `lane` (see [`parse`]), if any.
pub(crate) fn configured(lane: &str) -> Option<usize> {
    static SPEC: OnceLock<HashMap<String, usize>> = OnceLock::new();
    SPEC.get_or_init(|| {
        std::env::var("VICTORY_LANE_WORKERS").map(|s| parse(&s)).unwrap_or_default()
    })
    .get(lane)
    .copied()
}

/// The scaled count of a small-job lane: `max(base, cores / 6)` up to 8, from
/// the host's cores and `MemAvailable` (MiB). `b14` used ~10 of 28 CPUs while
/// 901 builds queued behind 3 workers. Hosts of <= 4 cores (the Deck) and ones
/// with under 12 GiB available keep `base`.
pub(crate) fn scaled_for(base: usize, cores: usize, available_mib: Option<u64>) -> usize {
    if cores <= 4 || available_mib.is_some_and(|m| m < 12 * 1024) {
        return base;
    }
    (cores / 6).clamp(base, 8.max(base))
}

/// [`scaled_for`] for this host, read once when the lane starts.
/// `VICTORY_LANE_SCALE=0` = the fixed counts.
pub(crate) fn scaled(base: usize) -> usize {
    if std::env::var_os("VICTORY_LANE_SCALE").is_some_and(|v| v == "0") {
        return base;
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    scaled_for(base, cores, crate::host_os::memory_mib().map(|(a, _)| a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_grow_with_idle_cores_but_not_on_a_deck_or_a_full_machine() {
        assert_eq!(scaled_for(3, 28, Some(20_000)), 4);
        assert_eq!(scaled_for(3, 64, Some(20_000)), 8);
        assert_eq!(scaled_for(3, 16, Some(20_000)), 3, "cores / 6 = 2: base");
        assert_eq!(scaled_for(3, 4, Some(20_000)), 3, "Steam Deck: today's count");
        assert_eq!(scaled_for(3, 28, Some(8_000)), 3, "no headroom: today's count");
        assert_eq!(scaled_for(3, 28, None), 4);
    }

    #[test]
    fn spec_keeps_known_lanes_with_sane_counts_only() {
        let _serial = crate::test_serial::lock();
        let got = parse("Compute=4, bigcompute=2,bogus=3,warm=0,fast=x,giant=99,graphics");
        let mut v: Vec<_> = got.into_iter().collect();
        v.sort();
        assert_eq!(v, vec![("bigcompute".to_owned(), 2), ("compute".to_owned(), 4)]);
    }
}
