//! `VICTORY_LANE_WORKERS=<lane>=<n>,...`: worker count per compile lane.
//!
//! Defaults: 20 foreground + warm workers, on the E-cores while the title is busy
//! and on every core while it is quiet (`victory_core::compile_boost`; before that, all pinned to the
//! E-cores by `pin_background_worker`: 12 of them on an i7-14700K, so a busy
//! world load oversubscribes them ~1.7x while the P-cores run the title).
//! This only makes the counts measurable; a change of default needs a soak
//! A/B (see the report of the change that added it). Lane names are the
//! lower-case variant names: `fast`, `lighting`, `graphics`, `giant`,
//! `compute`, `bigcompute`, `giantcompute`, `background`, `warm`.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Parses a spec; unknown lanes, zero counts and junk are ignored.
pub(crate) fn parse(spec: &str) -> HashMap<String, usize> {
    spec.split(',')
        .filter_map(|part| {
            let (name, n) = part.split_once('=')?;
            let n: usize = n.trim().parse().ok().filter(|n| (1..=64).contains(n))?;
            let name = name.trim().to_ascii_lowercase();
            const KNOWN: [&str; 9] = [
                "fast", "lighting", "graphics", "giant", "compute", "bigcompute",
                "giantcompute", "background", "warm",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_keeps_known_lanes_with_sane_counts_only() {
        let _serial = crate::test_serial::lock();
        let got = parse("Compute=4, bigcompute=2,bogus=3,warm=0,fast=x,giant=99,graphics");
        let mut v: Vec<_> = got.into_iter().collect();
        v.sort();
        assert_eq!(v, vec![("bigcompute".to_owned(), 2), ("compute".to_owned(), 4)]);
    }
}
