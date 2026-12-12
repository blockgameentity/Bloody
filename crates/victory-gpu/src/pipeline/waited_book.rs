//! `VICTORY_PRIME_WAITED_FIRST=1` (off by default): the boot warmer queues the
//! compute pipelines earlier runs' frames waited on (`<cache>/waited-pipelines.txt`,
//! written by the soak from `waits`' lines, most dropped binds first) ahead of
//! the other primed ones.
//!
//! Primed jobs nobody has bound yet sort after every bound one
//! (`Queue::bound_first`) and among themselves by name tier and size, so a
//! 9 KB lighting kernel the last run dropped 4,000 dispatches for waited behind
//! every smaller tier-0 kernel. With the switch a waited pipeline gets tier 0
//! and its rank in the book as its size: they go first, in the book's order,
//! and still after anything a frame is waiting for now.

use std::collections::HashMap;
use std::sync::OnceLock;

/// The book's file name in the cache dir (the soak's `report_waits::FILE`).
pub(crate) const FILE: &str = "waited-pipelines.txt";

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRIME_WAITED_FIRST").is_some_and(|v| v == "1"))
}

/// Compute hash -> rank (0 = most dropped binds) from the book's text.
pub(crate) fn parse_compute(text: &str) -> HashMap<String, usize> {
    let mut ranks = HashMap::new();
    for line in text.lines() {
        if let Some(hash) = line.trim().strip_prefix("hot-pipeline|c|")
            && hash.len() == 16
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            let next = ranks.len();
            ranks.entry(hash.to_ascii_lowercase()).or_insert(next);
        }
    }
    ranks
}

fn book() -> &'static HashMap<String, usize> {
    static BOOK: OnceLock<HashMap<String, usize>> = OnceLock::new();
    BOOK.get_or_init(|| {
        let Some(dir) = victory_core::Config::load().ok().map(|c| c.cache_dir) else {
            return HashMap::new();
        };
        let ranks = std::fs::read_to_string(dir.join(FILE)).map(|t| parse_compute(&t)).unwrap_or_default();
        tracing::info!(compute = ranks.len(), "waited-on pipelines of earlier runs, primed first");
        ranks
    })
}

/// The queue priority a primed compute pipeline gets instead of `normal`, when
/// the switch is on and an earlier run waited on it.
pub(crate) fn primed_priority(hash: &str, normal: usize) -> usize {
    if !enabled() {
        return normal;
    }
    book().get(hash).map_or(normal, |&rank| priority_for_rank(rank, normal))
}

/// Tier 0 with the rank as its size (never worse than `normal`).
pub(crate) fn priority_for_rank(rank: usize, normal: usize) -> usize {
    rank.min(normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_tokens_rank_in_book_order_and_graphics_are_skipped() {
        let _serial = crate::test_serial::lock();
        let text = "hot-pipeline|c|00000000000000AA\nhot-pipeline|g|97|-|3|-|vertex:1111111111111111\n\
                    hot-pipeline|c|00000000000000bb\nhot-pipeline|c|00000000000000aa\nhot-pipeline|c|short\n";
        let r = parse_compute(text);
        assert_eq!(r.len(), 2);
        assert_eq!((r["00000000000000aa"], r["00000000000000bb"]), (0, 1));
    }

    #[test]
    fn a_waited_pipeline_sorts_ahead_of_every_primed_tier() {
        let _serial = crate::test_serial::lock();
        // A normal-tier 40 KB kernel and a tier-0 9 KB one: rank 3 beats both.
        assert_eq!(priority_for_rank(3, (1 << 24) + 40_000), 3);
        assert!(priority_for_rank(3, 9_000) < 9_000);
        assert_eq!(priority_for_rank(50_000, 9_000), 9_000, "never worse than its own priority");
    }
}
