//! What the `bg-precompile` workers translate, and when (`VICTORY_BG_PRECOMPILE_POLICY=all|book|auto`).
//!
//! b14 (`target/loop/b14`, 150 s windowed load): three workers at 92-93 % of a
//! core each (975 ms/frame each at 0.93 fps) translated 12,000 of 26,503 archive
//! containers in file order, every one new (`translated=12000 cached=0`), while
//! the run bound ~2,400 shaders in total (`hot-shaders.txt`; the persistent book
//! holds ~3,000). So at least 4 of 5 translations were speculative, and they
//! cost allocator arenas and page-table traffic that the title shares. On the
//! 4-core Steam Deck they would be a quarter of the machine.
//!
//! - `all`: the old behaviour, the archive in file order.
//! - `book`: only containers the books name (`<cache>/hot-shaders.txt` and
//!   `waited-pipelines.txt`: every 16-hex token), then the workers finish.
//! - `book` is the default since 2026-12-13 (b37: three workers at 55-83 % of a core
//!   each for the whole load, after a full offline warm had already built every
//!   booked pipeline; the user saw 4 busy cores and 25 GB in use). Archive-wide
//!   translation belongs in the offline warm (`scripts/warmd`, every core).
//! - `auto`: the books first; the rest of the archive only on a
//!   machine with spare cores ([`speculation_possible`]), and only while the
//!   title is not drawing world frames and memory is not tight
//!   ([`speculation_now`]).
//!
//! Workers: `VICTORY_BG_PRECOMPILE_THREADS` still wins; otherwise one on
//! <= 8 cores, `cores / 4` (max 4) above.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

/// Cores from which `auto` translates the archive beyond the books at all.
pub const SPECULATIVE_MIN_CORES: usize = 12;
/// `MemAvailable` (MiB) under which speculative translation pauses.
pub const SPECULATIVE_MIN_AVAILABLE_MIB: u64 = 8 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    All,
    Book,
    Auto,
}

pub fn parse_policy(v: Option<&str>) -> Policy {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("all" | "1") => Policy::All,
        Some("auto") => Policy::Auto,
        _ => Policy::Book,
    }
}

pub fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| parse_policy(std::env::var("VICTORY_BG_PRECOMPILE_POLICY").ok().as_deref()))
}

/// Default worker count (before `job_count` clamping).
pub fn default_threads(cores: usize) -> usize {
    if cores <= 8 { 1 } else { (cores / 4).clamp(1, 4) }
}

/// Whether anything beyond the books may ever be translated on this machine.
pub fn speculation_possible(policy: Policy, cores: usize) -> bool {
    match policy {
        Policy::All => true,
        Policy::Book => false,
        Policy::Auto => cores >= SPECULATIVE_MIN_CORES,
    }
}

/// Whether speculative work may run right now.
pub fn speculation_now(policy: Policy, world_frames: bool, available_mib: Option<u64>) -> bool {
    match policy {
        Policy::All => true,
        Policy::Book => false,
        Policy::Auto => !world_frames && available_mib.is_none_or(|m| m >= SPECULATIVE_MIN_AVAILABLE_MIB),
    }
}

/// Live gate: the world sampler of `bg_world` and `/proc/meminfo` (re-read at most once a second).
pub fn speculation_now_live(policy: Policy) -> bool {
    if policy == Policy::All {
        return true;
    }
    static MEM: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);
    let avail = {
        let mut g = MEM.lock();
        match *g {
            Some((at, v)) if at.elapsed() < Duration::from_secs(1) => v,
            _ => {
                let v = crate::host_os::memory_mib().map(|(a, _)| a);
                *g = Some((Instant::now(), v));
                v
            }
        }
    };
    speculation_now(policy, super::bg_world::world_now(), avail)
}

/// The 16-hex tokens of the books (lowercase).
pub fn parse_book(text: &str) -> FxHashSet<String> {
    text.split(|c: char| !c.is_ascii_hexdigit())
        .filter(|w| w.len() == 16)
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Loads `hot-shaders.txt` and `waited-pipelines.txt` (beside it).
pub fn load_book() -> FxHashSet<String> {
    let mut book = FxHashSet::default();
    let Some(hot) = super::boot_warm::hot_shaders_path() else { return book };
    let waited: Option<PathBuf> = hot.parent().map(|d| d.join("waited-pipelines.txt"));
    for path in [Some(hot), waited].into_iter().flatten() {
        if let Ok(text) = std::fs::read_to_string(path) {
            book.extend(parse_book(&text));
        }
    }
    book
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_parses_and_defaults_to_book() {
        assert_eq!(parse_policy(None), Policy::Book);
        assert_eq!(parse_policy(Some("")), Policy::Book);
        assert_eq!(parse_policy(Some("auto")), Policy::Auto);
        assert_eq!(parse_policy(Some(" ALL ")), Policy::All);
        assert_eq!(parse_policy(Some("book")), Policy::Book);
        assert_eq!(parse_policy(Some("junk")), Policy::Book);
    }

    #[test]
    fn threads_scale_down_with_cores() {
        assert_eq!(default_threads(4), 1);
        assert_eq!(default_threads(8), 1);
        assert_eq!(default_threads(12), 3);
        assert_eq!(default_threads(28), 4);
        assert_eq!(default_threads(64), 4);
    }

    #[test]
    fn small_machines_never_translate_beyond_the_book() {
        assert!(!speculation_possible(Policy::Auto, 4));
        assert!(!speculation_possible(Policy::Auto, 8));
        assert!(speculation_possible(Policy::Auto, 28));
        assert!(speculation_possible(Policy::All, 4));
        assert!(!speculation_possible(Policy::Book, 28));
    }

    #[test]
    fn speculation_pauses_in_world_frames_and_under_memory_pressure() {
        assert!(speculation_now(Policy::Auto, false, Some(20_000)));
        assert!(!speculation_now(Policy::Auto, true, Some(20_000)));
        assert!(!speculation_now(Policy::Auto, false, Some(4_000)));
        assert!(speculation_now(Policy::Auto, false, None));
        assert!(speculation_now(Policy::All, true, Some(1)));
        assert!(!speculation_now(Policy::Book, false, Some(99_999)));
    }

    #[test]
    fn the_book_takes_every_16_hex_token() {
        let b = parse_book("000d0757f026318b\nhot-pipeline|c|ABCDEF0123456789 x\nshort 1234\n");
        assert_eq!(b.len(), 2);
        assert!(b.contains("000d0757f026318b") && b.contains("abcdef0123456789"));
    }
}
