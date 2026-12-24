//! Hashes the title's `shaders.rpf` does not hold, remembered across runs.
//!
//! The prefetch books name 1,501 shader hashes; 1,499 are found in the unpacked containers and the
//! other two never are (w92, w94-w98: `found=1499` of `hashes=1501` every run), so every boot ran the
//! full-archive scan (`containers`: `source.bytes()` and a hash of each of ~26k containers on
//! `threads` idle-priority threads, 0.7-2.1 s wall, seconds of CPU during the title's boot) to
//! find nothing. A scan that completed writes the hashes it did not find to
//! `<cache>/store-prefetch-absent.txt`, stamped with the archive's length and mtime; the next run
//! leaves them out of the scan (`VICTORY_STORE_PREFETCH_ABSENT=0` = scan for every wanted hash, as
//! before; a replaced archive changes the stamp and re-scans).

use rustc_hash::FxHashSet;
use std::path::Path;

/// File name inside the cache directory.
pub(super) const FILE: &str = "store-prefetch-absent.txt";

/// Whether the cache is used (default on; `VICTORY_STORE_PREFETCH_ABSENT=0` = off).
pub(super) fn enabled() -> bool {
    std::env::var("VICTORY_STORE_PREFETCH_ABSENT").map_or(true, |v| v.trim() != "0")
}

/// `"<length> <mtime seconds>"` of the archive, or `None` when it cannot be read.
pub(super) fn stamp(archive: &Path) -> Option<String> {
    let meta = std::fs::metadata(archive).ok()?;
    let mtime = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    Some(format!("{} {}", meta.len(), mtime))
}

/// The hashes `text` lists, if its first line is `stamp`.
pub(super) fn parse(text: &str, stamp: &str) -> FxHashSet<String> {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(stamp) {
        return FxHashSet::default();
    }
    lines.map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// The file's text for `absent` (sorted, so a rerun writes the same bytes).
pub(super) fn render(stamp: &str, absent: &FxHashSet<String>) -> String {
    let mut sorted: Vec<&str> = absent.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let mut out = format!("{stamp}\n");
    for h in sorted {
        out.push_str(h);
        out.push('\n');
    }
    out
}

/// `wanted` without what an earlier scan of the same archive did not find.
pub(super) fn left_to_scan(wanted: &FxHashSet<String>, absent: &FxHashSet<String>) -> FxHashSet<String> {
    wanted.difference(absent).cloned().collect()
}

/// The wanted hashes a completed scan did not find, merged with the older absent list (a hash that
/// was found this time is dropped: the archive is the same, but the list must not grow stale).
pub(super) fn after_scan(wanted: &FxHashSet<String>, found: &FxHashSet<String>) -> FxHashSet<String> {
    wanted.difference(found).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> FxHashSet<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn roundtrip_needs_the_same_stamp() {
        let absent = set(&["bb", "aa"]);
        let text = render("100 5", &absent);
        assert_eq!(text, "100 5\naa\nbb\n");
        assert_eq!(parse(&text, "100 5"), absent);
        // A replaced archive (other length or mtime) forgets the list.
        assert!(parse(&text, "101 5").is_empty());
        assert!(parse(&text, "100 6").is_empty());
        assert!(parse("", "100 5").is_empty());
    }

    #[test]
    fn scan_leaves_out_absent_hashes_and_records_new_ones() {
        let wanted = set(&["a", "b", "c", "d"]);
        let absent = set(&["d", "zz"]);
        assert_eq!(left_to_scan(&wanted, &absent), set(&["a", "b", "c"]));
        // The scan found a, b, c: only d is absent, whatever the old list said.
        assert_eq!(after_scan(&wanted, &set(&["a", "b", "c"])), set(&["d"]));
        assert_eq!(after_scan(&wanted, &set(&["a"])), set(&["b", "c", "d"]));
    }

    #[test]
    fn stamp_of_a_missing_file_is_none() {
        assert!(stamp(Path::new("/definitely/not/here.rpf")).is_none());
    }
}
