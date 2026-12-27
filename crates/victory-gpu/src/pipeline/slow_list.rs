//! The pipelines whose compile took long, persisted in `<cache>/slow-pipelines.txt`.
//!
//! `b14` (2026-12-13): 901 waited pipelines summed 4342 s of queue against 405 s
//! of work: every book token counted as *cheap* (a driver cache hit,
//! `known_hot`), including ones whose build had taken 4-18 s, so they were
//! served and borrowed like ms-long hits and held workers the real hits needed.
//!
//! A build (a run's worker or the warm) that takes longer than
//! `VICTORY_SLOW_PIPELINE_MS` (default 1000) appends its book token here; the
//! next run reads the file with the book and `known_hot` does not call those
//! tokens cheap. `VICTORY_SLOW_LIST=0` = off (every book token is cheap).
//! With the binary store a build that took seconds once is a stored binary: the offline warm marked every heavy pipeline it had just stored (3,142 tokens
//! on 2026-12-27, 1,240 of them in the warm book), and the next run neither prefetched them nor waited for them. So with that store active the
//! list says nothing (`VICTORY_SLOW_STORED=1` = it does, old).
//! Log: `slow list: these book tokens are not cheap`.

use std::io::Write;
use std::sync::OnceLock;
use std::time::Duration;

use parking_lot::RwLock;
use rustc_hash::FxHashSet;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_SLOW_LIST").is_some_and(|v| v == "0"))
}

/// Compiles at or over this are slow.
pub(super) fn threshold() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_SLOW_PIPELINE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    }))
}

static SLOW: RwLock<Option<FxHashSet<String>>> = RwLock::new(None);

/// The tokens of a list's text (one per line, `#` comments and blanks skipped;
/// a `-<token>` line removes an earlier one: that build was fast later, e.g.
/// once the binary store held it).
pub(super) fn parse(text: &str) -> FxHashSet<String> {
    let mut set = FxHashSet::default();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        match l.strip_prefix('-') {
            Some(token) => _ = set.remove(token),
            None => _ = set.insert(l.to_owned()),
        }
    }
    set
}

fn append(line: &str) {
    if let Some(p) = path()
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p)
    {
        let _ = writeln!(f, "{line}");
    }
}

fn path() -> Option<std::path::PathBuf> {
    victory_core::Config::load().ok().map(|c| c.cache_dir.join("slow-pipelines.txt"))
}

/// Reads the file (once, on the `known-hot` thread).
pub(super) fn load() {
    if !enabled() {
        return;
    }
    let set = path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| parse(&t))
        .unwrap_or_default();
    tracing::info!(tokens = set.len(), "slow list: these book tokens are not cheap");
    SLOW.write().get_or_insert_with(FxHashSet::default).extend(set);
}

/// Whether what the list says counts: not where the build's result was stored (`stored`), unless asked for (`raw`).
fn counts(stored: bool, raw: Option<&str>) -> bool {
    !stored || raw.is_some_and(|v| v.trim() == "1")
}

/// Whether `token` is known slow.
pub(super) fn contains(token: &str) -> bool {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    enabled()
        && counts(super::cold_evict::binary_store_active(), RAW.get_or_init(|| std::env::var("VICTORY_SLOW_STORED").ok()).as_deref())
        && SLOW.read().as_ref().is_some_and(|s| s.contains(token))
}

/// Records a finished compile of `token`: slow ones join the set and the file.
pub(crate) fn note(token: &str, took: Duration) {
    if !enabled() {
        return;
    }
    let fast = took < threshold();
    {
        let guard = SLOW.read();
        if let Some(set) = guard.as_ref() {
            let present = set.contains(token);
            if fast && !present {
                return;
            }
            if !fast && present {
                return;
            }
        } else if fast {
            return;
        }
    }
    let mut slow = SLOW.write();
    let set = slow.get_or_insert_with(FxHashSet::default);
    if fast {
        if set.remove(token) {
            drop(slow);
            append(&format!("-{token}"));
        }
    } else if set.insert(token.to_owned()) {
        drop(slow);
        append(token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_gives_one_token_per_line() {
        let got = parse("# slow\nhot-pipeline|g|97|-|0|-|vertex:aa\n\n  hot-pipeline|c|bb \n");
        assert_eq!(got.len(), 2);
        assert!(got.contains("hot-pipeline|c|bb"));
    }

    #[test]
    fn a_minus_line_removes_an_earlier_token() {
        let got = parse("hot-pipeline|c|aa\nhot-pipeline|c|bb\n-hot-pipeline|c|aa\n");
        assert_eq!(got.len(), 1);
        assert!(got.contains("hot-pipeline|c|bb"));
    }

    #[test]
    fn a_stored_build_is_not_slow_again() {
        assert!(counts(false, None));
        assert!(!counts(true, None));
        assert!(!counts(true, Some("0")));
        assert!(counts(true, Some("1")));
    }

    #[test]
    fn a_fast_compile_is_not_noted() {
        let _serial = crate::test_serial::lock();
        note("hot-pipeline|c|fast", Duration::from_millis(5));
        assert!(!contains("hot-pipeline|c|fast"));
    }
}
