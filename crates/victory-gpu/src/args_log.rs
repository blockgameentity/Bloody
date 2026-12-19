//! `VICTORY_INDIRECT_ARGS_LOG=<hash,...>` (off): one log line per indirect dispatch of the listed
//! compute programs, with the argument words as the host copy holds them, which copy the dispatch
//! was recorded against, and whether the page is a VRAM tile now.
//!
//! Why: the per-kernel cost of a GPU-sized dispatch (`CS_ScreenProbes_TraceRays`, `7de70a3e`) says
//! "empty or short grid" only through its ms/bind. This says it per bind: `copy=tile` with
//! `words=unread` is the producer's output living in VRAM (the CPU is not asked to read it); `copy=host`
//! with words `[0, 0, 0]` while the plain run shows `[3332, 1, 1]` is a lost write. Compare two runs by
//! their `indirect args` lines (`rg 'indirect args' run-*.log`), or read the counters
//! `args_log.{binds,tile,host,unread,zero}` (windowed, all listed hashes).
//!
//! A hash is matched as a prefix of the program's 16-digit hash, so `7de70a3e` works. Only dispatch
//! signatures (kinds 2 and 105) name a compute program the log can see.
//! `VICTORY_INDIRECT_ARGS_LOG_MAX` (default 20000) caps the lines, not the counters.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static BINDS: AtomicU64 = AtomicU64::new(0);
static TILE: AtomicU64 = AtomicU64::new(0);
static HOST: AtomicU64 = AtomicU64::new(0);
static UNREAD: AtomicU64 = AtomicU64::new(0);
static ZERO: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);

fn hashes() -> &'static [String] {
    static H: OnceLock<Vec<String>> = OnceLock::new();
    H.get_or_init(|| parse(std::env::var("VICTORY_INDIRECT_ARGS_LOG").ok().as_deref()))
}

fn parse(value: Option<&str>) -> Vec<String> {
    value
        .map(|v| v.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect())
        .unwrap_or_default()
}

/// Whether any hash is listed.
pub(crate) fn enabled() -> bool {
    !hashes().is_empty()
}

fn matches(list: &[String], hash: &str) -> bool {
    let hash = hash.to_ascii_lowercase();
    list.iter().any(|h| hash.starts_with(h.as_str()))
}

fn most() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_INDIRECT_ARGS_LOG_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(20_000)
    })
}

/// One indirect dispatch of `list` was recorded with its arguments at `address` (`ran`: the
/// recorder took it). Reads nothing the CPU may not read.
pub(crate) fn note(list: usize, kind: u32, address: u64, max: u32, ran: bool) {
    if !matches!(kind, 2 | 105) {
        return;
    }
    let Some((hash, label, compiled)) = crate::indirect_audit::current_compute_shader(list) else { return };
    if !matches(hashes(), &hash) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let need = 12u64;
    let tile = crate::phys::vram_tiles::owns(address, need);
    // Reading a promoted granule would demote it: the log never asks.
    let readable = crate::devmem::host_may_read(address, need)
        && crate::resource::readable_end(address).is_some_and(|e| address.checked_add(need).is_some_and(|end| end <= e));
    let words = readable.then(|| {
        // SAFETY: checked `address..address+12` lies in readable memory.
        unsafe { (address as *const [u32; 3]).read_unaligned() }
    });
    let placed = crate::resource::device_span_for(address, need).map(|(buffer, off, _)| (buffer, off));
    BINDS.fetch_add(1, Relaxed);
    if tile {
        TILE.fetch_add(1, Relaxed);
    } else {
        HOST.fetch_add(1, Relaxed);
    }
    match words {
        None => {
            UNREAD.fetch_add(1, Relaxed);
        }
        Some([0, ..]) | Some([_, 0, _]) | Some([_, _, 0]) => {
            ZERO.fetch_add(1, Relaxed);
        }
        Some(_) => {}
    }
    if LINES.fetch_add(1, Relaxed) >= most() {
        return;
    }
    tracing::info!(
        frame = crate::frame::current(),
        hash = %hash,
        name = %label,
        compiled,
        kind,
        count = max,
        recorded = ran,
        addr = format_args!("{address:#x}"),
        copy = if tile { "tile" } else { "host" },
        words = %fmt_words(words),
        placed = ?placed.map(|(b, o)| format!("buffer {b:#x} +{o:#x}")),
        "indirect args"
    );
}

fn fmt_words(words: Option<[u32; 3]>) -> String {
    words.map_or_else(|| "unread".to_string(), |w| format!("[{}, {}, {}]", w[0], w[1], w[2]))
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("binds", &BINDS), ("tile", &TILE), ("host", &HOST), ("unread", &UNREAD), ("zero", &ZERO)] {
        out.push((format!("args_log.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_split_on_commas_and_matched_by_prefix_in_either_case() {
        let l = parse(Some(" 7DE70A3E, ,151fe94a "));
        assert_eq!(l, ["7de70a3e", "151fe94a"]);
        assert!(matches(&l, "7de70a3e1234abcd"));
        assert!(matches(&l, "151FE94A00000000"));
        assert!(!matches(&l, "7de70a3f1234abcd"));
        assert!(parse(None).is_empty());
        assert!(parse(Some("")).is_empty());
    }

    #[test]
    fn words_print_as_a_triple_or_unread() {
        assert_eq!(fmt_words(Some([3332, 1, 1])), "[3332, 1, 1]");
        assert_eq!(fmt_words(None), "unread");
    }
}
