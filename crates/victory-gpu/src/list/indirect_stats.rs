//! Periodic low-overhead `execute_indirect` non-zero telemetry.
//!
//! Reads only CPU-mappable indirect argument/count words at command-list
//! record time (never stalling the GPU) and logs per-kind call counts and
//! non-zero counts every 10 seconds (`VICTORY_INDIRECT_STATS=0` opts out).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const WINDOW_MS: u64 = 10_000;
const WINDOW_SECS: u64 = WINDOW_MS / 1000;
const KINDS: usize = 4;
const KIND_MESH: usize = 0;
const KIND_INDEXED: usize = 1;
const KIND_DISPATCH: usize = 2;
const KIND_DRAW: usize = 3;

static WIN_CALLS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static WIN_NONZERO: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static TOT_CALLS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static TOT_NONZERO: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static TOT_UNREAD: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static NEXT_LOG_MS: AtomicU64 = AtomicU64::new(0);

/// Whether periodic `execute_indirect` telemetry is enabled (default ON;
/// `VICTORY_INDIRECT_STATS=0` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_INDIRECT_STATS").is_some_and(|v| v == "0"))
}

fn register_counters() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    const NAMES: [&str; KINDS] = ["mesh", "indexed", "dispatch", "draw"];
    for (i, name) in NAMES.iter().enumerate() {
        out.push((format!("indirect.{name}.calls"), TOT_CALLS[i].load(Relaxed)));
        out.push((format!("indirect.{name}.nonzero"), TOT_NONZERO[i].load(Relaxed)));
        // Calls whose argument words were not read (a VRAM granule): counted zero above, unknown.
        out.push((format!("indirect.{name}.unread"), TOT_UNREAD[i].load(Relaxed)));
    }
}

/// Maps `execute_indirect` signature `kind` and argument words into
/// `(bucket_index, args_are_non_zero)`.
pub(crate) fn classify_args(
    kind: u32,
    words: &[u32],
    count_word: Option<u32>,
) -> Option<(usize, bool)> {
    let bucket = match kind {
        10 => KIND_MESH,
        1 => KIND_INDEXED,
        2 | 105 => KIND_DISPATCH,
        0 => KIND_DRAW,
        _ => return None,
    };
    if count_word == Some(0) {
        return Some((bucket, false));
    }
    let args_nonzero = match bucket {
        KIND_MESH | KIND_DISPATCH => {
            words.len() >= 3 && words[0] > 0 && words[1] > 0 && words[2] > 0
        }
        KIND_INDEXED | KIND_DRAW => words.len() >= 2 && words[0] > 0 && words[1] > 0,
        _ => false,
    };
    Some((bucket, args_nonzero))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn read_args(kind: u32, address: u64, counter: Option<u64>) -> (Option<u32>, [u32; 3], bool) {
    let count_word = counter.and_then(|c| {
        (c >= 0x10000
            && crate::devmem::host_may_read(c, 4)
            && crate::resource::readable_end(c).is_some_and(|e| c.saturating_add(4) <= e))
        .then(|| {
            // SAFETY: checked `c..c+4` lies in readable memory.
            unsafe { (c as *const u32).read_unaligned() }
        })
    });
    let mut words = [0u32; 3];
    let mut read = false;
    let need = match kind {
        2 | 10 | 105 => 12u64,
        0 | 1 => 8u64,
        _ => return (count_word, words, true),
    };
    // A promoted (VRAM) granule is not read: the read would demote it (`devmem::host_may_read`).
    if address >= 0x10000
        && crate::devmem::host_may_read(address, need)
        && crate::resource::readable_end(address).is_some_and(|e| address.saturating_add(need) <= e)
    {
        read = true;
        if need == 12 {
            // SAFETY: checked `address..address+12` lies in readable memory.
            words = unsafe { (address as *const [u32; 3]).read_unaligned() };
        } else {
            // SAFETY: checked `address..address+8` lies in readable memory.
            let pair = unsafe { (address as *const [u32; 2]).read_unaligned() };
            words[0] = pair[0];
            words[1] = pair[1];
        }
    }
    (count_word, words, read)
}

fn maybe_log() {
    let now = now_ms();
    let due = NEXT_LOG_MS.load(Relaxed);
    if due == 0 {
        let _ = NEXT_LOG_MS.compare_exchange(0, now.saturating_add(WINDOW_MS), Relaxed, Relaxed);
        return;
    }
    if now < due {
        return;
    }
    if NEXT_LOG_MS
        .compare_exchange(due, now.saturating_add(WINDOW_MS), Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let wc = [
        WIN_CALLS[0].swap(0, Relaxed),
        WIN_CALLS[1].swap(0, Relaxed),
        WIN_CALLS[2].swap(0, Relaxed),
        WIN_CALLS[3].swap(0, Relaxed),
    ];
    let wn = [
        WIN_NONZERO[0].swap(0, Relaxed),
        WIN_NONZERO[1].swap(0, Relaxed),
        WIN_NONZERO[2].swap(0, Relaxed),
        WIN_NONZERO[3].swap(0, Relaxed),
    ];
    let tc = [
        TOT_CALLS[0].load(Relaxed),
        TOT_CALLS[1].load(Relaxed),
        TOT_CALLS[2].load(Relaxed),
        TOT_CALLS[3].load(Relaxed),
    ];
    let tn = [
        TOT_NONZERO[0].load(Relaxed),
        TOT_NONZERO[1].load(Relaxed),
        TOT_NONZERO[2].load(Relaxed),
        TOT_NONZERO[3].load(Relaxed),
    ];
    crate::pipeline::log_queue_depth();
    tracing::info!(
        frame = crate::frame::current(),
        window_s = WINDOW_SECS,
        draw_mesh = format_args!("{}/{}", wn[0], wc[0]),
        draw_indexed = format_args!("{}/{}", wn[1], wc[1]),
        dispatch = format_args!("{}/{}", wn[2], wc[2]),
        draw = format_args!("{}/{}", wn[3], wc[3]),
        total_mesh = format_args!("{}/{}", tn[0], tc[0]),
        total_indexed = format_args!("{}/{}", tn[1], tc[1]),
        total_dispatch = format_args!("{}/{}", tn[2], tc[2]),
        total_draw = format_args!("{}/{}", tn[3], tc[3]),
        "execute_indirect non-zero telemetry"
    );
}

/// Records one `execute_indirect` call for periodic non-zero telemetry.
pub(crate) fn note(kind: u32, address: u64, counter: Option<u64>) {
    if !enabled() {
        return;
    }
    register_counters();
    let (count_word, words, read) = read_args(kind, address, counter);
    let Some((bucket, nonzero)) = classify_args(kind, &words, count_word) else {
        return;
    };
    crate::indirect_audit::note_indirect(kind, address, count_word, words, nonzero, !read);
    if !read {
        TOT_UNREAD[bucket].fetch_add(1, Relaxed);
    }
    WIN_CALLS[bucket].fetch_add(1, Relaxed);
    TOT_CALLS[bucket].fetch_add(1, Relaxed);
    if nonzero {
        WIN_NONZERO[bucket].fetch_add(1, Relaxed);
        TOT_NONZERO[bucket].fetch_add(1, Relaxed);
    }
    maybe_log();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_indirect_kinds_and_nonzero_args() {
        let _serial = crate::test_serial::lock();
        assert_eq!(classify_args(10, &[4, 1, 1], None), Some((KIND_MESH, true)));
        assert_eq!(classify_args(10, &[0, 1, 1], None), Some((KIND_MESH, false)));
        assert_eq!(
            classify_args(10, &[4, 1, 1], Some(0)),
            Some((KIND_MESH, false))
        );
        assert_eq!(
            classify_args(1, &[36, 1, 0], Some(2)),
            Some((KIND_INDEXED, true))
        );
        assert_eq!(
            classify_args(1, &[36, 0, 0], None),
            Some((KIND_INDEXED, false))
        );
        assert_eq!(
            classify_args(2, &[8, 8, 1], None),
            Some((KIND_DISPATCH, true))
        );
        assert_eq!(
            classify_args(105, &[1, 0, 1], None),
            Some((KIND_DISPATCH, false))
        );
        assert_eq!(classify_args(0, &[3, 1], None), Some((KIND_DRAW, true)));
        assert_eq!(classify_args(99, &[1, 1, 1], None), None);
    }
}
