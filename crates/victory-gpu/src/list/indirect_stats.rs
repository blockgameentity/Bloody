//! Periodic low-overhead `execute_indirect` non-zero telemetry.
//!
//! Reads only CPU-mappable indirect argument/count words at command-list
//! record time (never stalling the GPU) and logs per-kind call counts and
//! non-zero counts every 10 seconds (`VICTORY_INDIRECT_STATS=0` opts out).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;

const WINDOW_MS: u64 = 10_000;
const WINDOW_SECS: u64 = WINDOW_MS / 1000;
const CLOCK_STRIDE: u32 = 512;
const KINDS: usize = 4;
const KIND_MESH: usize = 0;
const KIND_INDEXED: usize = 1;
const KIND_DISPATCH: usize = 2;
const KIND_DRAW: usize = 3;

#[repr(align(64))]
struct BucketTotals {
    calls: AtomicU64,
    nonzero: AtomicU64,
    unread: AtomicU64,
}

impl BucketTotals {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            nonzero: AtomicU64::new(0),
            unread: AtomicU64::new(0),
        }
    }
}

struct LogState {
    prev_calls: [u64; KINDS],
    prev_nonzero: [u64; KINDS],
}

static TOTALS: [BucketTotals; KINDS] = [const { BucketTotals::new() }; KINDS];
static NEXT_LOG_MS: AtomicU64 = AtomicU64::new(0);
static LOG_STATE: Mutex<LogState> = Mutex::new(LogState {
    prev_calls: [0; KINDS],
    prev_nonzero: [0; KINDS],
});

#[derive(Clone, Copy, Debug)]
struct ClockGate {
    last_frame: u64,
    calls: u32,
}

impl ClockGate {
    const fn new() -> Self {
        Self {
            last_frame: 0,
            calls: CLOCK_STRIDE,
        }
    }

    #[inline]
    fn should_poll(&mut self, frame: u64) -> bool {
        if frame != self.last_frame || self.calls >= CLOCK_STRIDE {
            self.last_frame = frame;
            self.calls = 0;
            true
        } else {
            self.calls += 1;
            false
        }
    }
}

thread_local! {
    static CLOCK_GATE: Cell<ClockGate> = const { Cell::new(ClockGate::new()) };
}

/// Whether periodic `execute_indirect` telemetry is enabled (default ON;
/// `VICTORY_INDIRECT_STATS=0` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var_os("VICTORY_INDIRECT_STATS").is_some_and(|v| v == "0");
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

fn fields(out: &mut Vec<(String, u64)>) {
    const NAMES: [&str; KINDS] = ["mesh", "indexed", "dispatch", "draw"];
    for (i, name) in NAMES.iter().enumerate() {
        out.push((
            format!("indirect.{name}.calls"),
            TOTALS[i].calls.load(Relaxed),
        ));
        out.push((
            format!("indirect.{name}.nonzero"),
            TOTALS[i].nonzero.load(Relaxed),
        ));
        // Calls whose argument words were not read (a VRAM granule): counted zero above, unknown.
        out.push((
            format!("indirect.{name}.unread"),
            TOTALS[i].unread.load(Relaxed),
        ));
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

fn read_args(kind: u32, address: u64, counter: Option<u64>) -> (Option<u32>, [u32; 3], bool) {
    let count_word = counter.and_then(|c| {
        (c >= 0x10000
            && crate::devmem::host_may_read(c, 4)
            && crate::resource::readable_end(c)
                .is_some_and(|e| c.checked_add(4).is_some_and(|end| end <= e)))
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
        && crate::resource::readable_end(address)
            .is_some_and(|e| address.checked_add(need).is_some_and(|end| end <= e))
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

fn elapsed_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn try_advance_window(next_log_ms: &AtomicU64, now: u64) -> bool {
    let due = next_log_ms.load(Relaxed);
    if due == 0 {
        let _ = next_log_ms.compare_exchange(0, now.saturating_add(WINDOW_MS), Relaxed, Relaxed);
        return false;
    }
    if now < due {
        return false;
    }
    next_log_ms
        .compare_exchange(due, now.saturating_add(WINDOW_MS), Relaxed, Relaxed)
        .is_ok()
}

fn snapshot_window(
    totals: &[BucketTotals; KINDS],
    log_state: &Mutex<LogState>,
) -> ([u64; KINDS], [u64; KINDS], [u64; KINDS], [u64; KINDS]) {
    let mut prev = log_state.lock();
    let tc = std::array::from_fn(|i| totals[i].calls.load(Relaxed));
    let tn = std::array::from_fn(|i| totals[i].nonzero.load(Relaxed));
    let wc = std::array::from_fn(|i| tc[i].saturating_sub(prev.prev_calls[i]));
    let wn = std::array::from_fn(|i| tn[i].saturating_sub(prev.prev_nonzero[i]));
    prev.prev_calls = tc;
    prev.prev_nonzero = tn;
    (wc, wn, tc, tn)
}

fn maybe_log(frame: u64) {
    let now = elapsed_ms();
    if !try_advance_window(&NEXT_LOG_MS, now) {
        return;
    }
    let (wc, wn, tc, tn) = snapshot_window(&TOTALS, &LOG_STATE);
    crate::pipeline::log_queue_depth();
    tracing::info!(
        frame,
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
    let (count_word, words, read) = read_args(kind, address, counter);
    let Some((bucket, nonzero)) = classify_args(kind, &words, count_word) else {
        return;
    };
    crate::indirect_audit::note_indirect(kind, address, count_word, words, nonzero, !read);
    let totals = &TOTALS[bucket];
    totals.calls.fetch_add(1, Relaxed);
    if nonzero {
        totals.nonzero.fetch_add(1, Relaxed);
    }
    if !read {
        totals.unread.fetch_add(1, Relaxed);
    }
    let frame = crate::frame::current();
    let poll = CLOCK_GATE.with(|gate| {
        let mut g = gate.get();
        let poll = g.should_poll(frame);
        gate.set(g);
        poll
    });
    if poll {
        maybe_log(frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_indirect_kinds_and_nonzero_args() {
        let _serial = crate::test_serial::lock();
        assert_eq!(classify_args(10, &[4, 1, 1], None), Some((KIND_MESH, true)));
        assert_eq!(
            classify_args(10, &[0, 1, 1], None),
            Some((KIND_MESH, false))
        );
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

    #[test]
    fn clock_gate_polls_on_frame_change_and_stride_only() {
        let _serial = crate::test_serial::lock();
        let mut gate = ClockGate::new();
        assert!(gate.should_poll(10));
        for _ in 0..CLOCK_STRIDE {
            assert!(!gate.should_poll(10));
        }
        assert!(gate.should_poll(10));
        assert!(!gate.should_poll(10));
        assert!(gate.should_poll(11));
    }

    #[test]
    fn window_advance_and_totals_snapshot_preserve_sums() {
        let _serial = crate::test_serial::lock();
        let next = AtomicU64::new(0);
        assert!(!try_advance_window(&next, 100));
        assert_eq!(next.load(Relaxed), 100 + WINDOW_MS);
        assert!(!try_advance_window(&next, 100 + WINDOW_MS - 1));
        assert!(try_advance_window(&next, 100 + WINDOW_MS));
        assert!(!try_advance_window(&next, 100 + WINDOW_MS + 1));

        let totals = [const { BucketTotals::new() }; KINDS];
        let log_state = Mutex::new(LogState {
            prev_calls: [0; KINDS],
            prev_nonzero: [0; KINDS],
        });
        totals[KIND_MESH].calls.fetch_add(10, Relaxed);
        totals[KIND_MESH].nonzero.fetch_add(4, Relaxed);
        let (wc1, wn1, tc1, tn1) = snapshot_window(&totals, &log_state);
        assert_eq!([wc1[0], wn1[0], tc1[0], tn1[0]], [10, 4, 10, 4]);

        totals[KIND_MESH].calls.fetch_add(7, Relaxed);
        totals[KIND_MESH].nonzero.fetch_add(2, Relaxed);
        let (wc2, wn2, tc2, tn2) = snapshot_window(&totals, &log_state);
        assert_eq!([wc2[0], wn2[0], tc2[0], tn2[0]], [7, 2, 17, 6]);
        assert_eq!((wc1[0] + wc2[0], wn1[0] + wn2[0]), (tc2[0], tn2[0]));
    }

    #[test]
    fn concurrent_window_advance_emits_once_per_window_and_conserves_totals() {
        let _serial = crate::test_serial::lock();
        let next = AtomicU64::new(WINDOW_MS);
        let winners = std::sync::atomic::AtomicUsize::new(0);
        let totals = [const { BucketTotals::new() }; KINDS];
        let log_state = Mutex::new(LogState {
            prev_calls: [0; KINDS],
            prev_nonzero: [0; KINDS],
        });
        let win_sum = [const { AtomicU64::new(0) }; KINDS];
        let win_nz = [const { AtomicU64::new(0) }; KINDS];
        let (next_r, winners_r, totals_r, log_r, sum_r, nz_r) =
            (&next, &winners, &totals, &log_state, &win_sum, &win_nz);
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for i in 0..500usize {
                        let b = (t + i) % KINDS;
                        totals_r[b].calls.fetch_add(1, Relaxed);
                        if i % 3 == 0 {
                            totals_r[b].nonzero.fetch_add(1, Relaxed);
                        }
                        if try_advance_window(next_r, WINDOW_MS + ((i as u64) / 250) * WINDOW_MS) {
                            winners_r.fetch_add(1, Relaxed);
                            let (wc, wn, _, _) = snapshot_window(totals_r, log_r);
                            for k in 0..KINDS {
                                sum_r[k].fetch_add(wc[k], Relaxed);
                                nz_r[k].fetch_add(wn[k], Relaxed);
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(winners.load(Relaxed), 2);
        let (wc, wn, tc, tn) = snapshot_window(&totals, &log_state);
        for k in 0..KINDS {
            assert_eq!(
                (
                    win_sum[k].load(Relaxed) + wc[k],
                    win_nz[k].load(Relaxed) + wn[k],
                    tc[k]
                ),
                (tc[k], tn[k], 500)
            );
        }
    }
}
