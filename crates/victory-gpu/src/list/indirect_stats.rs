//! Periodic low-overhead `execute_indirect` non-zero telemetry.
//!
//! Reads only CPU-mappable indirect argument/count words at command-list
//! record time (never stalling the GPU) and logs per-kind call counts and
//! non-zero counts every 10 seconds (`VICTORY_INDIRECT_STATS=0` opts out).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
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

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled() -> bool {
    let on = !std::env::var_os("VICTORY_INDIRECT_STATS").is_some_and(|v| v == "0");
    if on {
        crate::counters::register_provider(fields);
    }
    ENABLED.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether periodic `execute_indirect` telemetry is enabled (default ON;
/// `VICTORY_INDIRECT_STATS=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    match ENABLED.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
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

const READABLE_SLOTS: usize = 32;

#[derive(Clone, Copy)]
struct ReadableCache {
    gens: (u64, u64, u64, u64),
    len: usize,
    next: usize,
    spans: [(u64, u64); READABLE_SLOTS],
}

impl ReadableCache {
    const fn empty() -> Self {
        Self { gens: (0, 0, 0, 0), len: 0, next: 0, spans: [(0, 0); READABLE_SLOTS] }
    }

    #[inline]
    fn contains(&mut self, gens: (u64, u64, u64, u64), addr: u64, end_need: u64) -> bool {
        if self.gens != gens {
            *self = Self { gens, ..Self::empty() };
            return false;
        }
        for i in 0..self.len {
            let (s, e) = self.spans[i];
            if addr >= s && end_need <= e {
                if i != 0 {
                    self.spans.swap(0, i);
                }
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, gens: (u64, u64, u64, u64), start: u64, end: u64) {
        if self.gens != gens {
            *self = Self { gens, ..Self::empty() };
        }
        if end <= start {
            return;
        }
        for i in 0..self.len {
            let (s, e) = self.spans[i];
            if start >= s && end <= e {
                return;
            }
            // `readable_end(start) == e` proves `[start, e)` is contiguous, so merging down is sound.
            if e == end && start < s {
                self.spans[i].0 = start;
                if i != 0 {
                    self.spans.swap(0, i);
                }
                return;
            }
        }
        let idx = if self.len < READABLE_SLOTS {
            let i = self.len;
            self.len += 1;
            i
        } else {
            let i = self.next;
            self.next = (i + 1) % READABLE_SLOTS;
            i
        };
        self.spans[idx] = (start, end);
    }
}

thread_local! {
    static READABLE_CACHE: std::cell::RefCell<ReadableCache> = const { std::cell::RefCell::new(ReadableCache::empty()) };
}

/// Returns quiescent `(tiles_gen, shadow_seq, maps_gen, holes_gen)` when readable-span caching is sound.
#[inline]
fn readable_gens_quiescent() -> Option<(u64, u64, u64, u64)> {
    let tiles = crate::phys::vram_tiles::generation();
    if tiles & 1 != 0 {
        return None;
    }
    let shadow_start = crate::phys::vram_shadow::pub_seq();
    let shadow_done = crate::phys::vram_shadow::pub_done_seq();
    if shadow_start != shadow_done {
        return None;
    }
    let (maps_g, holes_g) = crate::maps::readable_gens()?;
    Some((tiles, shadow_done, maps_g, holes_g))
}

#[inline]
fn span_readable_with_gens(
    addr: u64,
    need: u64,
    gens_before: &mut Option<(u64, u64, u64, u64)>,
    host_ok: impl FnOnce(u64, u64) -> bool,
    gens_fn: impl Fn() -> Option<(u64, u64, u64, u64)>,
    readable_end_fn: impl FnOnce(u64) -> Option<u64>,
) -> bool {
    if addr < 0x10000 {
        return false;
    }
    let Some(end_need) = addr.checked_add(need) else {
        return false;
    };
    if !host_ok(addr, need) {
        return false;
    }
    if let Some(g) = *gens_before
        && READABLE_CACHE.with(|c| c.borrow_mut().contains(g, addr, end_need))
    {
        return true;
    }
    let Some(end) = readable_end_fn(addr) else {
        return false;
    };
    if let Some(g) = *gens_before {
        let g_after = gens_fn();
        if g_after == Some(g) {
            READABLE_CACHE.with(|c| c.borrow_mut().insert(g, addr, end));
        } else {
            *gens_before = g_after;
        }
    }
    end_need <= end
}

#[cfg(test)]
#[inline]
fn span_readable_with(
    addr: u64,
    need: u64,
    host_ok: impl FnOnce(u64, u64) -> bool,
    gens_fn: impl Fn() -> Option<(u64, u64, u64, u64)>,
    readable_end_fn: impl FnOnce(u64) -> Option<u64>,
) -> bool {
    let mut gens = gens_fn();
    span_readable_with_gens(addr, need, &mut gens, host_ok, gens_fn, readable_end_fn)
}

#[inline]
fn span_readable_cached(addr: u64, need: u64, gens: &mut Option<(u64, u64, u64, u64)>) -> bool {
    // A promoted (VRAM) granule is not read: the read would demote it (`devmem::host_may_read`).
    // Call `maps::readable_end` directly to avoid `Stage::Readable` timer overhead per indirect call.
    span_readable_with_gens(
        addr,
        need,
        gens,
        crate::devmem::host_may_read,
        readable_gens_quiescent,
        crate::maps::readable_end,
    )
}

fn read_args(kind: u32, address: u64, counter: Option<u64>) -> (Option<u32>, [u32; 3], bool) {
    let need = match kind {
        2 | 10 | 105 => 12u64,
        0 | 1 => 8u64,
        _ => return (None, [0u32; 3], true),
    };
    let mut gens = if address >= 0x10000 || counter.is_some_and(|c| c >= 0x10000) {
        readable_gens_quiescent()
    } else {
        None
    };
    let count_word = counter.and_then(|c| {
        span_readable_cached(c, 4, &mut gens).then(|| {
            // SAFETY: checked `c..c+4` lies in readable memory.
            unsafe { (c as *const u32).read_unaligned() }
        })
    });
    let mut words = [0u32; 3];
    let mut read = false;
    if span_readable_cached(address, need, &mut gens) {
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

fn add(bucket: usize, calls: u64, nonzero: u64, unread: u64) {
    let totals = &TOTALS[bucket];
    totals.calls.fetch_add(calls, Relaxed);
    if nonzero != 0 {
        totals.nonzero.fetch_add(nonzero, Relaxed);
    }
    if unread != 0 {
        totals.unread.fetch_add(unread, Relaxed);
    }
}

static BATCHING: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_batching() -> bool {
    let on = std::env::var_os("VICTORY_INDIRECT_STATS_BATCH").is_none_or(|v| v != "0");
    BATCHING.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_INDIRECT_STATS_BATCH` (default on, `=0` = three shared `fetch_add`s a call): the counts are kept in the calling thread and
/// added to the shared totals every [`BATCH`] calls. w218: 3.84 M calls in 123 s over five job threads, every one a write to the
/// same cache line (the kinds are 64-byte aligned, the threads are not apart); the totals lag by under `BATCH` per thread.
#[inline]
fn batching() -> bool {
    match BATCHING.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_batching(),
    }
}

const BATCH: u32 = 256;

struct Pending {
    rows: [[Cell<u32>; 3]; KINDS],
    n: Cell<u32>,
}

impl Pending {
    const fn new() -> Self {
        Self {
            rows: [const { [const { Cell::new(0) }; 3] }; KINDS],
            n: Cell::new(0),
        }
    }

    fn flush(&self) {
        for (b, r) in self.rows.iter().enumerate() {
            let calls = r[0].replace(0);
            if calls != 0 {
                let nonzero = r[1].replace(0);
                let unread = r[2].replace(0);
                add(b, u64::from(calls), u64::from(nonzero), u64::from(unread));
            }
        }
        self.n.set(0);
    }
}

thread_local! {
    /// Per kind: calls, non-zero, unread; and the calls since the last flush.
    static PENDING: Pending = const { Pending::new() };
}

fn batch(bucket: usize, nonzero: bool, unread: bool) {
    PENDING.with(|p| {
        let r = &p.rows[bucket];
        r[0].set(r[0].get() + 1);
        if nonzero {
            r[1].set(r[1].get() + 1);
        }
        if unread {
            r[2].set(r[2].get() + 1);
        }
        let n = p.n.get() + 1;
        if n >= BATCH {
            p.flush();
        } else {
            p.n.set(n);
        }
    });
}

/// The calling thread's unflushed counts, added now (tests).
#[cfg(test)]
pub(crate) fn flush_here() {
    PENDING.with(Pending::flush);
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
    if batching() {
        batch(bucket, nonzero, !read);
    } else {
        add(bucket, 1, u64::from(nonzero), u64::from(!read));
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

    fn sums() -> (u64, u64, u64) {
        let t = |f: fn(&BucketTotals) -> u64| TOTALS.iter().map(f).sum::<u64>();
        (t(|b| b.calls.load(Relaxed)), t(|b| b.nonzero.load(Relaxed)), t(|b| b.unread.load(Relaxed)))
    }

    #[test]
    fn batched_counts_add_up_to_the_exact_counts_after_a_flush() {
        let _serial = crate::test_serial::lock();
        let before = sums();
        for i in 0..1000usize {
            // An address below 0x10000 is never read: counted unread, zero words.
            note([10, 1, 2, 0][i % 4], 0x1000, None);
        }
        let seen = sums();
        assert_eq!(seen.0 - before.0, 768, "three full batches of 256 are visible, 232 calls are still in the thread");
        flush_here();
        let after = sums();
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (1000, 0, 1000));
    }

    #[test]
    fn the_batch_switch_off_adds_every_call_at_once() {
        let _serial = crate::test_serial::lock();
        let before = sums();
        add(KIND_MESH, 1, 1, 0);
        assert_eq!(sums().0 - before.0, 1);
        assert_eq!(sums().1 - before.1, 1);
    }

    #[test]
    fn readable_cache_hits_within_span_and_invalidates_on_gen_change() {
        READABLE_CACHE.with(|c| *c.borrow_mut() = ReadableCache::empty());
        let probes = Cell::new(0u32);
        let gens = Cell::new(Some((2u64, 1u64, 5u64, 3u64)));
        let host_ok = Cell::new(true);
        let check = |addr: u64, need: u64, end: u64| {
            span_readable_with(
                addr,
                need,
                |_, _| host_ok.get(),
                || gens.get(),
                |_| {
                    probes.set(probes.get() + 1);
                    Some(end)
                },
            )
        };
        assert!(check(0x10_0000, 12, 0x11_0000));
        assert_eq!(probes.get(), 1);
        // Any sub-range inside the cached span skips readable_end at the same gens.
        assert!(check(0x10_0000, 12, 0x11_0000));
        assert!(check(0x10_fffc, 4, 0x11_0000));
        assert_eq!(probes.get(), 1);
        // Past the span end misses and probes again.
        assert!(!check(0x10_fffe, 4, 0x11_0000));
        assert_eq!(probes.get(), 2);
        // host_may_read=false always blocks even on a cached span.
        host_ok.set(false);
        assert!(!check(0x10_0000, 12, 0x11_0000));
        host_ok.set(true);
        // Generation bump invalidates the cache.
        gens.set(Some((4, 1, 5, 3)));
        assert!(check(0x10_0000, 12, 0x11_0000));
        assert_eq!(probes.get(), 3);
        // Non-quiescent (None) bypasses the cache.
        gens.set(None);
        assert!(check(0x10_0000, 12, 0x11_0000));
        assert_eq!(probes.get(), 4);
    }

    #[test]
    fn readable_cache_merges_down_and_holds_32_spans() {
        let mut cache = ReadableCache::empty();
        let g = (2, 1, 5, 3);
        cache.insert(g, 0x20_0000, 0x21_0000);
        // Same end, lower start merges into the existing slot instead of adding a second.
        cache.insert(g, 0x1f_8000, 0x21_0000);
        assert_eq!(cache.len, 1);
        assert!(cache.contains(g, 0x1f_c000, 0x1f_c010));
        // Duplicate contained span does not consume another slot.
        cache.insert(g, 0x20_1000, 0x20_8000);
        assert_eq!(cache.len, 1);
        // 31 more disjoint spans fit without evicting the first (old limit was 8).
        for i in 1..32u64 {
            let base = 0x30_0000 + i * 0x10_0000;
            cache.insert(g, base, base + 0x1000);
        }
        assert_eq!(cache.len, READABLE_SLOTS);
        assert_eq!(READABLE_SLOTS, 32);
        assert!(cache.contains(g, 0x1f_8000, 0x1f_800c));
        assert!(cache.contains(g, 0x30_0000 + 31 * 0x10_0000, 0x30_0000 + 31 * 0x10_0000 + 12));
    }

    /// The counting step alone, five threads, shared `fetch_add`s against the thread batch.
    #[test]
    #[ignore = "bench: cargo nextest run --release -p victory-gpu indirect_stats_bench --run-ignored all --no-capture"]
    fn indirect_stats_bench() {
        for threads in [1u64, 5] {
            for batched in [false, true] {
                let t0 = Instant::now();
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        std::thread::spawn(move || {
                            for i in 0..2_000_000u64 {
                                let (bucket, nonzero, unread) = (((i + t) % 4) as usize, i % 5 == 0, i % 2 == 0);
                                if batched {
                                    batch(bucket, nonzero, unread);
                                } else {
                                    add(bucket, 1, u64::from(nonzero), u64::from(unread));
                                }
                            }
                        })
                    })
                    .collect();
                for h in hs {
                    h.join().unwrap();
                }
                let ns = t0.elapsed().as_nanos() as f64 / 2_000_000.0;
                println!("indirect_stats bench: {threads} thread(s), batched {batched}: {ns:.1} ns per call per thread");
            }
        }
    }
}
