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

#[path = "indirect_stats_sample.rs"]
mod sample;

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
    // `nonzero` and `unread` are estimates from one call in this many (`sample`).
    out.push(("indirect.sampled_every".into(), u64::from(sample::every())));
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

#[inline]
fn bucket_of(kind: u32) -> Option<usize> {
    Some(match kind {
        10 => KIND_MESH,
        1 => KIND_INDEXED,
        2 | 105 => KIND_DISPATCH,
        0 => KIND_DRAW,
        _ => return None,
    })
}

/// Maps `execute_indirect` signature `kind` and argument words into
/// `(bucket_index, args_are_non_zero)`.
pub(crate) fn classify_args(
    kind: u32,
    words: &[u32],
    count_word: Option<u32>,
) -> Option<(usize, bool)> {
    let bucket = bucket_of(kind)?;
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
            // Only spans[..len] is live. Keep the 512-byte backing array untouched.
            self.gens = gens;
            self.len = 0;
            self.next = 0;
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
            // Only spans[..len] is live. Keep the 512-byte backing array untouched.
            self.gens = gens;
            self.len = 0;
            self.next = 0;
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
pub(super) fn readable_gens_quiescent() -> Option<(u64, u64, u64, u64)> {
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

/// The generations of one call: `None` until a span needs them (a refused one, such as a VRAM
/// granule, never does), then what [`readable_gens_quiescent`] said.
type Gens = Option<Option<(u64, u64, u64, u64)>>;

#[inline]
fn span_readable_with_gens(
    addr: u64,
    need: u64,
    gens_before: &mut Gens,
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
    // Sampled before `readable_end_fn` below, which is what the cache entry is made from.
    let before = *gens_before.get_or_insert_with(&gens_fn);
    if let Some(g) = before
        && READABLE_CACHE.with(|c| c.borrow_mut().contains(g, addr, end_need))
    {
        return true;
    }
    let Some(end) = readable_end_fn(addr) else {
        return false;
    };
    if let Some(g) = before {
        let g_after = gens_fn();
        if g_after == Some(g) {
            READABLE_CACHE.with(|c| c.borrow_mut().insert(g, addr, end));
        } else {
            *gens_before = Some(g_after);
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
    let mut gens = None;
    span_readable_with_gens(addr, need, &mut gens, host_ok, gens_fn, readable_end_fn)
}

#[inline]
fn span_readable_cached(addr: u64, need: u64, gens: &mut Gens) -> bool {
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
    let mut gens = None;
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

/// Hands the window's log to the `ei-stats` thread: the queue report clones every pipeline slot under its lock and the
/// lines go through the subscriber, and the caller is a job thread in the middle of recording a list.
fn maybe_log(frame: u64) {
    static LOGGER: OnceLock<Option<crossbeam_channel::Sender<u64>>> = OnceLock::new();
    if !try_advance_window(&NEXT_LOG_MS, elapsed_ms()) {
        return;
    }
    let logger = LOGGER.get_or_init(|| {
        let (sender, frames) = crossbeam_channel::bounded(1);
        std::thread::Builder::new()
            .name("ei-stats".into())
            .spawn(move || frames.iter().for_each(log_window))
            .ok()
            .map(|_| sender)
    });
    match logger {
        // (Full: the last window is still being written; this one's calls are in the next.)
        Some(sender) => drop(sender.try_send(frame)),
        None => log_window(frame),
    }
}

fn log_window(frame: u64) {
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

/// One call, and the non-zero and unread calls its reading stands for. Returns `true` on flush.
#[inline]
fn batch(bucket: usize, nonzero: u32, unread: u32) -> bool {
    PENDING.with(|p| {
        let r = &p.rows[bucket];
        r[0].set(r[0].get() + 1);
        r[1].set(r[1].get() + nonzero);
        r[2].set(r[2].get() + unread);
        let n = p.n.get() + 1;
        if n >= BATCH {
            p.flush();
            true
        } else {
            p.n.set(n);
            false
        }
    })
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
    let Some(bucket) = bucket_of(kind) else {
        return;
    };
    let (nonzero, unread) = match sample::due(bucket) {
        Some(stands_for) => {
            let (count_word, words, read) = read_args(kind, address, counter);
            let nonzero = classify_args(kind, &words, count_word).is_some_and(|(_, n)| n);
            crate::indirect_audit::note_indirect(kind, address, count_word, words, nonzero, !read);
            (if nonzero { stands_for } else { 0 }, if read { 0 } else { stands_for })
        }
        None => (0, 0),
    };
    let check_log = if batching() {
        batch(bucket, nonzero, unread)
    } else {
        add(bucket, 1, u64::from(nonzero), u64::from(unread));
        true
    };
    if check_log {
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
}

#[cfg(test)]
#[path = "indirect_stats_tests.rs"]
mod tests;
