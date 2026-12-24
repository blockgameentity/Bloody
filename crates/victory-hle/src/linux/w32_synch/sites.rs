//! The wait graph of the title, measured: which of the title's call sites block, for how long, who
//! signalled them, and how long the signalled thread took to run again.
//!
//! Every blocking `WaitForSingleObject` (a wait that found its object not ready) is one *edge*:
//! `(waiter thread, waiter call site) <- (signaller thread, signaller call site)`, with the time the
//! waiter was blocked and the **signal-to-wake latency** (the signaller's stamp, taken under the
//! object's lock, to the waiter holding the lock again). The title's job system, the render thread
//! and the submit thread wait on each other through these objects, so the edges ranked by blocked
//! time say which wait is on the critical path and whether the wake itself (ours) or the signaller's
//! lateness (the title's, or our hooks inside the signaller) is the cost.
//!
//! Call sites are title return addresses found by a short scan of the stack above the hook (the same
//! shape as `diag::title_frame`, bounded to [`SCAN_WORDS`] words and with no symbol lookup), cached
//! nowhere: with the table on, the scan runs only when a thread is about to block, or when a signal meets a blocked
//! waiter. The table is opt-in: `VICTORY_WAIT_SITES=1` (or `VICTORY_CRIT_PATH`) turns it on, `=0` keeps it off.
//!
//! Counters (`wait_edge.<waiter thread>.<site>.<signaller thread>.<site>.<field>` in
//! `counters-*.json`, the busiest [`DUMPED`] edges): `count`, `blocked_us`, `blocked_max_us`,
//! `wake_n` (waits whose signal was identified), `wake_us`, `wake_max_us`, `wake_100us` (wakes of
//! 100 us or more), `wake_1ms`. A site of 0 is "not the title's main image" (our own thread, a
//! timeout, or a signal stamped before the wait began).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use ahash::AHashMap;
use parking_lot::Mutex;

/// Words of stack scanned above the hook for the title's return address.
const SCAN_WORDS: usize = 160;
/// Edges kept; one more is counted in `wait_edge_overflow`.
const MAX_EDGES: usize = 4096;
/// Edges written at each counter dump (the busiest by blocked time).
const DUMPED: usize = 96;

/// Whether the table runs: `VICTORY_WAIT_SITES=1`, or the critical-path recorder (which names its
/// waits by these sites). Off by default since a blocked wait then costs two clock reads, a stack
/// scan and one global lock, and its signaller a clock read and a scan, on every title thread.
#[inline]
pub(super) fn on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init(flag: &AtomicU8) -> bool {
        static INIT_LOCK: parking_lot::Once = parking_lot::Once::new();
        INIT_LOCK.call_once(|| {
            let var = std::env::var("VICTORY_WAIT_SITES").ok();
            let on = wanted(var.as_deref(), victory_core::critpath::on());
            if on {
                victory_gpu::counters::register_provider(fields);
            }
            flag.store(if on { 1 } else { 2 }, Ordering::Release);
        });
        flag.load(Ordering::Acquire) == 1
    }
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => init(&ON),
    }
}

/// `VICTORY_WAIT_SITES` set wins (`0` = off); unset follows the recorder.
fn wanted(var: Option<&str>, critpath: bool) -> bool {
    var.map_or(critpath, |v| v.trim() != "0")
}

/// Monotonic ns since the first call (the stamp a signal leaves on its object).
#[inline]
pub(super) fn now_ns() -> u64 {
    ns_of(Instant::now())
}

/// Converts an existing `Instant` into monotonic ns since the first call (avoids a duplicate clock read).
#[inline]
pub(super) fn ns_of(now: Instant) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = *START.get_or_init(|| now);
    now.saturating_duration_since(start).as_nanos() as u64 + 1
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key {
    pub waiter_thread: u16,
    pub waiter_site: u64,
    pub signal_thread: u16,
    pub signal_site: u64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Edge {
    pub count: u64,
    pub blocked_us: u64,
    pub blocked_max_us: u64,
    pub wake_n: u64,
    pub wake_us: u64,
    pub wake_max_us: u64,
    pub wake_100us: u64,
    pub wake_1ms: u64,
}

impl Edge {
    fn add(&mut self, blocked_us: u64, wake_us: Option<u64>) {
        self.count += 1;
        self.blocked_us += blocked_us;
        self.blocked_max_us = self.blocked_max_us.max(blocked_us);
        if let Some(w) = wake_us {
            self.wake_n += 1;
            self.wake_us += w;
            self.wake_max_us = self.wake_max_us.max(w);
            self.wake_100us += u64::from(w >= 100);
            self.wake_1ms += u64::from(w >= 1000);
        }
    }
}

static EDGES: Mutex<Option<AHashMap<Key, Edge>>> = Mutex::new(None);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A test's stand-in for the title's image: the range its own code lies in.
#[cfg(test)]
static TEST_RANGE: Mutex<Option<(usize, usize)>> = Mutex::new(None);

#[cfg(test)]
pub(super) fn set_test_range(range: (usize, usize)) {
    *TEST_RANGE.lock() = Some(range);
}

thread_local! {
    static SLOT: Cell<u16> = const { Cell::new(u16::MAX) };
}

/// This thread's small number (its name, kept once).
pub(super) fn thread_slot() -> u16 {
    SLOT.with(|slot| {
        if slot.get() != u16::MAX {
            return slot.get();
        }
        let mut names = NAMES.lock();
        let name = std::thread::current().name().map_or_else(|| format!("unnamed-{}", names.len()), str::to_owned);
        let at = names.iter().position(|n| *n == name).unwrap_or_else(|| {
            names.push(name);
            names.len() - 1
        });
        let at = at.min(usize::from(u16::MAX) - 1) as u16;
        slot.set(at);
        at
    })
}

#[inline]
fn image_range() -> Option<(usize, usize)> {
    #[cfg(test)]
    if let Some(range) = *TEST_RANGE.lock() {
        return Some(range);
    }
    // 0 = uninitialized, 1 = Some(base..end), 2 = None
    static RANGE_STATE: AtomicU8 = AtomicU8::new(0);
    static RANGE_BASE: AtomicUsize = AtomicUsize::new(0);
    static RANGE_END: AtomicUsize = AtomicUsize::new(0);
    match RANGE_STATE.load(Ordering::Acquire) {
        1 => return Some((RANGE_BASE.load(Ordering::Relaxed), RANGE_END.load(Ordering::Relaxed))),
        2 => return None,
        _ => {}
    }
    let Some(base) = crate::runtime::main_image() else {
        return None;
    };
    // SAFETY: `base` is the title's mapped main image; its DOS and NT headers are the first
    // page, and `e_lfanew` bounds the NT header the size is read from.
    let size = unsafe {
        let lfanew = std::ptr::read_unaligned((base + 0x3c) as *const u32) as usize;
        // IMAGE_NT_HEADERS: signature 4 + file header 20 + optional header; SizeOfImage at +56.
        std::ptr::read_unaligned((base + lfanew + 24 + 56) as *const u32) as usize
    };
    let range = (size > 0x1000 && size < 0x4000_0000).then_some((base, base + size));
    match range {
        Some((b, e)) => {
            RANGE_BASE.store(b, Ordering::Relaxed);
            RANGE_END.store(e, Ordering::Relaxed);
            RANGE_STATE.store(1, Ordering::Release);
        }
        None => RANGE_STATE.store(2, Ordering::Release),
    }
    range
}

/// A title call site: the return address of the call into this hook, and the one above it (the title
/// reaches most waits through a small wrapper, so the first alone names the wrapper), as offsets from
/// its image packed `outer << 32 | inner`; 0 = unknown.
///
/// `marker` is the address of a local of the hook's own frame: the scan starts there, so the stale
/// words our callees left lower on the stack (title return addresses of earlier calls) are never read.
pub(super) fn call_site(marker: usize) -> u64 {
    let Some((base, end)) = image_range() else { return 0 };
    let mut found = [0u32; 2];
    let mut n = 0;
    let start = (marker + 7) & !7;
    for i in 0..SCAN_WORDS {
        // SAFETY: the words above a local of this frame are this thread's live stack (the hook's
        // frame, then the title's); the scan is bounded and stops at two hits.
        let word = unsafe { std::ptr::read((start + i * 8) as *const usize) };
        if word >= base + 8 && word < end && super::diag::after_call(word) {
            found[n] = (word - base) as u32;
            n += 1;
            if n == 2 {
                break;
            }
        }
    }
    u64::from(found[1]) << 32 | u64::from(found[0])
}

/// The address of a local of the caller's frame, for [`call_site`]: the compiler must give it a slot.
#[inline(always)]
pub(super) fn frame_marker(local: &u8) -> usize {
    std::hint::black_box(local) as *const u8 as usize
}

/// A site as a counter-name part: `<inner>` or `<inner>_<outer>` in hex; `0` = none.
pub(super) fn site_name(site: u64) -> String {
    match (site as u32, (site >> 32) as u32) {
        (0, _) => "0".to_owned(),
        (inner, 0) => format!("{inner:x}"),
        (inner, outer) => format!("{inner:x}_{outer:x}"),
    }
}

/// One finished blocking wait. `signal` is the object's stamp `(ns, site, thread)` as the waiter
/// saw it when it took the object (`ns` 0 = none), `began_ns` when the wait began, `woke_ns` now.
pub(super) fn record(waiter_site: u64, began_ns: u64, woke_ns: u64, signal: (u64, u64, u16), timed_out: bool) {
    let blocked_us = woke_ns.saturating_sub(began_ns) / 1000;
    let (stamp, signal_site, signal_thread) = signal;
    // A stamp older than the wait is a previous signal, not the one that woke it.
    let known = !timed_out && stamp >= began_ns && stamp != 0;
    let key = Key {
        waiter_thread: thread_slot(),
        waiter_site,
        signal_thread: if known { signal_thread } else { u16::MAX },
        signal_site: if known { signal_site } else { 0 },
    };
    let wake = known.then(|| woke_ns.saturating_sub(stamp) / 1000);
    add(key, blocked_us, wake);
}

fn add(key: Key, blocked_us: u64, wake: Option<u64>) {
    let mut guard = EDGES.lock();
    let map = guard.get_or_insert_with(AHashMap::new);
    if map.len() >= MAX_EDGES && !map.contains_key(&key) {
        OVERFLOW.fetch_add(1, Ordering::Relaxed);
        return;
    }
    map.entry(key).or_default().add(blocked_us, wake);
}

/// `(key, edge)` busiest by blocked time first.
pub(super) fn top(n: usize) -> Vec<(Key, Edge)> {
    let guard = EDGES.lock();
    let mut all: Vec<(Key, Edge)> = guard.iter().flat_map(|m| m.iter().map(|(k, e)| (*k, *e))).collect();
    drop(guard);
    all.sort_by(|a, b| b.1.blocked_us.cmp(&a.1.blocked_us).then(a.0.waiter_site.cmp(&b.0.waiter_site)));
    all.truncate(n);
    all
}

fn name(slot: u16) -> String {
    if slot == u16::MAX {
        return "none".to_owned();
    }
    NAMES.lock().get(usize::from(slot)).cloned().unwrap_or_else(|| "?".to_owned())
}

/// The counter fields of the busiest edges (`wait_edge.<waiter>.<site>.<signaller>.<site>.<field>`).
pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("wait_edge_overflow".into(), OVERFLOW.load(Ordering::Relaxed)));
    for (k, e) in top(DUMPED) {
        let base = format!("wait_edge.{}.{}.{}.{}", name(k.waiter_thread), site_name(k.waiter_site), name(k.signal_thread), site_name(k.signal_site));
        for (field, v) in [
            ("count", e.count),
            ("blocked_us", e.blocked_us),
            ("blocked_max_us", e.blocked_max_us),
            ("wake_n", e.wake_n),
            ("wake_us", e.wake_us),
            ("wake_max_us", e.wake_max_us),
            ("wake_100us", e.wake_100us),
            ("wake_1ms", e.wake_1ms),
        ] {
            out.push((format!("{base}.{field}"), v));
        }
    }
}

#[cfg(test)]
pub(super) fn take_for_test() -> Vec<(Key, Edge)> {
    top(usize::MAX)
}

#[cfg(test)]
pub(super) fn thread_name_for_test(slot: u16) -> String {
    name(slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_opt_in_and_the_recorder_turns_it_on() {
        assert!(!wanted(None, false));
        assert!(wanted(None, true));
        assert!(wanted(Some("1"), false));
        assert!(!wanted(Some("0"), true));
    }

    #[test]
    fn an_edge_sums_blocked_time_and_counts_only_identified_wakes() {
        let mut e = Edge::default();
        e.add(500, Some(40));
        e.add(2000, Some(1500));
        e.add(10, None);
        assert_eq!((e.count, e.blocked_us, e.blocked_max_us), (3, 2510, 2000));
        assert_eq!((e.wake_n, e.wake_us, e.wake_max_us, e.wake_100us, e.wake_1ms), (2, 1540, 1500, 1, 1));
    }

    #[test]
    fn a_stamp_older_than_the_wait_is_not_the_signal_that_woke_it() {
        let key = |site| Key { waiter_thread: thread_slot(), waiter_site: site, signal_thread: u16::MAX, signal_site: 0 };
        // Waited 100 us (began 1_000_000 ns, woke 1_100_000), stamp from before it began.
        record(0xA1, 1_000_000, 1_100_000, (900_000, 7, 3), false);
        // A timeout never names a signaller.
        record(0xA2, 1_000_000, 1_100_000, (1_050_000, 7, 3), true);
        let all = take_for_test();
        let find = |site| all.iter().find(|(k, _)| *k == key(site)).map(|(_, e)| *e);
        assert_eq!(find(0xA1).map(|e| (e.count, e.wake_n, e.blocked_us)), Some((1, 0, 100)));
        assert_eq!(find(0xA2).map(|e| (e.count, e.wake_n)), Some((1, 0)));
    }

    #[test]
    fn a_stamp_inside_the_wait_gives_the_wake_latency() {
        record(0xB1, 1_000_000, 1_300_000, (1_250_000, 9, thread_slot()), false);
        let all = take_for_test();
        let (k, e) = all.iter().find(|(k, _)| k.waiter_site == 0xB1).unwrap();
        assert_eq!((e.count, e.wake_n, e.wake_us, e.blocked_us), (1, 1, 50, 300));
        assert_eq!((k.signal_site, k.signal_thread), (9, thread_slot()));
    }

    #[test]
    fn the_dump_names_threads_and_sites_in_the_key() {
        record(0xC1, 0, 3_000_000, (1_000_000, 0x43c421e, thread_slot()), false);
        let mut out = Vec::new();
        fields(&mut out);
        let me = thread_name_for_test(thread_slot());
        let key = format!("wait_edge.{me}.c1.{me}.43c421e.wake_us");
        assert_eq!(out.iter().find(|(k, _)| *k == key).map(|(_, v)| *v), Some(2000), "{out:?}");
    }
}
