//! The views a dispatch hook's table walk meets again and again, remembered per thread
//! (`VICTORY_VIEW_MEMO`, default on, `=0` = [`slim_records_with`] and a resource read per slot, as before).
//!
//! A walk of a root table (`taint::walk`) resolves each kind-0 record (a view of a resource) in the
//! shared [`VIEWS`] list (one read of a lock line the five Subrender job threads share, then a 120-byte
//! view and the `Resource` the view names, both cold) to learn what `buffer_of` answers for it. The same
//! UAV/SRV records come back dispatch after dispatch and frame after frame (w210: ~2,800 dispatch hooks a
//! frame, each walking ~60 slots, half of them kind 0). Here the answer is kept per thread, keyed by the
//! record's `(entry, generation)` words and valid while [`entry_frees`] of the entry is what it was when
//! the answer was made: a resource release (`forget`) bumps that count under the write lock of [`VIEWS`],
//! before it can be seen, and an entry reused by another view has another generation, so another key.
//! The count is read before the lookup, so a free that lands in between leaves a memo that no longer
//! matches. Constant and placed records name their view whole and are resolved as [`slim_records_with`] does.

use std::cell::RefCell;

use smallvec::SmallVec;

use super::batch::{CHUNK, Slim, slim_of, slim_records_with};
use super::*;

/// What `buffer_of` answers for the resources of a [`Slim`]: `[resource, counter]` for a UAV, `[resource, None]`
/// for an SRV, none for anything else.
pub(crate) type Bufs = [Option<(u64, u64)>; 2];

const FLUSH_BATCH: u64 = 256;

/// `VICTORY_VIEW_MEMO` (default on, `=0` = no memo).
#[inline]
pub(crate) fn enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&STATE),
    }
}

#[cold]
fn init_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_VIEW_MEMO").is_none_or(|v| v != "0");
    state.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Entries of a thread's memo (a power of two; `VICTORY_VIEW_MEMO_LOG2`, default 10).
#[inline]
fn log2() -> u32 {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.load(std::sync::atomic::Ordering::Relaxed);
    if n != 0 { n } else { init_log2(&N) }
}

#[cold]
fn init_log2(slot: &std::sync::atomic::AtomicU32) -> u32 {
    let n = std::env::var("VICTORY_VIEW_MEMO_LOG2")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(10, |n: u32| n.clamp(4, 16));
    slot.store(n, std::sync::atomic::Ordering::Relaxed);
    n
}

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    frees: u32,
    slim: Slim,
    bufs: Bufs,
}

struct ThreadMemo {
    entries: Box<[Option<Entry>]>,
    shift: u32,
    mask: usize,
    pending_hits: u64,
    pending_misses: u64,
}

impl ThreadMemo {
    fn new() -> Self {
        let bits = log2();
        let len = 1usize << bits;
        Self {
            entries: vec![None; len].into_boxed_slice(),
            shift: 64 - bits,
            mask: len - 1,
            pending_hits: 0,
            pending_misses: 0,
        }
    }

    #[inline]
    fn note_hits(&mut self, n: u64) {
        self.pending_hits += n;
        if self.pending_hits >= FLUSH_BATCH {
            flush_counter(&HITS, &mut self.pending_hits);
        }
    }

    #[inline]
    fn note_misses(&mut self, n: u64) {
        self.pending_misses += n;
        if self.pending_misses >= FLUSH_BATCH {
            flush_counter(&MISSES, &mut self.pending_misses);
        }
    }
}

#[cold]
fn flush_counter(counter: &std::sync::atomic::AtomicU64, pending: &mut u64) {
    counter.fetch_add(*pending, std::sync::atomic::Ordering::Relaxed);
    *pending = 0;
}

impl Drop for ThreadMemo {
    fn drop(&mut self) {
        if self.pending_hits != 0 {
            HITS.fetch_add(self.pending_hits, std::sync::atomic::Ordering::Relaxed);
        }
        if self.pending_misses != 0 {
            MISSES.fetch_add(self.pending_misses, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

thread_local! {
    static MEMO: RefCell<ThreadMemo> = RefCell::new(ThreadMemo::new());
}

/// Memo hits and misses of this process (`view_memo.{hit,miss}`).
pub(crate) static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The table entry a kind-0 record (a view of a resource) names, `None` for any other record (constant and placed
/// records name their view whole). Its [`entry_frees`] is what a memoized answer about the record is checked against.
pub(crate) fn kind0_entry(w: &[u32; 3]) -> Option<u32> {
    (w[0] == VIEW_TAG && w[2] >> KIND_SHIFT == 0).then_some(w[1])
}

/// The range a constant buffer record names (`None`: another record): it says so itself, whatever happens to the table of views.
#[inline]
pub(crate) fn constant_range(w: &[u32; 3]) -> Option<(u64, u32)> {
    if w[0] != VIEW_TAG || w[2] >> KIND_SHIFT != CONSTANT {
        return None;
    }
    match constant_of(w[1], w[2]) {
        View::Constant(at, len) => Some((at, len)),
        _ => None,
    }
}

/// [`Slim`] of each record and what `bufs_of` says of it, `None` for a record that names no view; the
/// same answers as [`slim_records_with`] followed by `bufs_of` of each, whichever way [`enabled`] says.
/// `bufs_of` runs under the lock of [`VIEWS`], so it may read the resources it is given; it must take no lock.
pub(crate) fn resolve_records(words: &[[u32; 3]], out: &mut SmallVec<[Option<(Slim, Bufs)>; CHUNK]>, bufs_of: impl Fn(&Slim) -> Bufs) {
    resolve_records_with(enabled(), words, out, bufs_of);
}

/// Streaming counterpart to [`resolve_records`]: calls `f` once per record in order without
/// allocating or filling a `SmallVec<[Option<(Slim, Bufs)>; CHUNK]>`.
pub(crate) fn resolve_records_each(
    words: &[[u32; 3]],
    bufs_of: impl Fn(&Slim) -> Bufs,
    f: impl FnMut(Option<(Slim, Bufs)>),
) {
    resolve_records_each_with(enabled(), words, bufs_of, f);
}

fn resolve_records_each_plain(
    words: &[[u32; 3]],
    bufs_of: impl Fn(&Slim) -> Bufs,
    mut f: impl FnMut(Option<(Slim, Bufs)>),
) {
    if words.is_empty() {
        return;
    }
    let (mut hits, mut misses) = (0u64, 0u64);
    let mut views: Option<parking_lot::MappedRwLockReadGuard<'static, Views>> = None;
    MEMO.with(|m| {
        let mut st = m.borrow_mut();
        let shift = st.shift;
        let mask = st.mask;
        let entries = &mut *st.entries;
        for w in words {
            if w[0] != VIEW_TAG {
                f(None);
                continue;
            }
            let kind = w[2] >> KIND_SHIFT;
            f(if kind == 0 {
                let key = u64::from(w[1]) << 32 | u64::from(w[2]);
                let at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize & mask;
                let frees = entry_frees(w[1]);
                match entries[at] {
                    Some(e) if e.key == key && e.frees == frees => {
                        hits += 1;
                        Some((e.slim, e.bufs))
                    }
                    _ => {
                        misses += 1;
                        let s = views.get_or_insert_with(views_read).slim_at(w[1], w[2]);
                        s.map(|slim| {
                            let bufs = bufs_of(&slim);
                            entries[at] = Some(Entry { key, frees, slim, bufs });
                            (slim, bufs)
                        })
                    }
                }
            } else if kind == CONSTANT {
                let s = slim_of(&constant_of(w[1], w[2]));
                Some((s, bufs_of(&s)))
            } else if kind == PLACED {
                views.get_or_insert_with(views_read).slim_at(w[1], w[2]).map(|s| (s, bufs_of(&s)))
            } else {
                None
            });
        }
        if hits != 0 {
            st.note_hits(hits);
        }
        if misses != 0 {
            st.note_misses(misses);
        }
    });
}

pub(crate) fn resolve_records_each_with(
    memo: bool,
    words: &[[u32; 3]],
    bufs_of: impl Fn(&Slim) -> Bufs,
    mut f: impl FnMut(Option<(Slim, Bufs)>),
) {
    if words.is_empty() {
        return;
    }
    if !memo || !super::batch::enabled() {
        let mut slim: SmallVec<[Option<Slim>; CHUNK]> = SmallVec::new();
        // Held until `bufs_of` has read the resources: a release waits for it.
        let _held = slim_records_with(true, words, &mut slim);
        for s in slim {
            f(s.map(|s| (s, bufs_of(&s))));
        }
        return;
    }
    if super::batch_memo_blood::enabled() {
        super::batch_memo_blood::resolve_records_each(words, bufs_of, f);
        return;
    }
    resolve_records_each_plain(words, bufs_of, f);
}

pub(crate) fn resolve_records_with(
    memo: bool,
    words: &[[u32; 3]],
    out: &mut SmallVec<[Option<(Slim, Bufs)>; CHUNK]>,
    bufs_of: impl Fn(&Slim) -> Bufs,
) {
    out.clear();
    if words.is_empty() {
        return;
    }
    if !memo || !super::batch::enabled() {
        let mut slim: SmallVec<[Option<Slim>; CHUNK]> = SmallVec::new();
        // Held until `bufs_of` has read the resources: a release waits for it.
        let _held = slim_records_with(true, words, &mut slim);
        out.extend(slim.into_iter().map(|s| s.map(|s| (s, bufs_of(&s)))));
        return;
    }
    if super::batch_memo_blood::enabled() {
        super::batch_memo_blood::resolve_records(words, out, bufs_of);
        return;
    }
    out.reserve(words.len());
    let dst_ptr = out.as_mut_ptr();
    let mut written = 0usize;
    resolve_records_each_plain(words, bufs_of, |item| {
        // SAFETY: `out.reserve(words.len())` guarantees capacity; `Option<(Slim, Bufs)>` is `Copy`.
        unsafe { dst_ptr.add(written).write(item) };
        written += 1;
    });
    // SAFETY: `written` elements were initialized above.
    unsafe { out.set_len(written) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bufs_of(s: &Slim) -> Bufs {
        let of = |r: usize| (r != 0).then(|| crate::resource::buffer_bytes(r as _)).flatten().map(|(d, n)| (d as u64, n));
        match *s {
            Slim::Unordered(r, c) => [of(r), of(c)],
            Slim::Shader(r) => [of(r), None],
            _ => [None, None],
        }
    }

    /// The memo answers what the lookups answer, for records seen twice, and stops answering for a record
    /// whose resource was released, whichever order the questions come in.
    #[test]
    fn the_memo_answers_what_a_lookup_does_and_forgets_a_released_resource() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![0u8; 32 * 16];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        let (r1, r2, r3) = (
            crate::resource::test_buffer(0x100) as usize,
            crate::resource::test_buffer(0x200) as usize,
            crate::resource::test_buffer(0x300) as usize,
        );
        let views = [View::Unordered(r1, r2, None), View::Shader(r3, None), View::Shader(crate::resource::test_buffer(0x400) as usize, None), View::Constant(0x5000_0000, 64)];
        let mut words = Vec::new();
        for (k, v) in views.iter().enumerate() {
            test_record(base + k as u64 * 32, v.clone());
            words.push(record_at(base + k as u64 * 32).expect("a record"));
        }
        words.push([VIEW_TAG, 0x7f_ffff, 1]);
        words.push([0; 3]);
        let ask = |memo: bool| {
            let mut out = SmallVec::new();
            resolve_records_with(memo, &words, &mut out, bufs_of);
            out
        };
        let plain = ask(false);
        for round in 0..3 {
            let memoed = ask(true);
            assert_eq!(memoed.len(), plain.len());
            for (a, b) in memoed.iter().zip(&plain) {
                assert_eq!(a.map(|x| x.0), b.map(|x| x.0), "round {round}");
                assert_eq!(a.map(|x| x.1), b.map(|x| x.1), "round {round}");
            }
        }
        assert!(plain[0].is_some_and(|(_, b)| b[0].is_some() && b[1].is_some()));
        // The title releases `r1`: its UAV view is stale for the lookups and for the memo, which had it.
        forget(r1);
        let after_plain = ask(false);
        let after_memo = ask(true);
        assert!(after_plain[0].is_none(), "a released resource's view reads as no view");
        assert_eq!(after_memo[0].map(|x| x.0), after_plain[0].map(|x| x.0));
        assert_eq!(after_memo[1].map(|x| x.0), after_plain[1].map(|x| x.0));
    }
}
