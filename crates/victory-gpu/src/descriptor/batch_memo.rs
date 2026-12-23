//! The views a dispatch hook's table walk meets again and again, remembered per thread
//! (`VICTORY_VIEW_MEMO`, default on, `=0` = [`slim_records`] and a resource read per slot, as before).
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
//! matches. Constant and placed records name their view whole and are resolved as [`slim_records`] does.

use std::cell::RefCell;

use smallvec::SmallVec;

use super::batch::{CHUNK, Slim, slim_of, slim_records};
use super::*;

/// What `buffer_of` answers for the resources of a [`Slim`]: `[resource, counter]` for a UAV, `[resource, None]`
/// for an SRV, none for anything else.
pub(crate) type Bufs = [Option<(u64, u64)>; 2];

/// `VICTORY_VIEW_MEMO` (default on, `=0` = no memo).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MEMO").is_none_or(|v| v != "0"))
}

/// Entries of a thread's memo (a power of two; `VICTORY_VIEW_MEMO_LOG2`, default 10).
fn log2() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_VIEW_MEMO_LOG2").ok().and_then(|v| v.parse().ok()).map_or(10, |n: u32| n.clamp(4, 16)))
}

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    frees: u32,
    slim: Slim,
    bufs: Bufs,
}

thread_local! {
    static MEMO: RefCell<Vec<Option<Entry>>> = RefCell::new(vec![None; 1 << log2()]);
}

/// Memo hits and misses of this process (`view_memo.{hit,miss}`).
pub(crate) static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The table entry a kind-0 record (a view of a resource) names, `None` for any other record (constant and placed
/// records name their view whole). Its [`entry_frees`] is what a memoized answer about the record is checked against.
pub(crate) fn kind0_entry(w: &[u32; 3]) -> Option<u32> {
    (w[0] == VIEW_TAG && w[2] >> KIND_SHIFT == 0).then_some(w[1])
}

/// [`Slim`] of each record and what `bufs_of` says of it, `None` for a record that names no view; the
/// same answers as [`slim_records`] followed by `bufs_of` of each, whichever way [`enabled`] says.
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

pub(crate) fn resolve_records_each_with(
    memo: bool,
    words: &[[u32; 3]],
    bufs_of: impl Fn(&Slim) -> Bufs,
    mut f: impl FnMut(Option<(Slim, Bufs)>),
) {
    if memo && super::batch::enabled() && super::batch_memo_blood::enabled() {
        super::batch_memo_blood::resolve_records_each(words, bufs_of, f);
        return;
    }
    if !memo || !super::batch::enabled() {
        let mut slim: SmallVec<[Option<Slim>; CHUNK]> = SmallVec::new();
        slim_records(words, &mut slim);
        for s in slim {
            f(s.map(|s| (s, bufs_of(&s))));
        }
        return;
    }
    let shift = 64 - log2();
    let (mut hits, mut misses) = (0u64, 0u64);
    let mut views: Option<parking_lot::MappedRwLockReadGuard<'static, Views>> = None;
    MEMO.with(|m| {
        let mut m = m.borrow_mut();
        for w in words {
            let kind = w[2] >> KIND_SHIFT;
            f(if w[0] != VIEW_TAG {
                None
            } else if kind == CONSTANT {
                let s = slim_of(&constant_of(w[1], w[2]));
                Some((s, bufs_of(&s)))
            } else if kind > PLACED {
                None
            } else if kind == PLACED {
                views.get_or_insert_with(views_read).slim_at(w[1], w[2]).map(|s| (s, bufs_of(&s)))
            } else {
                let key = u64::from(w[1]) << 32 | u64::from(w[2]);
                let at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
                let frees = entry_frees(w[1]);
                match m[at] {
                    Some(e) if e.key == key && e.frees == frees => {
                        hits += 1;
                        Some((e.slim, e.bufs))
                    }
                    _ => {
                        misses += 1;
                        let s = views.get_or_insert_with(views_read).slim_at(w[1], w[2]);
                        s.map(|slim| {
                            let bufs = bufs_of(&slim);
                            m[at] = Some(Entry { key, frees, slim, bufs });
                            (slim, bufs)
                        })
                    }
                }
            });
        }
    });
    if hits != 0 {
        HITS.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
    }
    if misses != 0 {
        MISSES.fetch_add(misses, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn resolve_records_with(
    memo: bool,
    words: &[[u32; 3]],
    out: &mut SmallVec<[Option<(Slim, Bufs)>; CHUNK]>,
    bufs_of: impl Fn(&Slim) -> Bufs,
) {
    out.clear();
    if memo && super::batch::enabled() && super::batch_memo_blood::enabled() {
        super::batch_memo_blood::resolve_records(words, out, bufs_of);
        return;
    }
    out.reserve(words.len());
    let dst_ptr = out.as_mut_ptr();
    let mut written = 0usize;
    resolve_records_each_with(memo, words, bufs_of, |item| {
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
