//! Blood SIMD SwissTable backend for [`super::batch_memo`] and `taint::walk::extra_compute_uavs_params`.
//!
//! Enabled by default (`VICTORY_BLOOD_VIEW_MEMO=0` disables for A/B runs).
//! Each thread owns a [`victory_blood::view_memo::BloodViewMemo`] (64-byte buckets, 16-way SIMD
//! probing in `blood/kernels/view_memo.blood`, dynamic growth up to `1 << max_log2`, and cached
//! immutable placed-view shapes). Global `HITS`/`MISSES` counters are flushed in batches of 256
//! (and on thread exit) to eliminate cross-core atomic bouncing across the 5 job threads.

use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::atomic::Ordering;

use smallvec::SmallVec;
use victory_blood::view_memo::{
    BloodViewMemo, FLAG_B0, FLAG_B1, ResolvedView, TAG_CONSTANT, TAG_NONE, TAG_OTHER,
    TAG_PLACED_UAV_NONE, TAG_PLACED_UAV_SOME, TAG_SHADER, TAG_UNORDERED, UavRange, ViewBucket,
    entry_key, placed_shape_key,
};

use super::batch::{CHUNK, Slim};
use super::batch_memo::{Bufs, HITS, MISSES};
use super::*;

const FLUSH_BATCH: u64 = 256;

#[cfg(test)]
static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn set_test_enabled(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    TEST_MODE.store(v, Ordering::SeqCst);
}

/// Blood SIMD view_memo backend (default on; `VICTORY_BLOOD_VIEW_MEMO=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&STATE),
    }
}

#[cold]
fn init_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_VIEW_MEMO").is_none_or(|v| v != "0");
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn max_log2() -> u32 {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.load(Ordering::Relaxed);
    if n != 0 { n } else { init_max_log2(&N) }
}

#[cold]
fn init_max_log2(slot: &std::sync::atomic::AtomicU32) -> u32 {
    let n = std::env::var("VICTORY_BLOOD_VIEW_MEMO_LOG2")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(14, |n: u32| n.clamp(6, 16));
    slot.store(n, Ordering::Relaxed);
    n
}

struct ThreadMemo {
    memo: BloodViewMemo,
    pending_hits: u64,
    pending_misses: u64,
}

impl ThreadMemo {
    fn new() -> Self {
        let max = max_log2();
        let init = max.min(11);
        Self { memo: BloodViewMemo::new(init, max), pending_hits: 0, pending_misses: 0 }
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
    counter.fetch_add(*pending, Ordering::Relaxed);
    *pending = 0;
}

impl Drop for ThreadMemo {
    fn drop(&mut self) {
        if self.pending_hits != 0 {
            HITS.fetch_add(self.pending_hits, Ordering::Relaxed);
        }
        if self.pending_misses != 0 {
            MISSES.fetch_add(self.pending_misses, Ordering::Relaxed);
        }
    }
}

thread_local! {
    static MEMO: RefCell<ThreadMemo> = RefCell::new(ThreadMemo::new());
}

#[inline]
fn encode_entry_bucket(key: u64, frees: u32, slim: Slim, bufs: Bufs) -> (ViewBucket, ResolvedView) {
    let mut meta = match slim {
        Slim::Unordered(..) => TAG_UNORDERED,
        Slim::Shader(..) => TAG_SHADER,
        Slim::Constant(..) => TAG_CONSTANT,
        Slim::PlacedUav(Some(_)) => TAG_PLACED_UAV_SOME,
        Slim::PlacedUav(None) => TAG_PLACED_UAV_NONE,
        Slim::Other => TAG_OTHER,
    };
    let (res, counter) = match slim {
        Slim::Unordered(r, c) => (r as u64, c as u64),
        Slim::Shader(r) => (r as u64, 0),
        _ => (0, 0),
    };
    let (b0_addr, b0_len) = match slim {
        Slim::Constant(addr, size) => (addr, u64::from(size)),
        Slim::PlacedUav(Some((addr, len))) => (addr, len),
        _ => match bufs[0] {
            Some((a, l)) => {
                meta |= FLAG_B0;
                (a, l)
            }
            None => (0, 0),
        },
    };
    let (b1_addr, b1_len) = match bufs[1] {
        Some((a, l)) => {
            meta |= FLAG_B1;
            (a, l)
        }
        None => (0, 0),
    };
    let bucket = ViewBucket { key, res, counter, b0_addr, b0_len, b1_addr, b1_len, frees, meta };
    let resolved = ResolvedView { res, counter, b0_addr, b0_len, b1_addr, b1_len, meta, pad: 0 };
    (bucket, resolved)
}

#[inline]
fn decode_resolved(r: &ResolvedView) -> Option<(Slim, Bufs)> {
    match r.meta & 15 {
        TAG_NONE => None,
        TAG_UNORDERED => {
            let b0 = ((r.meta & FLAG_B0) != 0).then_some((r.b0_addr, r.b0_len));
            let b1 = ((r.meta & FLAG_B1) != 0).then_some((r.b1_addr, r.b1_len));
            Some((Slim::Unordered(r.res as usize, r.counter as usize), [b0, b1]))
        }
        TAG_SHADER => {
            let b0 = ((r.meta & FLAG_B0) != 0).then_some((r.b0_addr, r.b0_len));
            Some((Slim::Shader(r.res as usize), [b0, None]))
        }
        TAG_CONSTANT => Some((Slim::Constant(r.b0_addr, r.b0_len as u32), [None, None])),
        TAG_PLACED_UAV_SOME => Some((Slim::PlacedUav(Some((r.b0_addr, r.b0_len))), [None, None])),
        TAG_PLACED_UAV_NONE => Some((Slim::PlacedUav(None), [None, None])),
        TAG_OTHER => Some((Slim::Other, [None, None])),
        _ => None,
    }
}

/// Resolves `words` using the per-thread Blood SIMD SwissTable, streaming each result to `f`
/// with zero `SmallVec` buffering or push-capacity checks.
pub(crate) fn resolve_records_each(
    words: &[[u32; 3]],
    bufs_of: impl Fn(&Slim) -> Bufs,
    mut f: impl FnMut(Option<(Slim, Bufs)>),
) {
    if words.is_empty() {
        return;
    }
    let frees_ptr = FREES.as_ptr().cast::<u32>();
    let mut views: Option<parking_lot::MappedRwLockReadGuard<'static, Views>> = None;
    MEMO.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut resolved: [MaybeUninit<ResolvedView>; CHUNK] = [const { MaybeUninit::uninit() }; CHUNK];
        for chunk in words.chunks(CHUNK) {
            // SAFETY: `FREES` is a static `[AtomicU32; 1 << 18]` matching `FREES_LEN`;
            // Blood initializes every non-missed slot in `resolved[..chunk.len()]`.
            let (mut miss_mask, hits) =
                unsafe { st.memo.resolve_batch_uninit(frees_ptr, chunk, &mut resolved[..chunk.len()]) };
            if hits != 0 {
                st.note_hits(hits);
            }
            if miss_mask != 0 {
                let mut misses = 0u64;
                let v = views.get_or_insert_with(views_read);
                while miss_mask != 0 {
                    let idx = miss_mask.trailing_zeros() as usize;
                    miss_mask &= miss_mask - 1;
                    let w = chunk[idx];
                    let kind = w[2] >> KIND_SHIFT;
                    if kind == 0 {
                        misses += 1;
                        let frees = entry_frees(w[1]);
                        if let Some(slim) = v.slim_at(w[1], w[2]) {
                            let bufs = bufs_of(&slim);
                            let (bucket, rv) = encode_entry_bucket(entry_key(w[1], w[2]), frees, slim, bufs);
                            st.memo.insert(&bucket);
                            resolved[idx].write(rv);
                        } else {
                            resolved[idx].write(ResolvedView { meta: TAG_NONE, ..Default::default() });
                        }
                    } else if kind == PLACED {
                        let p = payload(w[1], w[2]);
                        let addr = p & ((1u64 << PLACED_ADDRESS_BITS) - 1);
                        let shape_id = p >> PLACED_ADDRESS_BITS;
                        if let Some(&(unordered, resource, _)) = v.shapes.get(shape_id as usize) {
                            let (shape_meta, shape_len) = if unordered {
                                if resource[0] == 1 {
                                    let len = (u64::from(resource[4]) | u64::from(resource[5]) << 32).max(1);
                                    (TAG_PLACED_UAV_SOME, len)
                                } else {
                                    (TAG_PLACED_UAV_NONE, 0)
                                }
                            } else {
                                (TAG_OTHER, 0)
                            };
                            st.memo.insert(&ViewBucket {
                                key: placed_shape_key(shape_id),
                                b0_len: shape_len,
                                meta: shape_meta,
                                ..Default::default()
                            });
                            let rv = if shape_meta == TAG_PLACED_UAV_SOME && addr >= 0x10000 {
                                ResolvedView { b0_addr: addr, b0_len: shape_len, meta: TAG_PLACED_UAV_SOME, ..Default::default() }
                            } else if shape_meta == TAG_PLACED_UAV_SOME {
                                ResolvedView { meta: TAG_PLACED_UAV_NONE, ..Default::default() }
                            } else {
                                ResolvedView { meta: shape_meta, ..Default::default() }
                            };
                            resolved[idx].write(rv);
                        } else {
                            resolved[idx].write(ResolvedView { meta: TAG_NONE, ..Default::default() });
                        }
                    } else {
                        resolved[idx].write(ResolvedView { meta: TAG_NONE, ..Default::default() });
                    }
                }
                if misses != 0 {
                    st.note_misses(misses);
                }
            }
            for slot in &resolved[..chunk.len()] {
                // SAFETY: every slot was written either by Blood (non-missed) or in the miss loop above.
                let r = unsafe { slot.assume_init_ref() };
                f(decode_resolved(r));
            }
        }
    });
}

/// Resolves `words` using the per-thread Blood SIMD SwissTable, reserving `out` once up front
/// to eliminate per-element `SmallVec::push` grow/spill branches in the hot loop.
pub(crate) fn resolve_records(
    words: &[[u32; 3]],
    out: &mut SmallVec<[Option<(Slim, Bufs)>; CHUNK]>,
    bufs_of: impl Fn(&Slim) -> Bufs,
) {
    out.clear();
    if words.is_empty() {
        return;
    }
    out.reserve(words.len());
    let dst_ptr = out.as_mut_ptr();
    let mut written = 0usize;
    resolve_records_each(words, bufs_of, |item| {
        // SAFETY: `out.reserve(words.len())` guarantees space for all `words.len()` elements;
        // `Option<(Slim, Bufs)>` is `Copy` so no drop is skipped if `bufs_of` unwinds.
        unsafe { dst_ptr.add(written).write(item) };
        written += 1;
    });
    // SAFETY: `written` elements at `dst_ptr..dst_ptr + written` were initialized above.
    unsafe { out.set_len(written) };
}

/// Fused single-call root-table walk for `taint::walk::roots_of_params` (slots `0..n_slots`, max 16).
/// Returns `Some(any_view)` on a full hit after appending into the caller's vectors, or `None`
/// on any miss / stale free / overflow so the caller falls back cleanly without mutating outputs.
///
/// # Safety
/// `table_ptr` must be 4-byte aligned and readable for `n_slots * 32` bytes.
#[inline]
pub(crate) unsafe fn taint_walk_table(
    table_ptr: *const u32,
    n_slots: usize,
    uav_out: &mut Vec<(u64, u64)>,
    tables_out: &mut Vec<(u64, u64)>,
    placed_out: &mut Vec<(u64, u64)>,
    uav_other: &mut usize,
) -> Option<bool> {
    if n_slots > 16 {
        return None;
    }
    let frees_ptr = FREES.as_ptr().cast::<u32>();
    MEMO.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut uav_buf: [MaybeUninit<UavRange>; 32] = [const { MaybeUninit::uninit() }; 32];
        let mut tbl_buf: [MaybeUninit<UavRange>; 32] = [const { MaybeUninit::uninit() }; 32];
        let mut pl_buf: [MaybeUninit<UavRange>; 16] = [const { MaybeUninit::uninit() }; 16];
        // SAFETY: caller guarantees `table_ptr` readability and alignment; `FREES` is static.
        let stats = unsafe {
            st.memo.taint_walk_table_uninit(
                frees_ptr,
                table_ptr,
                n_slots,
                &mut uav_buf,
                &mut tbl_buf,
                &mut pl_buf,
            )
        }?;
        if stats.hits != 0 {
            st.note_hits(stats.hits);
        }
        if stats.uav_len != 0 {
            uav_out.extend(uav_buf[..stats.uav_len].iter().map(|r| {
                // SAFETY: Blood initialized `uav_buf[..stats.uav_len]` on full hit.
                let r = unsafe { r.assume_init_ref() };
                (r.addr, r.len)
            }));
        }
        if stats.tables_len != 0 {
            tables_out.extend(tbl_buf[..stats.tables_len].iter().map(|r| {
                // SAFETY: Blood initialized `tbl_buf[..stats.tables_len]` on full hit.
                let r = unsafe { r.assume_init_ref() };
                (r.addr, r.len)
            }));
        }
        if stats.placed_len != 0 {
            placed_out.extend(pl_buf[..stats.placed_len].iter().map(|r| {
                // SAFETY: Blood initialized `pl_buf[..stats.placed_len]` on full hit.
                let r = unsafe { r.assume_init_ref() };
                (r.addr, r.len)
            }));
        }
        *uav_other += stats.uav_other;
        Some(stats.any_view)
    })
}

/// Fused single-call extra-slot UAV scan for `taint::walk::extra_compute_uavs_params`.
///
/// # Safety
/// `table_ptr` must be 4-byte aligned and readable for `n_slots * 32` bytes.
#[inline]
pub(crate) unsafe fn extra_uavs_walk(table_ptr: *const u32, n_slots: usize, out: &mut Vec<(u64, u64)>) -> bool {
    let frees_ptr = FREES.as_ptr().cast::<u32>();
    MEMO.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut buf: [MaybeUninit<UavRange>; 64] = [const { MaybeUninit::uninit() }; 64];
        // SAFETY: caller guarantees `table_ptr` readability and alignment; `FREES` is static.
        match unsafe { st.memo.extra_uavs_walk_uninit(frees_ptr, table_ptr, n_slots, &mut buf) } {
            Some((n, hits)) => {
                if hits != 0 {
                    st.note_hits(hits);
                }
                out.extend(buf[..n].iter().map(|r| {
                    // SAFETY: Blood initialized `buf[..n]` when returning `Some((n, _))`.
                    let r = unsafe { r.assume_init_ref() };
                    (r.addr, r.len)
                }));
                true
            }
            None => false,
        }
    })
}
