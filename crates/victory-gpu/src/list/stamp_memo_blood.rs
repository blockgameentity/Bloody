//! Blood AVX2 compact hot/cold 16-way SwissMap backend for [`super`] and
//! `table_cache::stamp_table_with`.
//!
//! Enabled by default (`VICTORY_BLOOD_STAMP_MEMO=0` disables for A/B runs).

use std::cell::RefCell;
#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_LIVE_VULKAN,
    CFG_RECORDING, CFG_TABLE_ALIGNED, CFG_TITLE_FAST, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, FLAG_HAS_KEY1,
    FLAG_HAS_KEYS, FLAG_HAS_OWNER, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_TEX_NZ,
    FLAG_VOLATILE, FrameRenewal, RENEW_FRAME_REFRESH, RENEW_FRAME_SHARED, RENEW_GENS, RENEW_SLOT_MASK,
    RENEW_TILE, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, record_key,
};

#[path = "stamp_memo_blood_v2.rs"]
pub(in crate::list) mod v2;
#[path = "stamp_memo_blood_v3.rs"]
pub(in crate::list) mod v3;
#[path = "stamp_memo_blood_v4.rs"]
pub(in crate::list) mod v4;
#[path = "stamp_memo_blood_v5.rs"]
pub(in crate::list) mod v5;

use super::{Memo, address};

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_BLOOD_STAMP_MEMO` on this thread.
    pub(in crate::list) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests and benches: `Some(false)` disables the batch scanner while keeping Blood lookup/put on.
    pub(in crate::list) static TEST_BATCH: Cell<Option<bool>> = const { Cell::new(None) };
    /// Tests and benches: overrides `max_log2` on this thread.
    pub(in crate::list) static TEST_MAX_LOG2: Cell<Option<u32>> = const { Cell::new(None) };
}

#[inline]
pub(in crate::list) fn batch_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BATCH.with(Cell::get) {
        return on;
    }
    true
}

/// Whether the recording-aware batch scanner is enabled (default on;
/// `VICTORY_BLOOD_STAMP_RECORD_BATCH=0` disables).
#[inline]
pub(in crate::list) fn record_batch_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_record_batch_enabled(&ON),
    }
}

#[cold]
fn init_record_batch_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_STAMP_RECORD_BATCH").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether the Blood stamp memo backend is enabled (default on; `VICTORY_BLOOD_STAMP_MEMO=0` disables).
#[inline]
pub(in crate::list) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_STAMP_MEMO").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn max_log2() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_MAX_LOG2.with(Cell::get) {
        return n.clamp(6, 18);
    }
    static N: AtomicU32 = AtomicU32::new(0);
    let v = N.load(Ordering::Relaxed);
    if v != 0 {
        return v;
    }
    init_max_log2(&N)
}

/// Whether inline batch tile-proof revalidation is enabled in `scan_table_record_raw`
/// (default on; `VICTORY_BLOOD_TILE_REVALIDATE=0` disables).
#[inline]
pub(in crate::list) fn tile_revalidate_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_tile_revalidate_enabled(&ON),
    }
}

#[cold]
fn init_tile_revalidate_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_TILE_REVALIDATE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether inline frame refresh/shared renewal is enabled inside `scan_table_record_raw`
/// (default on; `VICTORY_BLOOD_FRAME_INLINE=0` disables).
#[inline]
pub(in crate::list) fn frame_inline_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_frame_inline_enabled(&ON),
    }
}

#[cold]
fn init_frame_inline_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_FRAME_INLINE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[cold]
fn init_max_log2(slot: &AtomicU32) -> u32 {
    // Starts at init=12 (4k) and only grows to 32k when a thread exceeds 14,336 live records.
    let v = std::env::var("VICTORY_BLOOD_STAMP_MEMO_LOG2")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(15, |n: u32| n.clamp(6, 18));
    slot.store(v, Ordering::Relaxed);
    v
}

fn new_memo() -> BloodStampMemo {
    let max = max_log2();
    let init = max.min(12);
    BloodStampMemo::new(init, max)
}

const TEX_SCRATCH_LEN: usize = 512;
const RENEW_SCRATCH_LEN: usize = 512;

/// Single heap-boxed per-thread state (8 bytes in `PT_TLS`, 1 TLS lookup + 1 borrow per scan).
struct BloodTls {
    memo: BloodStampMemo,
    tex_scratch: Box<[RecordedTex]>,
    renew_scratch: [u32; RENEW_SCRATCH_LEN],
}

impl BloodTls {
    fn new() -> Box<Self> {
        Box::new(Self {
            memo: new_memo(),
            tex_scratch: vec![RecordedTex::default(); TEX_SCRATCH_LEN].into_boxed_slice(),
            renew_scratch: [0u32; RENEW_SCRATCH_LEN],
        })
    }
}

thread_local! {
    static BLOOD_TLS: RefCell<Option<Box<BloodTls>>> = const { RefCell::new(None) };
}

#[inline]
fn encode(m: &Memo) -> (StampHot, StampCold) {
    let mut flags = 0u32;
    if m.has_target {
        flags |= FLAG_HAS_TARGET;
    }
    if m.volatile {
        flags |= FLAG_VOLATILE;
    }
    if m.keys[0] != 0 {
        flags |= FLAG_HAS_KEYS;
    }
    if m.keys[1] != 0 {
        flags |= FLAG_HAS_KEY1;
    }
    if m.tex != 0 {
        flags |= FLAG_TEX_NZ;
    }
    if m.owner_note != 0 {
        flags |= FLAG_HAS_OWNER;
    }
    if (m.words[1] >> 30) == 0 {
        flags |= FLAG_KIND0;
    }
    let (tile_gen, tile_mirrors) = match m.tile {
        Some(t) => {
            flags |= FLAG_HAS_TILE;
            t.parts()
        }
        None => (0, 0),
    };
    let hot = StampHot {
        key: record_key(m.words[0], m.words[1]),
        dev: m.dev,
        target: m.target,
        gens: m.gens,
        frame: m.frame,
        size: m.size,
        word6: m.word6,
        frees: m.frees,
        flags,
        epoch0: m.epochs[0],
        epoch1: m.epochs[1],
    };
    let cold = StampCold {
        key0: m.keys[0] as u64,
        key1: m.keys[1] as u64,
        owner_note: m.owner_note,
        tile_gen,
        tile_mirrors,
        full: m.full,
        tex: m.tex,
    };
    (hot, cold)
}

#[inline]
fn decode(h: &StampHot, c: &StampCold) -> Memo {
    let fl = h.flags;
    Memo {
        words: [h.key as u32, (h.key >> 32) as u32],
        frees: h.frees,
        has_target: (fl & FLAG_HAS_TARGET) != 0,
        volatile: (fl & FLAG_VOLATILE) != 0,
        keys: [c.key0 as usize, c.key1 as usize],
        epochs: [h.epoch0, h.epoch1],
        frame: h.frame,
        gens: h.gens,
        target: h.target,
        dev: h.dev,
        owner_note: c.owner_note,
        size: h.size,
        full: c.full,
        word6: h.word6,
        tile: ((fl & FLAG_HAS_TILE) != 0).then(|| address::Tile::from_parts(c.tile_gen, c.tile_mirrors)),
        tex: c.tex,
    }
}

#[cfg(test)]
pub(super) fn clear() {
    BLOOD_TLS.with(|m| *m.borrow_mut() = None);
    super::prefetch::clear_handoff();
}

#[cfg(test)]
pub(super) fn with_test_memo_mut<R>(f: impl FnOnce(&mut BloodStampMemo) -> R) -> Option<R> {
    BLOOD_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let tls = guard.as_deref_mut()?;
        Some(f(&mut tls.memo))
    })
}

#[inline]
pub(super) fn put(m: &Memo) {
    let (h, c) = encode(m);
    let k = h.key;
    let cleared_or_grew = BLOOD_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let tls = guard.get_or_insert_with(BloodTls::new);
        let table = &mut tls.memo;
        let cap_before = table.capacity();
        let len_before = table.len();
        table.put(&h, &c);
        table.capacity() != cap_before || table.len() < len_before
    });
    if cleared_or_grew {
        super::prefetch::clear_handoff();
    } else {
        super::prefetch::invalidate_handoff_key(k);
    }
}

#[inline]
pub(super) fn lookup(key: [u32; 2]) -> Option<(usize, Memo)> {
    let k = record_key(key[0], key[1]);
    BLOOD_TLS.with(|cell| {
        let guard = cell.borrow();
        let table = &guard.as_deref()?.memo;
        let (slot, h, c) = table.find_ref(k)?;
        Some((slot, decode(h, c)))
    })
}

/// Zero-decode witness peek over the Blood memo table.
#[inline]
pub(super) fn peek_raw(
    words: [u32; 3],
    frame: u64,
    world: u64,
) -> Result<super::policy::Peek, super::policy::NoPeek> {
    use super::policy::{NoPeek, Peek, Stale};
    let k = record_key(words[1], words[2]);
    let (keys, epochs, volatile, frees, target, dev, size, word6, tex, gens, memo_frame) =
        BLOOD_TLS.with(|cell| {
            let guard = cell.borrow();
            let table = &guard.as_deref()?.memo;
            let (_, h, c) = table.find_ref(k)?;
            Some((
                [c.key0 as usize, c.key1 as usize],
                [h.epoch0, h.epoch1],
                (h.flags & FLAG_VOLATILE) != 0,
                h.frees,
                h.target,
                h.dev,
                h.size,
                h.word6,
                c.tex,
                h.gens,
                h.frame,
            ))
        })
        .ok_or(NoPeek::NoMemo)?;
    if keys[0] != 0 && memo_frame != frame {
        return Err(NoPeek::Stale(Stale::Frame));
    }
    if target >= 0x10000 && gens != world {
        return Err(NoPeek::Stale(if gens == u64::MAX { Stale::Unfixed } else { Stale::World }));
    }
    if keys
        .iter()
        .zip(epochs)
        .any(|(&key, e)| key != 0 && super::super::table_shared::key_epoch(key) != e)
    {
        return Err(NoPeek::Stale(Stale::Other));
    }
    if words[2] >> 30 == 0 && crate::descriptor::entry_frees(words[1]) != frees {
        return Err(NoPeek::Stale(Stale::Other));
    }
    let dev = if target < 0x10000 { 0 } else { dev };
    if super::super::stamp::missing_buffer(target, dev, size, tex) {
        return Err(NoPeek::Stale(Stale::Other));
    }
    Ok(Peek { keys, epochs, volatile, frees, dev, size, word6 })
}

#[inline]
pub(super) fn update_frame(slot: usize, words: [u32; 2], frame: u64) {
    let k = record_key(words[0], words[1]);
    super::prefetch::invalidate_handoff_key(k);
    BLOOD_TLS.with(|cell| {
        if let Some(tls) = cell.borrow_mut().as_deref_mut() {
            let table = &mut tls.memo;
            if !table.update_frame(slot, k, frame)
                && let Some((s, _)) = table.find_hot(k)
            {
                table.update_frame(s, k, frame);
            }
        }
    });
}

#[inline]
pub(super) fn update_at(slot: usize, m: &Memo) {
    let (h, c) = encode(m);
    let k = h.key;
    let cleared_or_grew = BLOOD_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(tls) = guard.as_deref_mut() else {
            return false;
        };
        let table = &mut tls.memo;
        let cap_before = table.capacity();
        let len_before = table.len();
        table.update_at(slot, &h, &c);
        table.capacity() != cap_before || table.len() < len_before
    });
    if cleared_or_grew {
        super::prefetch::clear_handoff();
    } else {
        super::prefetch::invalidate_handoff_key(k);
    }
}

#[inline]
pub(super) fn update_tile(slot: usize, words: [u32; 2], tile: address::Tile) {
    let k = record_key(words[0], words[1]);
    super::prefetch::invalidate_handoff_key(k);
    let (tg, tm) = tile.parts();
    BLOOD_TLS.with(|cell| {
        if let Some(tls) = cell.borrow_mut().as_deref_mut() {
            let table = &mut tls.memo;
            if !table.update_tile(slot, k, tg, tm)
                && let Some((s, _)) = table.find_hot(k)
            {
                table.update_tile(s, k, tg, tm);
            }
        }
    });
}

/// The address of `words` is good at generation `gens` (`address::revalidate_host`).
#[inline]
pub(super) fn update_gens(slot: usize, words: [u32; 2], gens: u64) {
    let k = record_key(words[0], words[1]);
    super::prefetch::invalidate_handoff_key(k);
    BLOOD_TLS.with(|cell| {
        if let Some(tls) = cell.borrow_mut().as_deref_mut() {
            let table = &mut tls.memo;
            if !table.update_gens(slot, k, gens)
                && let Some((s, _)) = table.find_hot(k)
            {
                table.update_gens(s, k, gens);
            }
        }
    });
}

#[inline]
pub(super) fn prefetch_key(words: [u32; 2]) {
    let k = record_key(words[0], words[1]);
    BLOOD_TLS.with(|cell| {
        if let Some(tls) = cell.borrow().as_deref() {
            tls.memo.prefetch_key(k);
        }
    });
}

/// This thread's memo, if it has one yet.
#[inline]
pub(super) fn with_memo(f: impl FnOnce(&BloodStampMemo)) {
    BLOOD_TLS.with(|cell| {
        if let Some(tls) = cell.borrow().as_deref() {
            f(&tls.memo);
        }
    });
}

#[cfg(test)]
#[allow(dead_code)]
pub(in crate::list) fn memory_stats() -> (usize, usize, usize, usize) {
    BLOOD_TLS.with(|cell| match cell.borrow().as_deref() {
        Some(tls) => {
            let t = &tls.memo;
            (t.capacity(), t.len(), t.allocated_bytes(), t.hot_bytes())
        }
        None => (0, 0, 0, 0),
    })
}

struct ScanCtx {
    params: ScanParams,
    dirty_bits_ptr: *const u64,
    tb_ptr: *const u64,
    tb_len: usize,
    since: u64,
    trans_epoch: u32,
    heap_bounds: (u64, u64),
}

#[inline]
fn build_scan_ctx(table_host: u64, n_slots: usize, recording: bool) -> ScanCtx {
    let (dirty_any, dirty_filter, dirty_bits_ptr) = crate::target::dirty_snapshot();
    let (win_base, win_size) = crate::phys::vram_tiles::window_bounds();
    let mut cfg = 0u32;
    if dirty_any {
        cfg |= CFG_DIRTY_ANY;
    }
    if dirty_filter {
        cfg |= CFG_DIRTY_FILTER;
    }
    if super::kind0_enabled() {
        cfg |= CFG_KIND0_ON;
    }
    if super::super::stamp::live_vulkan() {
        cfg |= CFG_LIVE_VULKAN;
    }
    if recording {
        cfg |= CFG_RECORDING;
    }
    if table_host.is_multiple_of(8) {
        cfg |= CFG_TABLE_ALIGNED;
    }
    if super::super::stamp_index::enabled() {
        cfg |= CFG_TRACK_UNINDEXED;
    }
    if crate::resource::title_stamp::fast_enabled() {
        cfg |= CFG_TITLE_FAST;
    }
    let (heap_lo, heap_hi) = super::super::heap_roots::heap_bounds();
    let overlaps = heap_lo < heap_hi
        && table_host < heap_hi
        && table_host.saturating_add((n_slots as u64) * 32) > heap_lo;
    let trans_epoch = if overlaps {
        super::super::heap_transient::epoch()
    } else {
        0
    };
    let (heap_start, heap_end, heap_stride) = if overlaps {
        (heap_lo, heap_hi, 32u64)
    } else {
        (0, 0, 32u64)
    };
    if overlaps && super::super::heap_transient::enabled() {
        cfg |= CFG_TRANS_ON;
    }
    // Take the retire epoch before sampling any address proof.
    let since = super::super::stamp_index::epoch();
    let v5 = super::super::table_stamp_v2::v5::enabled();
    let ((tile_gen, tile_mirrors), cur_gens) = if v5 {
        let tile = address::Tile::begin();
        let pair = tile.map_or((u64::MAX, 0), |t| t.parts());
        let mirrors = tile.map_or_else(|| crate::resource::tables_generation().0, |t| t.parts().1);
        (pair, mirrors.wrapping_add(super::RETIRED_GEN.load(Ordering::Acquire)))
    } else {
        (address::Tile::begin().map_or((u64::MAX, 0), |t| t.parts()), super::gens_now())
    };
    let params = ScanParams {
        tile_gen, tile_mirrors, cur_gens, cur_frame: crate::frame::current(),
        win_base, win_size, table_addr: table_host,
        heap_start, heap_end, heap_stride, cfg_flags: cfg, pad: 0,
    };
    let (tb_ptr, tb_len) = if overlaps {
        (super::super::heap_transient::bits_ptr(), super::super::heap_transient::BITS_WORDS)
    } else {
        (std::ptr::null(), 0)
    };
    ScanCtx {
        params,
        dirty_bits_ptr,
        tb_ptr,
        tb_len,
        since,
        trans_epoch,
        heap_bounds: (heap_lo, heap_hi),
    }
}

#[inline]
fn scan_raced(ctx: &ScanCtx) -> bool {
    (ctx.params.tile_gen != u64::MAX
        && !address::Tile::from_parts(ctx.params.tile_gen, ctx.params.tile_mirrors).current())
        || super::super::stamp_index::epoch() != ctx.since
        || (ctx.params.heap_start != ctx.params.heap_end
            && super::super::heap_transient::epoch() != ctx.trans_epoch)
        || super::super::heap_roots::heap_bounds() != ctx.heap_bounds
}

/// Scans `n_slots` of `table_host` in a single zero-`setjmp` Blood AVX2 pass.
/// Returns `Some(stats)` with `out_slow[..stats.slow_count]` holding slot indices that
/// require Rust slow-path handling, or `None` if no table is initialized yet or an import
/// retire raced the scan.
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable and 4-byte aligned.
#[inline]
#[cfg(test)]
pub(in crate::list) unsafe fn scan_table(
    table_host: u64,
    n_slots: usize,
    out_slow: &mut [u32],
) -> Option<ScanStats> {
    unsafe {
        scan_table_raw(table_host, n_slots, out_slow.as_mut_ptr(), out_slow.len())
    }
}

/// Scans `n_slots` of `table_host` into a possibly uninitialized `out_slow_ptr`.
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable and 4-byte aligned, and
/// `out_slow_ptr` must be valid for writes of at least `out_slow_cap` `u32` elements.
#[inline]
pub(in crate::list) unsafe fn scan_table_raw(
    table_host: u64,
    n_slots: usize,
    out_slow_ptr: *mut u32,
    out_slow_cap: usize,
) -> Option<ScanStats> {
    if n_slots == 0 || n_slots > 256 || out_slow_cap < n_slots {
        return None;
    }
    // SAFETY: the caller guarantees `table_host` readability.
    unsafe { super::ahead::table(table_host, n_slots) };
    let ctx = build_scan_ctx(table_host, n_slots, super::super::table_shared::recording());
    let stats = BLOOD_TLS.with(|cell| {
        let guard = cell.borrow();
        let table = &guard.as_deref()?.memo;
        // SAFETY: static global arrays match exact constants; caller guarantees `table_host` readability.
        unsafe {
            table.scan_batch_raw(
                crate::descriptor::frees_ptr(),
                super::super::table_shared::key_epochs_ptr(),
                ctx.dirty_bits_ptr,
                super::unindexed::unindexed_bits_ptr(),
                ctx.tb_ptr,
                ctx.tb_len,
                table_host as *const u32,
                n_slots,
                &ctx.params,
                out_slow_ptr,
                out_slow_cap,
            )
        }
    })?;
    if scan_raced(&ctx) {
        // An import retired or the heap changed mid-scan: fall back to per-slot path verbatim.
        return None;
    }
    Some(stats)
}

/// Recording-aware batch scanner: validates texture hits inside the single SIMD pass and
/// appends their `(key, epoch, volatile)` records to `table_shared::USED` in one borrow
/// (only if the scan did not race an import/heap change).
///
/// # Safety
/// `table_host..table_host + n_slots * 32` must be readable and 4-byte aligned, and
/// `out_slow_ptr` must be valid for writes of at least `out_slow_cap` `u32` elements.
#[inline]
pub(in crate::list) unsafe fn scan_table_record_raw(
    table_host: u64,
    n_slots: usize,
    out_slow_ptr: *mut u32,
    out_slow_cap: usize,
) -> Option<ScanStats> {
    // SAFETY: caller guarantees `table_host` readability and `out_slow_cap`.
    unsafe { scan_table_record_raw_skip(table_host, n_slots, out_slow_ptr, out_slow_cap, None) }
}

/// [`scan_table_record_raw`], skipping slots whose bit is set in `skip_done` (`(done_bits, first)`).
///
/// # Safety
/// Same as [`scan_table_record_raw`], plus `first + n_slots <= 256` when `skip_done` is `Some`.
#[inline]
pub(in crate::list) unsafe fn scan_table_record_raw_skip(
    table_host: u64,
    n_slots: usize,
    out_slow_ptr: *mut u32,
    out_slow_cap: usize,
    skip_done: Option<(&[u64; 4], usize)>,
) -> Option<ScanStats> {
    if n_slots == 0 || n_slots > 256 || out_slow_cap < n_slots {
        return None;
    }
    let v5 = super::super::table_stamp_v2::v5::enabled();
    if !v5 {
        // SAFETY: the caller guarantees `table_host` readability.
        unsafe { super::ahead::table_skip(table_host, n_slots, skip_done) };
    }
    let ctx = build_scan_ctx(table_host, n_slots, true);
    let use_reval = tile_revalidate_enabled() && ctx.params.tile_gen & 1 == 0;
    let use_frame = frame_inline_enabled();
    let stats = BLOOD_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let tls = guard.as_deref_mut()?;
        let table = &mut tls.memo;
        if v5 {
            // SAFETY: single fused TLS borrow; caller guarantees `table_host` readability.
            unsafe { super::ahead::table_skip_memo(table, table_host, n_slots, skip_done) };
        }
        let tex_buf = &mut tls.tex_scratch;
        let renew_buf = &mut tls.renew_scratch;
        let reval_tile = |target: u64, size: u64, dev: u64| {
            crate::phys::vram_tiles::device_address_for(target, size) == Some(dev)
        };
        let renew_frame = |h: &StampHot, c: &StampCold, cur_frame: u64| {
            let keys = [c.key0 as usize, c.key1 as usize];
            let volatile = (h.flags & FLAG_VOLATILE) != 0;
            let refreshed = {
                #[cfg(test)]
                {
                    if super::TEST_REFRESH.with(Cell::get).is_some() || super::TEST_TOUCH.with(Cell::get).is_some() {
                        super::refresh_keys(volatile, keys)
                    } else {
                        super::super::table_shared::coalesce_v6::refresh_keys_coalesced(
                            volatile, keys, [h.epoch0, h.epoch1], cur_frame,
                        )
                        .unwrap_or_else(|| super::refresh_keys(volatile, keys))
                    }
                }
                #[cfg(not(test))]
                {
                    super::super::table_shared::coalesce_v6::refresh_keys_coalesced(
                        volatile, keys, [h.epoch0, h.epoch1], cur_frame,
                    )
                    .unwrap_or_else(|| super::refresh_keys(volatile, keys))
                }
            };
            if refreshed {
                FrameRenewal::Refresh
            } else if super::frame_share::matches_shared_raw(
                [h.key as u32, (h.key >> 32) as u32], cur_frame, h.frees, keys,
                [h.epoch0, h.epoch1], (h.flags & FLAG_HAS_TARGET) != 0, h.target, h.dev,
                h.gens, h.size, h.word6, volatile, c.tex, c.owner_note, c.full,
            ) {
                FrameRenewal::Shared
            } else {
                FrameRenewal::None
            }
        };
        // SAFETY: static global arrays match exact constants; caller guarantees `table_host` readability.
        let (stats, v3_noted) = unsafe {
            v5::scan_record_dispatch_v5(
                table, crate::descriptor::frees_ptr(), super::super::table_shared::key_epochs_ptr(),
                ctx.dirty_bits_ptr, super::unindexed::unindexed_bits_ptr(), ctx.tb_ptr, ctx.tb_len,
                table_host as *const u32, n_slots, &ctx.params, out_slow_ptr, out_slow_cap,
                tex_buf.as_mut_ptr(), tex_buf.len(), renew_buf.as_mut_ptr(), renew_buf.len(),
                skip_done, use_reval, reval_tile, use_frame, renew_frame,
                super::super::table_stamp_v2::enabled(),
                |h: &StampHot, c: &StampCold| {
                    address::renew_scoped_batch_at(
                        h.target, h.size, c.full, h.dev, h.gens,
                        (h.flags & FLAG_HAS_KEYS) != 0, ctx.params.cur_frame, ctx.params.tile_gen,
                    )
                },
            )
        };
        let stats = stats?;
        if scan_raced(&ctx) {
            return None;
        }
        if stats.renew_count != 0 {
            let shared_on = super::shared::enabled();
            for &entry in &renew_buf[..stats.renew_count] {
                let slot = (entry & RENEW_SLOT_MASK) as usize;
                if (entry & RENEW_TILE) != 0 {
                    table.set_cold_tile_gen(slot, ctx.params.tile_gen);
                } else if (entry & RENEW_GENS) != 0 {
                    table.set_hot_gens(slot, ctx.params.cur_gens);
                    if !v3_noted && let Some((h, _)) = table.get_hot_cold(slot) {
                        crate::placement::note_stamp(false, u64::from(h.size));
                    }
                } else if (entry & RENEW_FRAME_REFRESH) != 0 {
                    table.set_hot_frame(slot, ctx.params.cur_frame);
                    if shared_on && let Some((h, c)) = table.get_hot_cold(slot) {
                        let key = [h.key as u32, (h.key >> 32) as u32];
                        let epochs = [h.epoch0, h.epoch1];
                        if super::super::table_shared::coalesce_v6::should_put_shared(
                            key, ctx.params.cur_frame, h.frees, epochs, h.size, c.full, h.dev,
                        ) {
                            if !v5 || !super::shared::matches_current(key, ctx.params.cur_frame, h.frees, epochs, h.dev, h.size, c.full) {
                                super::shared::put(&decode(h, c));
                            }
                            super::super::table_shared::coalesce_v6::note_shared_sent(
                                key, ctx.params.cur_frame, h.frees, epochs, h.size, c.full, h.dev,
                            );
                        }
                    }
                } else if (entry & RENEW_FRAME_SHARED) != 0 {
                    table.set_hot_frame(slot, ctx.params.cur_frame);
                    if shared_on && let Some((h, c)) = table.get_hot_cold(slot) {
                        let key = [h.key as u32, (h.key >> 32) as u32];
                        super::super::table_shared::coalesce_v6::note_shared_sent(
                            key, ctx.params.cur_frame, h.frees, [h.epoch0, h.epoch1], h.size, c.full, h.dev,
                        );
                    }
                }
            }
        }
        if stats.tex_count != 0 {
            super::super::table_shared::note_texture_batch(&tex_buf[..stats.tex_count]);
        }
        Some(stats)
    })?;
    Some(stats)
}

#[inline]
pub(in crate::list) fn note_batch_hits(
    hits: u64,
    kind0_hits: u64,
    tile_revalidated: u64,
    retire_scoped: u64,
    frame_refreshed: u64,
    frame_shared: u64,
) {
    if hits != 0 {
        super::count_add(super::C::Unwritten, hits as u32);
        super::count_add(super::C::Hit, hits as u32);
    }
    if kind0_hits != 0 {
        super::count_add(super::C::Kind0Hit, kind0_hits as u32);
    }
    if tile_revalidated != 0 {
        super::count_add(super::C::TileRevalidated, tile_revalidated as u32);
    }
    if retire_scoped != 0 {
        super::count_add(super::C::RetireScoped, retire_scoped as u32);
    }
    if frame_refreshed != 0 {
        super::count_add(super::C::Refreshed, frame_refreshed as u32);
    }
    if frame_shared != 0 {
        super::count_add(super::C::FrameShared, frame_shared as u32);
    }
}
