//! Blood AVX2 compact hot/cold 16-way SwissMap backend for [`super`] and
//! `table_cache::stamp_table_with`.
//!
//! Enabled by default (`VICTORY_BLOOD_STAMP_MEMO=0` disables for A/B runs).

use std::cell::{OnceCell, RefCell};
#[cfg(test)]
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use victory_blood::stamp_memo::{
    BloodStampMemo, CFG_DIRTY_ANY, CFG_DIRTY_FILTER, CFG_KIND0_ON, CFG_LIVE_VULKAN,
    CFG_RECORDING, CFG_TABLE_ALIGNED, CFG_TRACK_UNINDEXED, CFG_TRANS_ON, FLAG_HAS_KEY1,
    FLAG_HAS_KEYS, FLAG_HAS_OWNER, FLAG_HAS_TARGET, FLAG_HAS_TILE, FLAG_KIND0, FLAG_TEX_NZ,
    FLAG_VOLATILE, RecordedTex, ScanParams, ScanStats, StampCold, StampHot, record_key,
};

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

fn alloc_tex_scratch() -> RefCell<Box<[RecordedTex]>> {
    RefCell::new(vec![RecordedTex::default(); TEX_SCRATCH_LEN].into_boxed_slice())
}

thread_local! {
    static BLOOD_MEMO: RefCell<Option<BloodStampMemo>> = const { RefCell::new(None) };
    /// Heap-boxed 8 KiB scratch buffer for `scan_batch_record_raw` (tiny in `PT_TLS`).
    static TEX_SCRATCH: OnceCell<RefCell<Box<[RecordedTex]>>> = const { OnceCell::new() };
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
    BLOOD_MEMO.with(|m| *m.borrow_mut() = None);
    super::prefetch::clear_handoff();
}

#[inline]
pub(super) fn put(m: &Memo) {
    let (h, c) = encode(m);
    let k = h.key;
    let cleared_or_grew = BLOOD_MEMO.with(|cell| {
        let mut guard = cell.borrow_mut();
        let table = guard.get_or_insert_with(new_memo);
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
    BLOOD_MEMO.with(|cell| {
        let guard = cell.borrow();
        let table = guard.as_ref()?;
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
        BLOOD_MEMO.with(|cell| {
            let guard = cell.borrow();
            let table = guard.as_ref()?;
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
    BLOOD_MEMO.with(|cell| {
        if let Some(table) = cell.borrow_mut().as_mut() {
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
    let cleared_or_grew = BLOOD_MEMO.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(table) = guard.as_mut() else {
            return false;
        };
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
    BLOOD_MEMO.with(|cell| {
        if let Some(table) = cell.borrow_mut().as_mut() {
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
    BLOOD_MEMO.with(|cell| {
        if let Some(table) = cell.borrow_mut().as_mut()
            && !table.update_gens(slot, k, gens)
            && let Some((s, _)) = table.find_hot(k)
        {
            table.update_gens(s, k, gens);
        }
    });
}

#[inline]
pub(super) fn prefetch_key(words: [u32; 2]) {
    let k = record_key(words[0], words[1]);
    BLOOD_MEMO.with(|cell| {
        if let Some(table) = cell.borrow().as_ref() {
            table.prefetch_key(k);
        }
    });
}

#[cfg(test)]
#[allow(dead_code)]
pub(in crate::list) fn memory_stats() -> (usize, usize, usize, usize) {
    BLOOD_MEMO.with(|cell| match cell.borrow().as_ref() {
        Some(t) => (t.capacity(), t.len(), t.allocated_bytes(), t.hot_bytes()),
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
    let (heap_lo, heap_hi) = super::super::heap_roots::heap_bounds();
    let trans_epoch = super::super::heap_transient::epoch();
    let overlaps = heap_lo < heap_hi
        && table_host < heap_hi
        && table_host.saturating_add((n_slots as u64) * 32) > heap_lo;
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
    let (tile_gen, tile_mirrors) = address::Tile::begin().map_or((u64::MAX, 0), |t| t.parts());
    let params = ScanParams {
        tile_gen,
        tile_mirrors,
        cur_gens: super::gens_now(),
        cur_frame: crate::frame::current(),
        win_base,
        win_size,
        table_addr: table_host,
        heap_start,
        heap_end,
        heap_stride,
        cfg_flags: cfg,
        pad: 0,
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
        || super::super::heap_transient::epoch() != ctx.trans_epoch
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
    let ctx = build_scan_ctx(table_host, n_slots, super::super::table_shared::recording());
    let stats = BLOOD_MEMO.with(|cell| {
        let guard = cell.borrow();
        let table = guard.as_ref()?;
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
    if n_slots == 0 || n_slots > 256 || out_slow_cap < n_slots {
        return None;
    }
    let ctx = build_scan_ctx(table_host, n_slots, true);
    let use_reval = tile_revalidate_enabled() && ctx.params.tile_gen & 1 == 0;
    let mut renew_slots = std::mem::MaybeUninit::<[u32; 256]>::uninit();
    let renew_ptr = renew_slots.as_mut_ptr().cast::<u32>();
    let mut reval_fn = |target: u64, size: u64, dev: u64| {
        crate::phys::vram_tiles::device_address_for(target, size) == Some(dev)
    };
    let stats = BLOOD_MEMO.with(|cell| {
        let mut guard = cell.borrow_mut();
        let table = guard.as_mut()?;
        TEX_SCRATCH.with(|s| {
            let mut tex_buf = s.get_or_init(alloc_tex_scratch).borrow_mut();
            // SAFETY: static global arrays match exact constants; caller guarantees `table_host` readability.
            let stats = unsafe {
                table.scan_batch_record_reval_raw(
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
                    tex_buf.as_mut_ptr(),
                    tex_buf.len(),
                    renew_ptr,
                    256,
                    if use_reval { Some(&mut reval_fn) } else { None },
                )
            }?;
            if scan_raced(&ctx) {
                return None;
            }
            if stats.tile_revalidated != 0 {
                // SAFETY: `stats.tile_revalidated <= out_renew_cap (256)` entries initialized by scanner.
                let renewed = unsafe {
                    std::slice::from_raw_parts(renew_ptr, stats.tile_revalidated as usize)
                };
                for &slot in renewed {
                    table.set_cold_tile_gen(slot as usize, ctx.params.tile_gen);
                }
            }
            if stats.tex_count != 0 {
                super::super::table_shared::note_texture_batch(&tex_buf[..stats.tex_count]);
            }
            Some(stats)
        })
    })?;
    Some(stats)
}

#[inline]
pub(in crate::list) fn note_batch_hits(hits: u64, kind0_hits: u64, tile_revalidated: u64) {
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
}
