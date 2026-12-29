//! `VICTORY_EI_DISPATCH_V2=1` (accepts `1|on|true`, default OFF, runtime, no warm):
//! delta/coalescing fast path for `ExecuteIndirect` and `Dispatch` recording.
//!
//! 1. **Indirect span memo (`resolve_spans`)**: lazily allocated 128-entry direct-mapped TLS
//!    cache plus a single `last` interior sub-span entry, validated by `(stamp_memo::gens_now(),
//!    vram_tiles::generation())` (even) and `!coherent::observing()`, storing only non-tile
//!    spans (`!owns && !window_buffer`) — the same validity contract as `resource::span_memo`.
//!    Hits bypass `span_memo`, `device_span_for`, and `vram_tiles::keep_whole`'s lease/memo
//!    lookup while still calling `vram_shadow::check_view`. Colocated 4-byte-aligned counters
//!    reuse `args` via `roots::reuse_count_span`.
//! 2. **Coalesced indirect-dispatch runs (`push_dispatch_indirect_run`)**: calls
//!    `dispatch_hint::hint_run_v2` once per run instead of `max` separate `hint()` calls,
//!    resolving `bound_shard`, root tables, and `writes` once and splicing each command's
//!    `(address + i * stride, 12)` into `reads` via [`with_args_access`] (zero-alloc when
//!    `reads_unknown` or already covered; `writes` `Arc` is always shared).
//! 3. **Lock-free versioned `BoundShard` TLS cache (`BoundCache`)**: used by
//!    `dispatch_hint::hint_v2` and `hint_run_v2` to eliminate per-dispatch `bound_shard` mutex
//!    locks and `FxHashMap` lookups on consecutive same-pipeline dispatches.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use smallvec::SmallVec;
use victory_vulkan::stream::Command;

use crate::list::{This, ei_phase, record, roots, stamp_memo, state, vulkan};

static ON: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

/// Parses a `VICTORY_EI_DISPATCH_V2` env value (default OFF; accepts `1|on|true`).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init() -> bool {
    let on = parse_flag(std::env::var("VICTORY_EI_DISPATCH_V2").ok().as_deref());
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_EI_DISPATCH_V2=1` is enabled (default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cfg(test)]
pub(crate) fn force_for_test(on: Option<bool>) {
    TEST_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Relaxed,
    );
}

// ---------------------------------------------------------------------------
// Indirect span memo (non-tile spans only, exact `span_memo` validity pair)
// ---------------------------------------------------------------------------

const SPAN_SLOTS: usize = 128;
const SPAN_SHIFT: u32 = 64 - 7;

#[derive(Clone, Copy, Default)]
struct SpanEntry {
    /// 0 = empty sentinel.
    address: u64,
    size: u64,
    gens: u64,
    tiles: u64,
    value: (u64, u64, u64),
}

struct SpanCache {
    last: SpanEntry,
    table: Option<Box<[SpanEntry; SPAN_SLOTS]>>,
}

impl SpanCache {
    const fn new() -> Self {
        Self {
            last: SpanEntry { address: 0, size: 0, gens: 0, tiles: 0, value: (0, 0, 0) },
            table: None,
        }
    }

    #[inline]
    fn slot(address: u64) -> usize {
        ((address >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> SPAN_SHIFT) as usize
    }

    /// Checks `last` (exact or interior sub-span) and then the direct-mapped table.
    #[inline]
    fn get(&self, address: u64, size: u64, gens: u64, tiles: u64) -> Option<(u64, u64, u64)> {
        let l = &self.last;
        if l.address != 0 && l.gens == gens && l.tiles == tiles {
            if l.address == address && l.size == size {
                return Some(l.value);
            }
            if let Some(delta) = address.checked_sub(l.address)
                && delta.checked_add(size).is_some_and(|end| end <= l.size)
                && l.value.2 >= delta.saturating_add(size)
            {
                let off = l.value.1.checked_add(delta)?;
                if off % 4 == 0 {
                    return Some((l.value.0, off, l.value.2 - delta));
                }
            }
        }
        let tbl = self.table.as_deref()?;
        let e = &tbl[Self::slot(address)];
        (e.address == address && e.size == size && e.gens == gens && e.tiles == tiles)
            .then_some(e.value)
    }

    #[inline]
    fn put(&mut self, address: u64, size: u64, gens: u64, tiles: u64, value: (u64, u64, u64)) {
        let entry = SpanEntry { address, size, gens, tiles, value };
        self.last = entry;
        let tbl = self
            .table
            .get_or_insert_with(|| Box::new([SpanEntry::default(); SPAN_SLOTS]));
        tbl[Self::slot(address)] = entry;
    }
}

thread_local! {
    static SPAN_CACHE: RefCell<SpanCache> = const { RefCell::new(SpanCache::new()) };
}

#[inline]
fn resolve_single_span(
    address: u64,
    size: u64,
    gens: u64,
    tiles: u64,
    allow_memo: bool,
    run_keep_whole: bool,
) -> Option<(u64, u64, u64)> {
    if allow_memo {
        let hit = SPAN_CACHE.with_borrow(|c| c.get(address, size, gens, tiles));
        if let Some(span) = hit {
            if run_keep_whole {
                // Preserves `vram_shadow::check_view` straddle protection without re-entering
                // `vram_tiles::keep_whole`'s lease/memo lookup on a verified non-tile range.
                crate::phys::vram_shadow::check_view(address, size);
            }
            return Some(span);
        }
    }
    if run_keep_whole {
        crate::phys::vram_tiles::keep_whole(address, size);
    }
    let span = crate::resource::device_span_for(address, size)?;
    if span.1 % 4 != 0 || span.2 < size {
        return None;
    }
    if allow_memo
        && address != 0
        && !crate::phys::vram_tiles::window_buffer(span.0)
        && !crate::phys::vram_tiles::owns(address, size)
        && stamp_memo::gens_now() == gens
        && crate::phys::vram_tiles::generation() == tiles
    {
        SPAN_CACHE.with_borrow_mut(|c| c.put(address, size, gens, tiles, span));
    }
    Some(span)
}

/// Resolves `(args_span, count_span)` for `execute_indirect` using the per-thread span memo
/// and colocated counter reuse. Returns `None` if either span cannot be resolved or aligned.
#[inline]
pub(in crate::list) fn resolve_spans(
    address: u64,
    needed: u64,
    counter: Option<u64>,
) -> Option<((u64, u64, u64), Option<(u64, u64, u64)>)> {
    let gens = stamp_memo::gens_now();
    let tiles = crate::phys::vram_tiles::generation();
    let observing = crate::phys::vram_tiles::coherent::observing();
    let allow_memo = !observing && (tiles & 1 == 0);
    let args = resolve_single_span(address, needed, gens, tiles, allow_memo, true)?;
    let count_span = match counter {
        Some(addr) => {
            let reused = if !observing {
                roots::reuse_count_span(address, needed, args, addr)
            } else {
                None
            };
            let span = match reused {
                Some(s) => s,
                None => resolve_single_span(addr, 4, gens, tiles, allow_memo, false)?,
            };
            Some(span)
        }
        None => None,
    };
    Some((args, count_span))
}

#[cfg(test)]
pub(in crate::list) fn clear_span_cache_for_test() {
    SPAN_CACHE.with_borrow_mut(|c| {
        c.last = SpanEntry::default();
        c.table = None;
    });
}

// ---------------------------------------------------------------------------
// Fast-path entrypoints called from `record_call.rs`
// ---------------------------------------------------------------------------

/// `Dispatch(x, y, z)` fast path under `VICTORY_EI_DISPATCH_V2=1`.
pub(super) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if crate::compute_hooks::dead(this as usize) {
        return;
    }
    crate::compute_hooks::run(this as usize, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HOOKS);
    let sets = state::flush_roots_cmd(this, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_ROOTS);
    let hint = crate::dispatch_hint::hint_v2(this as usize, None, sets.is_some());
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HINT);
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets {
            stream.push(sets);
        }
        if let Some(hint) = hint {
            stream.push(hint);
        }
        stream.push(Command::Dispatch { x, y, z });
    }
    crate::ambient_gi::after_dispatch(this, x, y, z);
    crate::img_dump::after_work(this, true, record);
}

/// Pushes a multi-dispatch indirect run resolving `dispatch_hint` ONCE per run.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_dispatch_indirect_run(
    this: This,
    sets: Option<Command>,
    buf: u64,
    base_offset: u64,
    address: u64,
    stride: u32,
    max: u32,
) {
    use victory_vulkan::stream::handles::buffer;
    if max == 0 {
        return;
    }
    let mut hints: SmallVec<[Option<Command>; 4]> = SmallVec::with_capacity(max as usize);
    crate::dispatch_hint::hint_run_v2(this as usize, address, stride, max, &mut hints);
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets {
            stream.push(sets);
        }
        for (i, hint) in hints.into_iter().enumerate() {
            let off = (i as u64) * u64::from(stride);
            if let Some(hint) = hint {
                stream.push(hint);
            }
            stream.push(Command::DispatchIndirect {
                buffer: buffer(buf),
                offset: base_offset + off,
            });
        }
    }
}

/// `ExecuteIndirect` fast path for `kind == 2 | 105` (compute dispatch) when `max == 1` or `max > 1`.
pub(super) fn execute_indirect_dispatch(
    this: This,
    address: u64,
    stride: u32,
    max: u32,
    args: (u64, u64, u64),
) {
    use victory_vulkan::stream::handles::buffer;
    let sets = state::flush_roots_cmd(this, true);
    ei_phase::mark(ei_phase::Phase::Flush);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
    if max == 1 {
        let hint = crate::dispatch_hint::hint_v2(this as usize, Some(address), sets.is_some());
        if let Some(mut list) = vulkan(this) {
            let stream = list.stream_mut();
            if let Some(sets) = sets {
                stream.push(sets);
            }
            if let Some(hint) = hint {
                stream.push(hint);
            }
            stream.push(Command::DispatchIndirect {
                buffer: buffer(args.0),
                offset: args.1,
            });
        }
    } else {
        push_dispatch_indirect_run(this, sets, args.0, args.1, address, stride, max);
    }
    crate::ambient_gi::after_dispatch(this, 1, 1, 1);
}

#[cfg(test)]
#[path = "record_call_v2_tests.rs"]
mod tests;
