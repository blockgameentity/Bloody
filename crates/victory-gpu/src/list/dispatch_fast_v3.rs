//! `VICTORY_DISPATCH_FAST_V3=1` (accepts `1|on|true`, trimmed ASCII case-insensitive;
//! default OFF; runtime switch, no shader cache key change).
//!
//! Eliminates remaining per-call overhead on `execute_indirect`, `dispatch`, `draw`,
//! `draw_indexed`, and `draw_mesh_tasks` on top of `VICTORY_EI_DISPATCH_V2=1` and
//! `VICTORY_HOOKS_SLIM_V2=1` while maintaining 100% behavioral/visibility parity:
//!
//! 1. **Epoch-validated `ArgsNoteCacheV3` (`note_args_pair`)**:
//!    - When `!vram_shadow::counters::armed()`, delegates straight to
//!      `vram_shadow::args::note` (~2 ns).
//!    - When `counters::armed()` IS true (steady state in live runs: `837k+` noted args in
//!      `r200-w7-rt-safe`), skips redundant `vram_shadow::args::note` calls
//!      (`EytzRanges::overlaps_one`, `SLOTS.may_differ`, contended global `NOTES.write()`
//!      `RwLock`, `clock_gettime`, and `args_split` `RwLock`) for repeated
//!      `(buf, offset, address, len, stride, count)` within the same
//!      `(frame, gens, tiles, shadow_seq, watch_ptr, watch_names)`.
//!    - `watch_names` (`Watch::names()`) prevents ABA on `Arc::as_ptr(&watch)`. Refreshes
//!      every frame so `LAST_MS` (10 s) and `args_split::last_ms` (30 s) stay current.
//!    - Single TLS borrow and single `Watch` guard load shared across both argument and
//!      optional count-word notes; `stable_shadow_seq()` runs only on cache miss.
//! 2. **Cached `HINT_ACTIVE`**:
//!    - Skips `dispatch_hint::hint_v2` / `hint_run_v2` completely when neither `precise` clamp
//!      nor `barrier_ranges` is enabled.
//! 3. **Single-lock `draw` / `draw_indexed` / `draw_mesh_tasks`**:
//!    - Uses `flush_roots_cmd` + `repair_pending_bind_v3` + a single `list.vulkan.lock()`
//!      instead of locking `list.vulkan` twice on dirty roots.
//! 4. **Reuses `record_call::v2::resolve_spans`**:
//!    - Measured 9.1 ns vs 13.4 ns for a separate `pub_seq`-gated duplicate cache on a
//!      pinned core, so V3 keeps V2's verified span cache directly.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_vulkan::stream::Command;
use victory_vulkan::stream::handles::buffer;

use crate::list::{This, ei_phase, note_policy_draw, record, record_call, stamp_memo, state, vulkan};

static ON: AtomicU8 = AtomicU8::new(0);
#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

/// Parses a `VICTORY_DISPATCH_FAST_V3` env value (default OFF; accepts `1|on|true`).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true"))
}

#[cold]
fn init() -> bool {
    let on = parse_flag(std::env::var("VICTORY_DISPATCH_FAST_V3").ok().as_deref());
    ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_DISPATCH_FAST_V3=1` is enabled (default OFF).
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
    TEST_FORCE.store(match on { Some(true) => 1, Some(false) => 2, None => 0 }, Relaxed);
}

// ---------------------------------------------------------------------------
// Cached immutable hint-active flag
// ---------------------------------------------------------------------------

const HINT_INIT: u8 = 1;
const HINT_ON: u8 = 2;
static HINT_ACTIVE: AtomicU8 = AtomicU8::new(0);

#[inline]
fn hint_active() -> bool {
    let v = HINT_ACTIVE.load(Relaxed);
    if v != 0 { (v & HINT_ON) != 0 } else { init_hint_active() }
}

#[cold]
fn init_hint_active() -> bool {
    let on = (victory_vulkan::indirect_clamp::enabled()
        && victory_vulkan::indirect_clamp::barriers() == victory_vulkan::indirect_clamp::Barriers::Precise)
        || victory_vulkan::barrier_ranges::active_mode() != victory_vulkan::barrier_ranges::Mode::Off
        || victory_vulkan::barrier_ranges::disjoint_elide_enabled();
    HINT_ACTIVE.store(HINT_INIT | if on { HINT_ON } else { 0 }, Relaxed);
    on
}

// ---------------------------------------------------------------------------
// Epoch-validated vram_shadow::args::note memo (zero extra cost when !armed)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(in crate::list) struct Epoch {
    gens: u64,
    tiles: u64,
    shadow_seq: u64,
}

impl Epoch {
    #[inline]
    pub(in crate::list) fn now() -> Self {
        Self {
            gens: stamp_memo::gens_now(),
            tiles: crate::phys::vram_tiles::generation(),
            shadow_seq: crate::phys::vram_shadow::pub_seq(),
        }
    }
}

#[inline]
fn stable_shadow_seq(before: u64) -> bool {
    crate::phys::vram_shadow::pub_done_seq() == before
        && crate::phys::vram_shadow::pub_seq() == before
}

const ARGS_SLOTS: usize = 32;
const ARGS_MASK: usize = ARGS_SLOTS - 1;

/// Compact per-entry key (40 bytes vs 96 bytes previously: shared epoch hoisted to cache header,
/// `(stride, count)` packed into one `u64`). `buf == 0` is the empty sentinel.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ArgsNoteKey {
    buf: u64,
    offset: u64,
    address: u64,
    len: u64,
    stride_count: u64,
}

impl ArgsNoteKey {
    const EMPTY: Self = Self { buf: 0, offset: 0, address: 0, len: 0, stride_count: 0 };

    #[inline]
    fn make(buf: u64, offset: u64, address: u64, len: u64, stride: u64, count: u32) -> Option<Self> {
        if buf == 0 || stride > u32::MAX as u64 {
            return None;
        }
        Some(Self {
            buf,
            offset,
            address,
            len,
            stride_count: stride | (u64::from(count) << 32),
        })
    }

    #[inline]
    fn slot(&self) -> usize {
        let h = self.buf.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self.offset.rotate_left(17)
            ^ self.address.rotate_left(33);
        (h.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 59) as usize & ARGS_MASK
    }
}

/// Zero-`RefCell`, epoch-hoisted TLS cache with split `last_args`/`last_ctr` slots so counted
/// indirect draws never evict their own argument record from the MRU slot.
struct ArgsNoteCache {
    frame: Cell<u64>,
    gens: Cell<u64>,
    tiles: Cell<u64>,
    shadow_seq: Cell<u64>,
    watch_ptr: Cell<usize>,
    watch_names: Cell<u64>,
    last_args: Cell<ArgsNoteKey>,
    last_ctr: Cell<ArgsNoteKey>,
    slots: [Cell<ArgsNoteKey>; ARGS_SLOTS],
}

impl ArgsNoteCache {
    const fn new() -> Self {
        Self {
            frame: Cell::new(u64::MAX),
            gens: Cell::new(u64::MAX),
            tiles: Cell::new(u64::MAX),
            shadow_seq: Cell::new(u64::MAX),
            watch_ptr: Cell::new(0),
            watch_names: Cell::new(0),
            last_args: Cell::new(ArgsNoteKey::EMPTY),
            last_ctr: Cell::new(ArgsNoteKey::EMPTY),
            slots: [const { Cell::new(ArgsNoteKey::EMPTY) }; ARGS_SLOTS],
        }
    }

    #[inline]
    fn epoch_matches(&self, frame: u64, ep: Epoch, watch_ptr: usize, watch_names: u64) -> bool {
        self.frame.get() == frame
            && self.gens.get() == ep.gens
            && self.tiles.get() == ep.tiles
            && self.shadow_seq.get() == ep.shadow_seq
            && self.watch_ptr.get() == watch_ptr
            && self.watch_names.get() == watch_names
    }

    #[inline]
    fn reset_epoch(&self, frame: u64, ep: Epoch, watch_ptr: usize, watch_names: u64) {
        self.frame.set(frame);
        self.gens.set(ep.gens);
        self.tiles.set(ep.tiles);
        self.shadow_seq.set(ep.shadow_seq);
        self.watch_ptr.set(watch_ptr);
        self.watch_names.set(watch_names);
        self.last_args.set(ArgsNoteKey::EMPTY);
        self.last_ctr.set(ArgsNoteKey::EMPTY);
        for s in &self.slots {
            s.set(ArgsNoteKey::EMPTY);
        }
    }

    #[inline]
    fn hit_one(&self, key: ArgsNoteKey, is_ctr: bool) -> bool {
        let last = if is_ctr { &self.last_ctr } else { &self.last_args };
        if last.get() == key {
            return true;
        }
        let s = self.slots[key.slot()].get();
        if s == key {
            last.set(key);
            return true;
        }
        false
    }

    #[inline]
    fn put(&self, key: ArgsNoteKey, frame: u64, ep: Epoch, watch_ptr: usize, watch_names: u64, is_ctr: bool) {
        if !self.epoch_matches(frame, ep, watch_ptr, watch_names) {
            self.reset_epoch(frame, ep, watch_ptr, watch_names);
        }
        self.slots[key.slot()].set(key);
        if is_ctr {
            self.last_ctr.set(key);
        } else {
            self.last_args.set(key);
        }
    }

    #[cfg(test)]
    fn clear(&self) {
        self.reset_epoch(
            u64::MAX,
            Epoch { gens: u64::MAX, tiles: u64::MAX, shadow_seq: u64::MAX },
            0,
            0,
        );
    }
}

thread_local! {
    static ARGS_NOTE_CACHE: ArgsNoteCache = const { ArgsNoteCache::new() };
}

/// Resolves `(args_span, count_span)` via V2's verified span cache (fastest measured path).
#[inline]
pub(in crate::list) fn resolve_spans(
    address: u64,
    needed: u64,
    counter: Option<u64>,
) -> Option<((u64, u64, u64), Option<(u64, u64, u64)>, Epoch)> {
    let (args, count_span) = record_call::v2::resolve_spans(address, needed, counter)?;
    Some((args, count_span, Epoch { gens: 0, tiles: 0, shadow_seq: 0 }))
}

/// Calls `vram_shadow::args::note` for indirect args (and optional counter).
/// Single fast `!counters::armed()` exit; when armed, checks both args and counter under
/// one TLS borrow and one `Watch` guard load, calling `stable_shadow_seq()` only on miss.
#[inline]
pub(in crate::list) fn note_args_pair(
    args_place: (u64, u64),
    address: u64,
    bytes: u64,
    stride: u64,
    records: u32,
    counter: Option<(u64, (u64, u64, u64))>,
    _ep: Epoch,
) {
    if !crate::phys::vram_shadow::counters::armed() {
        crate::phys::vram_shadow::args::note(args_place, address, bytes, stride, records);
        if let Some((at, span)) = counter {
            crate::phys::vram_shadow::args::note((span.0, span.1), at, 4, 0, 1);
        }
        return;
    }
    let ep = Epoch::now();
    let frame = crate::frame::current();
    let watch = crate::phys::vram_shadow::counters::watching();
    let (watch_ptr, watch_names) = (Arc::as_ptr(&watch) as usize, watch.names());
    drop(watch);
    let args_key = ArgsNoteKey::make(args_place.0, args_place.1, address, bytes, stride, records);
    let ctr_key = counter.and_then(|(at, span)| ArgsNoteKey::make(span.0, span.1, at, 4, 0, 1));
    let tiles_even = ep.tiles & 1 == 0;

    let (args_hit, ctr_hit) = if tiles_even {
        ARGS_NOTE_CACHE.with(|c| {
            if !c.epoch_matches(frame, ep, watch_ptr, watch_names) {
                c.reset_epoch(frame, ep, watch_ptr, watch_names);
                return (false, counter.is_none());
            }
            let ah = args_key.is_some_and(|k| c.hit_one(k, false));
            let ch = match counter {
                Some(_) => ctr_key.is_some_and(|k| c.hit_one(k, true)),
                None => true,
            };
            (ah, ch)
        })
    } else {
        (false, counter.is_none())
    };
    if args_hit && ctr_hit {
        return;
    }
    let still_stable = tiles_even
        && stable_shadow_seq(ep.shadow_seq)
        && stamp_memo::gens_now() == ep.gens
        && crate::phys::vram_tiles::generation() == ep.tiles;
    if !args_hit {
        crate::phys::vram_shadow::args::note(args_place, address, bytes, stride, records);
        if still_stable
            && let Some(k) = args_key
            && crate::phys::vram_shadow::pub_seq() == ep.shadow_seq
        {
            ARGS_NOTE_CACHE.with(|c| c.put(k, frame, ep, watch_ptr, watch_names, false));
        }
    }
    if !ctr_hit
        && let Some((at, span)) = counter
    {
        crate::phys::vram_shadow::args::note((span.0, span.1), at, 4, 0, 1);
        if still_stable
            && let Some(k) = ctr_key
            && crate::phys::vram_shadow::pub_seq() == ep.shadow_seq
        {
            ARGS_NOTE_CACHE.with(|c| c.put(k, frame, ep, watch_ptr, watch_names, true));
        }
    }
}

// ---------------------------------------------------------------------------
// Fast-path entrypoints
// ---------------------------------------------------------------------------

/// `Dispatch(x, y, z)` fast path under `VICTORY_DISPATCH_FAST_V3=1`.
pub(in crate::list) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if crate::compute_hooks::dead(this as usize) { return; }
    crate::compute_hooks::run(this as usize, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HOOKS);
    let sets = state::flush_roots_cmd(this, true);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_ROOTS);
    let hint = hint_active().then(|| crate::dispatch_hint::hint_v2(this as usize, None, sets.is_some())).flatten();
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HINT);
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets { stream.push(sets); }
        if let Some(hint) = hint { stream.push(hint); }
        stream.push(Command::Dispatch { x, y, z });
    }
    crate::ambient_gi::after_dispatch(this, x, y, z);
    crate::img_dump::after_work(this, true, record);
}

/// Pushes a multi-dispatch indirect run skipping `dispatch_hint` entirely when `!hint_active()`.
pub(in crate::list) fn push_dispatch_indirect_run(
    this: This,
    sets: Option<Command>,
    buf: u64,
    base_offset: u64,
    address: u64,
    stride: u32,
    max: u32,
) {
    if max == 0 { return; }
    if !hint_active() {
        if let Some(mut list) = vulkan(this) {
            let stream = list.stream_mut();
            if let Some(sets) = sets { stream.push(sets); }
            let (b, s) = (buffer(buf), u64::from(stride));
            for i in 0..u64::from(max) {
                stream.push(Command::DispatchIndirect { buffer: b, offset: base_offset + i * s });
            }
        }
        return;
    }
    let mut hints: smallvec::SmallVec<[Option<Command>; 4]> = smallvec::SmallVec::with_capacity(max.min(4) as usize);
    crate::dispatch_hint::hint_run_v2(this as usize, address, stride, max, &mut hints);
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if let Some(sets) = sets { stream.push(sets); }
        let (b, s) = (buffer(buf), u64::from(stride));
        for (i, hint) in hints.into_iter().enumerate() {
            if let Some(hint) = hint { stream.push(hint); }
            stream.push(Command::DispatchIndirect { buffer: b, offset: base_offset + (i as u64) * s });
        }
    }
}

/// `ExecuteIndirect` fast path for compute dispatch (`kind == 2 | 105`).
pub(in crate::list) fn execute_indirect_dispatch(this: This, address: u64, stride: u32, max: u32, args: (u64, u64, u64)) {
    let sets = state::flush_roots_cmd(this, true);
    ei_phase::mark(ei_phase::Phase::Flush);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
    if max == 1 {
        let hint = hint_active().then(|| crate::dispatch_hint::hint_v2(this as usize, Some(address), sets.is_some())).flatten();
        if let Some(mut list) = vulkan(this) {
            let stream = list.stream_mut();
            if let Some(sets) = sets { stream.push(sets); }
            if let Some(hint) = hint { stream.push(hint); }
            stream.push(Command::DispatchIndirect { buffer: buffer(args.0), offset: args.1 });
        }
    } else {
        push_dispatch_indirect_run(this, sets, args.0, args.1, address, stride, max);
    }
    crate::ambient_gi::after_dispatch(this, 1, 1, 1);
}

#[inline(always)]
fn draw_common(this: This, cmd: Command, count: u32, instances: u32, audit_name: &'static str) {
    let sets = state::flush_roots_cmd(this, false);
    let repaired = record_call::repair_pending_bind_v3(this);
    crate::devmem::on_draw(this as usize);
    crate::placement::on_draw(this as usize);
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_draw(this as usize, audit_name);
    }
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if !repaired && let Some(sets) = sets { stream.push(sets); }
        note_policy_draw(this);
        stream.push(cmd);
    }
    crate::settled_movie::after_quad(this, count, instances);
    crate::skin_alloc::on_draw(this);
    crate::img_dump::after_work(this, false, record);
}

/// Single-lock `Draw` fast path.
#[inline]
pub(in crate::list) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    draw_common(this, Command::Draw { vertex_count: vertices, instance_count: instances, first_vertex: first, first_instance }, vertices, instances, "draw");
}

/// Single-lock `DrawIndexed` fast path.
#[inline]
pub(in crate::list) fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    draw_common(this, Command::DrawIndexed { index_count: indices, instance_count: instances, first_index: first, vertex_offset: base, first_instance }, indices, instances, "draw_indexed");
}

/// Single-lock `DispatchMesh` / `DispatchMeshX` fast path.
pub(in crate::list) fn draw_mesh_tasks(this: This, x: u32, y: u32, z: u32) {
    let mut sets = state::flush_roots_cmd(this, false);
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_draw(this as usize, "draw_mesh");
    }
    if crate::mesh_fallback::enabled() {
        if let Some(s) = sets.take() { record(this, s); }
        if crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Direct { x, y, z }) { return; }
    }
    let repaired = record_call::repair_pending_bind_v3(this);
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        if !repaired && let Some(sets) = sets { stream.push(sets); }
        note_policy_draw(this);
        stream.push(Command::DrawMeshTasks { x, y, z });
    }
    crate::skin_alloc::on_draw(this);
    crate::img_dump::after_work(this, false, record);
}

#[cfg(test)]
pub(super) fn clear_caches_for_test() {
    ARGS_NOTE_CACHE.with(|c| c.clear());
}

#[cfg(test)]
pub(super) fn args_note_cached_for_test(buf: u64, offset: u64, address: u64, len: u64, stride: u64, count: u32) -> bool {
    let Some(key) = ArgsNoteKey::make(buf, offset, address, len, stride, count) else {
        return false;
    };
    let ep = Epoch::now();
    let frame = crate::frame::current();
    let watch = crate::phys::vram_shadow::counters::watching();
    let (watch_ptr, watch_names) = (Arc::as_ptr(&watch) as usize, watch.names());
    drop(watch);
    ARGS_NOTE_CACHE.with(|c| {
        c.epoch_matches(frame, ep, watch_ptr, watch_names)
            && (c.hit_one(key, false) || c.hit_one(key, true))
    })
}

#[cfg(test)]
#[path = "dispatch_fast_v3_tests.rs"]
mod tests;
