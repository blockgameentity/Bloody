//! The resource-heap root argument: the base a bindless shader indexes.
//! A shader with dynamic resources (SM 6.6) loads a descriptor from
//! `ResourceDescriptorHeap[index]` with `s_load` through the heap's address in
//! a user SGPR, which the console's runtime sets from `SetDescriptorHeaps`.
//! The layout names no root-signature slot for it (it reads `0`), so the
//! translated shader read the block's slot 0, the title's *table* pointer,
//! and added `index << 5` to it: an address up to 64 MiB past the table, often
//! past the imported window, which the GPU faults on (Xid 31, then the
//! timeline freezes with Xid 109). The heap has a slot of its own now
//! ([`RESOURCE_HEAP_SLOT`]), written by [`word`], and the descriptors in it are
//! stamped with their device addresses like a table's.
//!
//! The heap is about a million descriptors, so a publish cannot look at all of
//! them: the create and copy calls name what they wrote ([`wrote`]), and a
//! round-robin window covers writes nobody announced.
//!
//! Stamping a texture descriptor used to make a Vulkan image (a tiled read of
//! mip 0 and an upload: 1 ms in a debug build, 5 ms or more in release for the
//! big ones, 20k+ of them while the title streams), and the render thread's
//! `SetDescriptorHeaps` takes the same lock as the publish. So a publish only
//! *collects* under the lock ([`Heap::gather`]) and stamps outside it, and
//! [`super::stamp::stamp_slot`] leaves the images to the `tex-make-N` threads
//! of [`super::tex_lazy`] (the buffer address at once, texture slot `0`, the
//! stand-in, until the image exists). A want those threads drop or fail is
//! given back through [`retry`].

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

#[path = "heap_late.rs"]
pub(super) mod late;
#[path = "heap_light.rs"]
mod light;
#[path = "heap_pending.rs"]
mod heap_pending;
#[path = "heap_scan.rs"]
mod heap_scan;
#[path = "heap_stamp.rs"]
pub(super) mod heap_stamp;
pub(crate) use heap_stamp::uav_ranges;
#[path = "heap_sweep.rs"]
mod heap_sweep;
#[path = "heap_settle.rs"]
pub(crate) mod settle;
#[path = "publish_detile_fast.rs"]
mod publish_detile_fast;

use heap_stamp::{commit_slice, stamp_jobs_into};
#[cfg(test)]
use super::stamp::{Stamp, stamp_slot_with};
pub(crate) use victory_shader::emit::RESOURCE_HEAP_SLOT;

const MOST: u32 = 1 << 21;
const WINDOW: usize = 8192;
const FAST_WINDOW: usize = 1024;
const FAST_MARGIN: usize = 4096;
const SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_millis(4);
const PUBLISH_COALESCE_MS: u64 = 2;

pub(super) fn parse_coalesce_ms(val: Option<&str>) -> u64 {
    val.and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(PUBLISH_COALESCE_MS, |n| n.min(100))
}

pub(super) fn parse_sweep_ms(val: Option<&str>) -> u64 {
    val.and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(SWEEP_INTERVAL.as_millis() as u64, |n| n.clamp(1, 250))
}

#[cold]
fn init_coalesce_ms(slot: &AtomicU64) -> u64 {
    let ms = parse_coalesce_ms(std::env::var("VICTORY_HEAP_PUBLISH_COALESCE_MS").ok().as_deref());
    // Encode as `ms + 1` so `0` remains the uninitialized sentinel.
    slot.store(ms + 1, Ordering::Relaxed);
    ms
}

#[inline]
pub(super) fn publish_coalesce_ms() -> u64 {
    static MS: AtomicU64 = AtomicU64::new(0);
    match MS.load(Ordering::Relaxed) {
        0 => init_coalesce_ms(&MS),
        enc => enc - 1,
    }
}

#[cold]
fn init_sweep_ms(slot: &AtomicU64) -> u64 {
    let ms = parse_sweep_ms(std::env::var("VICTORY_HEAP_SWEEP_MS").ok().as_deref());
    slot.store(ms, Ordering::Relaxed);
    ms
}

#[inline]
pub(super) fn sweep_ms() -> u64 {
    static MS: AtomicU64 = AtomicU64::new(0);
    match MS.load(Ordering::Relaxed) {
        0 => init_sweep_ms(&MS),
        ms => ms,
    }
}

#[inline]
pub(super) fn sweep_interval() -> std::time::Duration {
    std::time::Duration::from_millis(sweep_ms())
}
const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(25);
const MAX_RETRIES: u8 = 40;
const RETRY_MOST: usize = 8192;

#[cold]
fn init_fast_scan(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_HEAP_SCAN_FAST").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn fast_scan() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_fast_scan(&ON),
    }
}

#[cold]
fn init_async_publish(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_HEAP_ASYNC_PUBLISH").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn async_publish() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_async_publish(&ON),
    }
}

/// Dirty ranges kept before the next publish rescans the whole heap instead.
const DIRTY_MOST: usize = 1 << 15;

/// What a descriptor's last look left.
/// `#[repr(u32)]` with `Open = 0` so `#[repr(C)] struct Seen([u32; 3], State)` is 16 bytes
/// with zero uninitialized padding and matches `victory_blood::heap_scan::SeenSlot`.
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum State {
    /// Never stamped, or nothing stampable in it (tried again each window).
    #[default]
    Open = 0,
    /// Stamped with a device address and, for a texture, its slot.
    Done = 1,
    /// Stamped with the stand-in texture; a worker owes the image.
    Deferred = 2,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Seen(pub [u32; 3], pub State);

const _: () = {
    assert!(std::mem::size_of::<Seen>() == std::mem::size_of::<victory_blood::heap_scan::SeenSlot>());
    assert!(std::mem::align_of::<Seen>() == std::mem::align_of::<victory_blood::heap_scan::SeenSlot>());
    assert!(std::mem::offset_of!(Seen, 0) == 0);
    assert!(std::mem::offset_of!(Seen, 1) == 12);
};

#[repr(align(64))]
struct Aligned<T>(T);

impl<T> std::ops::Deref for Aligned<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[repr(align(64))]
struct HeapRange(AtomicU64, AtomicU64);

struct Heap {
    start: u64,
    count: u32,
    step: u64,
    seen: Vec<Seen>,
    cursor: usize,
    high_written: usize,
    last_sweep: Option<std::time::Instant>,
    dirty: Vec<(u64, u32)>,
    retries: Option<rustc_hash::FxHashMap<usize, ([u32; 3], u8, std::time::Instant)>>,
    next_retry_due: Option<std::time::Instant>,
    retry_bounds: Option<(usize, usize)>,
    rescan: bool,
}

impl Heap {
    const fn empty(start: u64, count: u32, step: u64, rescan: bool) -> Self {
        Self {
            start, count, step, seen: Vec::new(), cursor: 0, high_written: 0,
            last_sweep: None, dirty: Vec::new(), retries: None,
            next_retry_due: None, retry_bounds: None, rescan,
        }
    }
}

struct DirtyPending {
    dirty: Vec<(u64, u32)>,
    high_written: usize,
    rescan: bool,
}

impl DirtyPending {
    const fn empty() -> Self {
        Self { dirty: Vec::new(), high_written: 0, rescan: false }
    }

    fn clear(&mut self) {
        self.dirty.clear();
        self.high_written = 0;
        self.rescan = false;
    }

    fn note_wrote(&mut self, start: u64, step: u64, at: u64, count: u32) -> u64 {
        let step_nz = step.max(1);
        let delta = at.saturating_sub(start);
        let first = if step_nz.is_power_of_two() {
            delta >> step_nz.trailing_zeros()
        } else {
            delta / step_nz
        };
        let end = first + u64::from(count);
        self.high_written = self.high_written.max(end as usize);
        if !self.rescan && !heap_scan::coalesce_dirty_tail(&mut self.dirty, start, step_nz, at, count) {
            if self.dirty.len() >= DIRTY_MOST {
                self.rescan = true;
            } else {
                self.dirty.push((at, count));
            }
        }
        end
    }
}

static HEAP_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("heap_roots");
static HEAP: Mutex<Heap> = Mutex::new(Heap::empty(0, 0, 32, false));
/// Lightweight queue for [`wrote`] so recording threads never stall behind `gather_inner`.
/// Lock ordering: always `HEAP` -> `DIRTY_PENDING`, never `DIRTY_PENDING` -> `HEAP`.
static DIRTY_PENDING: Mutex<DirtyPending> = Mutex::new(DirtyPending::empty());

/// The heap's address range and descriptor stride, for the cheap test in [`wrote`] and [`start_addr`].
/// Cache-line isolated from the frequently written worker flags below.
static RANGE: HeapRange = HeapRange(AtomicU64::new(0), AtomicU64::new(0));
static STEP: AtomicU64 = AtomicU64::new(32);
/// Serializes [`word`] / worker publishes so two threads never race on the same slots.
static PUBLISH: Mutex<()> = Mutex::new(());
static PUBLISH_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("heap_publish");
static FAST_DEV_ADDR: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static FAST_NEEDS_WORK: AtomicBool = AtomicBool::new(true);
static FAST_NEXT_SWEEP_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PUBLISH_MS: AtomicU64 = AtomicU64::new(0);
static IMPORTED_START: AtomicU64 = AtomicU64::new(0);
static IMPORTED_COUNT: AtomicU32 = AtomicU32::new(0);
/// Leaf lock guarding invalidation of `IMPORTED_START`/`IMPORTED_COUNT` so an
/// `import_span` running outside `HEAP` cannot overwrite a concurrent retire/set.
/// Lock ordering: always `HEAP` -> `IMPORT_EPOCH_LOCK`, never held across `import_span`.
static IMPORT_EPOCH_LOCK: Mutex<u64> = Mutex::new(0);
#[cfg(test)]
pub(super) static IMPORT_GATE: Mutex<()> = Mutex::new(());

fn invalidate_import() {
    let mut ep = IMPORT_EPOCH_LOCK.lock();
    *ep = ep.wrapping_add(1);
    IMPORTED_START.store(0, Ordering::Release);
    IMPORTED_COUNT.store(0, Ordering::Relaxed);
}

static WORKER_WOKEN: AtomicBool = AtomicBool::new(false);
static WORKER_PENDING: Mutex<bool> = Mutex::new(false);
static WORKER_CV: parking_lot::Condvar = parking_lot::Condvar::new();
static WORKER_START: std::sync::Once = std::sync::Once::new();

fn worker_ensure_started() {
    WORKER_START.call_once(|| {
        crate::target::heap_fresh::start();
        if let Err(e) = std::thread::Builder::new().name("heap-publish".into()).spawn(worker_loop) {
            tracing::warn!(%e, "no heap-publish thread");
        }
    });
}

fn should_wake_worker() -> bool {
    if WORKER_WOKEN.load(Ordering::Relaxed) {
        return false;
    }
    if heap_stamp::urgent_pending() {
        return true;
    }
    let now = fast_now_ms();
    if FAST_NEEDS_WORK.load(Ordering::Relaxed) {
        now >= LAST_PUBLISH_MS.load(Ordering::Relaxed).saturating_add(publish_coalesce_ms())
    } else {
        now >= FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed)
    }
}

fn worker_wake() {
    worker_ensure_started();
    if !WORKER_WOKEN.swap(true, Ordering::AcqRel) {
        *WORKER_PENDING.lock() = true;
        WORKER_CV.notify_one();
    }
}

fn worker_loop() {
    loop {
        {
            let mut g = WORKER_PENDING.lock();
            if !*g && !FAST_NEEDS_WORK.load(Ordering::Acquire) && !heap_stamp::urgent_pending() {
                if RANGE.1.load(Ordering::Acquire) == 0 { WORKER_CV.wait(&mut g); }
                else { WORKER_CV.wait_for(&mut g, sweep_interval()); }
            }
        }
        if (FAST_DEV_ADDR.load(Ordering::Acquire) != 0 || late::on())
            && !heap_stamp::urgent_pending()
            && !publish_detile_fast::has_leftover()
        {
            let until = LAST_PUBLISH_MS.load(Ordering::Relaxed).saturating_add(publish_coalesce_ms());
            let now = fast_now_ms();
            if now < until {
                let mut g = WORKER_PENDING.lock();
                if !heap_stamp::urgent_pending() {
                    WORKER_CV.wait_for(&mut g, std::time::Duration::from_millis(until - now));
                }
            }
        }
        *WORKER_PENDING.lock() = false;
        WORKER_WOKEN.store(false, Ordering::Release);
        heap_stamp::flush_urgent();
        if fast_scan() && async_publish() && RANGE.1.load(Ordering::Acquire) > 0
            && (FAST_DEV_ADDR.load(Ordering::Acquire) == 0
                || FAST_NEEDS_WORK.load(Ordering::Acquire)
                || publish_detile_fast::has_leftover()
                || fast_now_ms() >= FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed))
        {
            let _ = publish_once(false);
            victory_core::arena::trim_thread_v2();
        }
    }
}

fn fast_now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

// Tile promotion and remapping need the heap's bounds during imports (and
// `heap_light` still imports while holding HEAP), so never re-enter HEAP here.
// Writers hold HEAP, readers only copy the tuple before doing other work.
static GEOMETRY: parking_lot::RwLock<Option<(u64, u32, u64)>> = parking_lot::RwLock::new(None);

/// The bound view heap as `(start, count, step)`, or `None` before one is set.
pub(crate) fn geometry() -> Option<(u64, u32, u64)> {
    *GEOMETRY.read()
}

/// Returns the guest virtual base address of the active resource descriptor heap, or `0`.
pub(crate) fn start_addr() -> u64 {
    RANGE.0.load(Ordering::Relaxed)
}

/// The import covering title addresses `start..end` was retired or replaced.
pub(crate) fn on_import_retired(start: u64, end: u64) {
    // Before `stamp_index` logs the retire: a stamp that reads the log's epoch after it sees this too.
    super::stamp_memo::retired::note_ranges(&[(start, end)]);
    let lo = RANGE.0.load(Ordering::Relaxed);
    let hi = RANGE.1.load(Ordering::Relaxed);
    if hi > lo && start < hi && end > lo {
        invalidate_import();
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
    super::stamp_index::retired(start, end);
}

/// [`on_import_retired`] for many ranges, with one stamp-memo generation bump for all of them
/// (each bump makes every memoized descriptor miss once).
pub(crate) fn on_imports_retired(ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    super::stamp_memo::retired::note_ranges(ranges);
    let lo = RANGE.0.load(Ordering::Relaxed);
    let hi = RANGE.1.load(Ordering::Relaxed);
    if hi > lo && ranges.iter().any(|&(s, e)| s < hi && e > lo) {
        invalidate_import();
        FAST_DEV_ADDR.store(0, Ordering::Release);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
    }
    if ranges.len() == 1 {
        let (s, e) = ranges[0];
        super::stamp_index::retired(s, e);
        return;
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut write = 0usize;
    for i in 1..sorted.len() {
        let (s, e) = sorted[i];
        if s <= sorted[write].1 {
            sorted[write].1 = sorted[write].1.max(e);
        } else {
            write += 1;
            sorted[write] = (s, e);
        }
    }
    for &(s, e) in &sorted[..=write] {
        super::stamp_index::retired(s, e);
    }
}

/// Title addresses `start..end`, which no import covered, are imported now.
pub(crate) fn on_import_covered(start: u64, end: u64) {
    super::stamp_index::covered(start, end);
}

/// Whether `(start, count, step)` already matches the active view heap (lock-free fast path).
#[inline]
pub(crate) fn is_current(start: u64, count: u32, step: u64) -> bool {
    let count = count.min(MOST);
    let hi = RANGE.1.load(Ordering::Acquire);
    let lo = RANGE.0.load(Ordering::Relaxed);
    lo == start && STEP.load(Ordering::Relaxed) == step && hi == start.saturating_add(u64::from(count) * step)
}

/// `SetDescriptorHeaps`: remembers the view heap among `heaps`.
pub(crate) fn set(heaps: &[crate::object::This]) {
    let Some((start, count, step)) = heaps.iter().find_map(|h| crate::descriptor::view_heap_of(*h)) else {
        return;
    };
    set_geometry(start, count, step);
}

/// Applies a view heap geometry already extracted from the title's `ID3D12DescriptorHeap`.
pub(crate) fn set_geometry(start: u64, count: u32, step: u64) {
    let mut heap = HEAP.lock();
    let count = count.min(MOST);
    if heap.start == start && heap.count == count && heap.step == step {
        return;
    }
    invalidate_import();
    FAST_DEV_ADDR.store(0, Ordering::SeqCst);
    tracing::info!(start = format_args!("{start:#x}"), count, step, "the resource heap a bindless shader indexes");
    crate::counters::heap_set(start, count);
    *heap = Heap::empty(start, count, step, true);
    *GEOMETRY.write() = (start != 0).then_some((start, count, step));
    super::heap_transient::reset();
    publish_detile_fast::clear_leftover();
    publish_detile_fast::clear_clean_blocks();
    {
        heap_pending::clear_all_and(|| {
            let mut pending = DIRTY_PENDING.lock();
            pending.clear();
            STEP.store(step, Ordering::Relaxed);
            RANGE.0.store(start, Ordering::Relaxed);
            RANGE.1.store(start + u64::from(count) * step, Ordering::Release);
        });
    }
    FAST_NEEDS_WORK.store(true, Ordering::Release);
    crate::phys::vram_tiles::note_heap_changed();
    drop(heap);
    if late::on() && !light::active() {
        worker_wake();
    }
}

/// Drops the tracked heap when its `ID3D12DescriptorHeap` is released.
pub(crate) fn retire(start: u64, count: u32) {
    super::table_cache::bump_generation();
    super::stamp_index::forget_slots(start, start.saturating_add(u64::from(count) * 32));
    let mut heap = HEAP.lock();
    if heap.start == start && heap.count == count.min(MOST) {
        invalidate_import();
        FAST_DEV_ADDR.store(0, Ordering::SeqCst);
        *heap = Heap::empty(0, 0, 32, false);
        *GEOMETRY.write() = None;
        super::heap_transient::reset();
        publish_detile_fast::clear_leftover();
        publish_detile_fast::clear_clean_blocks();
        {
            heap_pending::clear_all_and(|| {
                let mut pending = DIRTY_PENDING.lock();
                pending.clear();
                STEP.store(32, Ordering::Relaxed);
                RANGE.0.store(0, Ordering::Relaxed);
                RANGE.1.store(0, Ordering::Release);
            });
        }
        FAST_NEEDS_WORK.store(true, Ordering::Release);
        heap_stamp::clear_urgent();
        crate::phys::vram_tiles::note_heap_changed();
    }
}

/// Whether `at` lies in the published resource heap (lock-free).
#[inline]
pub(super) fn in_heap(at: u64) -> bool {
    at >= RANGE.0.load(Ordering::Relaxed) && at < RANGE.1.load(Ordering::Relaxed)
}

/// The published heap's first address (`0`: none).
#[inline]
pub(super) fn heap_start() -> u64 { RANGE.0.load(Ordering::Relaxed) }

/// The published heap's `(start, end)` bounds (lock-free).
#[inline]
pub(crate) fn heap_bounds() -> (u64, u64) {
    let hi = RANGE.1.load(Ordering::Acquire);
    let lo = RANGE.0.load(Ordering::Relaxed);
    (lo, hi)
}

/// The published heap's `(start, end)` bounds (lock-free, Relaxed).
#[inline]
pub(super) fn heap_bounds_relaxed() -> (u64, u64) {
    (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed))
}

/// Whether `[start, start + len_bytes)` overlaps the published heap range.
#[inline]
pub(crate) fn overlaps_heap(start: u64, len_bytes: u64) -> bool {
    let lo = RANGE.0.load(Ordering::Relaxed);
    let hi = RANGE.1.load(Ordering::Relaxed);
    start < hi && start.saturating_add(len_bytes) > lo
}

/// Tests and benches: the heap covers `start..end` (the title's root tables lie inside it).
#[cfg(test)]
pub(super) fn test_range(start: u64, end: u64) {
    RANGE.0.store(start, Ordering::Relaxed);
    RANGE.1.store(end, Ordering::Release);
}

/// Benches: a heap of `count` slots whose slots from `ring` on are root tables (`0`: none).
#[cfg(test)]
pub(crate) fn bench_heap(start: u64, count: u32, ring: u32) {
    super::heap_transient::reset();
    test_range(start, start + u64::from(count) * 32);
    for slot in (ring..count).step_by(256) {
        super::heap_transient::mark(start + u64::from(slot) * 32, u64::from((count - slot).min(256)));
    }
}

/// Benches: takes the noted writes, as a publish does.
#[cfg(test)]
pub(crate) fn bench_drain() {
    FAST_NEEDS_WORK.store(false, Ordering::Release);
    DIRTY_PENDING.lock().clear();
    heap_pending::clear_all();
}

#[cfg(test)]
pub(crate) fn test_drain_count() -> usize {
    let mut heap = HEAP.lock();
    heap.drain_pending();
    let n = heap.dirty.len();
    heap.dirty.clear();
    n
}

/// The title wrote `count` descriptors at `at` (a create call or a copy).
pub(crate) fn wrote(at: u64, count: u32) {
    wrote_kind(at, count, true);
}

/// [`wrote`] when the caller knows whether any slot written can be a table-entry record (`kind == 0`).
/// When `may_be_table_entry` is `false` (inline CBV or inline placed view), skips `target::prep::wrote`
/// because `names_table_entry` would return `false` for those exact bytes.
pub(crate) fn wrote_kind(at: u64, count: u32, may_be_table_entry: bool) {
    super::table_cache::bump_range(at, at.saturating_add(u64::from(count.max(1)) * 32));
    if count == 0 {
        return;
    }
    let hi = RANGE.1.load(Ordering::Acquire);
    let lo = RANGE.0.load(Ordering::Relaxed);
    if at < lo || at >= hi {
        return;
    }
    let step_hint = STEP.load(Ordering::Relaxed);
    if step_hint == 32 {
        let ep = super::heap_transient::epoch();
        if super::heap_transient::all_marked_in(lo, at, count)
            && super::heap_transient::epoch() == ep
            && RANGE.0.load(Ordering::Acquire) == lo
            && RANGE.1.load(Ordering::Acquire) == hi
        {
            if may_be_table_entry {
                crate::target::prep::wrote(at, count, 32);
            }
            return;
        }
    }
    let Some((end, step)) = (if crate::pipeline::hook_switch::BIND_DESC_FAST.on() {
        let mut pending = heap_pending::lock_my_shard();
        // `set()`/`retire()` update `STEP`/`RANGE` while holding every shard lock.
        let (start, cur_hi) = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
        if at < start || at >= cur_hi {
            None
        } else {
            let step = STEP.load(Ordering::Relaxed);
            let end = pending.note_wrote(start, step, at, count);
            if !FAST_NEEDS_WORK.load(Ordering::Relaxed) {
                FAST_NEEDS_WORK.store(true, Ordering::Release);
            }
            Some((end, step))
        }
    } else {
        let mut pending = DIRTY_PENDING.lock();
        // `set()`/`retire()` update `STEP`/`RANGE` while holding `DIRTY_PENDING`, so re-checking
        // here prevents recording a write against a replaced or retired heap.
        let (start, cur_hi) = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
        if at < start || at >= cur_hi {
            None
        } else {
            let step = STEP.load(Ordering::Relaxed);
            let end = pending.note_wrote(start, step, at, count);
            // `publish_once` clears `FAST_NEEDS_WORK` before draining `DIRTY_PENDING`, so the mutex
            // orders that store before this read: no lost wake-up and no extra store when already set.
            if !FAST_NEEDS_WORK.load(Ordering::Relaxed) {
                FAST_NEEDS_WORK.store(true, Ordering::Release);
            }
            Some((end, step))
        }
    }) else {
        return;
    };
    crate::counters::heap_written(end);
    if publish_detile_fast::enabled() {
        publish_detile_fast::note_dirty_addr(lo, step, at, count);
    }
    if may_be_table_entry {
        crate::target::prep::wrote(at, count, step);
    }
}

/// Descriptor slots whose texture the `tex-make-N` threads dropped or could not make.
static RETRY: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub(crate) fn retry(at: u64) {
    retry_many(&[at]);
}

pub(crate) fn retry_many(slots: &[u64]) {
    let (lo, hi) = (RANGE.0.load(Ordering::Relaxed), RANGE.1.load(Ordering::Relaxed));
    let mut inside = slots.iter().copied().filter(|&at| at >= lo && at < hi).peekable();
    if inside.peek().is_some() {
        RETRY.lock().extend(inside);
        FAST_NEEDS_WORK.store(true, Ordering::Release);
        if fast_scan() && async_publish() && FAST_DEV_ADDR.load(Ordering::Relaxed) != 0 && should_wake_worker() {
            worker_wake();
        }
    }
}

pub(crate) use heap_stamp::retry_retired;

/// Re-stamps any queued retired buffer heap slots before recording or submitting GPU work.
#[inline]
pub(crate) fn flush_urgent() {
    heap_stamp::flush_urgent();
}

/// [`flush_urgent`] before a draw or dispatch is *recorded*: stamps what needs no wait and waits for nobody.
#[inline]
pub(crate) fn flush_urgent_ready() {
    heap_stamp::flush_urgent_ready();
}

/// One descriptor to stamp: its index and the words read.
struct Job {
    i: usize,
    words: [u32; 3],
}

impl Heap {
    #[cfg_attr(not(test), allow(dead_code))]
    fn note_wrote(&mut self, at: u64, count: u32) -> (u64, u64) {
        let step = self.step.max(1);
        let delta = at.saturating_sub(self.start);
        let first = if step.is_power_of_two() {
            delta >> step.trailing_zeros()
        } else {
            delta / step
        };
        let end = first + u64::from(count);
        self.high_written = self.high_written.max(end as usize);
        if !self.rescan && !heap_scan::coalesce_dirty_tail(&mut self.dirty, self.start, step, at, count) {
            if self.dirty.len() >= DIRTY_MOST { self.rescan = true; } else { self.dirty.push((at, count)); }
        }
        (end, self.step)
    }

    fn drain_one_pending(&mut self, p: &mut DirtyPending) {
        if p.dirty.is_empty() && !p.rescan && p.high_written == 0 {
            return;
        }
        let high = std::mem::replace(&mut p.high_written, 0);
        let rescan = std::mem::replace(&mut p.rescan, false);
        self.high_written = self.high_written.max(high);
        if rescan {
            self.rescan = true;
            self.dirty.clear();
            p.dirty.clear();
        } else if !self.rescan {
            if self.dirty.is_empty() {
                std::mem::swap(&mut self.dirty, &mut p.dirty);
            } else {
                self.dirty.extend_from_slice(&p.dirty);
                p.dirty.clear();
            }
        } else {
            p.dirty.clear();
        }
    }

    fn drain_pending(&mut self) {
        {
            let mut p = DIRTY_PENDING.lock();
            self.drain_one_pending(&mut p);
        }
        heap_pending::drain_all(|p| self.drain_one_pending(p));
    }

    /// Compare the first 12 bytes per slot. The optional separate sweep finds
    /// unannounced writes for the background worker. A zero record has no view,
    /// so new slots can start settled until their first change.
    fn gather_inner(&mut self, now: std::time::Instant, split: bool, init_done: bool) -> (Vec<Job>, Vec<Job>, usize) {
        struct GatherScratch {
            ranges: Vec<(usize, usize)>,
            sweep: Vec<(usize, usize)>,
            retry: Vec<u64>,
        }
        thread_local! {
            static GATHER_SCRATCH: std::cell::RefCell<GatherScratch> = const {
                std::cell::RefCell::new(GatherScratch { ranges: Vec::new(), sweep: Vec::new(), retry: Vec::new() })
            };
        }
        let _gather = crate::counters::time(crate::counters::Stage::Gather);
        let count = self.count as usize;
        if count == 0 || self.start == 0 { return (Vec::new(), Vec::new(), 0); }
        let step = self.step.max(1);
        let step_shift = step.is_power_of_two().then(|| step.trailing_zeros());
        let div_step = |delta: u64| match step_shift {
            Some(sh) => delta >> sh,
            None => delta / step,
        };
        let readable = crate::resource::readable_end(self.start)
            .map_or(0, |end| div_step(end.saturating_sub(self.start)) as usize)
            .min(count);
        if readable == 0 { return (Vec::new(), Vec::new(), 0); }
        self.drain_pending();
        if self.seen.len() != count {
            self.seen = vec![Seen([0; 3], if init_done { State::Done } else { State::Open }); count];
        }
        let skip_bits = (step == 32 && self.start == heap_start() && super::heap_transient::enabled())
            .then(super::heap_transient::bits);
        let (mut ranges, mut sweep, mut retry_slots) = GATHER_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            s.ranges.clear();
            s.sweep.clear();
            s.retry.clear();
            (std::mem::take(&mut s.ranges), std::mem::take(&mut s.sweep), std::mem::take(&mut s.retry))
        });
        {
            let mut q = RETRY.lock();
            if !q.is_empty() {
                std::mem::swap(&mut retry_slots, &mut *q);
            }
        }
        let pdf_on = publish_detile_fast::enabled();
        let pdf_now_ms = if pdf_on { fast_now_ms() } else { 0 };
        let mut pure_sweep = false;
        if std::mem::take(&mut self.rescan) {
            if pdf_on {
                publish_detile_fast::clear_clean_blocks();
                publish_detile_fast::clear_leftover();
            }
            self.dirty.clear();
            self.reopen_into(&retry_slots, readable, &mut ranges);
            ranges.clear();
            ranges.push((0, readable));
        } else {
            if !self.dirty.is_empty() {
                ranges.reserve(self.dirty.len());
                for &(at, len) in &self.dirty {
                    let first = div_step(at.saturating_sub(self.start)) as usize;
                    let end = first.saturating_add(len as usize).min(readable);
                    if first < end { ranges.push((first, end)); }
                }
                self.dirty.clear();
            }
            if pdf_on {
                publish_detile_fast::drain_leftover_ranges(
                    self.start,
                    self.count,
                    self.step,
                    readable,
                    &mut ranges,
                );
            }
            if !retry_slots.is_empty() {
                self.reopen_into(&retry_slots, readable, &mut ranges);
            }
            if self.next_retry_due.is_some_and(|next| next <= now)
                && let Some(retries) = self.retries.as_mut()
            {
                let mut next_due: Option<std::time::Instant> = None;
                let mut bounds: Option<(usize, usize)> = None;
                let use_skip = skip_bits.is_some();
                retries.retain(|&i, &mut (_, _, due)| {
                    if use_skip && super::heap_transient::is_index(i) {
                        return false;
                    }
                    if i < readable && due <= now {
                        self.seen[i].1 = State::Open;
                        ranges.push((i, i + 1));
                        if pdf_on {
                            publish_detile_fast::note_dirty_indices(i, i + 1);
                        }
                    }
                    next_due = Some(next_due.map_or(due, |cur| cur.min(due)));
                    bounds = Some(bounds.map_or((i, i), |(lo, hi)| (lo.min(i), hi.max(i))));
                    true
                });
                self.next_retry_due = next_due;
                self.retry_bounds = bounds;
            }
            if pdf_on && !split && ranges.is_empty() && retry_slots.is_empty() {
                pure_sweep = true;
            }
            if fast_scan() {
                let due = self
                    .last_sweep
                    .is_none_or(|t| now.saturating_duration_since(t) >= sweep_interval());
                if due {
                    self.last_sweep = Some(now);
                    let span = (self.high_written + FAST_MARGIN).min(readable).max(1);
                    push_wrapped_window(if split { &mut sweep } else { &mut ranges }, &mut self.cursor, span, FAST_WINDOW);
                }
            } else {
                push_wrapped_window(if split { &mut sweep } else { &mut ranges }, &mut self.cursor, readable, WINDOW);
            }
            if pdf_on && pure_sweep && !ranges.is_empty() {
                publish_detile_fast::filter_sweep_ranges(&mut ranges, pdf_now_ms);
            }
        }
        retry_slots.clear();
        let mut ranges = heap_scan::merge_ranges(ranges);
        let (jobs, high, looked) =
            heap_scan::scan_ranges_skip(&self.seen, self.start, self.step, &ranges, skip_bits, |i, words| Job { i, words });
        if pdf_on && pure_sweep && jobs.is_empty() && !ranges.is_empty() {
            publish_detile_fast::mark_sweep_ranges_clean(&ranges, pdf_now_ms);
        }
        let (later, high_later, looked_later) = if sweep.is_empty() {
            (Vec::new(), 0, 0)
        } else {
            sweep = heap_scan::subtract_ranges(heap_scan::merge_ranges(sweep), &ranges);
            if pdf_on {
                publish_detile_fast::filter_sweep_ranges(&mut sweep, pdf_now_ms);
            }
            let out = heap_scan::scan_ranges_skip(&self.seen, self.start, self.step, &sweep, skip_bits, |i, words| Job { i, words });
            if pdf_on && out.0.is_empty() && !sweep.is_empty() {
                publish_detile_fast::mark_sweep_ranges_clean(&sweep, pdf_now_ms);
            }
            out
        };
        ranges.clear();
        sweep.clear();
        GATHER_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            s.ranges = ranges;
            s.sweep = sweep;
            s.retry = retry_slots;
        });
        let (high, looked) = (high.max(high_later), looked + looked_later);
        self.high_written = self.high_written.max(high);
        crate::counters::heap_nonzero(high as u64);
        crate::counters::memory::read_many(crate::counters::memory::Reader::HeapScan, self.start, looked as u64, 12);
        (jobs, later, looked)
    }

    /// Marks the descriptors at `slots` (addresses) as not stamped and appends
    /// their in-bounds `(i, i + 1)` ranges to `out`.
    fn reopen_into(&mut self, slots: &[u64], readable: usize, out: &mut Vec<(usize, usize)>) {
        let step = self.step.max(1);
        let step_shift = step.is_power_of_two().then(|| step.trailing_zeros());
        for &at in slots {
            if at < self.start {
                continue;
            }
            let delta = at - self.start;
            let i = match step_shift {
                Some(sh) => (delta >> sh) as usize,
                None => (delta / step) as usize,
            };
            if i < readable && let Some(seen) = self.seen.get_mut(i) {
                seen.1 = State::Open;
                out.push((i, i + 1));
                if publish_detile_fast::enabled() {
                    publish_detile_fast::note_dirty_indices(i, i + 1);
                }
            }
        }
    }

    /// Marks the descriptors at `slots` (addresses) as not stamped and returns
    /// their in-bounds indices so the next scan visits them immediately instead
    /// of waiting for the round-robin cursor to wrap.
    #[cfg(test)]
    fn reopen(&mut self, slots: Vec<u64>, readable: usize) -> Vec<usize> {
        let mut ranges = Vec::new();
        self.reopen_into(&slots, readable, &mut ranges);
        ranges.into_iter().map(|(i, _)| i).collect()
    }

    /// Schedules a bounded delayed retry for slot `i` carrying `words`.
    /// Stops retrying after [`MAX_RETRIES`] consecutive attempts for the same
    /// words so permanently unmapped slots do not spin forever.
    fn record_retry(&mut self, i: usize, words: [u32; 3], now: std::time::Instant) {
        let map = self.retries.get_or_insert_with(Default::default);
        let due = now + RETRY_DELAY;
        match map.get(&i).copied() {
            Some((prev_words, attempts, _)) if prev_words == words => {
                if attempts >= MAX_RETRIES {
                    map.remove(&i);
                    if map.is_empty() {
                        self.next_retry_due = None;
                        self.retry_bounds = None;
                    }
                } else {
                    map.insert(i, (words, attempts + 1, due));
                    self.next_retry_due = Some(self.next_retry_due.map_or(due, |cur| cur.min(due)));
                    self.retry_bounds = Some(self.retry_bounds.map_or((i, i), |(lo, hi)| (lo.min(i), hi.max(i))));
                    if publish_detile_fast::enabled() {
                        publish_detile_fast::note_dirty_indices(i, i + 1);
                    }
                }
            }
            _ => {
                if map.len() < RETRY_MOST {
                    map.insert(i, (words, 1, due));
                    self.next_retry_due = Some(self.next_retry_due.map_or(due, |cur| cur.min(due)));
                    self.retry_bounds = Some(self.retry_bounds.map_or((i, i), |(lo, hi)| (lo.min(i), hi.max(i))));
                    if publish_detile_fast::enabled() {
                        publish_detile_fast::note_dirty_indices(i, i + 1);
                    }
                }
            }
        }
    }

    fn clear_retry(&mut self, i: usize) {
        let Some((lo, hi)) = self.retry_bounds else {
            return;
        };
        if i < lo || i > hi {
            return;
        }
        if let Some(map) = self.retries.as_mut() {
            map.remove(&i);
            if map.is_empty() {
                self.next_retry_due = None;
                self.retry_bounds = None;
            }
        }
    }

    fn read(&self, i: usize) -> [u32; 3] {
        heap_scan::read_descriptor(self.start, self.step, i)
    }
}

fn push_wrapped_window(ranges: &mut Vec<(usize, usize)>, cursor: &mut usize, span: usize, window: usize) {
    let from = *cursor % span;
    let win = window.min(span);
    ranges.push((from, (from + win).min(span)));
    let wrapped = (from + win).saturating_sub(span);
    if wrapped > 0 { ranges.push((0, wrapped)); }
    *cursor = (from + win) % span;
}

/// Lock-free check for whether `word()` needs to run before a draw/dispatch.
#[inline]
pub(crate) fn needs_publish(last_dev_addr: u64) -> bool {
    if !fast_scan() { return true; }
    let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
    if async_publish() {
        if dev != 0 {
            if should_wake_worker() { worker_wake(); }
            return dev != last_dev_addr;
        }
        return if RANGE.1.load(Ordering::Relaxed) == 0 { last_dev_addr != 0 } else { true };
    }
    if FAST_NEEDS_WORK.load(Ordering::Acquire) || dev != last_dev_addr { return true; }
    dev != 0 && fast_now_ms() >= FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed)
}

/// The block word for the resource heap, without blocking guest threads on
/// `PUBLISH` once the active heap's device address is published.
pub(crate) fn word() -> Option<(u32, u64)> {
    if fast_scan() {
        let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
        if async_publish() {
            if dev != 0 {
                if should_wake_worker() { worker_wake(); }
                return Some((RESOURCE_HEAP_SLOT, dev));
            }
            if RANGE.1.load(Ordering::Relaxed) == 0 { return None; }
        } else if dev != 0
            && !FAST_NEEDS_WORK.load(Ordering::Acquire)
            && fast_now_ms() < FAST_NEXT_SWEEP_MS.load(Ordering::Relaxed)
        {
            return Some((RESOURCE_HEAP_SLOT, dev));
        }
    }
    if fast_scan() && async_publish() && light::active() { return light::publish_light(); }
    publish_once(fast_scan() && async_publish())
}

thread_local! {
    static STAMP_RESULTS: std::cell::RefCell<Vec<heap_stamp::Stamped>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn ensure_imported(start: u64, count: u32, step: u64, epoch: u64) -> Option<u64> {
    let got = {
        let _watch = super::stamp_stall::enter(super::stamp_stall::Kind::Import, start);
        #[cfg(test)]
        drop(IMPORT_GATE.lock());
        crate::resource::import_span(start, u64::from(count).saturating_mul(step))
    };
    if got.is_some() {
        let ep = IMPORT_EPOCH_LOCK.lock();
        if *ep == epoch {
            IMPORTED_COUNT.store(count, Ordering::Relaxed);
            IMPORTED_START.store(start, Ordering::Release);
        }
    }
    got
}

fn publish_once(allow_cached: bool) -> Option<(u32, u64)> {
    let smooth = late::on();
    let _running = settle::running();
    heap_stamp::flush_urgent();
    let mut serial = Some(PUBLISH_LOCK.lock(&PUBLISH));
    if allow_cached {
        let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
        if dev != 0 { return Some((RESOURCE_HEAP_SLOT, dev)); }
    }
    let prewarm = late::prewarm(allow_cached);
    let began = std::time::Instant::now();
    let _publish = crate::counters::time(crate::counters::Stage::Publish);
    let mut imported = None;
    let mut tried_import_for: Option<(u64, u32)> = None;
    let (start, count, step, mut jobs, deferred, settled, looked, late_range) = loop {
        let mut heap = HEAP_LOCK.lock(&HEAP);
        if heap.start == 0 || heap.count == 0 {
            FAST_NEEDS_WORK.store(false, Ordering::Release);
            return None;
        }
        if tried_import_for.is_none() {
            FAST_NEEDS_WORK.store(false, Ordering::SeqCst);
        }
        let already = IMPORTED_START.load(Ordering::Acquire) == heap.start
            && IMPORTED_COUNT.load(Ordering::Acquire) == heap.count;
        let key = (heap.start, heap.count);
        if !already && tried_import_for != Some(key) {
            let step = heap.step;
            let epoch = *IMPORT_EPOCH_LOCK.lock();
            drop(heap);
            tried_import_for = Some(key);
            imported = ensure_imported(key.0, key.1, step, epoch);
            continue;
        }
        let skip_empty = heap_stamp::skip_non_view();
        let (mut jobs, later, looked) = heap.gather_inner(std::time::Instant::now(), heap_sweep::enabled() && !smooth, skip_empty);
        let (deferred, settled) = heap_stamp::prepare_jobs(&mut heap, &mut jobs, later, skip_empty);
        let late_range = if smooth { late::LATE.submit(&mut heap, &jobs) } else { None };
        break (heap.start, heap.count, heap.step, jobs, deferred, settled, looked, late_range);
    };
    let deferred_n = deferred.len();
    if deferred_n > 0 && let Err(back) = heap_sweep::submit(start, count, step, deferred) {
        let mut heap = HEAP_LOCK.lock(&HEAP);
        if heap.start == start && heap.seen.len() == count as usize {
            for job in &back { heap.seen[job.i].1 = State::Open; }
        }
        drop(heap);
        jobs.extend(back);
    }
    let gather_us = began.elapsed().as_micros() as u64;
    light::early(&mut serial, start, allow_cached);
    let _watch = super::stamp_stall::enter(super::stamp_stall::Kind::Publish, start);
    let (owed, stamped) = if smooth {
        let left = late::end(&mut serial, late_range, allow_cached);
        (left, settled + jobs.len() - left.min(jobs.len()))
    } else if jobs.is_empty() {
        (0, settled)
    } else if publish_detile_fast::enabled() {
        let budget_us = if allow_cached {
            u64::MAX
        } else {
            publish_detile_fast::PUBLISH_BUDGET_US
        };
        STAMP_RESULTS.with(|cell| {
            let mut results = cell.borrow_mut();
            let (mut owed, mut stamped) = (0usize, settled);
            let (_processed, _yielded) = publish_detile_fast::stamp_chunked_with(
                &jobs,
                publish_detile_fast::PUBLISH_CHUNK_JOBS,
                budget_us,
                &mut results,
                |slice, out| stamp_jobs_into(start, step, slice, out),
                |chunk| {
                    for r in chunk {
                        if r.2 == State::Deferred { owed += 1; }
                        if r.2 != State::Open { stamped += 1; }
                    }
                    commit_slice(start, count, step, chunk, false);
                },
                |rest| {
                    publish_detile_fast::push_leftover(
                        start,
                        count,
                        step,
                        rest.iter().map(|j| j.i),
                    );
                    FAST_NEEDS_WORK.store(true, Ordering::Release);
                },
            );
            (owed, stamped)
        })
    } else {
        STAMP_RESULTS.with(|cell| {
            let mut results = cell.borrow_mut();
            results.clear();
            stamp_jobs_into(start, step, &jobs, &mut results);
            let (mut owed, mut stamped) = (0usize, settled);
            for r in results.iter() {
                if r.2 == State::Deferred { owed += 1; }
                if r.2 != State::Open { stamped += 1; }
            }
            commit_slice(start, count, step, &results, false);
            results.clear();
            (owed, stamped)
        })
    };
    light::log_publish(began, [count.into(), looked as u64, stamped as u64, jobs.len() as u64, owed as u64, deferred_n as u64, gather_us, imported.is_some().into()]);
    drop(_watch);
    let now_ms = fast_now_ms();
    LAST_PUBLISH_MS.store(now_ms, Ordering::Relaxed);
    if prewarm { return None; }
    let dev_addr = crate::resource::device_address_of(start);
    if dev_addr != 0 && fast_scan() {
        FAST_NEXT_SWEEP_MS.store(now_ms.saturating_add(sweep_ms()), Ordering::Relaxed);
        FAST_DEV_ADDR.store(dev_addr, Ordering::Release);
        light::mark_published();
        if async_publish() { worker_ensure_started(); }
    }
    Some((RESOURCE_HEAP_SLOT, dev_addr))
}

/// Tests and benches: the steady state of a run whose heap was published at device address `dev`.
#[cfg(test)]
pub(crate) fn test_published(dev: u64) {
    FAST_DEV_ADDR.store(dev, Ordering::Release);
    FAST_NEEDS_WORK.store(dev == 0, Ordering::Release);
    heap_stamp::clear_urgent();
    FAST_NEXT_SWEEP_MS.store(if dev == 0 { 0 } else { u64::MAX }, Ordering::Relaxed);
    WORKER_PENDING.lock().clone_from(&false);
    WORKER_WOKEN.store(false, Ordering::Release);
}

#[cfg(test)]
#[path = "heap_roots_tests.rs"]
pub(super) mod tests;
