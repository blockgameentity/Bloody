//! Lazy placed textures: no guest thread makes an image (PLAN P5 (a)).
//!
//! Stamping writes the buffer address at `+16`, leaves `+24` as `0` (stand-in)
//! with its seal at `+28`, and queues `(slot, want)` for `tex-make-N` workers.
//! Under `VICTORY_BOOT_FAST_V3=1`, workers and batch sizes temporarily scale up
//! via `warm_book::tex_make_{workers,batch}_for` during large boot backlogs;
//! extra boot-only workers exit and purge their mimalloc heaps once world
//! frames begin. `VICTORY_TEX_LAZY=0` makes images inline again.

use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};

use crate::pipeline::warm_book;
use crate::resource::ResourceDesc;
use crate::sharded::Sharded;
use crate::target::alias_census::mem_slim_v3::mem_seriesx_v4;

#[path = "tex_lazy_queue.rs"]
mod queue;

pub(super) use queue::{Finish, Owe, OweOutcome, Want, Wants};
use queue::{Phase, RETRY_AFTER};

#[path = "tex_lazy_first.rs"]
pub(super) mod first;

fn default_workers(cpus: usize) -> usize {
    (cpus / 3).clamp(3, 8)
}

fn pace_enabled_with(var: Option<&str>) -> bool {
    !matches!(var, Some("0"))
}

fn worker_count_with(cpus: usize, pace_on: bool, nvidia: bool, explicit: Option<&str>) -> usize {
    if let Some(n) = explicit.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0) {
        return n.clamp(1, 8);
    }
    if pace_on && nvidia {
        2
    } else {
        default_workers(cpus)
    }
}

#[cold]
fn init_pace(slot: &AtomicU8) -> bool {
    let on = pace_enabled_with(std::env::var("VICTORY_TEX_MAKE_PACE").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether NVIDIA pacing + in-flight address deduplication is enabled
/// (default ON; `VICTORY_TEX_MAKE_PACE=0` restores legacy worker count and disables dedup).
#[inline]
fn pace_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_pace(&ON),
    }
}

fn is_nvidia() -> bool {
    crate::record::shared().is_none_or(|r| r.device().vendor_id() == 0x10DE)
}

fn workers() -> usize {
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let explicit = std::env::var("VICTORY_TEX_MAKE_WORKERS").ok();
    let base = worker_count_with(cpus, pace_enabled(), is_nvidia(), explicit.as_deref());
    if explicit.as_deref().is_some_and(|v| !v.trim().is_empty()) {
        return base;
    }
    if warm_book::boot_fast_v3_enabled() {
        let boot_phase = !warm_book::boot_world_now();
        warm_book::tex_make_workers_for(cpus, pace_enabled() && is_nvidia(), boot_phase, 0)
    } else {
        base
    }
}

fn target_batch_size(queue_depth: usize) -> usize {
    if warm_book::boot_fast_v3_enabled() {
        warm_book::tex_make_batch_for(!warm_book::boot_world_now(), queue_depth)
    } else {
        warm_book::tex_make_steady_batch_max()
    }
}

const QUEUE_MOST: usize = (victory_vulkan::pipeline::SAMPLED_COUNT / 2) as usize;

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_TEX_LAZY").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether images are made on workers (default; `VICTORY_TEX_LAZY=0` is inline).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

static STATE: Mutex<Option<Wants>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
static STARTED_FLAG: AtomicU8 = AtomicU8::new(0);
static STEADY_WORKERS: AtomicUsize = AtomicUsize::new(0);
static BOOT_EXTRA_SPAWNED: AtomicUsize = AtomicUsize::new(0);

/// Sharded counter with `#[cfg(test)] load()` compatibility for `tex_lazy_tests.rs`.
struct ShardedCount(Sharded);
impl ShardedCount {
    const fn new() -> Self { Self(Sharded::new()) }
    #[inline] fn add(&self, n: u64) { self.0.add(n); }
    #[inline] fn get(&self) -> u64 { self.0.get() }
    #[cfg(test)] fn load(&self, _order: std::sync::atomic::Ordering) -> u64 { self.0.get() }
}

static OWED: Sharded = Sharded::new();
static QUEUED: Sharded = Sharded::new();
static NO_ADDRESS: ShardedCount = ShardedCount::new();
static DROPPED: Sharded = Sharded::new();
static MADE: Sharded = Sharded::new();
static FAILED: Sharded = Sharded::new();
static BUDGET_REFUSED: Sharded = Sharded::new();
static SUPERSEDED: Sharded = Sharded::new();
static ADDR_DEFERRED: Sharded = Sharded::new();
static WORKERS_STARTED: AtomicU64 = AtomicU64::new(0);
static BOOT_EXTRA_WORKERS: AtomicU64 = AtomicU64::new(0);
static HIGH: AtomicU64 = AtomicU64::new(0);
static NOW: AtomicU64 = AtomicU64::new(0);
static ZERO_ADDRESS: Sharded = Sharded::new();

#[inline]
pub(super) fn note_addr_deferred(n: u64) {
    ADDR_DEFERRED.add(n);
}

#[cfg(test)]
pub(super) fn refused_no_address() -> u64 {
    NO_ADDRESS.get()
}

#[cfg(test)]
pub(super) fn queued_now() -> usize {
    STATE.lock().as_ref().map_or(0, Wants::queued)
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("owed", OWED.get()),
        ("queued", QUEUED.get()),
        ("refused_no_address", NO_ADDRESS.get()),
        ("dropped", DROPPED.get()),
        ("made", MADE.get()),
        ("failed", FAILED.get()),
        ("budget_refused", BUDGET_REFUSED.get()),
        ("superseded", SUPERSEDED.get()),
        ("addr_deferred", ADDR_DEFERRED.get()),
        ("workers", WORKERS_STARTED.load(Relaxed)),
        ("boot_extra_workers", BOOT_EXTRA_WORKERS.load(Relaxed)),
        ("pace_enabled", u64::from(pace_enabled())),
        ("queue_high", HIGH.load(Relaxed)),
        ("queue_now", NOW.load(Relaxed)),
        ("stored_zero_address", ZERO_ADDRESS.get()),
    ] {
        out.push((format!("lazy.{name}"), v));
    }
    out.push(("stamp.odd_old".to_owned(), super::stamp_cas::odd_count()));
}

pub(super) fn store_slot(slot: u64, value: u32) {
    super::stamp_cas::store_tex(slot, value, false);
}

fn owed_qword(slot: u64) -> u64 {
    u64::from(super::stamp::seal_for(slot)) << 32
}

fn clear_slot_qword(slot: u64) {
    super::stamp_cas::set_owed(slot);
}

fn cas_slot_from_owed(slot: u64, value: u32) -> bool {
    let at = slot + 24;
    let owed = owed_qword(slot);
    // SAFETY: `slot` is a 32-byte CBV/SRV/UAV descriptor slot (`+24..+32` is inside it).
    let ok = unsafe {
        if at.is_multiple_of(8) {
            AtomicU64::from_ptr(at as *mut u64)
                .compare_exchange(
                    owed,
                    owed | u64::from(value),
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
        } else if (at as *const u64).read_unaligned() == owed {
            (at as *mut u64).write_unaligned(owed | u64::from(value));
            true
        } else {
            false
        }
    };
    if ok {
        crate::counters::memory::wrote_stamp(at, 8);
    }
    ok
}

pub(super) fn slot_readable(slot: u64) -> bool {
    slot >= 0x10000
        && crate::resource::readable_end(slot).is_some_and(|end| slot.saturating_add(32) <= end)
}

pub(crate) fn retire_range(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let wake_deferred = {
        let mut state = STATE.lock();
        if let Some(wants) = state.as_mut() {
            wants.retire_range(start, end);
            NOW.store(wants.queued() as u64, Relaxed);
            wants.take_wake_deferred()
        } else {
            false
        }
    };
    if wake_deferred {
        WAKE.notify_all();
    }
    crate::list::bake::wake();
}

pub(super) fn host_addr_readable(addr: u64) -> bool {
    addr >= 0x10000 && crate::resource::readable_end(addr).is_some()
}

#[cold]
fn ensure_started() {
    STARTED.call_once(|| {
        crate::counters::register_provider(fields);
        let count = workers();
        STEADY_WORKERS.store(count, Relaxed);
        WORKERS_STARTED.store(count as u64, Relaxed);
        tracing::info!(
            workers = count,
            pace = pace_enabled(),
            cap = QUEUE_MOST,
            v3 = warm_book::boot_fast_v3_enabled(),
            "placed textures are made on tex-make threads (VICTORY_TEX_LAZY=0: inline; VICTORY_TEX_MAKE_PACE=0: legacy)"
        );
        for n in 0..count {
            if let Err(why) = std::thread::Builder::new()
                .name(format!("tex-make-{n}"))
                .spawn(move || run(false))
            {
                tracing::warn!(%why, "a texture making thread did not start");
            }
        }
        STARTED_FLAG.store(1, Relaxed);
    });
}

/// Dynamically spawns bounded extra boot-only `tex-make` workers under
/// `VICTORY_BOOT_FAST_V3=1` when the boot backlog exceeds the threshold.
/// Extra workers exit cleanly (and purge their mimalloc heaps) after world frames start.
#[cold]
fn maybe_scale_boot_workers(queue_depth: usize) {
    if !warm_book::boot_fast_v3_enabled() || warm_book::boot_world_now() {
        return;
    }
    if std::env::var_os("VICTORY_TEX_MAKE_WORKERS").is_some_and(|v| !v.is_empty()) {
        return;
    }
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let desired = warm_book::tex_make_workers_for(cpus, pace_enabled() && is_nvidia(), true, queue_depth);
    let steady = STEADY_WORKERS.load(Relaxed);
    let extra_target = desired.saturating_sub(steady);
    let mut cur = BOOT_EXTRA_SPAWNED.load(Relaxed);
    let extra_to_spawn = loop {
        if cur >= extra_target {
            return;
        }
        match BOOT_EXTRA_SPAWNED.compare_exchange_weak(cur, extra_target, Relaxed, Relaxed) {
            Ok(_) => break extra_target - cur,
            Err(actual) => cur = actual,
        }
    };
    for n in 0..extra_to_spawn {
        let name = format!("tex-make-boot-{}", cur + n);
        if std::thread::Builder::new()
            .name(name)
            .spawn(move || run(true))
            .is_ok()
        {
            BOOT_EXTRA_WORKERS.fetch_add(1, Relaxed);
        }
    }
    tracing::info!(
        extra = extra_to_spawn,
        desired,
        queue_depth,
        "boot_fast_v3: scaled up boot-phase tex-make workers"
    );
}

pub(super) fn owe(slot: u64, want: Want, dev_addr: u64) -> OweOutcome {
    if dev_addr == 0 {
        if want.addr < 0x10000 {
            NO_ADDRESS.add(1);
            return OweOutcome::Refused;
        }
        if !host_addr_readable(want.addr) {
            NO_ADDRESS.add(1);
            return OweOutcome::Retry;
        }
    }
    if slot < 0x10000 {
        return OweOutcome::Refused;
    }
    if STARTED_FLAG.load(Relaxed) == 0 {
        ensure_started();
    }
    OWED.add(1);
    let now = Instant::now();
    let (result, dropped_n, queued_now) = {
        let mut state = STATE.lock();
        if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
            return OweOutcome::Refused;
        }
        let wants = state.get_or_insert_with(|| Wants::with_dedup(QUEUE_MOST, pace_enabled()));
        let (result, dropped_n) = wants.owe_count(slot, want, now);
        if result != Owe::Cooldown {
            clear_slot_qword(slot);
        }
        let queued = wants.queued() as u64;
        NOW.store(queued, Relaxed);
        if queued > HIGH.load(Relaxed) {
            HIGH.fetch_max(queued, Relaxed);
        }
        (result, dropped_n, queued as usize)
    };
    if result == Owe::Queued {
        QUEUED.add(1);
        if queued_now >= 256 && BOOT_EXTRA_SPAWNED.load(Relaxed) == 0 {
            maybe_scale_boot_workers(queued_now);
        }
    }
    if dropped_n > 0 {
        DROPPED.add(dropped_n as u64);
    }
    if result == Owe::Queued || dropped_n > 0 {
        WAKE.notify_one();
    }
    if result == Owe::Cooldown {
        OweOutcome::Retry
    } else {
        OweOutcome::Owed
    }
}

fn run(boot_extra: bool) {
    victory_core::topology::pin_background_worker();
    let _producer = victory_vulkan::detile::ProducerGuard::enter();
    const WATCH_SCAN: usize = 64;
    let steady_batch = warm_book::tex_make_steady_batch_max();
    let mut turn = 0u32;
    let mut purge_epoch = mem_seriesx_v4::current_purge_epoch();
    let mut batch: Vec<(u64, Want)> = Vec::with_capacity(steady_batch);
    let mut built: Vec<(u64, Want, u32, u32)> = Vec::with_capacity(steady_batch);
    loop {
        {
            let mut state = STATE.lock();
            loop {
                if let Some(wants) = state.as_mut() {
                    let qdepth = wants.queued();
                    if qdepth > 0 || !wants.watch.is_empty() {
                        if boot_extra && warm_book::boot_world_now() && qdepth == 0 {
                            drop(state);
                            drop(batch);
                            drop(built);
                            mem_seriesx_v4::purge_worker_exit();
                            return;
                        }
                        let watch_turn = (turn & 7) == 0;
                        turn = turn.wrapping_add(1);
                        let batch_max = target_batch_size(qdepth);
                        let now = Instant::now();
                        wants.take_batch_into(
                            &mut batch,
                            batch_max,
                            now,
                            watch_turn,
                            WATCH_SCAN,
                            |s, w| slot_readable(s) && crate::descriptor::record_at(s) == Some(*w),
                            host_addr_readable,
                        );
                        if !batch.is_empty() {
                            break;
                        }
                        if !wants.watch.is_empty() {
                            WAKE.wait_for(&mut state, RETRY_AFTER / 2);
                            continue;
                        }
                    } else if boot_extra && warm_book::boot_world_now() {
                        drop(state);
                        drop(batch);
                        drop(built);
                        mem_seriesx_v4::purge_worker_exit();
                        return;
                    } else if mem_seriesx_v4::enabled()
                        && mem_seriesx_v4::current_purge_epoch() != purge_epoch
                    {
                        if wants.shrink_idle() {
                            mem_seriesx_v4::note_dead_cache_dropped(1);
                        }
                        if batch.capacity() > steady_batch {
                            batch.shrink_to(steady_batch);
                        }
                        if built.capacity() > steady_batch {
                            built.shrink_to(steady_batch);
                        }
                    }
                }
                let epoch_due = mem_seriesx_v4::enabled()
                    && mem_seriesx_v4::current_purge_epoch() != purge_epoch;
                let trim_v2_due =
                    victory_core::slim::host_trim_v2() && victory_core::arena::trim_thread_due();
                if epoch_due || trim_v2_due {
                    parking_lot::MutexGuard::unlocked(&mut state, || {
                        if epoch_due {
                            mem_seriesx_v4::maybe_purge_thread(&mut purge_epoch);
                        } else {
                            victory_core::arena::trim_thread_v2();
                        }
                    });
                }
                WAKE.wait(&mut state);
            }
        }
        make_batch(&mut batch, &mut built);
        if mem_seriesx_v4::enabled() && mem_seriesx_v4::current_purge_epoch() != purge_epoch {
            if batch.capacity() > steady_batch && !warm_book::boot_fast_v3_enabled() {
                batch.shrink_to(steady_batch);
            }
            mem_seriesx_v4::maybe_purge_thread(&mut purge_epoch);
        }
    }
}

/// Conservative pre-allocation budget check for lazy worker images.
fn fits_budget(sampled: bool, desc: &ResourceDesc) -> bool {
    if !sampled {
        return true;
    }
    let Some(bytes) = desc.vulkan_image().ok().and_then(|image| {
        victory_vulkan::upload::byte_size_3d(image.format, image.width, image.height, image.depth)
    }) else {
        return true;
    };
    victory_vulkan::budget::admits_for_frame(crate::frame::current(), bytes)
}

/// A detile batch that failed to submit: the images whose pixels were in it are not made (all of
/// `built` when the batch names none).
fn retire_failed(built: &mut [(u64, Want, u32, u32)], failed_keys: &[usize]) {
    for (_, want, tex, encoded) in built {
        if *tex != 0 && (failed_keys.is_empty() || failed_keys.contains(&(want.addr as usize))) {
            crate::target::retire(want.addr as usize);
            *tex = 0;
            *encoded = 0;
        }
    }
}

/// Makes the images of a batch of wants under one GPU detile submission and
/// exposes their descriptor slots only after the detile batch is submitted.
fn make_batch(batch: &mut Vec<(u64, Want)>, built: &mut Vec<(u64, Want, u32, u32)>) {
    let scope = crate::target::gpu_detile::BatchScope::begin();
    built.clear();
    let mut flushed = 0usize;
    for (slot, want) in batch.drain(..) {
        let current = slot_readable(slot) && crate::descriptor::record_at(slot) == Some(want.words);
        let fits = fits_budget(current, &want.desc);
        if current && !fits {
            BUDGET_REFUSED.add(1);
        }
        let tex = if current && fits {
            crate::pipeline::vulkan::bind_placed_texture(
                want.addr,
                &want.desc,
                want.first,
                want.plane,
                want.view_dxgi,
                want.shape,
            )
        } else {
            0
        };
        let encoded = if tex != 0 {
            super::stamp::encode_tex_slot(tex, Some(&want.desc), want.plane, want.view_dxgi, want.shape)
        } else {
            0
        };
        built.push((slot, want, tex, encoded));
        if crate::target::gpu_detile::take_flush_request() {
            if let Some(rec) = crate::record::shared()
                && let Err(failed_keys) = crate::target::gpu_detile::flush_batch_and_clear(rec.device())
            {
                retire_failed(&mut built[flushed..], &failed_keys);
            }
            flushed = built.len();
        }
    }
    let dev = crate::record::shared();
    if let Err(failed_keys) = scope.finish(dev.as_ref().map(|r| r.device())) {
        retire_failed(&mut built[flushed..], &failed_keys);
    }
    let (mut made_n, mut superseded_n, mut failed_n, mut zero_addr_n) = (0u64, 0u64, 0u64, 0u64);
    let now = Instant::now();
    let wake_deferred = {
        let mut state = STATE.lock();
        let Some(wants) = state.as_mut() else {
            built.clear();
            return;
        };
        for (slot, want, tex, encoded) in built.drain(..) {
            let outcome = wants.finish(slot, &want, tex != 0, now);
            let final_outcome = if outcome == Finish::Write {
                if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
                    Finish::Superseded
                } else {
                    // SAFETY: the descriptor slot, 8 bytes at `+16`.
                    let address = unsafe { ((slot + 16) as *const u64).read_unaligned() };
                    if want.expect_dev_addr && address == 0 {
                        zero_addr_n += 1;
                        tracing::warn!(
                            slot = format_args!("{slot:#x}"),
                            "a texture's slot stored in a descriptor with no address"
                        );
                    }
                    if cas_slot_from_owed(slot, encoded) {
                        Finish::Write
                    } else {
                        Finish::Superseded
                    }
                }
            } else {
                outcome
            };
            match final_outcome {
                Finish::Write => made_n += 1,
                Finish::Superseded => superseded_n += 1,
                Finish::Failed => failed_n += 1,
            }
        }
        NOW.store(wants.queued() as u64, Relaxed);
        wants.take_wake_deferred()
    };
    if wake_deferred {
        WAKE.notify_all();
    }
    crate::list::bake::wake();
    if zero_addr_n > 0 {
        ZERO_ADDRESS.add(zero_addr_n);
    }
    if made_n > 0 {
        MADE.add(made_n);
    }
    if superseded_n > 0 {
        SUPERSEDED.add(superseded_n);
    }
    if failed_n > 0 {
        FAILED.add(failed_n);
    }
}

#[cfg(test)]
#[path = "tex_lazy_tests.rs"]
mod tests;
