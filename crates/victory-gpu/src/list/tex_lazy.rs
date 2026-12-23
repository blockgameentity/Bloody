//! Lazy placed textures: no guest thread makes an image (PLAN P5 (a)).
//!
//! Stamping writes the buffer address at `+16`, leaves `+24` as `0` (stand-in)
//! with its seal at `+28`, and queues `(slot, want)` for `tex-make-N` workers.
//! Workers pop newest-first from `Wants` and rotate overflowed/failed/unmapped
//! entries through `Watch` so early stalls never starve later streamed textures.
//! `VICTORY_TEX_LAZY=0` makes images inline again.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;

use crate::resource::ResourceDesc;
use crate::sharded::Sharded;

fn workers() -> usize {
    (std::thread::available_parallelism().map_or(4, |n| n.get()) / 3).clamp(3, 8)
}

const QUEUE_MOST: usize = (victory_vulkan::pipeline::SAMPLED_COUNT / 2) as usize;
const RETRY_AFTER: Duration = Duration::from_millis(100);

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

/// What a descriptor slot wants: the texture at `addr` matching `words`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Want {
    pub addr: u64,
    pub desc: ResourceDesc,
    pub words: [u32; 3],
    pub first: u32,
    pub plane: crate::target::Plane,
    pub view_dxgi: u32,
    pub shape: victory_vulkan::view_shape::ViewShape,
    /// False when CPU-readable memory suffices even with `dev_addr == 0`.
    pub expect_dev_addr: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase { Queued, Making, Failed(Instant) }

struct Entry { want: Want, phase: Phase }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Owe { Pending, Cooldown, Queued }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OweOutcome { Owed, Retry, Refused }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Finish { Write, Superseded, Failed }

/// Rotating watch ring for overflowed, unmapped, or failed wants so early
/// stalls never starve later streamed textures.
#[derive(Default)]
struct Watch {
    entries: FxHashMap<u64, (Want, Instant)>,
    ring: VecDeque<u64>,
    cap: usize,
}

impl Watch {
    fn new(cap: usize) -> Self {
        Self { entries: FxHashMap::default(), ring: VecDeque::new(), cap }
    }

    fn push(&mut self, slot: u64, want: Want, due: Instant) {
        if self.cap == 0 { return; }
        if let Some(entry) = self.entries.get_mut(&slot) {
            *entry = (want, due);
            return;
        }
        while self.entries.len() >= self.cap {
            let Some(evict) = self.ring.pop_front() else { break };
            self.entries.remove(&evict);
        }
        self.entries.insert(slot, (want, due));
        self.ring.push_back(slot);
    }

    #[inline]
    fn remove(&mut self, slot: u64) {
        if !self.entries.is_empty() {
            self.entries.remove(&slot);
        }
    }
    fn is_empty(&self) -> bool { self.entries.is_empty() }

    fn retire_range(&mut self, start: u64, end: u64) {
        if self.entries.is_empty() { return; }
        self.entries.retain(|&slot, _| slot < start || slot >= end);
        if self.entries.is_empty() { self.ring.clear(); }
    }

    fn pop_ready(
        &mut self,
        now: Instant,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) -> Option<(u64, Want)> {
        for _ in 0..max_scan.min(self.ring.len()) {
            let slot = self.ring.pop_front()?;
            let Some(&(want, due)) = self.entries.get(&slot) else { continue };
            if !slot_live(slot, &want.words) {
                self.entries.remove(&slot);
                continue;
            }
            if now >= due && addr_ready(want.addr) {
                self.entries.remove(&slot);
                return Some((slot, want));
            }
            self.ring.push_back(slot);
        }
        None
    }
}

/// The queue: pure data, unit-tested without a device.
#[derive(Default)]
pub(super) struct Wants {
    entries: FxHashMap<u64, Entry>,
    order: VecDeque<u64>,
    queued: usize,
    cap: usize,
    watch: Watch,
}

impl Wants {
    pub(super) fn new(cap: usize) -> Wants {
        Wants { cap, watch: Watch::new(cap.saturating_mul(2).max(64)), ..Wants::default() }
    }

    #[cfg(test)]
    pub(super) fn owe(&mut self, slot: u64, want: Want, now: Instant, dropped: &mut Vec<u64>) -> Owe {
        let (out, _) = self.owe_inner(slot, want, now, Some(dropped));
        out
    }

    pub(super) fn owe_count(&mut self, slot: u64, want: Want, now: Instant) -> (Owe, usize) {
        self.owe_inner(slot, want, now, None)
    }

    fn owe_inner(
        &mut self,
        slot: u64,
        want: Want,
        now: Instant,
        mut dropped: Option<&mut Vec<u64>>,
    ) -> (Owe, usize) {
        self.watch.remove(slot);
        let out = match self.entries.get_mut(&slot) {
            Some(e) if e.want == want => match e.phase {
                Phase::Queued | Phase::Making => return (Owe::Pending, 0),
                Phase::Failed(at) if now.saturating_duration_since(at) < RETRY_AFTER => return (Owe::Cooldown, 0),
                Phase::Failed(_) => {
                    e.phase = Phase::Queued;
                    self.queued += 1;
                    self.order.push_back(slot);
                    Owe::Queued
                }
            },
            Some(e) => {
                if e.phase != Phase::Queued {
                    self.queued += 1;
                    self.order.push_back(slot);
                }
                e.want = want;
                e.phase = Phase::Queued;
                Owe::Queued
            }
            None => {
                self.entries.insert(slot, Entry { want, phase: Phase::Queued });
                self.queued += 1;
                self.order.push_back(slot);
                Owe::Queued
            }
        };
        let mut dropped_n = 0usize;
        while self.queued > self.cap || self.order.len() > 2 * self.cap + 16 {
            let Some(old) = self.order.pop_front() else { break };
            if self.entries.get(&old).is_some_and(|e| e.phase == Phase::Queued) {
                if let Some(evicted) = self.entries.remove(&old) {
                    self.watch.push(old, evicted.want, now);
                }
                self.queued -= 1;
                dropped_n += 1;
                if let Some(d) = dropped.as_deref_mut() {
                    d.push(old);
                }
            }
        }
        (out, dropped_n)
    }

    pub(super) fn take(&mut self) -> Option<(u64, Want)> {
        while let Some(slot) = self.order.pop_back() {
            if let Some(e) = self.entries.get_mut(&slot) && e.phase == Phase::Queued {
                e.phase = Phase::Making;
                self.queued -= 1;
                return Some((slot, e.want));
            }
        }
        None
    }

    fn take_watch(
        &mut self,
        now: Instant,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) -> Option<(u64, Want)> {
        while let Some((slot, want)) = self.watch.pop_ready(now, max_scan, &slot_live, &addr_ready) {
            match self.entries.get_mut(&slot) {
                Some(e) if matches!(e.phase, Phase::Queued | Phase::Making) => continue,
                Some(e) => { e.want = want; e.phase = Phase::Making; }
                None => { self.entries.insert(slot, Entry { want, phase: Phase::Making }); }
            }
            return Some((slot, want));
        }
        None
    }

    pub(super) fn take_batch_into(
        &mut self,
        out: &mut Vec<(u64, Want)>,
        max: usize,
        now: Instant,
        watch_turn: bool,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) {
        out.clear();
        if watch_turn {
            while out.len() < max {
                let Some(job) = self.take_watch(now, max_scan, &slot_live, &addr_ready) else { break };
                out.push(job);
            }
        }
        while out.len() < max {
            let Some(job) = self.take() else { break };
            out.push(job);
        }
        if !watch_turn {
            while out.len() < max {
                let Some(job) = self.take_watch(now, max_scan, &slot_live, &addr_ready) else { break };
                out.push(job);
            }
        }
    }

    pub(super) fn finish(&mut self, slot: u64, want: &Want, made: bool, now: Instant) -> Finish {
        let Some(e) = self.entries.get_mut(&slot) else { return Finish::Superseded };
        if e.want != *want || e.phase != Phase::Making { return Finish::Superseded; }
        if made {
            self.entries.remove(&slot);
            self.watch.remove(slot);
            Finish::Write
        } else {
            e.phase = Phase::Failed(now);
            self.watch.push(slot, *want, now + RETRY_AFTER);
            Finish::Failed
        }
    }

    pub(super) fn queued(&self) -> usize { self.queued }

    pub(super) fn retire_range(&mut self, start: u64, end: u64) {
        if !self.entries.is_empty() {
            self.entries.retain(|&slot, e| {
                let keep = slot < start || slot >= end;
                if !keep && e.phase == Phase::Queued {
                    self.queued = self.queued.saturating_sub(1);
                }
                keep
            });
        }
        self.watch.retire_range(start, end);
        if self.entries.is_empty() {
            self.order.clear();
            self.queued = 0;
        }
    }
}

static STATE: Mutex<Option<Wants>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
static STARTED_FLAG: AtomicU8 = AtomicU8::new(0);

/// Sharded counter with `#[cfg(test)] load()` compatibility for `tex_lazy_tests.rs`.
struct ShardedCount(Sharded);
impl ShardedCount {
    const fn new() -> Self { Self(Sharded::new()) }
    #[inline] fn add(&self, n: u64) { self.0.add(n); }
    #[inline] fn get(&self) -> u64 { self.0.get() }
    #[cfg(test)]
    fn load(&self, _order: std::sync::atomic::Ordering) -> u64 { self.0.get() }
}

static OWED: Sharded = Sharded::new();
static QUEUED: Sharded = Sharded::new();
static NO_ADDRESS: ShardedCount = ShardedCount::new();
static DROPPED: Sharded = Sharded::new();
static MADE: Sharded = Sharded::new();
static FAILED: Sharded = Sharded::new();
static BUDGET_REFUSED: Sharded = Sharded::new();
static SUPERSEDED: Sharded = Sharded::new();
static HIGH: AtomicU64 = AtomicU64::new(0);
static NOW: AtomicU64 = AtomicU64::new(0);
static ZERO_ADDRESS: Sharded = Sharded::new();

#[cfg(test)]
pub(super) fn refused_no_address() -> u64 { NO_ADDRESS.get() }

#[cfg(test)]
pub(super) fn queued_now() -> usize { STATE.lock().as_ref().map_or(0, Wants::queued) }

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("owed", OWED.get()), ("queued", QUEUED.get()), ("refused_no_address", NO_ADDRESS.get()),
        ("dropped", DROPPED.get()), ("made", MADE.get()), ("failed", FAILED.get()),
        ("budget_refused", BUDGET_REFUSED.get()), ("superseded", SUPERSEDED.get()),
        ("queue_high", HIGH.load(Relaxed)), ("queue_now", NOW.load(Relaxed)),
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
                .compare_exchange(owed, owed | u64::from(value), std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire)
                .is_ok()
        } else if (at as *const u64).read_unaligned() == owed {
            (at as *mut u64).write_unaligned(owed | u64::from(value));
            true
        } else {
            false
        }
    };
    if ok {
        crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, at, 8);
    }
    ok
}

pub(super) fn slot_readable(slot: u64) -> bool {
    slot >= 0x10000 && crate::resource::readable_end(slot).is_some_and(|end| slot.saturating_add(32) <= end)
}

pub(crate) fn retire_range(start: u64, end: u64) {
    if end <= start { return; }
    let mut state = STATE.lock();
    if let Some(wants) = state.as_mut() {
        wants.retire_range(start, end);
        NOW.store(wants.queued() as u64, Relaxed);
    }
}

pub(super) fn host_addr_readable(addr: u64) -> bool {
    addr >= 0x10000 && crate::resource::readable_end(addr).is_some()
}

#[cold]
fn ensure_started() {
    STARTED.call_once(|| {
        crate::counters::register_provider(fields);
        let count = workers();
        tracing::info!(workers = count, cap = QUEUE_MOST, "placed textures are made on tex-make threads (VICTORY_TEX_LAZY=0: inline)");
        for n in 0..count {
            if let Err(why) = std::thread::Builder::new().name(format!("tex-make-{n}")).spawn(run) {
                tracing::warn!(%why, "a texture making thread did not start");
            }
        }
        STARTED_FLAG.store(1, Relaxed);
    });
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
    let (result, dropped_n) = {
        let mut state = STATE.lock();
        if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
            return OweOutcome::Refused;
        }
        let wants = state.get_or_insert_with(|| Wants::new(QUEUE_MOST));
        let (result, dropped_n) = wants.owe_count(slot, want, Instant::now());
        if result != Owe::Cooldown {
            clear_slot_qword(slot);
        }
        let queued = wants.queued() as u64;
        NOW.store(queued, Relaxed);
        if queued > HIGH.load(Relaxed) {
            HIGH.fetch_max(queued, Relaxed);
        }
        (result, dropped_n)
    };
    if result == Owe::Queued {
        QUEUED.add(1);
    }
    if dropped_n > 0 {
        DROPPED.add(dropped_n as u64);
    }
    if result == Owe::Queued || dropped_n > 0 {
        WAKE.notify_one();
    }
    if result == Owe::Cooldown { OweOutcome::Retry } else { OweOutcome::Owed }
}

fn run() {
    victory_core::topology::pin_background_worker();
    let _producer = victory_vulkan::detile::ProducerGuard::enter();
    const WATCH_SCAN: usize = 64;
    const BATCH_MAX: usize = 16;
    let mut turn = 0u32;
    let mut batch: Vec<(u64, Want)> = Vec::with_capacity(BATCH_MAX);
    let mut built: Vec<(u64, Want, u32, u32)> = Vec::with_capacity(BATCH_MAX);
    loop {
        {
            let mut state = STATE.lock();
            loop {
                if let Some(wants) = state.as_mut() {
                    if wants.queued() > 0 || !wants.watch.is_empty() {
                        let watch_turn = (turn & 7) == 0;
                        turn = turn.wrapping_add(1);
                        let now = Instant::now();
                        wants.take_batch_into(
                            &mut batch,
                            BATCH_MAX,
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
                    }
                }
                WAKE.wait(&mut state);
            }
        }
        make_batch(&mut batch, &mut built);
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
    // Entries before this index went out in an early flush (another thread was waiting on them).
    let mut flushed = 0usize;
    for (slot, want) in batch.drain(..) {
        let current = slot_readable(slot) && crate::descriptor::record_at(slot) == Some(want.words);
        let fits = fits_budget(current, &want.desc);
        if current && !fits {
            BUDGET_REFUSED.add(1);
        }
        let tex = if current && fits {
            crate::pipeline::vulkan::bind_placed_texture(
                want.addr, &want.desc, want.first, want.plane, want.view_dxgi, want.shape,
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
        // A thread asleep on one of our pending textures (`gpu_detile::wait_pending`) is a
        // `heap-publish` or title thread: submit what we have now, not after the other 15.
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
    {
        let mut state = STATE.lock();
        let Some(wants) = state.as_mut() else { built.clear(); return };
        let now = Instant::now();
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
                        tracing::warn!(slot = format_args!("{slot:#x}"), "a texture's slot stored in a descriptor with no address");
                    }
                    if cas_slot_from_owed(slot, encoded) { Finish::Write } else { Finish::Superseded }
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
    }
    if zero_addr_n > 0 { ZERO_ADDRESS.add(zero_addr_n); }
    if made_n > 0 { MADE.add(made_n); }
    if superseded_n > 0 { SUPERSEDED.add(superseded_n); }
    if failed_n > 0 { FAILED.add(failed_n); }
}

#[cfg(test)]
#[path = "tex_lazy_tests.rs"]
mod tests;

#[cfg(test)]
mod watch_tests {
    use super::*;

    fn mk_want(addr: u64) -> Want {
        Want {
            addr,
            desc: ResourceDesc::from_words([0; 14]),
            words: [1, addr as u32, 0],
            first: 0,
            plane: crate::target::Plane::Default,
            view_dxgi: 0,
            shape: victory_vulkan::view_shape::ViewShape::PLAIN,
            expect_dev_addr: true,
        }
    }

    #[test]
    fn watch_rotates_past_unmapped_early_wants_without_starving_later_textures() {
        let mut w = Wants::new(2);
        let t0 = Instant::now();
        let mut dropped = vec![];
        // Slots 1 & 2 overflow into Watch when 3 & 4 arrive.
        for i in 1..=4u64 {
            w.owe(i * 32, mk_want(i), t0, &mut dropped);
        }
        assert_eq!(dropped, [32, 64]);
        // Drain newest active items first (4, 3).
        assert_eq!(w.take().unwrap().0, 128);
        assert_eq!(w.take().unwrap().0, 96);
        assert!(w.take().is_none());

        // Slot 32 (addr 1) is unmapped, slot 64 (addr 2) is ready: Watch rotates past 32!
        let (s, _) = w
            .take_watch(t0, 8, |_, _| true, |addr| addr == 2)
            .expect("ready watched slot 64 must not be starved by unmapped slot 32");
        assert_eq!(s, 64);
        assert_eq!(w.finish(s, &mk_want(2), true, t0), Finish::Write);

        // Once addr 1 commits, rotating Watch picks up slot 32 cleanly.
        assert!(w.take_watch(t0, 8, |_, _| true, |addr| addr == 2).is_none());
        let (s2, want1) = w.take_watch(t0, 8, |_, _| true, |addr| addr == 1).unwrap();
        assert_eq!(s2, 32);
        // Failed build re-enters Watch behind RETRY_AFTER cooldown.
        assert_eq!(w.finish(s2, &want1, false, t0), Finish::Failed);
        assert!(w.take_watch(t0, 8, |_, _| true, |_| true).is_none());
        let (s3, _) = w.take_watch(t0 + RETRY_AFTER, 8, |_, _| true, |_| true).unwrap();
        assert_eq!(s3, 32);
    }

    #[test]
    fn take_batch_into_reuses_buffer_and_enabled_is_cached() {
        let mut w = Wants::new(8);
        let t0 = Instant::now();
        let mut dropped = vec![];
        for i in 1..=3u64 {
            w.owe(i * 32, mk_want(i), t0, &mut dropped);
        }
        let mut buf = Vec::with_capacity(4);
        let cap = buf.capacity();
        w.take_batch_into(&mut buf, 2, t0, false, 8, |_, _| true, |_| true);
        assert_eq!(buf.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [96, 64]);
        assert_eq!(buf.capacity(), cap);
        w.take_batch_into(&mut buf, 2, t0, false, 8, |_, _| true, |_| true);
        assert_eq!(buf.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [32]);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(enabled(), enabled());
    }
}
