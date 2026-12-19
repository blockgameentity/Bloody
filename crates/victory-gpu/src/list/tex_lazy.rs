//! Lazy placed textures: no guest thread makes an image (PLAN P5 (a)).
//!
//! Stamping writes the buffer address at `+16`, leaves `+24` as `0` (stand-in)
//! with its seal at `+28`, and queues `(slot, want)` for `tex-make-N` workers.
//! Workers pop newest-first from `Wants` and rotate overflowed/failed/unmapped
//! entries through `Watch` so early stalls never starve later streamed textures.
//! `VICTORY_TEX_LAZY=0` makes images inline again.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::resource::ResourceDesc;

fn workers() -> usize {
    (std::thread::available_parallelism().map_or(4, |n| n.get()) / 3).clamp(3, 8)
}

const QUEUE_MOST: usize = (victory_vulkan::pipeline::SAMPLED_COUNT / 2) as usize;
const RETRY_AFTER: Duration = Duration::from_millis(100);

/// Whether images are made on workers (default; `VICTORY_TEX_LAZY=0` is inline).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_LAZY").is_none_or(|v| v != "0"))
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
    entries: HashMap<u64, (Want, Instant)>,
    ring: VecDeque<u64>,
    cap: usize,
}

impl Watch {
    fn new(cap: usize) -> Self {
        Self { entries: HashMap::new(), ring: VecDeque::new(), cap }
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

    fn remove(&mut self, slot: u64) { self.entries.remove(&slot); }
    fn is_empty(&self) -> bool { self.entries.is_empty() }

    fn retire_range(&mut self, start: u64, end: u64) {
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
    entries: HashMap<u64, Entry>,
    order: VecDeque<u64>,
    queued: usize,
    cap: usize,
    watch: Watch,
}

impl Wants {
    pub(super) fn new(cap: usize) -> Wants {
        Wants { cap, watch: Watch::new(cap.saturating_mul(2).max(64)), ..Wants::default() }
    }

    pub(super) fn owe(&mut self, slot: u64, want: Want, now: Instant, dropped: &mut Vec<u64>) -> Owe {
        self.watch.remove(slot);
        let out = match self.entries.get_mut(&slot) {
            Some(e) if e.want == want => match e.phase {
                Phase::Queued | Phase::Making => return Owe::Pending,
                Phase::Failed(at) if now.saturating_duration_since(at) < RETRY_AFTER => return Owe::Cooldown,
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
        while self.queued > self.cap || self.order.len() > 2 * self.cap + 16 {
            let Some(old) = self.order.pop_front() else { break };
            if self.entries.get(&old).is_some_and(|e| e.phase == Phase::Queued) {
                if let Some(evicted) = self.entries.remove(&old) {
                    self.watch.push(old, evicted.want, now);
                }
                self.queued -= 1;
                dropped.push(old);
            }
        }
        out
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

    pub(super) fn take_batch(
        &mut self,
        max: usize,
        now: Instant,
        watch_turn: bool,
        max_scan: usize,
        slot_live: impl Fn(u64, &[u32; 3]) -> bool,
        addr_ready: impl Fn(u64) -> bool,
    ) -> Vec<(u64, Want)> {
        let mut out = Vec::with_capacity(max);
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
        out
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
        self.entries.retain(|&slot, e| {
            let keep = slot < start || slot >= end;
            if !keep && e.phase == Phase::Queued {
                self.queued = self.queued.saturating_sub(1);
            }
            keep
        });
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

static OWED: AtomicU64 = AtomicU64::new(0);
static QUEUED: AtomicU64 = AtomicU64::new(0);
static NO_ADDRESS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static BUDGET_REFUSED: AtomicU64 = AtomicU64::new(0);
static SUPERSEDED: AtomicU64 = AtomicU64::new(0);
static HIGH: AtomicU64 = AtomicU64::new(0);
static NOW: AtomicU64 = AtomicU64::new(0);
static ZERO_ADDRESS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) fn refused_no_address() -> u64 { NO_ADDRESS.load(Relaxed) }

#[cfg(test)]
pub(super) fn queued_now() -> usize { STATE.lock().as_ref().map_or(0, Wants::queued) }

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("owed", &OWED), ("queued", &QUEUED), ("refused_no_address", &NO_ADDRESS),
        ("dropped", &DROPPED), ("made", &MADE), ("failed", &FAILED),
        ("budget_refused", &BUDGET_REFUSED), ("superseded", &SUPERSEDED),
        ("queue_high", &HIGH), ("queue_now", &NOW), ("stored_zero_address", &ZERO_ADDRESS),
    ] {
        out.push((format!("lazy.{name}"), v.load(Relaxed)));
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

pub(super) fn owe(slot: u64, want: Want, dev_addr: u64) -> OweOutcome {
    if dev_addr == 0 {
        if want.addr < 0x10000 {
            NO_ADDRESS.fetch_add(1, Relaxed);
            return OweOutcome::Refused;
        }
        if !host_addr_readable(want.addr) {
            NO_ADDRESS.fetch_add(1, Relaxed);
            return OweOutcome::Retry;
        }
    }
    STARTED.call_once(|| {
        crate::counters::register_provider(fields);
        let count = workers();
        tracing::info!(workers = count, cap = QUEUE_MOST, "placed textures are made on tex-make threads (VICTORY_TEX_LAZY=0: inline)");
        for n in 0..count {
            if let Err(why) = std::thread::Builder::new().name(format!("tex-make-{n}")).spawn(run) {
                tracing::warn!(%why, "a texture making thread did not start");
            }
        }
    });
    OWED.fetch_add(1, Relaxed);
    let mut dropped = Vec::new();
    let result = {
        let mut state = STATE.lock();
        if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
            return OweOutcome::Refused;
        }
        let wants = state.get_or_insert_with(|| Wants::new(QUEUE_MOST));
        let result = wants.owe(slot, want, Instant::now(), &mut dropped);
        if result != Owe::Cooldown {
            clear_slot_qword(slot);
        }
        let queued = wants.queued() as u64;
        NOW.store(queued, Relaxed);
        HIGH.fetch_max(queued, Relaxed);
        result
    };
    if result == Owe::Queued {
        QUEUED.fetch_add(1, Relaxed);
        WAKE.notify_one();
    }
    if !dropped.is_empty() {
        DROPPED.fetch_add(dropped.len() as u64, Relaxed);
        WAKE.notify_one();
    }
    if result == Owe::Cooldown { OweOutcome::Retry } else { OweOutcome::Owed }
}

fn run() {
    victory_core::topology::pin_background_worker();
    let _producer = victory_vulkan::detile::ProducerGuard::enter();
    static TURN: AtomicU32 = AtomicU32::new(0);
    const WATCH_SCAN: usize = 64;
    const BATCH_MAX: usize = 16;
    loop {
        let batch = {
            let mut state = STATE.lock();
            loop {
                let watch_turn = (TURN.fetch_add(1, Relaxed) & 7) == 0;
                let now = Instant::now();
                if let Some(wants) = state.as_mut() {
                    let jobs = wants.take_batch(
                        BATCH_MAX,
                        now,
                        watch_turn,
                        WATCH_SCAN,
                        |s, w| slot_readable(s) && crate::descriptor::record_at(s) == Some(*w),
                        host_addr_readable,
                    );
                    if !jobs.is_empty() {
                        break jobs;
                    }
                    if !wants.watch.is_empty() {
                        WAKE.wait_for(&mut state, RETRY_AFTER / 2);
                        continue;
                    }
                }
                WAKE.wait(&mut state);
            }
        };
        make_batch(batch);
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
fn retire_failed(built: &mut [(u64, Want, u32)], failed_keys: &[usize]) {
    for (_, want, tex) in built {
        if *tex != 0 && (failed_keys.is_empty() || failed_keys.contains(&(want.addr as usize))) {
            crate::target::retire(want.addr as usize);
            *tex = 0;
        }
    }
}

/// Makes the images of a batch of wants under one GPU detile submission and
/// exposes their descriptor slots only after the detile batch is submitted.
fn make_batch(batch: Vec<(u64, Want)>) {
    let scope = crate::target::gpu_detile::BatchScope::begin();
    let mut built: Vec<(u64, Want, u32)> = Vec::with_capacity(batch.len());
    // Entries before this index went out in an early flush (another thread was waiting on them).
    let mut flushed = 0usize;
    for (slot, want) in batch {
        let current = slot_readable(slot) && crate::descriptor::record_at(slot) == Some(want.words);
        let fits = fits_budget(current, &want.desc);
        if current && !fits {
            BUDGET_REFUSED.fetch_add(1, Relaxed);
        }
        let tex = if current && fits {
            crate::pipeline::vulkan::bind_placed_texture(
                want.addr, &want.desc, want.first, want.plane, want.view_dxgi, want.shape,
            )
        } else {
            0
        };
        built.push((slot, want, tex));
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
    let (mut made_n, mut superseded_n, mut failed_n) = (0u64, 0u64, 0u64);
    {
        let mut state = STATE.lock();
        let Some(wants) = state.as_mut() else { return };
        let now = Instant::now();
        for (slot, want, tex) in built {
            let outcome = wants.finish(slot, &want, tex != 0, now);
            let final_outcome = if outcome == Finish::Write {
                if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
                    Finish::Superseded
                } else {
                    // SAFETY: the descriptor slot, 8 bytes at `+16`.
                    let address = unsafe { ((slot + 16) as *const u64).read_unaligned() };
                    if want.expect_dev_addr && address == 0 {
                        ZERO_ADDRESS.fetch_add(1, Relaxed);
                        tracing::warn!(slot = format_args!("{slot:#x}"), "a texture's slot stored in a descriptor with no address");
                    }
                    let encoded = super::stamp::encode_tex_slot(
                        tex, Some(&want.desc), want.plane, want.view_dxgi, want.shape,
                    );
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
    if made_n > 0 { MADE.fetch_add(made_n, Relaxed); }
    if superseded_n > 0 { SUPERSEDED.fetch_add(superseded_n, Relaxed); }
    if failed_n > 0 { FAILED.fetch_add(failed_n, Relaxed); }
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
}
