//! Lazy placed textures: no guest thread makes an image (PLAN P5 (a)).
//!
//! A descriptor slot that names a texture the title placed in its own memory
//! used to be turned into a Vulkan image where it was stamped: on the record
//! thread for the resource heap, on the five Subrender job threads for a root
//! table (readability, a dedicated allocation, a tiled read, an upload:
//! 1-7 ms each, 20k+ of them while the title streams). Now the stamping thread
//! does only what is cheap and always valid for the GPU to read:
//!
//! * the buffer address (the import) goes into `+16` at once ([`stamp`]); a
//!   descriptor that is *owed* an image never carries a zero address, and one
//!   that has none is not owed at all ([`owe`] refuses it, see H1 in PLAN 11.1);
//! * the texture slot at `+24` reads `0`, the stand-in, until the image exists;
//! * "slot `i` wants texture `T`" is queued, and `tex-make-N` threads make the
//!   image and store the slot (one 32-bit store, so a reader sees the stand-in
//!   or the whole descriptor, never a mix; the Set 1 ring entry is written
//!   before the store).
//!
//! The queue is newest-first (a descriptor the title has just written is the
//! one about to be sampled) and bounded by the ring that the images land in: a
//! want that would be overwritten in the ring before a worker reaches it is
//! dropped, not made. The title rewriting a descriptor replaces its want, so a
//! worker never writes an image into a descriptor that names another texture.
//! `VICTORY_TEX_LAZY=0` makes images inline again, as before.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Release};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::resource::ResourceDesc;

/// Threads making images, scaled dynamically with host core count.
fn workers() -> usize {
    (std::thread::available_parallelism().map_or(4, |n| n.get()) / 3).clamp(3, 8)
}

/// Wants kept: the placed ring, as many images as fit before the first one a
/// worker has not reached would be overwritten.
const QUEUE_MOST: usize = (victory_vulkan::pipeline::SAMPLED_COUNT / 2) as usize;

/// A texture that could not be made (memory not backed yet) is asked for again
/// after this long, not at every publish.
const RETRY_AFTER: Duration = Duration::from_millis(100);

/// Whether images are made on workers (default; `VICTORY_TEX_LAZY=0` is the
/// inline path). The first GPU runs of lazy textures on the integration
/// branch faulted the card (Xid 109 + 31); that was the Set 1 slot mask, not
/// the lazy path -- with the mask fixed (`2bc90ef`) three 20 s saved-profile
/// loads ran clean with 31,741-33,461 textures made off-thread,
/// `stored_zero_address = 0`, and no Xid.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_LAZY").is_none_or(|v| v != "0"))
}

/// What a descriptor slot wants: the texture at `addr`, as the record at the
/// slot (`words`: tag, index, generation) names it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Want {
    pub addr: u64,
    pub desc: ResourceDesc,
    pub words: [u32; 3],
    /// The view's most detailed mip (`resource::first_mip`).
    pub first: u32,
    /// Depth/stencil plane selected by the SRV format (`view_words[0]`).
    pub plane: crate::target::Plane,
    /// Typed DXGI view format (`view_words[0]`, `0` = resource default).
    pub view_dxgi: u32,
    /// The array / cube shape of the view (`stamp::resolved_shape`).
    pub shape: victory_vulkan::view_shape::ViewShape,
    /// Whether the descriptor slot carries a non-zero device address at `+16`.
    /// Placed textures whose host memory is CPU-readable can be bound into
    /// Set 1 even when `dev_addr == 0` (`image_sample` only reads `word6`).
    pub expect_dev_addr: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Queued,
    Making,
    Failed(Instant),
}

struct Entry {
    want: Want,
    phase: Phase,
}

/// What [`Wants::owe`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Owe {
    /// The same texture is already queued or being made by a worker.
    Pending,
    /// The same texture failed recently and is waiting out [`RETRY_AFTER`].
    Cooldown,
    /// Newly queued, or queued again with another texture.
    Queued,
}

/// Result of asking [`owe`] to queue a placed texture for a worker.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OweOutcome {
    /// Queued or already being made by a worker; slot carries `owed_qword`.
    Owed,
    /// Valid host address (`>= 0x10000`) not yet mapped/committed, or in retry
    /// cooldown after a failed build: caller should schedule a bounded retry.
    Retry,
    /// No usable address (e.g. null descriptor `< 0x10000`) or slot no longer
    /// matches `want.words`: do not retry.
    Refused,
}

/// What [`Wants::finish`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Finish {
    /// The want is still the slot's: store the image's slot.
    Write,
    /// The slot wants something else now (or nothing); the image is not stored.
    Superseded,
    /// No image could be made; asked for again after [`RETRY_AFTER`].
    Failed,
}

/// The queue: pure data, so its rules are unit-tested without a device.
#[derive(Default)]
pub(super) struct Wants {
    entries: HashMap<u64, Entry>,
    /// Slot addresses in the order asked; workers take from the back.
    order: VecDeque<u64>,
    queued: usize,
    cap: usize,
}

impl Wants {
    pub(super) fn new(cap: usize) -> Wants {
        Wants {
            cap,
            ..Wants::default()
        }
    }

    /// Slot `slot` wants `want`. Slots dropped to stay within the cap are
    /// pushed onto `dropped`.
    pub(super) fn owe(
        &mut self,
        slot: u64,
        want: Want,
        now: Instant,
        dropped: &mut Vec<u64>,
    ) -> Owe {
        let out = match self.entries.get_mut(&slot) {
            Some(e) if e.want == want => match e.phase {
                Phase::Queued | Phase::Making => return Owe::Pending,
                Phase::Failed(at) if now.saturating_duration_since(at) < RETRY_AFTER => {
                    return Owe::Cooldown;
                }
                Phase::Failed(_) => {
                    e.phase = Phase::Queued;
                    self.queued += 1;
                    self.order.push_back(slot);
                    Owe::Queued
                }
            },
            Some(e) => {
                // Another texture: the key is in `order` only if it was queued.
                if e.phase != Phase::Queued {
                    self.queued += 1;
                    self.order.push_back(slot);
                }
                e.want = want;
                e.phase = Phase::Queued;
                Owe::Queued
            }
            None => {
                self.entries.insert(
                    slot,
                    Entry {
                        want,
                        phase: Phase::Queued,
                    },
                );
                self.queued += 1;
                self.order.push_back(slot);
                Owe::Queued
            }
        };
        while self.queued > self.cap || self.order.len() > 2 * self.cap + 16 {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&old)
                .is_some_and(|e| e.phase == Phase::Queued)
            {
                self.entries.remove(&old);
                self.queued -= 1;
                dropped.push(old);
            }
        }
        out
    }

    /// The newest want not being made: `(slot, want)`, now `Making`.
    pub(super) fn take(&mut self) -> Option<(u64, Want)> {
        while let Some(slot) = self.order.pop_back() {
            if let Some(e) = self.entries.get_mut(&slot)
                && e.phase == Phase::Queued
            {
                e.phase = Phase::Making;
                self.queued -= 1;
                return Some((slot, e.want));
            }
        }
        None
    }

    /// A worker is done with `want` of `slot`: `made` says whether an image
    /// exists. The caller stores the slot while holding the lock on a
    /// [`Finish::Write`].
    pub(super) fn finish(&mut self, slot: u64, want: &Want, made: bool, now: Instant) -> Finish {
        let Some(e) = self.entries.get_mut(&slot) else {
            return Finish::Superseded;
        };
        if e.want != *want || e.phase != Phase::Making {
            return Finish::Superseded;
        }
        if made {
            self.entries.remove(&slot);
            Finish::Write
        } else {
            e.phase = Phase::Failed(now);
            Finish::Failed
        }
    }

    pub(super) fn queued(&self) -> usize {
        self.queued
    }

    /// Drops any tracked wants inside `[start, end)` (e.g. a released heap).
    pub(super) fn retire_range(&mut self, start: u64, end: u64) {
        self.entries.retain(|&slot, e| {
            let keep = slot < start || slot >= end;
            if !keep && e.phase == Phase::Queued {
                self.queued = self.queued.saturating_sub(1);
            }
            keep
        });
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
/// Textures made whose descriptor read address 0 when its slot was stored:
/// the H1 invariant, must stay 0.
static ZERO_ADDRESS: AtomicU64 = AtomicU64::new(0);

/// Stamps that would have been owed but had no address (tests).
#[cfg(test)]
pub(super) fn refused_no_address() -> u64 {
    NO_ADDRESS.load(Relaxed)
}

/// Wants waiting for a worker (tests).
#[cfg(test)]
pub(super) fn queued_now() -> usize {
    STATE.lock().as_ref().map_or(0, Wants::queued)
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("owed", &OWED),
        ("queued", &QUEUED),
        ("refused_no_address", &NO_ADDRESS),
        ("dropped", &DROPPED),
        ("made", &MADE),
        ("failed", &FAILED),
        ("budget_refused", &BUDGET_REFUSED),
        ("superseded", &SUPERSEDED),
        ("queue_high", &HIGH),
        ("queue_now", &NOW),
        ("stored_zero_address", &ZERO_ADDRESS),
    ] {
        out.push((format!("lazy.{name}"), v.load(Relaxed)));
    }
}

/// Stores `value` at the texture-slot word of descriptor slot `slot` (`+24`).
/// One aligned 32-bit store: the GPU reads the stand-in or the slot. Not into
/// a slot the title took back (no [`super::stamp::SLOT_MARK`]).
pub(super) fn store_slot(slot: u64, value: u32) {
    if !super::stamp::owned(slot) {
        return;
    }
    let at = slot + 24;
    // SAFETY: `slot` is a 32-byte descriptor slot in title memory (checked by
    // `descriptor::view` before anything is owed); `at` is inside it.
    unsafe {
        if at.is_multiple_of(4) {
            AtomicU32::from_ptr(at as *mut u32).store(value, Release);
        } else {
            (at as *mut u32).write_unaligned(value);
        }
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, at, 4);
}

/// The `+24..+32` of an owed slot: the stand-in `0` and the slot's seal.
fn owed_qword(slot: u64) -> u64 {
    u64::from(super::stamp::seal_for(slot)) << 32
}

/// Writes [`owed_qword`] when queueing a deferred `View::Placed` slot we still
/// own, so [`cas_slot_from_owed`] sees the title reusing the page: a list
/// node's NULL `next` there is zero, which a plain zero could not tell apart.
fn clear_slot_qword(slot: u64) {
    if !super::stamp::owned(slot) {
        return;
    }
    let at = slot + 24;
    let owed = owed_qword(slot);
    // SAFETY: `slot` is a 32-byte CBV/SRV/UAV descriptor slot (`+24..+32` is inside it).
    unsafe {
        if at.is_multiple_of(8) {
            AtomicU64::from_ptr(at as *mut u64).store(owed, Release);
        } else {
            (at as *mut u64).write_unaligned(owed);
        }
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, at, 8);
}

/// Atomically stores `value` at `+24` ONLY if `+24..+32` still holds
/// [`owed_qword`]. Returns `false` if the guest overwrote it while the worker ran.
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
        crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, at, 8);
    }
    ok
}

/// Whether a 32-byte descriptor slot at `slot` lies in readable memory.
pub(super) fn slot_readable(slot: u64) -> bool {
    slot >= 0x10000
        && crate::resource::readable_end(slot).is_some_and(|end| slot.saturating_add(32) <= end)
}

/// Retires any pending wants in `[start, end)` (a dropped descriptor heap).
pub(crate) fn retire_range(start: u64, end: u64) {
    if end <= start {
        return;
    }
    let mut state = STATE.lock();
    if let Some(wants) = state.as_mut() {
        wants.retire_range(start, end);
        NOW.store(wants.queued() as u64, Relaxed);
    }
}

/// Whether `addr` is a non-null host address inside a currently readable
/// mapping (`sampled_placed_view` checks exact mip byte bounds before reading).
pub(super) fn host_addr_readable(addr: u64) -> bool {
    addr >= 0x10000 && crate::resource::readable_end(addr).is_some()
}

/// Slot `slot` is owed the texture `want`: stores the stand-in and queues it.
/// When `dev_addr == 0`, a placed texture whose host address (`want.addr`) is
/// valid and CPU-readable is still queued (`image_sample` only reads `word6`);
/// an unmapped host address (`>= 0x10000`) returns [`OweOutcome::Retry`] so
/// `heap_roots` can revisit it when pages commit, while a null address
/// (`< 0x10000`) returns [`OweOutcome::Refused`].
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
        tracing::info!(
            workers = count,
            cap = QUEUE_MOST,
            "placed textures are made on tex-make threads (VICTORY_TEX_LAZY=0: inline)"
        );
        for n in 0..count {
            if let Err(why) = std::thread::Builder::new()
                .name(format!("tex-make-{n}"))
                .spawn(run)
            {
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
        // Under the lock, so a worker's store cannot land between the queue
        // saying "owed" and the stand-in going in. Mark +24..+32 owed so
        // `cas_slot_from_owed` sees the title reusing the page (a list node
        // over +24) even when it leaves +0..+12 alone.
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
        for slot in dropped {
            super::heap_roots::retry(slot);
        }
    }
    if result == Owe::Cooldown {
        OweOutcome::Retry
    } else {
        OweOutcome::Owed
    }
}

fn run() {
    victory_core::topology::pin_background_worker();
    loop {
        let (slot, want) = {
            let mut state = STATE.lock();
            loop {
                if let Some(job) = state.as_mut().and_then(Wants::take) {
                    break job;
                }
                WAKE.wait(&mut state);
            }
        };
        make(slot, want);
    }
}

/// The conservative pre-allocation check: only new lazy worker images are
/// gated. An existing cache entry stays usable, and drivers without live
/// usage retain the old allocation behavior. The actual Vulkan requirement
/// may exceed this mip-0 estimate; exact requirement admission is device work.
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

/// Makes the image of one want and stores its slot, if the slot still wants it.
fn make(slot: u64, want: Want) {
    // The record is the title's to rewrite: if it did, this want is dead.
    let current = slot_readable(slot) && crate::descriptor::record_at(slot) == Some(want.words);
    let fits = fits_budget(current, &want.desc);
    if current && !fits {
        BUDGET_REFUSED.fetch_add(1, Relaxed);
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
    let outcome = {
        let mut state = STATE.lock();
        let Some(wants) = state.as_mut() else { return };
        let outcome = wants.finish(slot, &want, tex != 0, Instant::now());
        let final_outcome = if outcome == Finish::Write {
            // Re-verify right before storing: the guest may have freed/reused
            // the descriptor slot while `bind_placed_texture` ran.
            if !slot_readable(slot) || crate::descriptor::record_at(slot) != Some(want.words) {
                Finish::Superseded
            } else {
                // SAFETY: the descriptor slot, 8 bytes at `+16`.
                let address = unsafe { ((slot + 16) as *const u64).read_unaligned() };
                if want.expect_dev_addr && address == 0 {
                    ZERO_ADDRESS.fetch_add(1, Relaxed);
                    tracing::warn!(
                        slot = format_args!("{slot:#x}"),
                        "a texture's slot stored in a descriptor with no address"
                    );
                }
                let encoded = super::stamp::encode_tex_slot(
                    tex,
                    Some(&want.desc),
                    want.plane,
                    want.view_dxgi,
                    want.shape,
                );
                if cas_slot_from_owed(slot, encoded) {
                    Finish::Write
                } else {
                    Finish::Superseded
                }
            }
        } else {
            outcome
        };
        NOW.store(wants.queued() as u64, Relaxed);
        final_outcome
    };
    match outcome {
        Finish::Write => {
            MADE.fetch_add(1, Relaxed);
        }
        Finish::Superseded => {
            SUPERSEDED.fetch_add(1, Relaxed);
        }
        Finish::Failed => {
            FAILED.fetch_add(1, Relaxed);
            super::heap_roots::retry(slot);
        }
    }
}

#[cfg(test)]
#[path = "tex_lazy_tests.rs"]
mod tests;
