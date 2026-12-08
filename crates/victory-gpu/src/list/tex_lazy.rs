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
    /// The same texture is already owed (or failed a moment ago).
    Pending,
    /// Newly queued, or queued again with another texture.
    Queued,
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
                    return Owe::Pending;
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

/// The `+24..+32` of an owed slot: the stand-in `0` and [`super::stamp::SLOT_MARK`].
const OWED_QWORD: u64 = (super::stamp::SLOT_MARK as u64) << 32;

/// Writes [`OWED_QWORD`] when queueing a deferred `View::Placed` slot we still
/// own, so [`cas_slot_from_owed`] sees the title reusing the page: a list
/// node's NULL `next` there is zero, which a plain zero could not tell apart.
fn clear_slot_qword(slot: u64) {
    if !super::stamp::owned(slot) {
        return;
    }
    let at = slot + 24;
    // SAFETY: `slot` is a 32-byte CBV/SRV/UAV descriptor slot (`+24..+32` is inside it).
    unsafe {
        if at.is_multiple_of(8) {
            AtomicU64::from_ptr(at as *mut u64).store(OWED_QWORD, Release);
        } else {
            (at as *mut u64).write_unaligned(OWED_QWORD);
        }
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::Stamp, at, 8);
}

/// Atomically stores `value` at `+24` ONLY if `+24..+32` still holds
/// [`OWED_QWORD`]. Returns `false` if the guest overwrote it while the worker ran.
fn cas_slot_from_owed(slot: u64, value: u32) -> bool {
    let at = slot + 24;
    // SAFETY: `slot` is a 32-byte CBV/SRV/UAV descriptor slot (`+24..+32` is inside it).
    let ok = unsafe {
        if at.is_multiple_of(8) {
            AtomicU64::from_ptr(at as *mut u64)
                .compare_exchange(
                    OWED_QWORD,
                    OWED_QWORD | u64::from(value),
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
        } else if (at as *const u64).read_unaligned() == OWED_QWORD {
            (at as *mut u64).write_unaligned(OWED_QWORD | u64::from(value));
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

/// Slot `slot` (its address already stamped as `dev_addr`) is owed the texture
/// `want`: stores the stand-in and queues it. `false` = not owed, the caller
/// stamps it as nothing: the descriptor has no address (H1), so nothing is
/// published for it that a worker would later complete.
pub(super) fn owe(slot: u64, want: Want, dev_addr: u64) -> bool {
    if dev_addr == 0 {
        NO_ADDRESS.fetch_add(1, Relaxed);
        return false;
    }
    debug_assert_ne!(dev_addr, 0, "an owed descriptor always carries its address");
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
            return false;
        }
        let wants = state.get_or_insert_with(|| Wants::new(QUEUE_MOST));
        let result = wants.owe(slot, want, Instant::now(), &mut dropped);
        // Under the lock, so a worker's store cannot land between the queue
        // saying "owed" and the stand-in going in. Mark +24..+32 owed so
        // `cas_slot_from_owed` sees the title reusing the page (a list node
        // over +24) even when it leaves +0..+12 alone.
        clear_slot_qword(slot);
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
    true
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
        victory_vulkan::upload::byte_size(image.format, image.width, image.height)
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
                if address == 0 {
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
mod tests {
    use super::*;

    fn want(addr: u64) -> Want {
        Want {
            addr,
            desc: ResourceDesc::from_words([0; 14]),
            words: [1, addr as u32, 0],
            first: 0,
            plane: crate::target::Plane::Default,
            view_dxgi: 0,
        }
    }

    #[test]
    fn newest_is_made_first_and_a_made_want_is_gone() {
        let mut w = Wants::new(8);
        let now = Instant::now();
        let mut dropped = vec![];
        for i in 1..=3u64 {
            assert_eq!(w.owe(i * 32, want(i), now, &mut dropped), Owe::Queued);
        }
        let (slot, got) = w.take().unwrap();
        assert_eq!((slot, got.addr), (96, 3), "newest first");
        assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
        assert_eq!(w.queued(), 2);
        assert!(w.take().is_some() && w.take().is_some() && w.take().is_none());
    }

    #[test]
    fn asking_again_for_the_same_texture_queues_nothing() {
        let mut w = Wants::new(8);
        let now = Instant::now();
        let mut dropped = vec![];
        assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Queued);
        assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Pending);
        let (slot, got) = w.take().unwrap();
        assert_eq!(
            w.owe(32, want(1), now, &mut dropped),
            Owe::Pending,
            "being made"
        );
        assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
        assert_eq!(w.queued(), 0);
    }

    #[test]
    fn a_rewritten_descriptor_supersedes_the_want_being_made() {
        let mut w = Wants::new(8);
        let now = Instant::now();
        let mut dropped = vec![];
        w.owe(32, want(1), now, &mut dropped);
        let (slot, old) = w.take().unwrap();
        assert_eq!(
            w.owe(32, want(2), now, &mut dropped),
            Owe::Queued,
            "another texture in the slot"
        );
        assert_eq!(
            w.finish(slot, &old, true, now),
            Finish::Superseded,
            "the old image is not stored"
        );
        let (_, new) = w.take().unwrap();
        assert_eq!(new.addr, 2);
        assert_eq!(w.finish(slot, &new, true, now), Finish::Write);
    }

    #[test]
    fn past_the_cap_the_oldest_wants_are_dropped() {
        let mut w = Wants::new(3);
        let now = Instant::now();
        let mut dropped = vec![];
        for i in 1..=5u64 {
            w.owe(i * 32, want(i), now, &mut dropped);
        }
        assert_eq!(dropped, [32, 64], "the first two asked");
        assert_eq!(w.queued(), 3);
        let mut taken = vec![];
        while let Some((s, _)) = w.take() {
            taken.push(s);
        }
        assert_eq!(taken, [160, 128, 96]);
        // A dropped slot can ask again.
        assert_eq!(w.owe(32, want(1), now, &mut dropped), Owe::Queued);
    }

    #[test]
    fn a_failed_want_waits_before_it_is_asked_again() {
        let mut w = Wants::new(8);
        let t0 = Instant::now();
        let mut dropped = vec![];
        w.owe(32, want(1), t0, &mut dropped);
        let (slot, got) = w.take().unwrap();
        assert_eq!(w.finish(slot, &got, false, t0), Finish::Failed);
        assert_eq!(w.owe(32, want(1), t0, &mut dropped), Owe::Pending);
        assert_eq!(
            w.owe(32, want(1), t0 + RETRY_AFTER, &mut dropped),
            Owe::Queued
        );
        assert_eq!(w.queued(), 1);
    }

    #[test]
    fn a_descriptor_without_an_address_is_never_owed() {
        let before = NO_ADDRESS.load(Relaxed);
        assert!(!owe(0x1000, want(1), 0), "address 0: not deferred");
        assert_eq!(NO_ADDRESS.load(Relaxed), before + 1);
        assert!(
            STATE.lock().as_ref().is_none_or(|w| w.queued() == 0),
            "nothing was queued for it"
        );
    }

    #[test]
    fn storing_the_slot_touches_only_its_own_four_bytes() {
        let mut slot = [0xAAu8; 40];
        let base = (slot.as_mut_ptr() as u64 + 7) & !7;
        let start = (base - slot.as_ptr() as u64) as usize;
        let mark = super::super::stamp::SLOT_MARK.to_le_bytes();
        slot[start + 28..start + 32].copy_from_slice(&mark);
        store_slot(base, 0x1234_5678);
        let words: &[u8] = &slot[start..start + 32];
        assert_eq!(&words[24..28], &0x1234_5678u32.to_le_bytes());
        assert_eq!(&words[28..32], &mark, "the mark stays");
        assert!(words[..24].iter().all(|b| *b == 0xAA), "no other byte changed");
    }

    #[test]
    fn retiring_a_heap_range_drops_only_slots_in_that_range() {
        let mut w = Wants::new(8);
        let now = Instant::now();
        let mut dropped = vec![];
        w.owe(0x1000_0000, want(1), now, &mut dropped);
        w.owe(0x1000_0020, want(2), now, &mut dropped);
        w.owe(0x2000_0000, want(3), now, &mut dropped);
        assert_eq!(w.queued(), 3);
        w.retire_range(0x1000_0000, 0x1000_0100);
        assert_eq!(w.queued(), 1);
        let (slot, got) = w.take().unwrap();
        assert_eq!(slot, 0x2000_0000);
        assert_eq!(w.finish(0x1000_0000, &want(1), true, now), Finish::Superseded);
        assert_eq!(w.finish(slot, &got, true, now), Finish::Write);
    }
}
