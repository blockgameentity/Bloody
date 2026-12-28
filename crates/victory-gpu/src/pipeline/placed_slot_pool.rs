//! Fence-ordered, generational free-list for Set 1 / Set 2 placed texture slots
//! (`PLACED_BASE..SAMPLED_COUNT`, 131,072 slots).
//!
//! Gated behind `VICTORY_PLACED_SLOT_REUSE=1` (default OFF).
//!
//! Why this exists:
//! - `counters::PLACED_RING` counted total binds minus 131,072 as "overwrites"
//!   (33,292–38,095 in live r200 runs).
//! - The legacy `texture_slots::Pool` monotonically bumped `next` all the way to
//!   `262,144` before ever reusing a retired slot, doubling descriptor working-set
//!   footprint and hiding whether retired slots were reclaimed in time.
//! - With `VICTORY_UAV_READ_ALIAS=0`, `reserve_placed_slot` fell back to a raw
//!   modulo ring that overwrote live visible textures with no fence check.
//!
//! With `VICTORY_PLACED_SLOT_REUSE=1`:
//! - Every placed slot (`[PLACED_BASE, SAMPLED_COUNT)`) has a generation and
//!   lifecycle state (`Free` | `Live` | `Deferred`).
//! - Released slots enter either `deferred` (waiting for `(due_gfx, due_compute)`
//!   GPU fence completion) or `free` (when released from `RetiredTarget::drop`,
//!   which already waited `remap::MARGIN` + compute + `xqueue` gate).
//! - Allocation prefers FIFO `free` slots (after draining ready `deferred` ones)
//!   before bumping `next`, keeping high-water near the live working set while
//!   maximizing cooldown before a slot index is reused.
//! - Live slots are NEVER overwritten; exhaustion returns `None` (caller falls
//!   back to stand-in slot `0`).
//! - Both placed SRVs (`textures.rs`) and placed UAVs (`storage_textures.rs`)
//!   share this single authoritative pool so they never collide.

use std::collections::VecDeque;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;

pub(crate) const PLACED_BASE: u32 = victory_vulkan::pipeline::SAMPLED_COUNT / 2;
pub(crate) const PLACED_END: u32 = victory_vulkan::pipeline::SAMPLED_COUNT;
pub(crate) const PLACED_CAPACITY: u32 = PLACED_END - PLACED_BASE;

/// `0` uninitialised, `1` off, `2` on.
static SWITCH: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn parse_env(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false" | "no"))
}

#[cold]
fn init_switch() -> bool {
    let on = parse_env(std::env::var("VICTORY_PLACED_SLOT_REUSE").ok().as_deref());
    SWITCH.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_PLACED_SLOT_REUSE` is active (default ON; `=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ON.with(|c| c.get()) {
        return v;
    }
    match SWITCH.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_switch(),
    }
}

/// Generational handle to a reserved placed texture slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotHandle {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    NeverUsed,
    Free,
    Live,
    Deferred,
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta {
    generation: u32,
    state: SlotState,
}

#[derive(Clone, Copy, Debug)]
struct DeferredSlot {
    slot: u32,
    generation: u32,
    due_gfx: u64,
    due_compute: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolStats {
    pub(crate) capacity: u64,
    pub(crate) live: u64,
    pub(crate) peak_live: u64,
    pub(crate) high_water: u64,
    pub(crate) deferred: u64,
    pub(crate) free: u64,
    pub(crate) fresh: u64,
    pub(crate) reclaimed: u64,
    pub(crate) reused: u64,
    pub(crate) overwrites: u64,
    pub(crate) dup_skipped: u64,
    pub(crate) stale_release: u64,
    pub(crate) exhausted: u64,
}

/// Fence-ordered generational free-list for `[base, end)`.
pub(crate) struct Pool {
    base: u32,
    end: u32,
    next: u32,
    meta: Vec<SlotMeta>,
    free: VecDeque<u32>,
    deferred: VecDeque<DeferredSlot>,
    live: u64,
    peak_live: u64,
    fresh: u64,
    reclaimed: u64,
    reused: u64,
    stale_release: u64,
    exhausted: u64,
}

impl Pool {
    pub(crate) fn new(base: u32, end: u32) -> Self {
        let cap = end.saturating_sub(base) as usize;
        Self {
            base,
            end,
            next: base,
            meta: vec![
                SlotMeta {
                    generation: 1,
                    state: SlotState::NeverUsed,
                };
                cap
            ],
            free: VecDeque::new(),
            deferred: VecDeque::new(),
            live: 0,
            peak_live: 0,
            fresh: 0,
            reclaimed: 0,
            reused: 0,
            stale_release: 0,
            exhausted: 0,
        }
    }

    #[inline]
    fn idx(&self, slot: u32) -> Option<usize> {
        if slot >= self.base && slot < self.end {
            Some((slot - self.base) as usize)
        } else {
            None
        }
    }

    #[inline]
    fn bump_gen(g: u32) -> u32 {
        let next = g.wrapping_add(1);
        if next == 0 { 1 } else { next }
    }

    /// Moves all deferred slots whose `(due_gfx, due_compute)` fences have
    /// completed into `free`. Because retirement pushes monotonically growing
    /// fence pairs, this stops at the first still-pending entry in O(1) when
    /// nothing is ready. Returns how many slots became free.
    pub(crate) fn drain(&mut self, gfx_done: u64, comp_done: u64) -> usize {
        let mut moved = 0usize;
        while let Some(&entry) = self.deferred.front() {
            if entry.due_gfx > gfx_done || entry.due_compute > comp_done {
                break;
            }
            self.deferred.pop_front();
            if let Some(i) = self.idx(entry.slot) {
                let m = &mut self.meta[i];
                if m.state == SlotState::Deferred && m.generation == entry.generation {
                    m.state = SlotState::Free;
                    self.free.push_back(entry.slot);
                    self.reclaimed += 1;
                    moved += 1;
                } else {
                    self.stale_release += 1;
                }
            }
        }
        moved
    }

    /// Reserves a slot without ever overwriting a live slot.
    ///
    /// Drains any fence-complete deferred slots first, prefers FIFO `free`
    /// reuse to keep descriptor working set tight and maximize slot cooldown,
    /// and bumps `next` only when no reclaimed slot is free.
    pub(crate) fn acquire(&mut self, gfx_done: u64, comp_done: u64) -> Option<SlotHandle> {
        if !self.deferred.is_empty() {
            self.drain(gfx_done, comp_done);
        }
        let (slot, was_reused) = if let Some(slot) = self.free.pop_front() {
            (slot, true)
        } else if self.next < self.end {
            let slot = self.next;
            self.next += 1;
            (slot, false)
        } else {
            self.exhausted += 1;
            return None;
        };
        let i = self.idx(slot)?;
        let m = &mut self.meta[i];
        debug_assert!(matches!(m.state, SlotState::NeverUsed | SlotState::Free));
        m.generation = Self::bump_gen(m.generation);
        m.state = SlotState::Live;
        let generation = m.generation;
        self.live += 1;
        if self.live > self.peak_live {
            self.peak_live = self.live;
        }
        if was_reused {
            self.reused += 1;
        } else {
            self.fresh += 1;
        }
        Some(SlotHandle { slot, generation })
    }

    /// Releases a live slot that is ALREADY known safe (e.g. `RetiredTarget::drop`,
    /// which waited `remap::MARGIN` + compute + `xqueue` gate) directly to `free`.
    pub(crate) fn release_ready(&mut self, slot: u32, expected_gen: Option<u32>) -> bool {
        let Some(i) = self.idx(slot) else {
            self.stale_release += 1;
            return false;
        };
        let m = &mut self.meta[i];
        if m.state != SlotState::Live || expected_gen.is_some_and(|g| m.generation != g) {
            self.stale_release += 1;
            return false;
        }
        m.generation = Self::bump_gen(m.generation);
        m.state = SlotState::Free;
        self.live = self.live.saturating_sub(1);
        self.reclaimed += 1;
        self.free.push_back(slot);
        true
    }

    /// Releases a live slot into the fence-ordered deferred queue until
    /// `(gfx_done >= due_gfx && comp_done >= due_compute)`.
    pub(crate) fn release_deferred(
        &mut self,
        slot: u32,
        expected_gen: Option<u32>,
        due_gfx: u64,
        due_compute: u64,
    ) -> bool {
        let Some(i) = self.idx(slot) else {
            self.stale_release += 1;
            return false;
        };
        let m = &mut self.meta[i];
        if m.state != SlotState::Live || expected_gen.is_some_and(|g| m.generation != g) {
            self.stale_release += 1;
            return false;
        }
        m.generation = Self::bump_gen(m.generation);
        m.state = SlotState::Deferred;
        let generation = m.generation;
        self.live = self.live.saturating_sub(1);
        // Preserve monotonic queue ordering if a caller supplies an earlier pair.
        let (dg, dc) = match self.deferred.back() {
            Some(back) => (due_gfx.max(back.due_gfx), due_compute.max(back.due_compute)),
            None => (due_gfx, due_compute),
        };
        self.deferred.push_back(DeferredSlot {
            slot,
            generation,
            due_gfx: dg,
            due_compute: dc,
        });
        true
    }

    #[cfg(test)]
    pub(crate) fn is_live(&self, slot: u32) -> bool {
        self.idx(slot).is_some_and(|i| self.meta[i].state == SlotState::Live)
    }

    #[cfg(test)]
    pub(crate) fn deferred_len(&self) -> usize {
        self.deferred.len()
    }

    pub(crate) fn stats(&self, dup_skipped: u64) -> PoolStats {
        PoolStats {
            capacity: u64::from(self.end.saturating_sub(self.base)),
            live: self.live,
            peak_live: self.peak_live,
            high_water: u64::from(self.next.saturating_sub(self.base)),
            deferred: self.deferred.len() as u64,
            free: self.free.len() as u64,
            fresh: self.fresh,
            reclaimed: self.reclaimed,
            reused: self.reused,
            overwrites: 0,
            dup_skipped,
            stale_release: self.stale_release,
            exhausted: self.exhausted,
        }
    }
}

static GLOBAL: LazyLock<Mutex<Pool>> = LazyLock::new(|| Mutex::new(Pool::new(PLACED_BASE, PLACED_END)));
static DEFERRED_LEN: AtomicUsize = AtomicUsize::new(0);
static LAST_GFX_DONE: AtomicU64 = AtomicU64::new(0);
static LAST_COMP_DONE: AtomicU64 = AtomicU64::new(0);
static DUP_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Reserves a placed slot from the global fence-ordered pool.
pub(crate) fn reserve() -> Option<u32> {
    let gfx = LAST_GFX_DONE.load(Relaxed);
    let comp = LAST_COMP_DONE.load(Relaxed);
    let mut pool = GLOBAL.lock();
    let handle = pool.acquire(gfx, comp);
    DEFERRED_LEN.store(pool.deferred.len(), Relaxed);
    if handle.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                capacity = PLACED_CAPACITY,
                "placed texture slot pool exhausted; returning stand-in slot 0 instead of overwriting a live texture"
            );
        });
    }
    handle.map(|h| h.slot)
}

/// Releases a placed slot whose `RetiredTarget` already passed `remap::MARGIN`
/// + compute + `xqueue` gate.
pub(crate) fn release_ready(slot: u32) {
    let mut pool = GLOBAL.lock();
    pool.release_ready(slot, None);
    DEFERRED_LEN.store(pool.deferred.len(), Relaxed);
}

/// Releases a placed slot into the fence-ordered deferred queue using the
/// current `remap::retire_due()` `(due_gfx, due_compute)` values.
pub(crate) fn release_deferred(slot: u32) {
    let (due_gfx, due_compute) = crate::remap::retire_due();
    let mut pool = GLOBAL.lock();
    pool.release_deferred(slot, None, due_gfx, due_compute);
    DEFERRED_LEN.store(pool.deferred.len(), Relaxed);
}

/// Records completed `(gfx_done, comp_done)` timeline values and moves any
/// fence-complete deferred slots into `free`. Fast no-op when disabled or empty.
#[inline]
pub(crate) fn drain(gfx_done: u64, comp_done: u64) {
    if !enabled() {
        return;
    }
    LAST_GFX_DONE.fetch_max(gfx_done, Relaxed);
    LAST_COMP_DONE.fetch_max(comp_done, Relaxed);
    if DEFERRED_LEN.load(Relaxed) == 0 {
        return;
    }
    let mut pool = GLOBAL.lock();
    pool.drain(gfx_done, comp_done);
    DEFERRED_LEN.store(pool.deferred.len(), Relaxed);
}

#[inline]
pub(crate) fn note_dup_skipped() {
    DUP_SKIPPED.fetch_add(1, Relaxed);
}

/// Appends `ring.placed.*` pool metrics to counter dumps when enabled (or
/// reports `ring.placed.reuse_enabled = 0` when disabled).
pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    let on = enabled();
    out.push(("ring.placed.reuse_enabled".to_owned(), u64::from(on)));
    if !on {
        return;
    }
    let s = GLOBAL.lock().stats(DUP_SKIPPED.load(Relaxed));
    out.push(("ring.placed.capacity".to_owned(), s.capacity));
    out.push(("ring.placed.live".to_owned(), s.live));
    out.push(("ring.placed.peak_live".to_owned(), s.peak_live));
    out.push(("ring.placed.high_water".to_owned(), s.high_water));
    out.push(("ring.placed.deferred".to_owned(), s.deferred));
    out.push(("ring.placed.free".to_owned(), s.free));
    out.push(("ring.placed.fresh".to_owned(), s.fresh));
    out.push(("ring.placed.reclaimed".to_owned(), s.reclaimed));
    out.push(("ring.placed.reused".to_owned(), s.reused));
    out.push(("ring.placed.dup_skipped".to_owned(), s.dup_skipped));
    out.push(("ring.placed.stale_release".to_owned(), s.stale_release));
    out.push(("ring.placed.exhausted".to_owned(), s.exhausted));
}

#[cfg(test)]
#[path = "placed_slot_pool_tests.rs"]
mod tests;
