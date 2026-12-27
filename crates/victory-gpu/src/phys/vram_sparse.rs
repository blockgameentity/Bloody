//! `VICTORY_VRAM_SPARSE=1` (off): a VRAM chunk's window is also bound into the sparse window, at
//! its title address, and the placement's device address is the window's.
//!
//! Why: a chunk is keyed by *backing* offset, so a view that is contiguous in title VA but scattered
//! over backing pages (the b15 `CS_MaterialTiles` view, 50 MiB, cut to 0x350000) is several
//! placements with unrelated device addresses, and `stamp_room` cuts the view at the first jump
//! (`clamped_short`), zeros past it. Host imports cannot cover it (the pool's pages are `PROT_NONE`,
//! their bytes live in VRAM). Bound into the window every placement's device address is
//! `base + (va - origin)`: consecutive placements are device-contiguous across chunks, and
//! `resource::device_room` joins them (`VICTORY_ROOM_JOIN`).
//!
//! The title page -> `(memory, offset)` map is `Place.into` over the chunk's memory (`vram_place::window`);
//! its pure form (merge, rebind, type check, tests) is `victory_vulkan::sparse_window::plan`.
//! Rebind on a remap: a placement of a VA page that another chunk (or a host import) held is a
//! later bind of the same window range (the window's books replace the owner); the demoted/dropped
//! chunk's `DeviceHeap` unbinds only what it still owns when it is freed.
//!
//! Without sparse binding (or the device's bind queue), outside the window, over a page-misaligned
//! piece, or with a memory type the sparse buffer refuses: the chunk's own address, as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Place;
use super::vram_host::Chunk;

static BOUND: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static EXTENDED: AtomicU64 = AtomicU64::new(0);
static EXTEND_STOPPED: AtomicU64 = AtomicU64::new(0);
static BATCH_FAILED: AtomicU64 = AtomicU64::new(0);

/// Whether `VICTORY_VRAM_SPARSE` is on (and so the window exists to bind into).
pub(crate) fn on() -> bool {
    victory_vulkan::sparse_window::vram_requested()
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("bound", &BOUND), ("kept_chunk_address", &KEPT), ("extended", &EXTENDED), ("extend_stopped", &EXTEND_STOPPED), ("batch_failed", &BATCH_FAILED)] {
        out.push((format!("vram_sparse.{n}"), v.load(Relaxed)));
    }
}

pub(super) fn order_mark() -> [u64; 2] {
    crate::devmem::issued()
}

/// Timeline mark for unbinding demoted/evicted sparse tiles past any command lists still being
/// recorded on title worker threads (`remap::MARGIN / 2`, completing well before `TileLease` frees
/// the slab slot at `remap::MARGIN`).
pub(super) fn unbind_mark() -> [u64; 2] {
    unbind_mark_from(order_mark())
}

/// The margin is in graphics submissions, as in `remap`. The compute lane gets only what it issued: with
/// `VICTORY_ASYNC_COMPUTE=1` it can stop submitting, and a mark ahead of it was then never reached, so the
/// pages stayed bound after `TileLease` had given their slot away.
fn unbind_mark_from([gfx, compute]: [u64; 2]) -> [u64; 2] {
    [gfx.saturating_add(crate::remap::MARGIN / 2), compute]
}

fn order_completed() -> [u64; 2] {
    use crate::record::QueueLane;
    // A lane that does not exist has nothing in flight.
    let at = |lane| crate::record::shared().and_then(|q| q.completed_for(lane)).unwrap_or(u64::MAX);
    [at(QueueLane::Graphics), at(QueueLane::Compute)]
}

fn order_semaphores() -> [u64; 2] {
    use crate::record::QueueLane;
    crate::record::shared().map_or([0, 0], |q| [q.lane_semaphore_raw(QueueLane::Graphics), q.lane_semaphore_raw(QueueLane::Compute)])
}

/// Hands the sparse window the title lanes' timelines, so a rebind of a live page and an unbind are
/// ordered after the submissions that can still read it (`sparse_window::order`).
pub(super) fn register_order() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        victory_vulkan::sparse_window::set_order(victory_vulkan::sparse_window::Order {
            mark: order_mark,
            completed: order_completed,
            semaphores: order_semaphores,
        });
    });
}

/// A chunk was demoted (its title views are host memory again): its window pages are unbound once
/// the GPU is past the submissions issued so far (no wait here), so nothing reads the old VRAM
/// through the window afterwards.
pub(super) fn retract(chunk: &Chunk) {
    if !on() {
        return;
    }
    register_order();
    victory_vulkan::sparse_window::release_memory_after_gpu(chunk.memory().0);
}

/// Applies the unbinds the GPU has passed (the pool's once-a-second tick).
pub(super) fn drain() {
    if on() || victory_vulkan::sparse_window::tiles_requested() {
        victory_vulkan::sparse_window::drain();
    }
}

/// `place` served from `chunk`, its device address replaced by the window's when the piece binds.
pub(super) fn windowed(mut place: Place, chunk: &Chunk) -> Place {
    if !on() {
        return place;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    register_order();
    let Some(queue) = crate::record::shared() else { return place };
    let (memory, memory_type) = chunk.memory();
    match victory_vulkan::sparse_window::enqueue_bind(
        queue.device(),
        place.va_lo,
        place.va_hi - place.va_lo,
        memory,
        Some(memory_type),
        place.into,
    ) {
        Some(device) => {
            place.device = device;
            BOUND.fetch_add(1, Relaxed);
        }
        None => {
            KEPT.fetch_add(1, Relaxed);
        }
    }
    place
}

/// Whether `next` continues `prev` in the device address space (the window's constant offset).
pub(crate) fn continues(prev: &Place, next: &Place) -> bool {
    next.va_lo == prev.va_hi && next.device == prev.device + (prev.va_hi - prev.va_lo)
}

/// A view of which `first` covers only the start: places the pieces that follow, up to `end`, so
/// the whole view is device-contiguous. `hold` enters each piece in the import table as the caller
/// does `first`. Stops at the first piece that is not placed or does not continue the window (the
/// view is then cut there as before). Answers the pieces held.
pub(crate) fn extend(first: &Place, end: u64, mut hold: impl FnMut(&Place)) -> u32 {
    let Some(_queue) = crate::record::shared() else { return 0 };
    let mut found: Vec<Place> = Vec::new();
    let mut prev = *first;
    while prev.va_hi < end && found.len() < 256 {
        let Some(next) = super::place(prev.va_hi) else { break };
        if !continues(&prev, &next) {
            EXTEND_STOPPED.fetch_add(1, Relaxed);
            break;
        }
        prev = next;
        found.push(next);
    }
    for p in &found {
        hold(p);
        EXTENDED.fetch_add(1, Relaxed);
    }
    found.len() as u32
}

#[cfg(test)]
mod unbind_mark_tests {
    use super::unbind_mark_from;
    use victory_vulkan::sparse_window::order::reached;

    #[test]
    fn an_idle_compute_lane_does_not_keep_an_unbind_waiting() {
        let margin = crate::remap::MARGIN / 2;
        let mark = unbind_mark_from([100, 7]);
        // Graphics runs on; compute finished what it had and submits no more.
        assert!(reached(mark, [100 + margin, 7]));
        assert!(!reached(mark, [100 + margin, 6]), "work in flight is waited for");
        assert!(!reached(mark, [100, 7]), "the graphics margin stays");
        assert_eq!(unbind_mark_from([0, 0]), [margin, 0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(va_lo: u64, va_hi: u64, device: u64) -> Place {
        Place { va_lo, va_hi, buffer: 1, device, into: 0 }
    }

    #[test]
    fn pieces_continue_when_their_window_addresses_do() {
        let a = p(0x10_0000, 0x12_0000, 0x5000_0000);
        assert!(continues(&a, &p(0x12_0000, 0x13_0000, 0x5002_0000)));
        assert!(!continues(&a, &p(0x12_0000, 0x13_0000, 0x9000_0000)), "a chunk's own address: a jump");
        assert!(!continues(&a, &p(0x13_0000, 0x14_0000, 0x5003_0000)), "a hole between");
    }
}

#[cfg(test)]
mod scatter_tests {
    use std::sync::Arc;

    use super::super::{PhysRun, vram_place::window};
    use super::*;

    fn run(va: u64, offset: u64, len: u64) -> PhysRun {
        PhysRun { va, offset, len, backing: 1, fd: -1, size: 1 << 30, keep: Arc::new(()) }
    }

    /// The b15 case: one view contiguous in title VA whose backing pages are scattered (the second
    /// run sits *below* the first in the chunk). With chunk addresses every placement has an
    /// unrelated device address and the room ends at the jump; with the window's addresses
    /// (`base + va - origin`) the same placements are one device-contiguous room.
    #[test]
    fn a_view_over_scattered_backing_pages_has_one_room_in_the_window() {
        let _serial = crate::test_serial::lock();
        const P: u64 = 0x1_0000;
        let (va, chunk_dev) = (0x6a00_0000_0000u64, 0xc000_0000_0000u64);
        let (runs, base, origin) = ([run(va, 8 * P, 2 * P), run(va + 2 * P, 2 * P, 3 * P)], 0x5e_0000_0000u64, 0x6a00_0000_0000u64 - 0x100_0000);
        let places: Vec<Place> = runs.iter().filter_map(|r| window(r, 0, 64 * P, 77, chunk_dev)).collect();
        assert_eq!(places.len(), 2);
        for p in &places {
            crate::resource::hold_chunk(p);
        }
        assert_eq!(crate::resource::device_room(va), Some(2 * P), "chunk addresses: cut at the jump");
        crate::resource::retire_imports(va, va + 5 * P);
        let windowed: Vec<Place> = places.iter().map(|p| Place { device: base + (p.va_lo - origin), ..*p }).collect();
        assert!(continues(&windowed[0], &windowed[1]));
        for p in &windowed {
            crate::resource::hold_chunk(p);
        }
        assert_eq!(crate::resource::device_room(va), Some(5 * P), "window addresses: the whole view");
        crate::resource::retire_imports(va, va + 5 * P);
    }
}
