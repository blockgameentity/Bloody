//! Least-recently-SAMPLED eviction order (`VICTORY_TEX_FEEDBACK=1`).
//!
//! `Target::last_used_frame` is refreshed when a texture is bound or stamped; a bindless heap texture sampled
//! every frame through an already-stamped slot never refreshes it, so P6 eviction could evict hot textures.
//! With the switch on, translated shaders mark every sampled Set 1 slot in a GPU bitmap
//! (`victory_spirv_emit` `tex_mark.rs`); [`pump`] reads it every few frames into [`SAMPLED`] (frame of the last
//! mark per slot) and [`effective_last_used`] folds that into the eviction order. [`Thrash`] is the hysteresis:
//! a texture evicted is pinned against eviction for a while, doubling each time it comes back and is evicted again.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_shader::emit::SAMPLED_MARK_BITS;

/// Frames between bitmap flips.
const PUMP_EVERY: u64 = 4;
/// Base pin after an eviction, in frames (about 2 s at 300 fps); doubles per repeat up to x16.
pub(crate) const PIN_BASE_FRAMES: u64 = 600;

static SAMPLED: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
static LAST_PUMP: AtomicU64 = AtomicU64::new(0);
static MARKS_SEEN: AtomicU64 = AtomicU64::new(0);
static PUMPS: AtomicU64 = AtomicU64::new(0);

fn table() -> &'static [AtomicU64] {
    SAMPLED.get_or_init(|| (0..SAMPLED_MARK_BITS).map(|_| AtomicU64::new(0)).collect())
}

/// Whether the feedback path is live (switch on and the device published a bitmap).
pub(crate) fn active() -> bool {
    victory_vulkan::tex_feedback::active()
}

/// Reads the GPU's marks into the table, at most every [`PUMP_EVERY`] frames.
pub(crate) fn pump(frame: u64) {
    if !active() || frame < LAST_PUMP.load(Relaxed).saturating_add(PUMP_EVERY) {
        return;
    }
    LAST_PUMP.store(frame, Relaxed);
    if let Some(slots) = victory_vulkan::tex_feedback::take() {
        PUMPS.fetch_add(1, Relaxed);
        MARKS_SEEN.fetch_add(slots.len() as u64, Relaxed);
        record(&slots, frame);
    }
}

/// Notes that `slots` were sampled at `frame`.
pub(crate) fn record(slots: &[u32], frame: u64) {
    let t = table();
    for &s in slots {
        if let Some(cell) = t.get(s as usize) {
            cell.fetch_max(frame, Relaxed);
        }
    }
}

/// The newest of a texture's own bind frame and the last sample of any of its Set 1 slots.
pub(crate) fn effective_last_used(bound: u64, slots: &[u32]) -> u64 {
    if !active() {
        return bound;
    }
    let t = table();
    slots.iter().filter_map(|&s| t.get(s as usize)).map(|c| c.load(Relaxed)).fold(bound, u64::max)
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (k, v) in [("pumps", PUMPS.load(Relaxed)), ("marks_seen", MARKS_SEEN.load(Relaxed)), ("active", u64::from(active()))] {
        out.push((format!("tex.feedback.{k}"), v));
    }
}

/// Eviction hysteresis: key -> (frame of the last eviction, how many times).
#[derive(Default)]
pub(crate) struct Thrash {
    evicted: FxHashMap<usize, (u64, u32)>,
}

impl Thrash {
    /// Frames a texture evicted `count` times stays pinned.
    fn pin_for(count: u32) -> u64 {
        PIN_BASE_FRAMES << count.saturating_sub(1).min(4)
    }

    pub(crate) fn record(&mut self, key: usize, frame: u64) {
        let e = self.evicted.entry(key).or_insert((frame, 0));
        // A new eviction after the pin ran out starts the count from its previous value: coming back
        // and being evicted AGAIN is the thrash signal; one evicted long ago starts over.
        if frame.saturating_sub(e.0) > Self::pin_for(e.1) * 4 {
            e.1 = 0;
        }
        *e = (frame, e.1 + 1);
        if self.evicted.len() > 1 << 16 {
            self.evicted.retain(|_, &mut (f, c)| frame.saturating_sub(f) <= Self::pin_for(c) * 4);
        }
    }

    pub(crate) fn pinned(&self, key: usize, frame: u64) -> bool {
        self.evicted.get(&key).is_some_and(|&(f, c)| frame < f.saturating_add(Self::pin_for(c)))
    }
}

pub(crate) static THRASH: Mutex<Option<Thrash>> = Mutex::new(None);
static HAS_THRASH: AtomicBool = AtomicBool::new(false);

#[inline]
pub(crate) fn pinned(key: usize, frame: u64) -> bool {
    if !HAS_THRASH.load(Acquire) {
        return false;
    }
    THRASH.lock().as_ref().is_some_and(|t| t.pinned(key, frame))
}

pub(crate) fn note_evicted(key: usize, frame: u64) {
    let mut guard = THRASH.lock();
    let thrash = guard.get_or_insert_with(Thrash::default);
    thrash.record(key, frame);
    HAS_THRASH.store(!thrash.evicted.is_empty(), Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cost model, run with `--run-ignored only --no-capture` (debug build: an upper bound, release is 3-10x less).
    /// (a) the host-only option: at every draw mark each Set 1 slot the draw could reach (~35k bound slots, the
    /// heap is bindless so "reachable" is all of them), (b) the shader-feedback pump, (c) folding marks into the order.
    #[test]
    #[ignore = "microbenchmark"]
    fn host_marking_cost_against_the_shader_feedback_pump() {
        let _serial = crate::test_serial::lock();
        use std::time::Instant;
        let bits: Vec<AtomicU64> = (0..SAMPLED_MARK_BITS / 64).map(|_| AtomicU64::new(0)).collect();
        let (draws, bound) = (200usize, 35_000u32);
        let t = Instant::now();
        for d in 0..draws {
            for s in 0..bound {
                bits[(s / 64) as usize].fetch_or(1 << (s % 64), Relaxed);
            }
            std::hint::black_box(d);
        }
        let per_draw = t.elapsed().as_secs_f64() / draws as f64;
        eprintln!("host marking: {:.1} us per draw for {bound} slots; x5000 draws/frame = {:.1} ms/frame", per_draw * 1e6, per_draw * 5000.0 * 1e3);
        let mut words = vec![0u32; (SAMPLED_MARK_BITS / 32) as usize];
        for s in (0..SAMPLED_MARK_BITS).step_by(7) {
            words[(s / 32) as usize] |= 1 << (s % 32);
        }
        let t = Instant::now();
        let n = 200;
        let mut total = 0usize;
        for _ in 0..n {
            let mut slots = Vec::new();
            for (w, &word) in words.iter().enumerate() {
                let mut b = word;
                while b != 0 {
                    slots.push(w as u32 * 32 + b.trailing_zeros());
                    b &= b - 1;
                }
            }
            record(&slots, 9);
            total += slots.len();
        }
        let pump = t.elapsed().as_secs_f64() / n as f64;
        eprintln!("pump: {:.1} us per take with {} slots marked (every {PUMP_EVERY} frames = {:.2} us/frame)", pump * 1e6, total / n, pump * 1e6 / PUMP_EVERY as f64);
        let slots: Vec<[u32; 3]> = (0..45_000u32).map(|i| [i * 3, i * 3 + 1, i * 3 + 2]).collect();
        let t = Instant::now();
        let mut acc = 0u64;
        for s in &slots {
            let v = s.iter().filter_map(|&x| table().get(x as usize)).map(|c| c.load(Relaxed)).fold(0, u64::max);
            acc = acc.max(v);
        }
        eprintln!("fold: {:.2} ms for 45k targets at an eviction pass (acc {acc})", t.elapsed().as_secs_f64() * 1e3);
    }

    #[test]
    fn record_keeps_the_newest_mark_per_slot_and_ignores_out_of_range() {
        let _serial = crate::test_serial::lock();
        record(&[10, 11, SAMPLED_MARK_BITS + 5], 100);
        record(&[10], 50);
        record(&[11], 150);
        assert_eq!(table()[10].load(Relaxed), 100, "an older mark never lowers it");
        assert_eq!(table()[11].load(Relaxed), 150);
    }

    #[test]
    fn a_pin_follows_an_eviction_and_doubles_when_it_comes_back_and_goes_again() {
        let _serial = crate::test_serial::lock();
        let mut t = Thrash::default();
        assert!(!t.pinned(7, 0));
        t.record(7, 1000);
        assert!(t.pinned(7, 1000 + PIN_BASE_FRAMES - 1));
        assert!(!t.pinned(7, 1000 + PIN_BASE_FRAMES));
        t.record(7, 1000 + PIN_BASE_FRAMES + 10); // back, evicted again soon: thrash
        assert!(t.pinned(7, 1000 + PIN_BASE_FRAMES + 10 + 2 * PIN_BASE_FRAMES - 1), "twice as long");
        assert!(!t.pinned(7, 1000 + PIN_BASE_FRAMES + 10 + 2 * PIN_BASE_FRAMES));
        // Long after, it starts over.
        t.record(7, 1_000_000);
        assert!(!t.pinned(7, 1_000_000 + PIN_BASE_FRAMES));
        assert!(t.pinned(7, 1_000_000 + PIN_BASE_FRAMES - 1));
        // The pin is capped.
        for i in 0..10 {
            t.record(9, 10 + i);
        }
        assert!(!t.pinned(9, 20 + (PIN_BASE_FRAMES << 4)));
    }
}

#[cfg(test)]
mod contract {
    #[test]
    fn the_vulkan_side_and_the_emitter_agree_on_the_header_slot_and_bit_count() {
        let _serial = crate::test_serial::lock();
        assert_eq!(victory_vulkan::tex_feedback::HEADER_SAMPLED_AT, victory_shader::emit::HEADER_SAMPLED_AT);
        assert_eq!(victory_vulkan::tex_feedback::SAMPLED_MARK_BITS, victory_shader::emit::SAMPLED_MARK_BITS);
        assert_eq!(victory_shader::emit::SAMPLED_MARK_BITS, victory_vulkan::pipeline::SAMPLED_COUNT);
    }

    #[test]
    fn guard_header_slots_never_overlap() {
        let _serial = crate::test_serial::lock();
        let mut at = [
            victory_devmem::bitmap::HEADER_BITMAP_AT,
            victory_shader::emit::SPARSE_HEADER_BASE_AT,
            victory_shader::emit::HEADER_SAMPLED_AT,
        ];
        at.sort_unstable();
        assert!(at.windows(2).all(|w| w[1] >= w[0] + 8), "{at:?}");
        assert!(at[2] as usize + 8 <= victory_vulkan::sanitize_publish::HEADER_BYTES);
    }
}
