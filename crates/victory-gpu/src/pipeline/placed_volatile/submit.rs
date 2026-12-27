//! A second look at the textures the CPU keeps rewriting, just before their submission is issued
//! (`VICTORY_PLACED_VOLATILE_SUBMIT=1`, off; runtime, no warm; needs the ordered rules).
//!
//! A bind compares a texture with its memory once per `frame::current()`, while the list is recorded.
//! The console's GPU reads the memory when the list *runs*. Two rewrites are lost in between:
//!
//! * `frame::current()` counts the title's frame-origin waits (its main thread), not the frames of
//!   the thread that records. Two frames recorded within one count: the second bind finds the
//!   texture "compared already" and keeps the image of the first;
//! * the title may record the bind first and let its raster job finish before it submits.
//!
//! For the CPU occlusion buffer either one tests a frame against the occluders of the frame before;
//! after a camera cut those belong to another view.
//!
//! A texture found rewritten in place [`HOT_AFTER`] times under one description is *hot* and is
//! compared again before each submission; one that differs is written again in its own image. The
//! upload is issued before the submission, after everything issued earlier. An image that cannot be
//! written in place stays as it is: its slots are in recorded lists. The next bind makes a new one.
//!
//! Counters: `placed_volatile.submit.{checks,rewritten,refused}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use smallvec::SmallVec;

use super::{Due, Outcome, SEEN, hash, span};
use crate::resource::ResourceDesc;

/// Rewrites before a texture is looked at again: streamed memory is reused, but seldom this often
/// for one description.
const HOT_AFTER: u32 = 3;
/// Frames without a rewrite after which it is forgotten. Long: a still camera rasterises the same bytes.
const KEEP: u64 = 600;
/// Bounds the work of a submission.
const MAX: usize = 8;

static CHECKS: AtomicU64 = AtomicU64::new(0);
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in [("checks", &CHECKS), ("rewritten", &REWRITTEN), ("refused", &REFUSED)] {
        out.push((format!("placed_volatile.submit.{name}"), n.load(Ordering::Relaxed)));
    }
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PLACED_VOLATILE_SUBMIT").is_ok_and(|v| v == "1") && super::ordered())
}

#[derive(Clone, Copy)]
struct Entry {
    addr: u64,
    desc: ResourceDesc,
    rewrites: u32,
    last: u64,
}

/// The textures seen rewritten, hot or on the way there. Pure: the frame comes from the caller.
struct Hot(Vec<Entry>);

impl Hot {
    /// `addr` was found rewritten in `frame`. A full list gives up its coldest entry, the oldest of them.
    fn note(&mut self, addr: u64, desc: &ResourceDesc, frame: u64) {
        self.0.retain(|e| frame.saturating_sub(e.last) <= KEEP);
        if let Some(e) = self.0.iter_mut().find(|e| e.addr == addr) {
            e.rewrites = if e.desc == *desc { e.rewrites.saturating_add(1) } else { 1 };
            e.desc = *desc;
            e.last = frame;
            return;
        }
        if self.0.len() == MAX
            && let Some(i) = (0..MAX).min_by_key(|&i| (self.0[i].rewrites >= HOT_AFTER, self.0[i].last))
        {
            self.0.swap_remove(i);
        }
        self.0.push(Entry { addr, desc: *desc, rewrites: 1, last: frame });
    }

    fn due(&self, frame: u64) -> SmallVec<[(u64, ResourceDesc); MAX]> {
        let hot = |e: &&Entry| e.rewrites >= HOT_AFTER && frame.saturating_sub(e.last) <= KEEP;
        self.0.iter().filter(hot).map(|e| (e.addr, e.desc)).collect()
    }
}

static HOT: Mutex<Hot> = Mutex::new(Hot(Vec::new()));
/// Entries in [`HOT`]: a submission before the first rewrite takes no lock.
static ANY: AtomicUsize = AtomicUsize::new(0);

/// A comparison found `addr` rewritten.
pub(super) fn rewritten(addr: u64, desc: &ResourceDesc, frame: u64) {
    if enabled() {
        let mut hot = HOT.lock();
        hot.note(addr, desc, frame);
        ANY.store(hot.0.len(), Ordering::Release);
    }
}

/// Whether the image of `addr` is known not to show its memory as it is now, whatever was compared
/// earlier this frame.
fn differs(addr: u64, desc: &ResourceDesc) -> bool {
    let frame = crate::frame::current();
    let Some((id, dirty)) = SEEN.read().get(addr).map(|r| (r.id, r.dirty)) else { return false };
    if dirty {
        return true;
    }
    let Some(bytes) = span(addr, desc) else { return false };
    CHECKS.fetch_add(1, Ordering::Relaxed);
    let now = hash(&bytes);
    let outcome = SEEN.write().publish(true, addr, Due { id, frame }, now);
    if outcome == Outcome::Rewritten {
        rewritten(addr, desc, frame);
    }
    outcome != Outcome::Same
}

/// Call before a submission is issued, with no queue or recorder lock held.
pub(crate) fn before_submit(device: &victory_vulkan::device::Device) {
    if !enabled() || ANY.load(Ordering::Acquire) == 0 || !crate::target::remake_in_place_enabled() {
        return;
    }
    let due = HOT.lock().due(crate::frame::current());
    for (addr, desc) in due {
        let key = addr as usize;
        // What the GPU wrote, or a description that moved on, is the lookup's business.
        if crate::hazard::placed_owner_written(addr, &desc) != (key, false) || !differs(addr, &desc) {
            continue;
        }
        crate::target::mark_remake_rewritten(key);
        // `None`: another thread is writing it now.
        let Some(_running) = crate::target::take_remake_pending(key) else { continue };
        let before = super::before(addr, &desc);
        if crate::target::remake_in_place(device, key, addr, &desc, 0, 0, true) {
            super::made(addr, &desc, &before, true);
            REWRITTEN.fetch_add(1, Ordering::Relaxed);
        } else {
            // The record stays dirty, so the next bind makes the image again.
            REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[path = "submit_tests.rs"]
mod tests;
