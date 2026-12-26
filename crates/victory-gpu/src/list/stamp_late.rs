//! Root tables stamped right behind the title's recording threads instead of on them (`VICTORY_STAMP_LATE=1`, off by
//! default, runtime, no warm; flippable with `--ab-switches`).
//!
//! `table_stamp` is 4.9..10 ms of the frame's critical path in heavy scenes. Here `Set*RootDescriptorTable` only puts
//! `(table, its fill generation)` into a ring of the recording thread's own ([`queue`]); one helper a ring
//! (`stamp-late-N`) runs the present path (`table_shared::lookup`, then `stamp_miss`) behind it, **in the order the
//! thread set the tables**. `stamp_defer` (w195..w198, slower) hashed tables over shards, which loses that order: a view
//! that writes a texture and a later one that reads it may lie in different tables, and the second one's image depends on
//! the first having been seen (`hazard.rs`). Between two threads there is no order today either.
//!
//! **What reads the result, and where it waits** ([`settle`]: everything set so far, by any thread, is stamped):
//! - the GPU: first thing in `queue::submit_to_vulkan` ([`join`]), before the streams and `map_readback` are read;
//! - texture copies and target clears, which look an image up that a stamp may have to make;
//! - `OMSetRenderTargets`, only when it has to make an image (a stamp never retires one that a target uses: it retires
//!   placed images, or those of a resource that was replaced);
//! - a barrier in or out of unordered access on a depth texture, whose twin a stamp makes;
//! - `stamp_trace` while a small range may move into VRAM, and `scratch_audit`, which read the stamped words.
//!
//! The flush, `taint`, the indirect paths and `refresh_compute_roots` use the tables' addresses and records only.
//! Diagnostics that read stamped words anywhere (`stamp_defer::reads_stamps`) leave the switch without effect.
//!
//! **The title writing over a table meanwhile.** The console reads a table when the GPU runs the list, so a title keeps
//! it until then; only a list it throws away gives its tables back sooner. Each stamp word is a compare-and-swap under the
//! slot's seal, so nothing of the title's is lost. If the fill generation is another one than at the set
//! (`conflict_refilled`), the table is somebody else's by now, maybe half written: it is left alone, as its own set comes.
//!
//! In place, after what the thread still has queued: the switch off, more than [`queue::MOST`] threads, a full ring.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::table_shared::{self, Lookup};

#[path = "stamp_late_queue.rs"]
pub(super) mod queue;

/// Who waits ([`settle`]); the counters' names in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Submit,
    Copy,
    Clear,
    Target,
    Twin,
    Trace,
    Audit,
    /// The thread's own ring, before a table is stamped in place.
    Own,
}

const WHY: [&str; 8] = ["submit", "copy", "clear", "target", "twin", "trace", "audit", "own"];

/// `[calls that found something queued, us]` a reason.
static WAITS: [[AtomicU64; 2]; WHY.len()] = [const { [const { AtomicU64::new(0) }; 2] }; WHY.len()];
/// Tables the waiting threads stamped themselves.
static HELPED: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_FULL: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_THREADS: AtomicU64 = AtomicU64::new(0);

/// Whether the run can stamp late at all: whatever `--ab-switches` says.
fn possible() -> bool {
    static YES: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| table_shared::enabled() && !super::stamp_defer::enabled() && !super::stamp_defer::reads_stamps());
    *YES
}

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    use victory_core::ab::live;
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("VICTORY_STAMP_LATE").is_ok_and(|v| v.trim() == "1"));
    live::get(live::Live::StampLate).unwrap_or_else(|| *ON) && possible()
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides [`enabled`] on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: the tables stamped late, in order, while it is `Some`.
#[cfg(test)]
pub(super) static RAN: parking_lot::Mutex<Option<Vec<u64>>> = parking_lot::Mutex::new(None);

/// Tests: a counter of `stamp_late.*`.
#[cfg(test)]
pub(super) fn counter(name: &str) -> u64 {
    let mut out = Vec::new();
    fields(&mut out);
    out.iter().find(|(n, _)| n.strip_prefix("stamp_late.") == Some(name)).map_or(0, |(_, v)| *v)
}

/// The title set the root table at `table`: queued when the switch is on, else stamped here.
#[inline]
pub(crate) fn ensure(table: u64) {
    if !enabled() {
        // A flip of the switch: what this thread queued before comes first.
        if queue::any() {
            queue::settle_own();
        }
        super::stamp_defer::ensure(table);
        return;
    }
    if table < 0x10000 {
        return;
    }
    let refused = match queue::push(table, super::table_fill::fill_gen_at(table)) {
        Ok(()) => return,
        Err(refused) => refused,
    };
    match refused {
        queue::Refused::Full => &IN_PLACE_FULL,
        queue::Refused::Threads => &IN_PLACE_THREADS,
    }
    .fetch_add(1, Relaxed);
    queue::settle_own();
    table_shared::ensure(table);
}

/// One queued table; `false`: the title has filled it again since.
fn run(table: u64, noted: Option<u64>) -> bool {
    let now = super::table_fill::fill_gen_at(table);
    if refilled(noted, now) {
        return false;
    }
    #[cfg(test)]
    if let Some(ran) = RAN.lock().as_mut() {
        ran.push(table);
    }
    let frame = crate::frame::current();
    if let Lookup::Stamp(miss) = table_shared::lookup(table, frame) {
        table_shared::stamp_miss(table, frame, miss.late_of(noted));
    }
    true
}

/// Whether a table with fill generation `noted` when it was set was filled again since, by the one it has now. A
/// generation that is gone was pushed out by other tables' fills and says nothing.
#[inline]
pub(super) fn refilled(noted: Option<u64>, now: Option<u64>) -> bool {
    now.is_some() && now != noted
}

/// Returns when every table set before this call is stamped, by this thread where no helper is at it. Not under a list's
/// lock or a lock a stamp may take.
#[inline]
pub(crate) fn settle(why: Why) {
    if queue::any() {
        queue::settle_all(why);
    }
}

/// A submission's wait: every list of it was recorded before the call.
#[inline]
pub(crate) fn join() {
    if queue::any() {
        let _span = crate::critspan::SUBMIT_STAMP_JOIN.span();
        queue::settle_all(Why::Submit);
    }
}

/// Before a barrier in or out of unordered access on `resource`: a depth texture's twin is made by a stamp.
#[inline]
pub(crate) fn settle_for_twin(resource: crate::object::This) {
    if queue::any() && queue::pending() && is_depth(resource) {
        queue::settle_all(Why::Twin);
    }
}

fn is_depth(resource: crate::object::This) -> bool {
    crate::resource::description_of(resource).is_some_and(|d| d.vulkan_image().is_ok_and(|v| victory_vulkan::format::aspect(v.format).contains(ash::vk::ImageAspectFlags::DEPTH)))
}

/// `stamp_late.*`.
fn fields(out: &mut Vec<(String, u64)>) {
    let mut put = |n: &str, v: u64| out.push((format!("stamp_late.{n}"), v));
    for (n, v) in queue::totals() {
        put(n, v);
    }
    put("helped", HELPED.load(Relaxed));
    put("in_place.full", IN_PLACE_FULL.load(Relaxed));
    put("in_place.threads", IN_PLACE_THREADS.load(Relaxed));
    for (n, [calls, us]) in WHY.iter().zip(&WAITS) {
        put(&format!("wait.{n}"), calls.load(Relaxed));
        put(&format!("wait.{n}_us"), us.load(Relaxed));
    }
}
