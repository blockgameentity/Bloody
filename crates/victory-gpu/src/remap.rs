//! Title memory whose pages change under what the GPU was given of it.
//!
//! Two things here are made from title memory once and then kept:
//!
//! * **imports** (`resource::import_at`): a `VkBuffer` over a 16 MiB window
//!   of the title's mapping. Importing pins the pages mapped *then*; when the
//!   title maps other physical pages there (`XMemMapPhysicalPages`, a
//!   `CopyPageMappingsBatchX` alias), every later GPU read through the import
//!   still sees the old pages.
//! * **sampled images** (`target`): uploaded from memory on first bind and
//!   found again by key, so new bytes at the same place were never seen.
//!
//! [`memory_remapped`] and [`memory_written`] are how the memory side says
//! so. A remap retires the imports over the range (the next view of those
//! bytes imports them again, over the new pages) and marks the images made
//! from it; a write only marks the images. A marked image is made again on
//! its next bind, in a slot of its own.
//!
//! Nothing retired is freed at once: a list recorded before the remap may
//! still name the buffer or the image. [`retire`] holds each thing until the
//! queue has reached [`MARGIN`] submissions past the last one issued when it
//! was retired ([`release`], from the submission path).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

#[path = "remap_group.rs"]
mod group;

/// Submissions a retired thing outlives the last one issued when it was
/// retired: lists recorded before a remap may sit through bursts of compute or
/// copy submissions before `ExecuteCommandLists`, so keep a 256-submission margin.
pub(crate) const MARGIN: u64 = 256;

/// The last timeline value the primary graphics queue issued ([`note_issued`]).
static ISSUED: AtomicU64 = AtomicU64::new(0);

/// The last timeline value the async compute queue issued ([`note_compute_issued`]).
static COMPUTE_ISSUED: AtomicU64 = AtomicU64::new(0);

/// Retired things, with the `(graphics, compute)` timeline values that must be
/// reached before they go.
static RETIRED: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// Counts for the log: imports retired, images marked, things released,
/// remaps reported, writes reported.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts one report of kind `at` (3 remap, 4 write), logged at powers of two.
fn reported(at: usize) {
    let n = COUNTS[at].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let (imports, images, released) = (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed));
        let (remaps, writes) = (COUNTS[3].load(Relaxed), COUNTS[4].load(Relaxed));
        tracing::info!(remaps, writes, imports, images, released, "title memory changes reported so far");
    }
}

/// The pages behind `[start, start + len)` are other pages now.
pub fn memory_remapped(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    reported(3);
    let retired = crate::resource::retire_imports(start, start.saturating_add(len));
    if retired > 0 {
        let n = COUNTS[0].fetch_add(retired, Relaxed) + retired;
        if n == retired || n.is_power_of_two() {
            tracing::info!(imports = n, "imports retired by remaps so far");
        }
    }
    // A view of a VRAM pool chunk mapped here is protected; one that left is forgotten.
    crate::phys::vram::on_remapped(start, len);
    images(start, len, false);
}

/// Bytes `offset..offset+len` of title physical backing `backing` (`PhysRun::backing`) were written
/// through the backing: a VRAM pool chunk over them gets them (`VICTORY_VRAM_POOL`). Call once per
/// backing range, not per view; [`memory_written`] for the views still marks images.
pub fn backing_written(backing: u64, offset: u64, len: u64) {
    crate::phys::vram::on_backing_written(backing, offset, len);
}

/// Held by a writer of title backing bytes from before its first host write to after
/// [`backing_written`] (`VICTORY_VRAM_PUNCH`: a punch of stale snapshot pages waits for none in flight).
pub use crate::phys::vram_punch::WriteGuard as BackingWriteGuard;

pub fn backing_write_guard() -> Option<BackingWriteGuard> {
    crate::phys::vram_punch::write_guard()
}

/// Whether a writer of ours must write title range `start..start+len` through its backing rather
/// than by address: part of it is a protected view of a VRAM pool chunk (a write there would send
/// the chunk home).
pub fn must_write_through_backing(start: u64, len: u64) -> bool {
    crate::phys::vram::owns(start, len)
}

/// Title range `[start, start + len)` is being decommitted (`MEM_DECOMMIT`: it must read zero
/// from now on). Brings a device-local placement of it home (`VICTORY_DEVMEM`) and answers the
/// parts an import holds, as `(address, len)`. Those the caller zeroes in place (then
/// [`memory_written`]): an import pinned the pages it was made over, so replacing or dropping them
/// would leave the GPU reading the old bytes while the CPU reads fresh zeros. The rest it may give
/// back to the kernel (then [`memory_remapped`], which also retires an import made in between).
pub fn pinned_for_decommit(start: u64, len: u64) -> Vec<(u64, u64)> {
    let end = start.saturating_add(len);
    if end <= start {
        return Vec::new();
    }
    crate::devmem::on_remap(start, end);
    crate::resource::imported_spans(start, end)
}

/// The bytes at `[start, start + len)` changed without a GPU command doing it
/// (a DirectStorage read into mapped pages).
pub fn memory_written(start: u64, len: u64) {
    reported(4);
    crate::target::invalidate_written_phys(start, start.saturating_add(len));
    images(start, len, true);
}

/// Marks the images made from `[start, start + len)`.
fn images(start: u64, len: u64, content_changed: bool) {
    let marked = crate::target::memory_changed_kind(start, start.saturating_add(len), content_changed);
    if marked > 0 {
        let n = COUNTS[1].fetch_add(marked, Relaxed) + marked;
        if n == marked || n.is_power_of_two() {
            tracing::info!(images = n, "images marked for a new upload so far");
        }
    }
}

/// Trait object for a retired import whose guard-table entry is removed after
/// pre-retirement GPU work completes.
trait UnlistSend: Unlist + Send {}
impl<T: Unlist + Send> UnlistSend for T {}

/// Lifecycle state of a retired object in [`RETIRED`].
enum Deferred {
    /// No guard-table entry to manage: freed once its timelines and gate pass.
    Plain(#[allow(dead_code)] Box<dyn Send>),
    /// Still admitted in `sanitize::ImportTable` while pre-retirement command
    /// lists (recorded, `xqueue`-gated, or in flight) finish using its GPUVA.
    PendingUnlist(Box<dyn UnlistSend>),
    /// Removed from `sanitize::ImportTable`; memory stays alive until the
    /// table without it is published and every submission that could have
    /// observed the old table has completed.
    Unlisted(Box<dyn UnlistSend>),
}

/// One retired thing: the `(graphics, compute)` values it waits for, the bytes
/// it pins, its `xqueue` gate, and its lifecycle state.
struct Entry {
    due_gfx: u64,
    due_compute: u64,
    bytes: u64,
    /// `crate::record::xqueue::gate()` when retired: submissions held behind a
    /// queue `Wait` at that moment may still name it (0 = none were held).
    gate: u64,
    thing: Deferred,
}

/// Bytes held by retired imports, now and at the peak (`phys.deferred_*`).
static DEFERRED_BYTES: AtomicU64 = AtomicU64::new(0);
static DEFERRED_PEAK: AtomicU64 = AtomicU64::new(0);
/// Retired things waiting beyond this are logged (never forced out: the GPU
/// may still name them, and the title thread never blocks on it).
const DEFERRED_WARN: usize = 8192;

/// What a retired import does once pre-retirement GPU work has drained, before
/// its memory is freed: leave the guard's range table. Keeping it listed until
/// pre-retirement command lists complete avoids refusing legitimate loads/stores
/// in already-recorded or in-flight submissions; keeping the memory alive until
/// the table without it is published (`flush_if_dirty`, at each submission) and
/// post-unlist submissions finish prevents a stale table from admitting freed
/// memory.
pub(crate) trait Unlist {
    /// Removes the range from the guard table (marks it dirty); `false` when
    /// the memory is still shared with a live owner, so nothing was removed.
    fn unlist(&self) -> bool;

    /// `(identity, strong count)` of the memory this entry holds a count of; identity `0` = entries of this kind are
    /// never grouped (`group`).
    fn owners(&self) -> (usize, usize) {
        (0, 0)
    }

    /// [`Self::unlist`] when `retired` entries of the retired list hold the memory: it is shared only if some
    /// other owner holds it too.
    fn unlist_among(&self, _retired: usize) -> bool {
        self.unlist()
    }
}

impl Unlist for std::sync::Arc<victory_vulkan::mirror::Held> {
    fn unlist(&self) -> bool {
        self.unlist_among(1)
    }

    fn owners(&self) -> (usize, usize) {
        (std::sync::Arc::as_ptr(self) as usize, std::sync::Arc::strong_count(self))
    }

    fn unlist_among(&self, retired: usize) -> bool {
        if std::sync::Arc::strong_count(self) != retired {
            return false;
        }
        victory_vulkan::mirror::Held::unlist(self);
        true
    }
}

/// `(bytes deferred now, peak, things waiting)`.
pub fn deferred() -> (u64, u64, u64) {
    (DEFERRED_BYTES.load(Relaxed), DEFERRED_PEAK.load(Relaxed), RETIRED.lock().len() as u64)
}

/// Retires an import: stays admitted in the guard table until pre-retirement
/// command lists and `xqueue`-gated work complete, then leaves the guard table
/// and is freed once the table without it is published and drained.
/// Whether a retired import's pieces and pins are one retire (`VICTORY_RETIRE_GROUP`, default on; `=0` = the old rule).
pub(crate) fn group_enabled() -> bool {
    group::enabled()
}

pub(crate) fn retire_unlisted<T: Unlist + Send + 'static>(thing: T, bytes: u64) {
    push(Deferred::PendingUnlist(Box::new(thing)), bytes);
}

/// Keeps `thing` until the graphics queue is [`MARGIN`] submissions past now
/// and all in-flight async compute submissions have completed. The margin
/// covers lists recorded before a remap but not yet submitted, which name the
/// buffer by handle.
pub(crate) fn retire(thing: Box<dyn Send>) {
    push(Deferred::Plain(thing), 0);
}

fn push(thing: Deferred, bytes: u64) {
    let due_gfx = ISSUED.load(Relaxed) + MARGIN;
    let due_compute = COMPUTE_ISSUED.load(Relaxed);
    let mut retired = RETIRED.lock();
    let gate = crate::record::xqueue::gate();
    retired.push(Entry { due_gfx, due_compute, bytes, gate, thing });
    if retired.len() == DEFERRED_WARN {
        tracing::warn!(waiting = retired.len(), "retired imports are piling up: the GPU is not completing submissions");
    }
    drop(retired);
    if bytes > 0 {
        let now = DEFERRED_BYTES.fetch_add(bytes, Relaxed) + bytes;
        DEFERRED_PEAK.fetch_max(now, Relaxed);
    }
}

/// Records the value the primary graphics queue just issued.
/// Test isolation: forgets everything retired and issued (a single-process run shares these statics).
#[cfg(test)]
pub(crate) fn reset_for_test() {
    RETIRED.lock().clear();
    for a in [&ISSUED, &COMPUTE_ISSUED, &DEFERRED_BYTES, &DEFERRED_PEAK] {
        a.store(0, Relaxed);
    }
}

pub(crate) fn note_issued(value: u64) {
    ISSUED.fetch_max(value, Relaxed);
}

/// Records the value the async compute queue just issued.
pub(crate) fn note_compute_issued(value: u64) {
    COMPUTE_ISSUED.fetch_max(value, Relaxed);
}

/// Whether the guard table that omits every unlisted range is on the GPU (a
/// dirty table is published at the next submission; no table, nothing to wait
/// for).
fn table_published() -> bool {
    !(victory_vulkan::sanitize::table_open() && victory_vulkan::sanitize::is_dirty())
}

/// Frees what the GPU is past: everything due at or below `completed`
/// (assuming compute has no pending work).
#[cfg(test)]
pub(crate) fn release(completed: u64) {
    release_with_compute(completed, u64::MAX);
}

/// Frees what both the graphics queue (`graphics_done`) and async compute
/// queue (`compute_done`) are past, and whose table removal is published.
/// Never blocks: called from the submission path.
pub(crate) fn release_with_compute(graphics_done: u64, compute_done: u64) {
    release_when(graphics_done, compute_done, table_published());
}

/// What [`take_due_with_compute`] left to free: dropping it later (see [`Gone::free`]) is what releases the memory.
/// Dropping an import is a driver call (`vkFreeMemory`, an unmap), too long for a thread that holds the queue lock.
#[must_use = "the retired things are only freed by `free()`"]
pub(crate) struct Gone(Vec<Entry>);

impl Gone {
    /// Frees what was taken (counted as [`release_with_compute`] counts it).
    pub(crate) fn free(self) {
        finish(self.0);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

/// [`release_with_compute`] without the freeing: everything is decided now (the guard-table unlisting, the gates,
/// which entries stay) and what is due is handed back, to be dropped by the caller once it holds no lock another
/// thread needs (`VICTORY_ISSUE_UNLOCKED`).
pub(crate) fn take_due_with_compute(graphics_done: u64, compute_done: u64) -> Gone {
    Gone(take_due(graphics_done, compute_done, table_published()))
}

fn release_when(graphics_done: u64, compute_done: u64, published: bool) {
    finish(take_due(graphics_done, compute_done, published));
}

fn take_due(graphics_done: u64, compute_done: u64, published: bool) -> Vec<Entry> {
    let gone: Vec<Entry> = {
        let mut retired = RETIRED.lock();
        if retired.is_empty() {
            return Vec::new();
        }
        let issued_gfx = ISSUED.load(Relaxed);
        let issued_compute = COMPUTE_ISSUED.load(Relaxed);
        // A thing retired while submissions were held behind a queue `Wait`
        // waits until they are issued, then for what they were issued as.
        for e in retired.iter_mut().filter(|e| e.gate != 0 && crate::record::xqueue::passed(e.gate)) {
            e.gate = 0;
            e.due_gfx = e.due_gfx.max(issued_gfx + MARGIN);
            e.due_compute = e.due_compute.max(issued_compute);
        }
        let is_due = |e: &Entry| e.gate == 0 && e.due_gfx <= graphics_done && e.due_compute <= compute_done;
        // Entries naming one memory (a window-cut import retired in pieces) leave the guard table together.
        let groups = group::plan(&retired, is_due);
        let mut due = Vec::new();
        let mut kept = Vec::with_capacity(retired.len());
        for mut e in retired.drain(..) {
            let timelines_done = is_due(&e);
            match e.thing {
                Deferred::Plain(_) => {
                    if timelines_done {
                        due.push(e);
                    } else {
                        kept.push(e);
                    }
                }
                Deferred::PendingUnlist(u) => {
                    if !timelines_done {
                        e.thing = Deferred::PendingUnlist(u);
                        kept.push(e);
                    } else if let Some(n) = group::decide(&groups, u.owners().0)
                        && u.unlist_among(n)
                    {
                        // Range is now removed from the guard table (dirty): wait for a
                        // subsequent publish (`published` was sampled before `unlist`)
                        // and for every submission issued up to now to finish.
                        e.due_gfx = issued_gfx;
                        e.due_compute = issued_compute;
                        e.thing = Deferred::Unlisted(u);
                        kept.push(e);
                    } else {
                        // Shared with another live owner; nothing left the guard table.
                        e.thing = Deferred::Unlisted(u);
                        due.push(e);
                    }
                }
                Deferred::Unlisted(u) => {
                    e.thing = Deferred::Unlisted(u);
                    if timelines_done && published {
                        due.push(e);
                    } else {
                        kept.push(e);
                    }
                }
            }
        }
        *retired = kept;
        due
    };
    gone
}

/// Frees every retired thing now: the device is idle or going away.
pub fn release_all() {
    let all: Vec<Entry> = std::mem::take(&mut *RETIRED.lock());
    finish(all);
}

fn finish(gone: Vec<Entry>) {
    if gone.is_empty() {
        return;
    }
    COUNTS[2].fetch_add(gone.len() as u64, Relaxed);
    let bytes: u64 = gone.iter().map(|e| e.bytes).sum();
    DEFERRED_BYTES.fetch_sub(bytes, Relaxed);
    drop(gone);
}

/// `(imports retired, images marked, things released)` so far.
pub fn counts() -> (u64, u64, u64) {
    (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed))
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// A retired thing outlives the submissions in flight when it was
    /// retired, and goes once the queue is past them.
    #[test]
    fn a_retired_thing_waits_for_the_queue() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        note_issued(100);
        let dropped_a = Arc::new(AtomicBool::new(false));
        let dropped_b = Arc::new(AtomicBool::new(false));
        retire(Box::new(Flag(Arc::clone(&dropped_a))));
        note_issued(150);
        retire(Box::new(Flag(Arc::clone(&dropped_b))));
        release(100 + MARGIN - 1);
        assert!(!dropped_a.load(Relaxed), "a still in flight");
        assert!(!dropped_b.load(Relaxed), "b still in flight");
        release(100 + MARGIN);
        assert!(dropped_a.load(Relaxed), "a released");
        assert!(!dropped_b.load(Relaxed), "b waits for its own margin");
        release(150 + MARGIN);
        assert!(dropped_b.load(Relaxed), "b released");
    }

    /// What the issue path now does (`VICTORY_ISSUE_UNLOCKED`): the same things are due as with
    /// `release_when`, nothing is dropped until `free`, and the counters read the same afterwards.
    #[test]
    fn taking_the_due_things_frees_nothing_until_free_and_frees_what_release_would() {
        let _serial = crate::test_serial::lock();
        let scenario = |take: bool| {
            reset_for_test();
            note_issued(100);
            let flags: Vec<Arc<AtomicBool>> = (0..3).map(|_| Arc::new(AtomicBool::new(false))).collect();
            retire(Box::new(Flag(Arc::clone(&flags[0]))));
            retire(Box::new(Flag(Arc::clone(&flags[1]))));
            note_issued(500);
            retire(Box::new(Flag(Arc::clone(&flags[2]))));
            let before = counts().2;
            // The queue is past the first two (issued 100 + margin) but not the third (500 + margin).
            let past = 100 + MARGIN;
            if take {
                let gone = Gone(take_due(past, u64::MAX, true));
                assert_eq!(gone.len(), 2);
                assert!(flags.iter().all(|f| !f.load(Relaxed)), "nothing is dropped while the caller holds its locks");
                assert_eq!(counts().2, before, "and nothing is counted as released yet");
                gone.free();
            } else {
                release_when(past, u64::MAX, true);
            }
            (flags.iter().map(|f| f.load(Relaxed)).collect::<Vec<_>>(), counts().2 - before, deferred())
        };
        let old = scenario(false);
        let new = scenario(true);
        assert_eq!(old, new);
        assert_eq!(new.0, [true, true, false]);
        assert_eq!(new.1, 2);
    }

    /// A test double for an import: logs `unlist` and `free` in order.
    struct Import {
        log: Arc<Mutex<Vec<&'static str>>>,
        frees: Arc<AtomicU64>,
        shared: bool,
    }
    impl Unlist for Import {
        fn unlist(&self) -> bool {
            if self.shared {
                return false;
            }
            self.log.lock().push("unlist");
            true
        }
    }
    impl Drop for Import {
        fn drop(&mut self) {
            self.log.lock().push("free");
            self.frees.fetch_add(1, Relaxed);
        }
    }

    fn import(log: &Arc<Mutex<Vec<&'static str>>>, frees: &Arc<AtomicU64>) -> Import {
        Import { log: Arc::clone(log), frees: Arc::clone(frees), shared: false }
    }

    /// (a) The range stays listed while pre-retirement work is in flight, then
    /// leaves the table before the memory is freed on a subsequent published release.
    #[test]
    fn the_range_leaves_the_table_after_in_flight_work_and_before_free() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
        retire_unlisted(import(&log, &frees), 4096);
        assert!(log.lock().is_empty(), "stays listed at retire while in-flight work may name it");
        assert_eq!(deferred().0, 4096);
        release_when(u64::MAX, u64::MAX, true);
        assert_eq!(*log.lock(), ["unlist"], "unlisted once pre-retirement work completes, not freed yet");
        assert_eq!(deferred().0, 4096);
        release_when(u64::MAX, u64::MAX, true);
        assert_eq!(*log.lock(), ["unlist", "free"]);
        assert_eq!(deferred().0, 0);
        assert_eq!(deferred().1, 4096, "peak kept");
    }

    /// (b) Unlist waits for both pre-retirement timelines; free then waits for
    /// the published table and any post-unlist timelines.
    #[test]
    fn a_free_waits_for_both_timelines_and_the_published_table() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
        note_issued(10);
        note_compute_issued(7);
        retire_unlisted(import(&log, &frees), 1);
        release_when(10 + MARGIN - 1, 7, true);
        assert!(log.lock().is_empty(), "graphics lane not past retire margin");
        release_when(10 + MARGIN, 6, true);
        assert!(log.lock().is_empty(), "compute lane not past retire value");
        // Pre-retirement work is now done: unlist happens here, even before publish.
        note_issued(10 + MARGIN + 5);
        note_compute_issued(9);
        release_when(10 + MARGIN, 7, true);
        assert_eq!(*log.lock(), ["unlist"]);
        assert_eq!(frees.load(Relaxed), 0, "must wait for publish + post-unlist drain");
        // Post-unlist: must wait for both the new issued timelines and published == true.
        release_when(10 + MARGIN + 4, 9, true);
        assert_eq!(frees.load(Relaxed), 0, "graphics lane not past post-unlist submission");
        release_when(10 + MARGIN + 5, 8, true);
        assert_eq!(frees.load(Relaxed), 0, "compute lane not past post-unlist submission");
        release_when(10 + MARGIN + 5, 9, false);
        assert_eq!(frees.load(Relaxed), 0, "table still admits the range");
        release_when(10 + MARGIN + 5, 9, true);
        assert_eq!(frees.load(Relaxed), 1);
        assert_eq!(*log.lock(), ["unlist", "free"]);
    }

    /// (c) Releasing again frees nothing twice; a shared owner skips unlist and drops once due.
    #[test]
    fn no_double_free_and_shared_owner_skips_unlist() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
        retire_unlisted(import(&log, &frees), 1);
        release_when(u64::MAX, u64::MAX, true);
        release_when(u64::MAX, u64::MAX, true);
        release_when(u64::MAX, u64::MAX, true);
        release_all();
        assert_eq!(frees.load(Relaxed), 1);

        let (slog, sfrees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
        retire_unlisted(Import { log: Arc::clone(&slog), frees: Arc::clone(&sfrees), shared: true }, 16);
        release_when(u64::MAX, u64::MAX, false);
        assert_eq!(*slog.lock(), ["free"], "shared owner drops immediately without waiting for publish");
        assert_eq!(sfrees.load(Relaxed), 1);
        assert_eq!(deferred().0, 0);
    }

    /// (d) Shutdown frees everything, due or not.
    #[test]
    fn shutdown_frees_everything() {
        let _serial = crate::test_serial::lock();
        reset_for_test();
        let (log, frees) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicU64::new(0)));
        note_issued(1_000);
        for _ in 0..3 {
            retire_unlisted(import(&log, &frees), 8);
        }
        release_when(0, 0, false);
        assert_eq!(frees.load(Relaxed), 0);
        release_all();
        assert_eq!(frees.load(Relaxed), 3);
        assert_eq!(deferred(), (0, 24, 0));
    }
}
