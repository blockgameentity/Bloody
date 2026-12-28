//! `VICTORY_TABLE_MIRROR=issue` and `=issue-all` (off by default, runtime, no warm): the root tables of a slice and the small
//! constant buffers they name, copied into video memory once, just before the submission that carries the slice is recorded.
//! `=issue` serves dispatches, `=issue-all` draws too, at most [`draws_cap`] draw slices a frame.
//!
//! # Why
//!
//! The title builds a dispatch's root table and its constants side by side in its own memory, new ones for each
//! dispatch. The first read of such a line crosses PCIe, and the constants can only be asked for once the table answered.
//! A slice is as new to the GPU, but lies in video memory (`docs/status/small-dispatch-latency-2026-12-26.md`: the numbers). Gate
//! G21 saw no gain from a mirror because it dispatched the same table again and again, so its lines were cached.
//!
//! # What may change after the copy, and what is done about it
//!
//! A publish only notes the tables ([`noted`]); a slice that never comes by here keeps the title's addresses. In place = the
//! root word names the title's table.
//!
//! - **The title writes before `ExecuteCommandLists`**, with or without a call of ours: the copy is made later than that. Filled
//!   with more slots than were noted, or no fill known any more: in place.
//! - **The title writes after it**: D3D12 forbids that while the list may run. `audit` samples whether it happens.
//! - **The GPU writes the table or the constants**, in this submission or one still running: `crate::gpu_writes` knows what the
//!   recorded commands may write; such a table, or such constants, stay in place. A write that is over is in the title's memory
//!   and so in the copy, unless the range lives in video memory (`elsewhere`): in place.
//! - **A stamp is renewed** (memory moved): [`settle`] runs after the last renewal before the submit and copies again when one
//!   happened. After the submit the old addresses stay good (`crate::remap` keeps retired memory until the GPU is past it).
//! - **A texture still owed** (`tex_lazy` writes its slot into the title's record when the image is made): in place.
//! - **The submission is cut in segments** (`crate::value_hold`): each segment copies the slices of its own lists only, so no
//!   slice of a segment that may already run is touched.
//! - **The list is executed again**: the first copy may still be read, so the root words go back to the title's tables (one
//!   8-byte store each; either value is good) and the area is left alone.
//!
//! Also in place: a table outside the resource heap, one longer than the area (never cut: a program may read any of its
//! slots). A constant buffer outside the heap, over [`MAX_CONST`] bytes or without room keeps its address in the copied record.
//!
//! # One copy for many slices
//!
//! Slices of one submission often name the same table. The first copy serves them all ([`Shared`]): every slice of a submission
//! has the same carrier, so the ring takes none of them, nor its area, before that submission has completed.
//!
//! Counters: `table_mirror.issue.*`.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;
use victory_vulkan::pipeline::{PARAMETERS_SLICE_BYTES, PARAMETERS_SLICES};
use victory_vulkan::table_mirror::{self as vk, Area, MAX_TABLES};

use crate::gpu_writes::uses::{Hit, Set, Window};

#[path = "table_mirror_audit.rs"]
mod audit;

/// Bytes of the largest constant buffer that is copied.
const MAX_CONST: u32 = 512;

/// A constant buffer's copy starts on one of these (the emitter reads rows of 16 bytes).
const CONST_ALIGN: u32 = 16;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Table {
    slot: u32,
    len: u32,
    src: u64,
}

/// The tables of the slice written in ring lap `lap`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Rec {
    lap: u64,
    /// The submission ([`Run::serial`]) that came by first (`0`: none yet).
    sent: u64,
    n: u8,
    /// Bit `i`: the slice's root word of `t[i]` names a copy.
    moved: u8,
    draw: bool,
    t: [Table; MAX_TABLES],
}

const SHARDS: usize = 16;

struct Recs {
    shards: [Mutex<Vec<Rec>>; SHARDS],
    slices: usize,
}

impl Recs {
    const fn new(slices: usize) -> Self {
        Self { shards: [const { Mutex::new(Vec::new()) }; SHARDS], slices }
    }

    fn with<R>(&self, idx: u32, f: impl FnOnce(&mut Rec) -> R) -> Option<R> {
        let idx = idx as usize;
        if idx >= self.slices {
            return None;
        }
        let mut shard = self.shards[idx % SHARDS].lock();
        if shard.is_empty() {
            shard.resize(self.slices.div_ceil(SHARDS), Rec::default());
        }
        Some(f(&mut shard[idx / SHARDS]))
    }
}

static RECS: Recs = Recs::new(PARAMETERS_SLICES as usize);

macro_rules! tallies {
    ($($name:ident),*) => {
        #[allow(non_upper_case_globals)]
        mod tally { $(pub(super) static $name: super::AtomicU64 = super::AtomicU64::new(0);)* }
        fn fields(out: &mut Vec<(String, u64)>) {
            $(out.push((concat!("table_mirror.issue.", stringify!($name)).to_owned(), tally::$name.load(Relaxed)));)*
            crate::gpu_writes::uses::fields(out);
            audit::fields(out);
        }
    };
}

// slices, draws: slices with a moved table, and those of draws among them. tables: copied. shared: served by an earlier copy.
// Left in place: no_count (by draw or dispatch below it), too_long, grown, gpu_written(_consts), elsewhere, owed, over_budget.
// under_dwords: copied by `VICTORY_TABLE_MIRROR_DWORDS`. rerun: lists executed again. resettled:
// submissions copied again for a renewed stamp. restored: root words given back.
tallies!(
    slices, draws, tables, shared, consts, bytes, no_count, no_count_draw_root0, no_count_draw, no_count_dispatch, too_long, grown, gpu_written, gpu_written_consts, elsewhere, under_dwords, owed, over_budget, rerun, resettled, restored
);

fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Relaxed);
}

/// What the copy asks of the title's memory and its books; the tests answer from plain memory.
trait Source {
    /// `addr..addr + len` lies in the resource heap.
    fn in_heap(&self, addr: u64, len: u32) -> bool;
    /// It does, and is readable.
    fn holds(&self, addr: u64, len: u32) -> bool;
    /// The slots the title's last fill of the table wrote.
    fn count(&self, table: u64) -> Option<u64>;
    /// The address a slice names the table by when it has no copy.
    fn device(&self, table: u64) -> u64;
    /// What a GPU command may still do to the range; `table`: a table its fill wrote whole.
    fn gpu_writes(&self, addr: u64, len: u32, table: bool) -> Hit;
    /// The range's newest bytes are not in the title's memory.
    fn elsewhere(&self, addr: u64, len: u32) -> bool;
    /// The record (its first three words) is of a texture; asked only when its slot word is 0.
    fn is_texture(&self, words: [u32; 3]) -> bool;
}

struct Live {
    /// The whole heap was readable when the call began.
    whole: bool,
    writes: Window,
}

impl Live {
    fn now(own: &Set) -> Self {
        let (lo, hi) = crate::list::heap_roots::heap_bounds();
        Self { whole: lo != 0 && lo < hi && crate::resource::readable_end(lo).is_some_and(|e| e >= hi), writes: Window::now(own) }
    }
}

impl Source for Live {
    fn in_heap(&self, addr: u64, len: u32) -> bool {
        crate::list::heap_roots::in_heap(addr) && crate::list::heap_roots::in_heap(addr + u64::from(len) - 1)
    }
    fn holds(&self, addr: u64, len: u32) -> bool {
        self.in_heap(addr, len) && (self.whole || crate::resource::readable_end(addr).is_some_and(|e| e >= addr + u64::from(len)))
    }
    fn count(&self, table: u64) -> Option<u64> {
        crate::list::table_fill::hooked().then(|| crate::list::table_fill::count_at(table)).flatten()
    }
    fn device(&self, table: u64) -> u64 {
        crate::resource::device_address_of(table)
    }
    fn gpu_writes(&self, addr: u64, len: u32, table: bool) -> Hit {
        let filled = table.then(|| crate::list::table_fill::frame_at(addr)).flatten();
        self.writes.hit(addr, u64::from(len), filled)
    }
    fn elsewhere(&self, addr: u64, len: u32) -> bool {
        crate::phys::vram_shadow::may_hold(addr, u64::from(len)) || crate::phys::vram_tiles::owns(addr, u64::from(len))
    }
    fn is_texture(&self, words: [u32; 3]) -> bool {
        crate::list::stamp_cbv::placed_texture(words)
    }
}

/// Notes `tables` (`(root slot, address)`, in slot order) of slice `idx`, just written in lap `lap` for a draw or a dispatch.
pub(super) fn noted((idx, lap): (u32, u64), tables: &[(u32, u64)], draw: bool) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let Some(area) = vk::area() else { return };
    ONCE.call_once(|| crate::counters::register_provider(fields));
    note(area.area(), &RECS, (idx, lap), wanted(tables), draw, &Live { whole: false, writes: Window::default() });
}

/// `tables`, or none while an in-run A/B (`--ab-switches VICTORY_TABLE_MIRROR=0`) has the mirror off: the slice keeps the
/// title's addresses. What was noted before the flip is still copied, so an arm is clean once the frames in flight are out.
fn wanted(tables: &[(u32, u64)]) -> &[(u32, u64)] {
    use victory_core::ab::live::{Live as Switch, get};
    if get(Switch::TableMirror) == Some(false) { &[] } else { tables }
}

fn note(area: u32, recs: &Recs, (idx, lap): (u32, u64), tables: &[(u32, u64)], draw: bool, src: &impl Source) {
    let mut rec = Rec { lap, draw, ..Rec::default() };
    for &(slot, at) in tables {
        if rec.n as usize == MAX_TABLES || at < 0x10000 || at & 31 != 0 {
            continue;
        }
        let Some(count) = src.count(at).filter(|&c| c != 0) else {
            add(&tally::no_count, 1);
            add(if draw && slot == 0 { &tally::no_count_draw_root0 } else if draw { &tally::no_count_draw } else { &tally::no_count_dispatch }, 1);
            continue;
        };
        let len = count as u32 * 32;
        if vk::footprint(len) > area {
            add(&tally::too_long, 1);
            continue;
        }
        if src.in_heap(at, len) {
            rec.t[rec.n as usize] = Table { slot, len, src: at };
            rec.n += 1;
        }
    }
    recs.with(idx, |r| *r = rec);
}

/// Most draw slices a frame that get a copy (`VICTORY_TABLE_MIRROR_DRAWS`, default 10,000): bounds the submitting thread's work.
fn draws_cap() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VICTORY_TABLE_MIRROR_DRAWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000))
}

/// Draw slices served in a frame: the frame in the high half, the count in the low one.
struct Budget(AtomicU64);

impl Budget {
    fn take(&self, frame: u64, cap: u32) -> bool {
        let frame = frame << 32;
        #[allow(deprecated)]
        self.0
            .fetch_update(Relaxed, Relaxed, |v| {
                let used = if v & !0xffff_ffff == frame { v & 0xffff_ffff } else { 0 };
                (used < u64::from(cap)).then_some(frame | (used + 1))
            })
            .is_ok()
    }
}

static BUDGET: Budget = Budget(AtomicU64::new(0));

/// One submission's copy.
struct Run<'a> {
    serial: u64,
    /// A second pass of the same submission: only what the first one moved.
    again: bool,
    budget: &'a dyn Fn() -> bool,
}

/// The copies made so far by one call, by table address.
struct Shared([(u64, u32, u64); 64]);

impl Shared {
    fn place(src: u64) -> usize {
        ((src >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
    }
    fn find(&self, t: &Table) -> Option<u64> {
        let e = self.0[Self::place(t.src)];
        (e.0 == t.src && e.1 == t.len).then_some(e.2)
    }
    fn keep(&mut self, t: &Table, dev: u64) {
        self.0[Self::place(t.src)] = (t.src, t.len, dev);
    }
}

/// What the thread's submission between [`copy`] and [`issued`] copied.
#[derive(Default)]
struct Current {
    slices: Vec<(u32, u64)>,
    serial: u64,
    epoch: u64,
    /// What the submission itself may write.
    writes: Set,
    samples: Vec<audit::Sample>,
}

thread_local! { static CURRENT: RefCell<Current> = RefCell::default(); }

fn run_live(area: &Area, slices: &[(u32, u64)], serial: u64, again: bool, own: &Set) -> Vec<audit::Sample> {
    let (frame, cap) = (crate::frame::current(), draws_cap());
    let run = Run { serial, again, budget: &|| BUDGET.take(frame, cap) };
    copy_with(area, &RECS, slices, &Live::now(own), &run, |idx, words| vk::patch_slice(idx * PARAMETERS_SLICE_BYTES as u32, words))
}

/// Just before a submission is recorded: the tables of every slice its lists use are copied and its root words name the
/// copies. [`settle`], then [`issued`] or [`failed`], follow on the same thread.
pub(super) fn copy(slices: &[(u32, u64)], own: &Set) {
    static SERIAL: AtomicU64 = AtomicU64::new(1);
    let Some(area) = vk::area() else { return };
    audit::check();
    // The epoch first: a renewal that starts after this line is seen by `settle`.
    let epoch = crate::list::stamp_index::epoch();
    crate::list::heap_roots::flush_urgent();
    let serial = SERIAL.fetch_add(1, Relaxed);
    let samples = run_live(area, slices, serial, false, own);
    CURRENT.with_borrow_mut(|c| {
        c.slices.clear();
        c.slices.extend_from_slice(slices);
        c.writes.clone_from(own);
        (c.serial, c.epoch, c.samples) = (serial, epoch, samples);
    });
}

/// After the last renewal of stamps before `vkQueueSubmit`: copies again when memory moved since [`copy`].
pub(super) fn settle() {
    let Some(area) = vk::area() else { return };
    CURRENT.with_borrow_mut(|c| {
        let epoch = crate::list::stamp_index::epoch();
        if c.slices.is_empty() || c.epoch == epoch {
            return;
        }
        c.epoch = epoch;
        c.samples = run_live(area, &c.slices, c.serial, true, &c.writes);
        add(&tally::resettled, 1);
    });
}

/// The submission was made as `value` of `lane`.
pub(super) fn issued(lane: crate::record::QueueLane, value: u64) {
    CURRENT.with_borrow_mut(|c| {
        c.slices.clear();
        audit::keep(&mut c.samples, lane, value);
    });
}

/// The submission was refused.
pub(super) fn failed() {
    CURRENT.with_borrow_mut(|c| {
        c.slices.clear();
        c.samples.clear();
    });
}

fn copy_with(
    area: &Area,
    recs: &Recs,
    slices: &[(u32, u64)],
    src: &impl Source,
    run: &Run<'_>,
    patch: impl Fn(u32, &[(u32, u64)]) -> bool,
) -> Vec<audit::Sample> {
    let mut shared = Shared([(0, 0, 0); 64]);
    let mut buf = vec![0u8; area.area() as usize];
    let mut samples = Vec::new();
    for &(idx, lap) in slices {
        recs.with(idx, |r| {
            if r.n == 0 || r.lap != lap {
                return;
            }
            if r.sent != 0 && r.sent != run.serial {
                // The list ran before and may still run: its area is not ours to write any more.
                let back: SmallVec<[(u32, u64); MAX_TABLES]> =
                    (0..r.n as usize).filter(|i| r.moved & 1 << i != 0).map(|i| (r.t[i].slot, src.device(r.t[i].src))).collect();
                if !back.is_empty() && patch(idx, &back) {
                    r.moved = 0;
                    add(&tally::restored, back.len() as u64);
                }
                add(&tally::rerun, 1);
                return;
            }
            // Twice in this submission, or left in place by its first pass.
            if (r.sent == run.serial && !run.again) || (run.again && r.moved == 0) {
                return;
            }
            r.sent = run.serial;
            if r.draw && !run.again && !(run.budget)() {
                add(&tally::over_budget, 1);
                return;
            }
            one(area, idx, r, src, &mut shared, &mut buf, &mut samples, &patch);
        });
    }
    samples
}

/// Copies the tables of slice `idx` that may be copied, and names the copies in its root words.
#[allow(clippy::too_many_arguments)]
fn one(
    area: &Area,
    idx: u32,
    r: &mut Rec,
    src: &impl Source,
    shared: &mut Shared,
    buf: &mut [u8],
    samples: &mut Vec<audit::Sample>,
    patch: &impl Fn(u32, &[(u32, u64)]) -> bool,
) {
    let mut words = SmallVec::<[(u32, u64); MAX_TABLES]>::new();
    let mut fresh = SmallVec::<[(usize, u32, bool); MAX_TABLES]>::new();
    let mut moved = 0u8;
    // Tables first, then constants: a table is never put out by the constants of the one before it.
    let mut at = 0u32;
    for (i, t) in r.t[..r.n as usize].iter().enumerate() {
        if let Some(dev) = shared.find(t) {
            words.push((t.slot, dev));
            moved |= 1 << i;
            add(&tally::shared, 1);
        } else if let Some(trust) = table(area, t, src, at, buf) {
            words.push((t.slot, area.device(idx, at)));
            moved |= 1 << i;
            fresh.push((i, at, trust));
            at += vk::footprint(t.len);
        } else if r.moved & 1 << i != 0 {
            words.push((t.slot, src.device(t.src)));
            add(&tally::restored, 1);
        }
    }
    for &(i, off, _) in &fresh {
        for rec in (off..off + r.t[i].len).step_by(32) {
            at = constants(area, idx, at, rec as usize, buf, src);
        }
    }
    if words.is_empty() || !area.put(idx, 0, &buf[..at as usize]) || !patch(idx, &words) {
        return;
    }
    r.moved = moved;
    for &(i, off, trust) in &fresh {
        shared.keep(&r.t[i], area.device(idx, off));
        // SAFETY: `table` found the source readable.
        audit::sample(samples, trust, |records| unsafe { audit::Sample::of(r.t[i].src, r.t[i].len, records, &|at, len| src.holds(at, len)) });
    }
    if moved != 0 {
        add(&tally::slices, 1);
        add(&tally::draws, u64::from(r.draw));
    }
    add(&tally::tables, fresh.len() as u64);
    add(&tally::bytes, u64::from(at));
}

/// The table and its zero pad to byte `at` of `buf`. `None`: it stays in place. `Some(true)`: it was copied although a program
/// that writes single dwords could reach it (`VICTORY_TABLE_MIRROR_DWORDS`).
fn table(area: &Area, t: &Table, src: &impl Source, at: u32, buf: &mut [u8]) -> Option<bool> {
    // Filled again since with more slots than were noted, the copy would be cut; without a count nobody knows.
    if src.count(t.src).is_none_or(|c| c * 32 > u64::from(t.len)) {
        add(&tally::grown, 1);
        return None;
    }
    if at + vk::footprint(t.len) > area.area() || !src.holds(t.src, t.len) {
        return None;
    }
    if src.elsewhere(t.src, t.len) {
        add(&tally::elsewhere, 1);
        return None;
    }
    let trust = match src.gpu_writes(t.src, t.len, true) {
        Hit::No => false,
        Hit::Dwords => true,
        Hit::Any => {
            add(&tally::gpu_written, 1);
            return None;
        }
    };
    let (bytes, pad) = buf[at as usize..(at + vk::footprint(t.len)) as usize].split_at_mut(t.len as usize);
    // SAFETY: `holds` said `t.src..t.src + t.len` is readable; `bytes` is `t.len` long.
    unsafe { std::ptr::copy_nonoverlapping(t.src as *const u8, bytes.as_mut_ptr(), bytes.len()) };
    pad.fill(0);
    if bytes.chunks_exact(32).any(|b| word(b, 24) == 0 && src.is_texture(title_words(b))) {
        add(&tally::owed, 1);
        return None;
    }
    add(&tally::under_dwords, u64::from(trust));
    Some(trust)
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// The words of a record the title wrote; the rest is the stamp.
fn title_words(b: &[u8]) -> [u32; 3] {
    [word(b, 0), word(b, 4), word(b, 8)]
}

/// Copies the constant buffer the record at byte `rec` of `buf` names to byte `at` and points the record at its place in slice
/// `idx`'s area. Returns the first free byte after it (`at` when nothing was copied).
fn constants(area: &Area, idx: u32, at: u32, rec: usize, buf: &mut [u8], src: &impl Source) -> u32 {
    let record = &buf[rec..rec + 32];
    let Some((from, size)) = crate::descriptor::constant_view(title_words(record)) else { return at };
    // A record the stamp refused (no size or no address) reads as zeros and must go on doing so.
    let stamped = word(record, 12) == size && (word(record, 16) | word(record, 20)) != 0;
    if !stamped || size == 0 || size > MAX_CONST || from % 16 != 0 {
        return at;
    }
    let end = at + size.next_multiple_of(CONST_ALIGN);
    if end > area.area() || !src.holds(from, size) {
        return at;
    }
    if src.elsewhere(from, size) || src.gpu_writes(from, size, false) != Hit::No {
        add(&tally::gpu_written_consts, 1);
        return at;
    }
    let (bytes, pad) = buf[at as usize..end as usize].split_at_mut(size as usize);
    // SAFETY: `holds` said `from..from + size` is readable; `bytes` is `size` long.
    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, bytes.as_mut_ptr(), bytes.len()) };
    pad.fill(0);
    buf[rec + 16..rec + 24].copy_from_slice(&area.device(idx, at).to_le_bytes());
    add(&tally::consts, 1);
    end
}

#[cfg(test)]
#[path = "table_mirror_issue_tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "table_mirror_issue_bench.rs"]
mod bench;
