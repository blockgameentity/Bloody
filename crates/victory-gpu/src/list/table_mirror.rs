//! `VICTORY_TABLE_MIRROR=1` (off by default): the root tables of a publish, copied into device-local memory.
//!
//! The mechanism, the layout and why it should help are in `victory_vulkan::table_mirror`. This is the recorder's
//! half: which root slots get a copy, how long a table is, and when a copy is stale.
//!
//! # What gets a copy
//!
//! A root slot that was set by `Set*RootDescriptorTable` (`table_mask`), whose table lies in the title's
//! resource heap (`heap_roots::in_heap`: the CPU-written descriptor memory the title builds its transient root
//! tables in; a table elsewhere may be written by the GPU, and a copy made at record time would not see that)
//! and holds a view record among its first four slots (the stamp's own test). Its length is the title's fill
//! count when the fill hook told it (`table_fill`), else the slots up to the last record before the first
//! foreign word, as the stamp scan reads them; both capped by the area. Up to
//! [`victory_vulkan::table_mirror::MAX_TABLES`] tables of a slice are placed in the order of their root slots;
//! one that no longer fits keeps its host address (the shader reads it where it was).
//!
//! # When a copy is exact
//!
//! The copy is made at publish, after the stamp (`set_for` stamped the table when the root was set), so it
//! holds the bytes the GPU would have read from the title's memory at that moment, stamp words included. The
//! title can still write the table before the list executes (a descriptor the D3D12 rules let it change up to
//! `ExecuteCommandLists`, a refill of a recycled transient page). Each copy therefore remembers a digest of its
//! source (`write_gen_for`: descriptor creates and copies over the range, and the fill generation of
//! `table_fill`), and the submission that carries the slice ([`revalidate`], from `queue_issue`) compares it
//! just before the commands are recorded and copies again when it moved. A slice is carried by one submission
//! and the slice ring does not reuse it before that submission completed, so the area is not read while it is
//! rewritten. What a digest cannot see: a raw write to a table that carries no fill note and no descriptor
//! write, and anything the GPU writes into the table's memory. The first leaves the mirror older than the
//! live read by that write; the second is why only the heap's own memory is mirrored.
//!
//! Counters (`counters-*.json`): `table_mirror.{published,tables,bytes,not_table,over_budget,outside_heap,
//! unreadable,refreshed,stale_records}`.

#[path = "table_mirror_issue.rs"]
mod issue;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;
use victory_vulkan::pipeline::PARAMETERS_SLICES;
use victory_vulkan::table_mirror::{self as vk, Area, MAX_TABLES};

/// The magic word at +0 of a view record (the stamp's `0x4549_5676`).
const VIEW_TAG: u32 = 0x4549_5676;

/// Most 32-byte slots one table copy may span (also held by the area).
const SLOT_CAP: u64 = 64;

/// What the first twelve bytes of a 32-byte table slot say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Slot {
    Record,
    Zero,
    Foreign,
}

/// Slots of a table a shader can find a view in: up to and including its last record. `None` when none of the
/// first four slots is a record (not a table: the stamp's own test). `kind(j)` reads slot `j`; `count` is the
/// title's fill count when known; `max` the readable slots (already capped).
pub(super) fn extent(kind: impl Fn(u64) -> Slot, count: Option<u64>, max: u64) -> Option<u64> {
    let n = count.map_or(max, |c| c.min(max));
    if !(0..n.min(4)).any(|j| kind(j) == Slot::Record) {
        return None;
    }
    let mut last = 0;
    for j in 0..n {
        match kind(j) {
            Slot::Record => last = j + 1,
            Slot::Zero => {}
            Slot::Foreign => break,
        }
    }
    (last != 0).then_some(last)
}

fn slot_at(addr: u64) -> Slot {
    // SAFETY: the caller took `addr..addr + 32` from `max_slots_at`, which says it is readable.
    let w = unsafe { (addr as *const [u32; 3]).read_unaligned() };
    if w[0] == VIEW_TAG {
        Slot::Record
    } else if w == [0; 3] {
        Slot::Zero
    } else {
        Slot::Foreign
    }
}

/// One copy: its source, bytes, offset in the area and the digest of the source when it was made.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Cp {
    src: u64,
    len: u32,
    off: u32,
    digest: u64,
}

/// The copies of the slice written in ring lap `lap`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Rec {
    lap: u64,
    n: u8,
    cp: [Cp; MAX_TABLES],
}

const SHARDS: usize = 16;

/// The record of every slice, in shards by slice index (publishes of five recording threads, one issue).
pub(super) struct Recs {
    shards: [Mutex<Vec<Rec>>; SHARDS],
    slices: usize,
}

impl Recs {
    pub(super) const fn new(slices: usize) -> Self {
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

static PUBLISHED: AtomicU64 = AtomicU64::new(0);
static TABLES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static NOT_TABLE: AtomicU64 = AtomicU64::new(0);
static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
static OUTSIDE_HEAP: AtomicU64 = AtomicU64::new(0);
static UNREADABLE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("published", &PUBLISHED),
        ("tables", &TABLES),
        ("bytes", &BYTES),
        ("not_table", &NOT_TABLE),
        ("over_budget", &OVER_BUDGET),
        ("outside_heap", &OUTSIDE_HEAP),
        ("unreadable", &UNREADABLE),
        ("refreshed", &REFRESHED),
        ("stale_records", &STALE),
    ] {
        out.push((format!("table_mirror.{n}"), v.load(Relaxed)));
    }
}

/// Whether the mirror is open (`VICTORY_TABLE_MIRROR=1` and the device made it).
#[inline]
pub(crate) fn active() -> bool {
    vk::area().is_some()
}

/// Whether a publish of compute (else graphics) roots tells the mirror its tables.
#[inline]
pub(crate) fn takes(compute: bool) -> bool {
    active() && takes_in(vk::mode(), compute)
}

/// Whether the mirror copies at the publish: what is written into a table after that is lost on it.
#[inline]
pub(crate) fn at_publish() -> bool {
    active() && vk::mode() == Some(vk::Mode::Publish)
}

/// [`takes`] of an open mirror in `mode`: `=issue` serves compute only.
fn takes_in(mode: Option<vk::Mode>, compute: bool) -> bool {
    compute || mode != Some(vk::Mode::Issue)
}

/// The digest of a source: descriptor writes over it and the title's fill generation of the table.
fn digest(src: u64, len: u32) -> u64 {
    u64::from(super::table_cache::write_gen_for(src, u64::from(len))) | (super::table_fill::fill_gen_at(src).unwrap_or(0) << 32)
}

/// The copy of `tables` (`(root slot, table address)`, in slot order) into slice `idx`'s area, after the
/// slice at ring offset `at` was written in lap `lap`. Patches the slice's root words; returns how many tables
/// went to the device.
pub(crate) fn after_publish(at: u32, lap_idx: (u32, u64), tables: &[(u32, u64)], compute: bool) -> usize {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if vk::mode().is_some_and(vk::Mode::at_issue) {
        issue::noted(lap_idx, tables, !compute);
        return 0;
    }
    let Some(area) = vk::area() else { return 0 };
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let items = items_of(area.area(), tables, super::heap_roots::in_heap, |a| super::table_cache::max_slots_at(a), |a| {
        super::table_fill::hooked().then(|| super::table_fill::count_at(a)).flatten()
    });
    let words = publish_into(area, &RECS, lap_idx, &items, digest);
    if words.is_empty() {
        return 0;
    }
    if !vk::patch_slice(at, &words) {
        // The ring is gone or a slot is outside the slice: the copies are written and unused.
        RECS.with(lap_idx.0, |r| r.n = 0);
        return 0;
    }
    words.len()
}

/// Which of `tables` get a copy and how long: `(slot, address, bytes)`.
pub(super) fn items_of(
    area: u32,
    tables: &[(u32, u64)],
    in_heap: impl Fn(u64) -> bool,
    readable: impl Fn(u64) -> Option<u64>,
    count: impl Fn(u64) -> Option<u64>,
) -> SmallVec<[(u32, u64, u32); MAX_TABLES]> {
    let cap = (u64::from(area.saturating_sub(vk::PAD)) / 32).min(SLOT_CAP);
    let mut out = SmallVec::new();
    for &(slot, addr) in tables {
        if out.len() >= MAX_TABLES {
            break;
        }
        if addr < 0x10000 || addr & 31 != 0 || !in_heap(addr) {
            OUTSIDE_HEAP.fetch_add(1, Relaxed);
            continue;
        }
        let Some(max) = readable(addr) else {
            UNREADABLE.fetch_add(1, Relaxed);
            continue;
        };
        match extent(|j| slot_at(addr + j * 32), count(addr), max.min(cap)) {
            Some(n) => out.push((slot, addr, (n * 32) as u32)),
            None => {
                NOT_TABLE.fetch_add(1, Relaxed);
            }
        }
    }
    out
}

/// The copy itself: places `items` in the area of slice `lap_idx.0`, records them under the lap, and returns the
/// root words to rewrite `(slot, device address of the copy)`.
pub(super) fn publish_into(
    area: &Area,
    recs: &Recs,
    (idx, lap): (u32, u64),
    items: &[(u32, u64, u32)],
    digest: impl Fn(u64, u32) -> u64,
) -> SmallVec<[(u32, u64); MAX_TABLES]> {
    let lens: SmallVec<[u32; MAX_TABLES]> = items.iter().map(|i| i.2).collect();
    let plan = vk::plan(area.area(), &lens);
    let mut rec = Rec { lap, ..Rec::default() };
    let mut words = SmallVec::new();
    for (item, off) in items.iter().zip(&plan) {
        let &(slot, src, len) = item;
        let Some(off) = *off else {
            OVER_BUDGET.fetch_add(1, Relaxed);
            continue;
        };
        // The digest first: a write that lands during the copy then differs from it and is copied again at issue.
        let d = digest(src, len);
        // SAFETY: `src..src + len` was found readable by `items_of`.
        let Some(dev) = (unsafe { area.place(idx, off, src as *const u8, len) }) else { continue };
        rec.cp[rec.n as usize] = Cp { src, len, off, digest: d };
        rec.n += 1;
        words.push((slot, dev));
        TABLES.fetch_add(1, Relaxed);
        BYTES.fetch_add(u64::from(len), Relaxed);
    }
    PUBLISHED.fetch_add(1, Relaxed);
    recs.with(idx, |r| *r = rec);
    words
}

/// Just before a submission is recorded: every slice it carries is looked at; a copy whose source moved since
/// it was made is made again. A slice rewritten in a later lap (`lap` differs) is not this submission's any more.
pub(crate) fn revalidate(slices: &[(u32, u64)], writes: &crate::gpu_writes::uses::Set) {
    if vk::mode().is_some_and(vk::Mode::at_issue) {
        return issue::copy(slices, writes);
    }
    let Some(area) = vk::area() else { return };
    revalidate_with(area, &RECS, slices, digest, |src, len| {
        super::table_cache::max_slots_at(src).is_some_and(|slots| slots * 32 >= u64::from(len))
    });
}

/// After the last renewal of stamps before the submit (`record`), on the thread that called [`revalidate`].
#[inline]
pub(crate) fn settle() {
    if crate::gpu_writes::on() {
        issue::settle();
    }
}

/// The submission [`revalidate`] prepared was made as `value` of `lane` (`None`: it was refused).
#[inline]
pub(crate) fn issued(lane: crate::record::QueueLane, value: Option<u64>) {
    if crate::gpu_writes::on() {
        match value {
            Some(value) => issue::issued(lane, value),
            None => issue::failed(),
        }
    }
}

pub(super) fn revalidate_with(
    area: &Area,
    recs: &Recs,
    slices: &[(u32, u64)],
    digest: impl Fn(u64, u32) -> u64,
    readable: impl Fn(u64, u32) -> bool,
) {
    for &(idx, lap) in slices {
        recs.with(idx, |r| {
            if r.n == 0 {
                return;
            }
            if r.lap != lap {
                STALE.fetch_add(1, Relaxed);
                return;
            }
            for cp in &mut r.cp[..r.n as usize] {
                let now = digest(cp.src, cp.len);
                if now == cp.digest || !readable(cp.src, cp.len) {
                    continue;
                }
                // SAFETY: `readable` said `src..src + len` is.
                if unsafe { area.place(idx, cp.off, cp.src as *const u8, cp.len) }.is_some() {
                    cp.digest = now;
                    REFRESHED.fetch_add(1, Relaxed);
                }
            }
        });
    }
}

#[cfg(test)]
#[path = "table_mirror_tests.rs"]
mod tests;
