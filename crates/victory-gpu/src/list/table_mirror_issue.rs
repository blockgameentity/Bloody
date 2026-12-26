//! `VICTORY_TABLE_MIRROR=issue` (off by default, runtime, no warm): the root tables of a compute slice and the small
//! constant buffers they name, copied into video memory once, just before the submission that carries the slice is recorded.
//!
//! # Why
//!
//! The title builds a dispatch's root table and its constants side by side in its own memory, new ones for each
//! dispatch. The first read of such a line crosses PCIe, and the constants can only be asked for once the table answered.
//! A slice is as new to the GPU, but lies in video memory (`docs/status/small-dispatch-latency-2026-12-26.md`: the numbers). Gate
//! G21 saw no gain from a mirror because it dispatched the same table again and again, so its lines were cached.
//!
//! # Why at the issue
//!
//! The title may write a table, and may write the constants with no call of ours, until it submits; and a stamp may be
//! renewed when memory moves. What is copied here is what the GPU would have read had it started now. A publish only
//! notes the tables ([`noted`]): a slice that never comes by here keeps the title's addresses.
//!
//! # What keeps its address in the title's memory
//!
//! A table outside the resource heap (the GPU may write it), one whose length the title's fill did not tell, one longer
//! than the area (never cut: a program may read any of its slots), and a constant buffer that is outside the heap, over
//! [`MAX_CONST`] bytes or finds no room. A write after the submission is not seen, which D3D12 forbids while the list may run.
//!
//! Counters: `table_mirror.issue.{slices,tables,consts,bytes,no_count,too_long,restored}`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;
use victory_vulkan::pipeline::{PARAMETERS_SLICE_BYTES, PARAMETERS_SLICES};
use victory_vulkan::table_mirror::{self as vk, Area, MAX_TABLES};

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
    n: u8,
    /// Bit `i`: the slice's root word of `t[i]` names the copy.
    moved: u8,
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

static SLICES: AtomicU64 = AtomicU64::new(0);
static TABLES: AtomicU64 = AtomicU64::new(0);
static CONSTS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static NO_COUNT: AtomicU64 = AtomicU64::new(0);
static TOO_LONG: AtomicU64 = AtomicU64::new(0);
static RESTORED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("slices", &SLICES),
        ("tables", &TABLES),
        ("consts", &CONSTS),
        ("bytes", &BYTES),
        ("no_count", &NO_COUNT),
        ("too_long", &TOO_LONG),
        ("restored", &RESTORED),
    ] {
        out.push((format!("table_mirror.issue.{n}"), v.load(Relaxed)));
    }
}

/// What the copy asks of the title's memory and its books; the tests answer from plain memory.
trait Source {
    /// `addr..addr + len` lies in the resource heap and is readable.
    fn holds(&self, addr: u64, len: u32) -> bool;
    /// The slots the title's last fill of the table wrote.
    fn count(&self, table: u64) -> Option<u64>;
    /// The address a slice names the table by when it has no copy.
    fn device(&self, table: u64) -> u64;
}

struct Live;

impl Source for Live {
    fn holds(&self, addr: u64, len: u32) -> bool {
        let end = addr + u64::from(len);
        crate::list::heap_roots::in_heap(addr)
            && crate::list::heap_roots::in_heap(end - 1)
            && crate::resource::readable_end(addr).is_some_and(|e| e >= end)
    }
    fn count(&self, table: u64) -> Option<u64> {
        crate::list::table_fill::hooked().then(|| crate::list::table_fill::count_at(table)).flatten()
    }
    fn device(&self, table: u64) -> u64 {
        crate::resource::device_address_of(table)
    }
}

/// Notes `tables` (`(root slot, address)`, in slot order) of slice `idx`, just written in lap `lap`.
pub(super) fn noted((idx, lap): (u32, u64), tables: &[(u32, u64)]) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let Some(area) = vk::area() else { return };
    ONCE.call_once(|| crate::counters::register_provider(fields));
    note(area.area(), &RECS, (idx, lap), tables, &Live);
}

fn note(area: u32, recs: &Recs, (idx, lap): (u32, u64), tables: &[(u32, u64)], src: &impl Source) {
    let mut rec = Rec { lap, ..Rec::default() };
    for &(slot, at) in tables {
        if rec.n as usize == MAX_TABLES || at < 0x10000 || at & 31 != 0 {
            continue;
        }
        let Some(count) = src.count(at).filter(|&c| c != 0) else {
            NO_COUNT.fetch_add(1, Relaxed);
            continue;
        };
        let len = count as u32 * 32;
        if vk::footprint(len) > area {
            TOO_LONG.fetch_add(1, Relaxed);
            continue;
        }
        if src.holds(at, len) {
            rec.t[rec.n as usize] = Table { slot, len, src: at };
            rec.n += 1;
        }
    }
    recs.with(idx, |r| *r = rec);
}

/// Just before a submission is recorded: the tables of every slice it carries are copied and its root words name the copies.
pub(super) fn copy(slices: &[(u32, u64)]) {
    let Some(area) = vk::area() else { return };
    copy_with(area, &RECS, slices, &Live, |idx, words| vk::patch_slice(idx * PARAMETERS_SLICE_BYTES as u32, words));
}

fn copy_with(area: &Area, recs: &Recs, slices: &[(u32, u64)], src: &impl Source, patch: impl Fn(u32, &[(u32, u64)]) -> bool) {
    for &(idx, lap) in slices {
        recs.with(idx, |r| {
            if r.n == 0 || r.lap != lap {
                return;
            }
            let mut words = SmallVec::<[(u32, u64); MAX_TABLES]>::new();
            let mut moved = 0u8;
            // Tables first, then constants: a table is never put out by the constants of the one before it.
            let mut at = 0u32;
            let mut put = SmallVec::<[(u32, SmallVec<[u8; 1024]>); MAX_TABLES]>::new();
            for (i, t) in r.t[..r.n as usize].iter().enumerate() {
                // Filled again since with more slots than were noted: the copy would be cut.
                let grown = src.count(t.src).is_some_and(|c| c * 32 > u64::from(t.len));
                let fits = at + vk::footprint(t.len) <= area.area();
                if grown || !fits || !src.holds(t.src, t.len) {
                    if r.moved & 1 << i != 0 {
                        words.push((t.slot, src.device(t.src)));
                        RESTORED.fetch_add(1, Relaxed);
                    }
                    continue;
                }
                let mut bytes = SmallVec::from_elem(0, vk::footprint(t.len) as usize);
                // SAFETY: `holds` said `t.src..t.src + t.len` is readable, and `bytes` is at least as long.
                unsafe { std::ptr::copy_nonoverlapping(t.src as *const u8, bytes.as_mut_ptr(), t.len as usize) };
                put.push((at, bytes));
                words.push((t.slot, area.device(idx, at)));
                moved |= 1 << i;
                at += vk::footprint(t.len);
            }
            for (off, bytes) in &mut put {
                for record in bytes.chunks_exact_mut(32) {
                    at = constants(area, idx, at, record, src);
                }
                area.put(idx, *off, bytes);
                BYTES.fetch_add(bytes.len() as u64, Relaxed);
            }
            if !words.is_empty() && patch(idx, &words) {
                r.moved = moved;
                SLICES.fetch_add(1, Relaxed);
                TABLES.fetch_add(u64::from(moved.count_ones()), Relaxed);
            }
        });
    }
}

/// Copies the constant buffer `record` names to byte `at` of slice `idx`'s area and points the record there.
/// Returns the first free byte after it (`at` when nothing was copied).
fn constants(area: &Area, idx: u32, at: u32, record: &mut [u8], src: &impl Source) -> u32 {
    let word = |i: usize| u32::from_le_bytes([record[i], record[i + 1], record[i + 2], record[i + 3]]);
    let Some((from, size)) = crate::descriptor::constant_view([word(0), word(4), word(8)]) else { return at };
    let end = at + size.next_multiple_of(CONST_ALIGN);
    // A record the stamp refused (no size or no address) reads as zeros and must go on doing so.
    let stamped = word(12) == size && (word(16) | word(20)) != 0;
    if !stamped || size == 0 || size > MAX_CONST || from % 16 != 0 || end > area.area() || !src.holds(from, size) {
        return at;
    }
    let mut bytes = [0u8; MAX_CONST as usize];
    // SAFETY: `holds` said `from..from + size` is readable; `size <= MAX_CONST`.
    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, bytes.as_mut_ptr(), size as usize) };
    if !area.put(idx, at, &bytes[..(end - at) as usize]) {
        return at;
    }
    record[16..24].copy_from_slice(&area.device(idx, at).to_le_bytes());
    CONSTS.fetch_add(1, Relaxed);
    BYTES.fetch_add(u64::from(size), Relaxed);
    end
}

#[cfg(test)]
#[path = "table_mirror_issue_tests.rs"]
mod tests;
