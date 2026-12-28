//! `VICTORY_SLICE_LINES=1` (runtime, off): a parameter slice writes only the cache lines of the ring that can change.
//!
//! The ring is write-combined memory across PCIe. A slice is 16 lines and most of them are zero before and after the write.
//! [`LINES`] keeps, per slice, the lines that may hold something other than zero in the ring. A line neither in that mask nor in
//! the new slice is zero on both sides and is left alone.
//!
//! **Every host writer of the ring must keep the mask true.** They are: `write_slice` ([`write`], or [`whole`] when it writes all
//! 1024 bytes), `restore_parameters` ([`restored`]), `table_mirror::patch_slice` ([`patched`]) and the zeroing of a new ring
//! ([`forget`]). Shaders only read it (`NonWritable`). A mask may name too many lines, never too few.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64};

use super::{PARAMETERS_SLICE_BYTES, PARAMETERS_SLICES, cached_flag};

const SLICES: usize = PARAMETERS_SLICES as usize;
pub(super) const LINE_BYTES: usize = 64;
pub(super) const WORDS: usize = (PARAMETERS_SLICE_BYTES / 8) as usize;
const LINE_WORDS: usize = LINE_BYTES / 8;
const LINES_PER_SLICE: usize = WORDS / LINE_WORDS;
/// Every line may hold something: what is known of a slice nobody tracked yet.
pub(super) const ALL: u32 = (1 << LINES_PER_SLICE) - 1;
/// A writer is between its claim of the entry and the end of its copy.
pub(super) const BUSY: u32 = 1 << LINES_PER_SLICE;

/// Starts at [`ALL`], so the first lap writes whole slices and nothing depends on what the ring held.
static LINES: [AtomicU32; SLICES] = [const { AtomicU32::new(ALL) }; SLICES];

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(super) static FORCE: AtomicU8 = AtomicU8::new(0);

static STATE: AtomicU8 = AtomicU8::new(0);

fn init() -> bool {
    std::env::var_os("VICTORY_SLICE_LINES").is_some_and(|v| v == "1")
}

#[inline(always)]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    // Either way leaves a mask that names every line that may hold something, so the in-run A/B may flip it. Slices
    // the other arm wrote are known only as `ALL`: this arm's first write of each is a whole one.
    use victory_core::ab::live::{Live, get};
    get(Live::SliceLines).unwrap_or_else(|| cached_flag(&STATE, init))
}

/// The entry of slice `idx`. Threads claim neighbouring slices at the same time, so neighbours are kept 4096 entries apart
/// instead of 16 to a cache line.
#[inline(always)]
pub(super) fn entry(idx: usize) -> &'static AtomicU32 {
    const _: () = assert!(SLICES.is_power_of_two() && SLICES >= 16);
    &LINES[(idx & 15) * (SLICES / 16) + (idx >> 4)]
}

/// The lines of `staged` that are not all zero.
#[inline]
pub(super) fn lines_of(staged: &[u64; WORDS]) -> u32 {
    let mut mask = 0;
    for (i, line) in staged.as_chunks::<LINE_WORDS>().0.iter().enumerate() {
        mask |= u32::from(line.iter().fold(0, |a, w| a | w) != 0) << i;
    }
    mask
}

/// Takes slice `idx`'s entry for a write whose non-zero lines are `new`: the lines to copy, and what [`settle`] is to leave.
#[inline]
pub(super) fn take(idx: usize, new: u32) -> (u32, u32) {
    let old = entry(idx).swap(BUSY, AcqRel);
    // Another writer is still copying (overtaken by a whole lap, after a forced or abandoned claim): nothing is known.
    if old & BUSY != 0 { (ALL, ALL) } else { (old | new, new) }
}

/// Ends the write [`take`] began, after its last byte. When anyone else touched the entry meanwhile, nothing is known.
#[inline]
pub(super) fn settle(idx: usize, left: u32) {
    if entry(idx).compare_exchange(BUSY, left, AcqRel, Acquire).is_err() {
        LOST.fetch_add(1, Relaxed);
        entry(idx).store(ALL, Release);
    }
}

/// Copies line `line` of `staged` to `to` with a fixed-size copy: ascending, each byte once, no `memcpy` call.
///
/// # Safety
/// `to` is valid for writes of [`PARAMETERS_SLICE_BYTES`] bytes and `line < 16`.
#[inline(always)]
pub(super) unsafe fn copy_line(to: *mut u8, staged: &[u64; WORDS], line: usize) {
    // SAFETY: `line` is inside both, by the caller.
    unsafe {
        let from = staged.as_ptr().add(line * LINE_WORDS).cast::<[u64; LINE_WORDS]>();
        to.add(line * LINE_BYTES).cast::<[u64; LINE_WORDS]>().write_unaligned(from.read());
    }
}

/// Writes `staged` over slice `idx`, handing each line that can change to `copy`.
#[inline]
pub(super) fn write_with(idx: usize, staged: &[u64; WORDS], mut copy: impl FnMut(usize)) {
    let (lines, left) = take(idx, lines_of(staged));
    let mut rest = lines;
    while rest != 0 {
        copy(rest.trailing_zeros() as usize);
        rest &= rest - 1;
    }
    settle(idx, left);
    tally(lines.count_ones());
}

/// Writes `staged` over slice `idx`, mapped at `to`: afterwards the slice's 1024 bytes are `staged`'s.
///
/// # Safety
/// `to` is slice `idx` of the live ring.
#[inline]
pub(super) unsafe fn write(idx: usize, to: *mut u8, staged: &[u64; WORDS]) {
    // SAFETY: the caller's; `write_with` names lines under 16.
    write_with(idx, staged, |line| unsafe { copy_line(to, staged, line) });
}

/// Slice `idx` was written whole by someone who keeps no mask. Call after the write.
#[inline]
pub(super) fn whole(idx: usize) {
    let e = entry(idx);
    // With the switch off this is always `ALL` already: a load, no store.
    if e.load(Relaxed) != ALL {
        e.store(ALL, Release);
    }
}

/// The first `bytes` bytes of the ring were overwritten. Call after the write.
pub(super) fn restored(bytes: usize) {
    for idx in 0..bytes.div_ceil(PARAMETERS_SLICE_BYTES as usize).min(SLICES) {
        whole(idx);
    }
}

/// Another ring takes the place of the last one.
pub(super) fn forget() {
    restored(SLICES * PARAMETERS_SLICE_BYTES as usize);
}

/// The 8 bytes at ring byte `at` were rewritten by the slice's owner. Call after the write.
#[inline]
pub(super) fn patched(at: usize) {
    let slice = PARAMETERS_SLICE_BYTES as usize;
    let mark = |byte: usize| {
        let bit = 1 << (byte % slice / LINE_BYTES);
        if byte / slice < SLICES && entry(byte / slice).load(Relaxed) & (BUSY | bit) != bit {
            entry(byte / slice).fetch_or(bit, AcqRel);
        }
    };
    mark(at);
    mark(at + 7);
}

static WRITES: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);

/// Counts a write of `lines` lines, 256 writes at a time: a shared counter a write would be a contended line.
#[inline]
fn tally(lines: u32) {
    thread_local! { static HELD: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) }; }
    HELD.with(|h| {
        let (n, sum) = h.get();
        let (n, sum) = (n + 1, sum + u64::from(lines));
        if n == 256 {
            WRITES.fetch_add(n, Relaxed);
            COPIED.fetch_add(sum, Relaxed);
            h.set((0, 0));
        } else {
            h.set((n, sum));
        }
    });
}

/// `(slices written by lines, lines copied for them, writers overtaken)`; the first two in steps of 256 slices a thread.
pub(crate) fn counts() -> (u64, u64, u64) {
    (WRITES.load(Relaxed), COPIED.load(Relaxed), LOST.load(Relaxed))
}
