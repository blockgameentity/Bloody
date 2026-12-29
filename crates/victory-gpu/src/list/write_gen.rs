//! Descriptor-write generations: the lock-free "was this table written?" digest
//! behind the shared cache's `fill_gen` fast path ([`super::table_shared`]).
//!
//! By default a write steps a counter per 4 KiB page, so a descriptor written
//! into one transient table also invalidates the tables beside it.
//! `VICTORY_TABLE_WRITE_FINE=1` steps counters per 256 bytes (8 slots) instead.
//! A write of more than [`FINE_MOST`] chunks still steps page counters, which a
//! fine reader looks at too, so large writes cost what they did.

use std::sync::atomic::{AtomicU64, Ordering};

const PAGE_SHIFT: u32 = 12;
const PAGE_BUCKETS: usize = 4096;
const CHUNK_SHIFT: u32 = 8;
/// Aliases every 16 MiB, as the page buckets do.
const CHUNK_BUCKETS: usize = 1 << 16;
/// Pages one write may step before it invalidates every table.
const PAGES_MOST: u64 = 64;
/// Chunks one write may step before it is counted by pages instead.
const FINE_MOST: u64 = 64;

#[repr(align(64))]
struct PaddedGen(AtomicU64);

/// One cache line per 4 KiB page bucket (4096 * 64B = 256 KiB) so threads writing
/// adjacent descriptor heap pages never bounce each other's cache lines.
static PAGE_GEN: [PaddedGen; PAGE_BUCKETS] = [const { PaddedGen(AtomicU64::new(0)) }; PAGE_BUCKETS];
static CHUNK_GEN: [AtomicU64; CHUNK_BUCKETS] = [const { AtomicU64::new(0) }; CHUNK_BUCKETS];
impl std::ops::Deref for PaddedGen {
    type Target = AtomicU64;
    #[inline]
    fn deref(&self) -> &AtomicU64 {
        &self.0
    }
}

static ALL_GEN: PaddedGen = PaddedGen(AtomicU64::new(1));

#[inline]
fn fine() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_TABLE_WRITE_FINE").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Descriptors at `start..end` were written; `0..u64::MAX` is everything.
#[inline]
pub(super) fn bump(start: u64, end: u64) {
    if !fine() {
        let first = start >> PAGE_SHIFT;
        if end > start && (end - 1) >> PAGE_SHIFT == first {
            PAGE_GEN[(first as usize) & (PAGE_BUCKETS - 1)]
                .0
                .fetch_add(1, Ordering::Release);
            return;
        }
        bump_slow_pages(start, end);
        return;
    }
    bump_fine(start, end);
}

#[inline]
fn bump_fine(start: u64, end: u64) {
    let first = start >> CHUNK_SHIFT;
    if end > start && (end - 1) >> CHUNK_SHIFT == first {
        CHUNK_GEN[(first as usize) & (CHUNK_BUCKETS - 1)]
            .fetch_add(1, Ordering::Release);
        return;
    }
    bump_slow_fine(start, end);
}

#[cold]
fn bump_slow_pages(start: u64, end: u64) {
    bump_as(false, start, end);
}

#[cold]
fn bump_slow_fine(start: u64, end: u64) {
    bump_as(true, start, end);
}

#[inline]
fn bump_as(fine: bool, start: u64, end: u64) {
    if start == 0 && end == u64::MAX {
        ALL_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    if end <= start {
        return;
    }
    if fine {
        let (first, last) = (start >> CHUNK_SHIFT, (end - 1) >> CHUNK_SHIFT);
        if last - first < FINE_MOST {
            step(&CHUNK_GEN, first, last);
            return;
        }
    }
    let (first, last) = (start >> PAGE_SHIFT, (end - 1) >> PAGE_SHIFT);
    if last - first >= PAGES_MOST {
        ALL_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    step_padded(&PAGE_GEN, first, last);
}

#[inline]
fn step_padded(gens: &[PaddedGen], first: u64, last: u64) {
    for at in first..=last {
        gens[(at as usize) & (gens.len() - 1)].0.fetch_add(1, Ordering::Release);
    }
}

#[inline]
fn step(gens: &[AtomicU64], first: u64, last: u64) {
    for at in first..=last {
        gens[(at as usize) & (gens.len() - 1)].fetch_add(1, Ordering::Release);
    }
}

fn mix_padded(mut acc: u64, gens: &[PaddedGen], first: u64, last: u64) -> u64 {
    if victory_blood::table_scan_v3::enabled() {
        debug_assert!(std::mem::size_of::<PaddedGen>() == 64);
        // SAFETY: `gens` has power-of-two length `PAGE_BUCKETS`, 64-byte stride, aligned `AtomicU64` at +0.
        return unsafe {
            victory_blood::table_scan_v3::write_gen_pages_raw(
                gens.as_ptr() as u64,
                (gens.len() - 1) as u64,
                first,
                last,
                acc,
            )
        };
    }
    if super::roots::blood::enabled() {
        debug_assert!(std::mem::size_of::<PaddedGen>() == 64);
        // SAFETY: `gens` has power-of-two length `PAGE_BUCKETS`, 64-byte stride, aligned `AtomicU64` at +0.
        return unsafe {
            victory_blood::root_args::write_gen_pages_raw(
                gens.as_ptr() as u64,
                (gens.len() - 1) as u64,
                first,
                last,
                acc,
            )
        };
    }
    for at in first..=last {
        let g = gens[(at as usize) & (gens.len() - 1)].0.load(Ordering::Acquire);
        acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ g;
    }
    acc
}

fn mix(mut acc: u64, gens: &[AtomicU64], first: u64, last: u64) -> u64 {
    if victory_blood::table_scan_v3::enabled() {
        // SAFETY: `gens` has power-of-two length `CHUNK_BUCKETS`, contiguous 8-byte `AtomicU64`.
        return unsafe {
            victory_blood::table_scan_v3::write_gen_chunks_raw(
                gens.as_ptr() as u64,
                (gens.len() - 1) as u64,
                first,
                last,
                acc,
            )
        };
    }
    if super::roots::blood::enabled() {
        // SAFETY: `gens` has power-of-two length `CHUNK_BUCKETS`, contiguous 8-byte `AtomicU64`.
        return unsafe {
            victory_blood::root_args::write_gen_chunks_raw(
                gens.as_ptr() as u64,
                (gens.len() - 1) as u64,
                first,
                last,
                acc,
            )
        };
    }
    for at in first..=last {
        let g = gens[(at as usize) & (gens.len() - 1)].load(Ordering::Acquire);
        acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ g;
    }
    acc
}

#[cfg(test)]
pub(super) fn write_gen_as_for_test(fine: bool, table: u64, bytes: u64) -> u32 {
    write_gen_as(fine, table, bytes)
}

/// Lock-free 32-bit descriptor-write generation digest for `table..table+bytes`
/// (`bytes` is a root table's, at most 8 KiB: up to 3 pages and 33 chunks).
#[inline]
pub(super) fn write_gen_for(table: u64, bytes: u64) -> u32 {
    write_gen_as(fine(), table, bytes)
}

fn write_gen_as(fine: bool, table: u64, bytes: u64) -> u32 {
    let mut acc = ALL_GEN.load(Ordering::Acquire);
    if bytes != 0 {
        let end = table.saturating_add(bytes - 1);
        let first = table >> PAGE_SHIFT;
        acc = mix_padded(acc, &PAGE_GEN, first, (end >> PAGE_SHIFT).min(first + 16));
        if fine {
            // Every chunk touched: a small write is recorded nowhere else.
            acc = mix(acc, &CHUNK_GEN, table >> CHUNK_SHIFT, end >> CHUNK_SHIFT);
        }
    }
    (acc ^ (acc >> 32)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPAN: u64 = 256 * 32;
    /// Misaligned for both granularities: 3 pages, 33 chunks.
    const TABLE: u64 = 0x5000_0000 + 0xfe0;

    fn changed(fine: bool, start: u64, end: u64) -> bool {
        let before = write_gen_as(fine, TABLE, SPAN);
        bump_as(fine, start, end);
        write_gen_as(fine, TABLE, SPAN) != before
    }

    #[test]
    fn fine_generations_tell_siblings_apart() {
        let _serial = crate::test_serial::lock();
        let (first, end) = (TABLE & !0xff, (TABLE + SPAN + 0xff) & !0xff);
        // Disjoint: the chunks beside the table, on its own first and last pages.
        assert!(!changed(true, first - 32, first));
        assert!(!changed(true, end, end + 32));
        assert!(changed(false, first - 32, first), "by page the neighbour counts");
        // Overlapping: every slot, in every chunk the table touches.
        for slot in 0..SPAN / 32 {
            assert!(changed(true, TABLE + slot * 32, TABLE + slot * 32 + 32), "slot {slot}");
        }
        // Straddling either edge, and an empty range.
        assert!(changed(true, first - 32, TABLE + 32));
        assert!(changed(true, TABLE + SPAN - 32, end + 32));
        assert!(!changed(true, TABLE, TABLE));
    }

    #[test]
    fn broad_writes_stay_conservative() {
        let _serial = crate::test_serial::lock();
        let chunks = FINE_MOST << CHUNK_SHIFT;
        let pages = PAGES_MOST << PAGE_SHIFT;
        for fine in [false, true] {
            // At and past the fine limit, ending inside the table.
            assert!(changed(fine, TABLE + 32 - chunks, TABLE + 32));
            assert!(changed(fine, TABLE + 32 - 2 * chunks, TABLE + 32));
            // Past the page limit every table goes stale, as for a full bump.
            assert!(changed(fine, 0x9000_0000, 0x9000_0000 + pages + 0x1000));
            assert!(changed(fine, 0, u64::MAX));
        }
    }

    #[test]
    fn public_bump_handles_single_page_edge_empty_and_full_ranges() {
        let _serial = crate::test_serial::lock();
        let aligned = 0x5200_0000u64;
        // Single-slot write inside one page.
        let b0 = write_gen_for(aligned, 256);
        bump(aligned + 32, aligned + 64);
        assert_ne!(write_gen_for(aligned, 256), b0);
        // Empty range must not bump.
        let b1 = write_gen_for(aligned, 256);
        bump(aligned + 32, aligned + 32);
        bump(aligned + 64, aligned + 32);
        assert_eq!(write_gen_for(aligned, 256), b1);
        // Straddling page boundary.
        let edge = aligned + (1 << PAGE_SHIFT);
        let b2 = write_gen_for(edge, 256);
        bump(edge - 32, edge + 32);
        assert_ne!(write_gen_for(edge, 256), b2);
        // Full-space bump.
        let b3 = write_gen_for(aligned, 256);
        bump(0, u64::MAX);
        assert_ne!(write_gen_for(aligned, 256), b3);
    }

    #[test]
    #[ignore = "timing"]
    fn bench_bump_range_five_threads() {
        let _serial = crate::test_serial::lock();
        let n = 400_000usize;
        // Compare cache-line padded PAGE_GEN against unpadded contiguous [AtomicU64; 4096].
        static UNPADDED: [AtomicU64; PAGE_BUCKETS] = [const { AtomicU64::new(0) }; PAGE_BUCKETS];
        let run = |label: &str, padded: bool| {
            let t0 = std::time::Instant::now();
            let worst = std::thread::scope(|s| {
                let hs: Vec<_> = (0..5usize)
                    .map(|t| {
                        s.spawn(move || {
                            let ts = std::time::Instant::now();
                            // Adjacent 4 KiB pages across 5 threads (classic false-sharing pattern).
                            for k in 0..n {
                                let page = ((t + (k & 3) * 5) & (PAGE_BUCKETS - 1)) as u64;
                                if padded {
                                    step_padded(&PAGE_GEN, page, page);
                                } else {
                                    step(&UNPADDED, page, page);
                                }
                            }
                            ts.elapsed()
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).max().unwrap()
            });
            eprintln!(
                "write_gen bump (5 threads, adjacent pages) {label}: {:.1} ns/op worst-thread (wall {:?}, PAGE_GEN={} KiB)",
                worst.as_nanos() as f64 / n as f64,
                t0.elapsed(),
                std::mem::size_of_val(&PAGE_GEN) / 1024
            );
        };
        run("unpadded [AtomicU64; 4096] (32 KiB)", false);
        run("padded 64B [PaddedGen; 4096] (256 KiB)", true);
    }
}
