//! Parallel range-merging, descriptor scanning, and slot-stamping helpers for
//! [`super::heap_roots`].

use std::sync::OnceLock;

use rayon::prelude::*;

use super::{Seen, State};

/// Minimum descriptors in a scan batch before dispatching onto [`scan_pool`].
pub(super) const PARALLEL_SCAN_MIN: usize = 1024;
/// Descriptors scanned per worker chunk.
const SCAN_CHUNK: usize = 2048;
/// Minimum queued descriptor jobs before stamping in parallel across [`scan_pool`].
pub(super) const PARALLEL_STAMP_MIN: usize = 256;

/// Dedicated worker pool for large descriptor-heap scans and parallel slot
/// stamping (`heap-scan-0..N`), isolated from shader compilation and DStorage.
fn scan_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(2, 8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("heap-scan-{i}"))
            .build()
            .inspect_err(|e| tracing::warn!(%e, "heap-scan pool unavailable; scanning serially"))
            .ok()
    })
    .as_ref()
}

/// Normalizes half-open `[start, end)` descriptor index ranges by dropping
/// empty ones, sorting, and coalescing overlapping or adjacent intervals.
pub(super) fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() >= 256 && victory_blood::placed_fast::enabled() && victory_blood::placed_fast::merge_ranges_usize(&mut ranges) {
        return ranges;
    }
    ranges.retain(|&(start, end)| start < end);
    if ranges.len() <= 1 {
        return ranges;
    }
    ranges.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut write = 0usize;
    for i in 1..ranges.len() {
        let (start, end) = ranges[i];
        if start <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(end);
        } else {
            write += 1;
            ranges[write] = (start, end);
        }
    }
    ranges.truncate(write + 1);
    ranges
}

/// The parts of the sorted, disjoint `from` that no range of the sorted, disjoint `cut` covers.
pub(super) fn subtract_ranges(from: Vec<(usize, usize)>, cut: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if cut.is_empty() || from.is_empty() {
        return from;
    }
    let mut out = Vec::with_capacity(from.len());
    let mut ci = 0usize;
    for (mut lo, hi) in from {
        while ci < cut.len() && cut[ci].1 <= lo {
            ci += 1;
        }
        let mut k = ci;
        while k < cut.len() {
            let (c_lo, c_hi) = cut[k];
            if c_lo >= hi {
                break;
            }
            if c_lo > lo {
                out.push((lo, c_lo));
            }
            lo = lo.max(c_hi);
            if lo >= hi {
                break;
            }
            k += 1;
        }
        if lo < hi {
            out.push((lo, hi));
        }
    }
    out
}

/// Computes `delta / step` when `delta` is an exact multiple of `step`, using a
/// mask/shift fast path for power-of-two descriptor strides (e.g. 32 bytes).
#[inline]
pub(super) fn offset_if_aligned(delta: u64, step: u64) -> Option<u64> {
    if step.is_power_of_two() {
        (delta & (step - 1) == 0).then_some(delta >> step.trailing_zeros())
    } else {
        delta.is_multiple_of(step).then_some(delta / step)
    }
}

/// Attempts to merge `(at, count)` into one of the last 8 entries of `dirty`
/// in O(1) when it overlaps or is immediately adjacent (forward or backward) at
/// a `step`-aligned offset, preventing interleaved or reverse-order writes from
/// filling `dirty` and triggering a full-heap rescan.
pub(super) fn coalesce_dirty_tail(
    dirty: &mut Vec<(u64, u32)>,
    start: u64,
    step: u64,
    at: u64,
    count: u32,
) -> bool {
    if at < start {
        return false;
    }
    const TAIL_SCAN: usize = 8;
    let first = dirty.len().saturating_sub(TAIL_SCAN);
    for entry in dirty[first..].iter_mut().rev() {
        if entry.0 < start {
            continue;
        }
        if at >= entry.0 {
            let Some(off) = offset_if_aligned(at - entry.0, step) else {
                continue;
            };
            if off > u64::from(entry.1) {
                continue;
            }
            let Ok(merged) = u32::try_from(u64::from(entry.1).max(off + u64::from(count))) else {
                return false;
            };
            entry.1 = merged;
            return true;
        }
        let Some(lead) = offset_if_aligned(entry.0 - at, step) else {
            continue;
        };
        if lead > u64::from(count) {
            continue;
        }
        let Ok(merged) = u32::try_from(u64::from(count).max(lead + u64::from(entry.1))) else {
            return false;
        };
        entry.0 = at;
        entry.1 = merged;
        return true;
    }
    false
}

#[inline]
pub(super) fn read_descriptor(start: u64, step: u64, i: usize) -> [u32; 3] {
    // SAFETY: `i` is within the readable descriptor range of the heap starting at `start`.
    unsafe { ((start + i as u64 * step) as *const [u32; 3]).read_unaligned() }
}

#[inline]
fn blood_heap_scan_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLOOD_HEAP_SCAN").is_none_or(|v| v != "0"))
}

#[inline]
fn scan_unmasked_into<J>(
    seen: &[Seen],
    start: u64,
    step: u64,
    lo: usize,
    hi: usize,
    jobs: &mut Vec<J>,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> usize {
    let count = hi - lo;
    if step == 32 && count >= 16 && blood_heap_scan_enabled() {
        let base = start + lo as u64 * 32;
        // SAFETY: `lo..hi` is readable 32B-strided heap memory; `Seen` matches `SeenSlot` layout.
        let (hb, ss) = unsafe {
            (std::slice::from_raw_parts(base as *const u8, count * 32),
             std::slice::from_raw_parts(seen[lo..hi].as_ptr().cast::<victory_blood::heap_scan::SeenSlot>(), count))
        };
        if victory_blood::heap_scan_v3::enabled()
            && let Some(high) = victory_blood::heap_scan_v3::scan_32_into(hb, ss, lo, jobs, build_job) { return high; }
        if victory_blood::heap_scan_v2::enabled()
            && let Some(high) = victory_blood::heap_scan_v2::scan_32_into(hb, ss, lo, jobs, build_job) { return high; }
        if let Some(high) = victory_blood::heap_scan::scan_32_into(hb, ss, lo, jobs, build_job) { return high; }
    }
    let mut high = 0usize;
    let mut addr = start + lo as u64 * step;
    for (i, &Seen(then, state)) in seen[lo..hi].iter().enumerate() {
        // SAFETY: `lo + i` is within the readable descriptor range of the heap starting at `start`.
        let words = unsafe { (addr as *const [u32; 3]).read_unaligned() };
        addr = addr.wrapping_add(step);
        let idx = lo + i;
        if (words[0] | words[1] | words[2]) != 0 { high = idx + 1; }
        if then != words || state == State::Open { jobs.push(build_job(idx, words)); }
    }
    high
}

fn scan_chunk_into<J>(
    seen: &[Seen],
    start: u64,
    step: u64,
    lo: usize,
    hi: usize,
    skip_bits: Option<&[std::sync::atomic::AtomicU64]>,
    jobs: &mut Vec<J>,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> usize {
    let Some(bits) = skip_bits else {
        return scan_unmasked_into(seen, start, step, lo, hi, jobs, build_job);
    };
    if step == 32 && hi - lo >= 16 && blood_heap_scan_enabled() && victory_blood::heap_scan_v2::enabled()
        && let Some(h) = unsafe {
            let hb = std::slice::from_raw_parts((start + lo as u64 * 32) as *const u8, (hi - lo) * 32);
            let ss = std::slice::from_raw_parts(seen[lo..hi].as_ptr().cast(), hi - lo);
            victory_blood::heap_scan_v2::scan_32_masked_into_raw(hb, ss, bits.as_ptr().cast(), bits.len(), lo, jobs, build_job)
        }
    { return h; }
    let mut high = 0usize;
    let mut cur = lo;
    let mut zero_run: Option<(usize, usize)> = None;
    while cur < hi {
        let word_idx = cur >> 6;
        let bit = cur & 63;
        let take = (64 - bit).min(hi - cur);
        let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << bit };
        let w = bits
            .get(word_idx)
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
            & mask;
        let end = cur + take;
        if w == 0 {
            zero_run = Some(match zero_run {
                Some((r_lo, _)) => (r_lo, end),
                None => (cur, end),
            });
            cur = end;
            continue;
        }
        if let Some((r_lo, r_hi)) = zero_run.take() {
            high = high.max(scan_unmasked_into(seen, start, step, r_lo, r_hi, jobs, build_job));
        }
        if w != mask {
            if step == 32 && end - cur >= 16 && victory_blood::placed_fast::enabled() && let Some(h) = unsafe {
                let hb = std::slice::from_raw_parts((start + cur as u64 * 32) as *const u8, (end - cur) * 32);
                let ss = std::slice::from_raw_parts(seen[cur..end].as_ptr().cast(), end - cur);
                victory_blood::placed_fast::heap_scan_32_masked_into_raw(hb, ss, bits.as_ptr().cast(), bits.len(), cur, jobs, build_job)
            } { high = high.max(h); cur = end; continue; }
            let mut addr = start + cur as u64 * step;
            for (i, &Seen(then, state)) in seen[cur..end].iter().enumerate() {
                let idx = cur + i;
                if (w >> (idx & 63)) & 1 == 0 {
                    // SAFETY: `idx` is within the readable descriptor range starting at `start`.
                    let words = unsafe { (addr as *const [u32; 3]).read_unaligned() };
                    if (words[0] | words[1] | words[2]) != 0 { high = idx + 1; }
                    if then != words || state == State::Open { jobs.push(build_job(idx, words)); }
                }
                addr = addr.wrapping_add(step);
            }
        }
        cur = end;
    }
    if let Some((r_lo, r_hi)) = zero_run {
        high = high.max(scan_unmasked_into(seen, start, step, r_lo, r_hi, jobs, build_job));
    }
    high
}

/// Merges two `(jobs, high)` accumulators in left-to-right order.
#[inline]
fn merge_scan_acc<J>(mut left: (Vec<J>, usize), right: (Vec<J>, usize)) -> (Vec<J>, usize) {
    if left.0.is_empty() {
        return (right.0, left.1.max(right.1));
    }
    left.0.extend(right.0);
    left.1 = left.1.max(right.1);
    left
}

/// Scans disjoint descriptor `ranges`, skipping any slot whose bit is set in
/// `skip_bits` (64 slots at a time when a whole word is set). Runs across
/// [`scan_pool`] when the total descriptor count reaches [`PARALLEL_SCAN_MIN`]
/// and spans more than one [`SCAN_CHUNK`]-sized work batch.
pub(super) fn scan_ranges_skip<J: Send>(
    seen: &[Seen],
    start: u64,
    step: u64,
    ranges: &[(usize, usize)],
    skip_bits: Option<&[std::sync::atomic::AtomicU64]>,
    build_job: impl Fn(usize, [u32; 3]) -> J + Sync,
) -> (Vec<J>, usize, usize) {
    let looked: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
    if looked == 0 {
        return (Vec::new(), 0, 0);
    }
    if looked < PARALLEL_SCAN_MIN || (ranges.len() == 1 && looked <= SCAN_CHUNK) {
        let (mut jobs, mut high) = (Vec::new(), 0usize);
        for &(lo, hi) in ranges {
            high = high.max(scan_chunk_into(seen, start, step, lo, hi, skip_bits, &mut jobs, &build_job));
        }
        return (jobs, high, looked);
    }

    // Fast path for a single large span (e.g. full rescan): avoid allocating
    // `spans`/`batches` and fold one `Vec` per rayon worker split in order.
    if ranges.len() == 1 {
        let (r0, r1) = ranges[0];
        let n_chunks = looked.div_ceil(SCAN_CHUNK);
        let (jobs, high) = match scan_pool() {
            Some(pool) => pool.install(|| {
                (0..n_chunks)
                    .into_par_iter()
                    .fold(
                        || (Vec::new(), 0usize),
                        |mut acc, c| {
                            let lo = r0 + c * SCAN_CHUNK;
                            let hi = (lo + SCAN_CHUNK).min(r1);
                            acc.1 = acc.1.max(scan_chunk_into(
                                seen, start, step, lo, hi, skip_bits, &mut acc.0, &build_job,
                            ));
                            acc
                        },
                    )
                    .reduce(|| (Vec::new(), 0usize), merge_scan_acc)
            }),
            None => {
                let mut jobs = Vec::new();
                let high = scan_chunk_into(seen, start, step, r0, r1, skip_bits, &mut jobs, &build_job);
                (jobs, high)
            }
        };
        return (jobs, high, looked);
    }

    // Split large spans into `SCAN_CHUNK` pieces and pack consecutive small
    // ranges into `SCAN_CHUNK`-sized batches so scattered dirty writes do not
    // dispatch hundreds of tiny rayon tasks.
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let mut batches: Vec<(usize, usize)> = Vec::with_capacity(looked.div_ceil(SCAN_CHUNK));
    let mut batch_start = 0usize;
    let mut batch_len = 0usize;
    for &(lo, hi) in ranges {
        let mut cur = lo;
        while cur < hi {
            let take = (hi - cur).min(SCAN_CHUNK);
            let end = cur + take;
            if batch_len > 0 && batch_len + take > SCAN_CHUNK {
                batches.push((batch_start, spans.len()));
                batch_start = spans.len();
                batch_len = 0;
            }
            spans.push((cur, end));
            batch_len += take;
            cur = end;
        }
    }
    if batch_len > 0 {
        batches.push((batch_start, spans.len()));
    }

    if batches.len() <= 1 {
        let (mut jobs, mut high) = (Vec::new(), 0usize);
        for &(lo, hi) in &spans {
            high = high.max(scan_chunk_into(seen, start, step, lo, hi, skip_bits, &mut jobs, &build_job));
        }
        return (jobs, high, looked);
    }

    let fold_batch = |mut acc: (Vec<J>, usize), &(b_lo, b_hi): &(usize, usize)| -> (Vec<J>, usize) {
        for &(lo, hi) in &spans[b_lo..b_hi] {
            acc.1 = acc.1.max(scan_chunk_into(seen, start, step, lo, hi, skip_bits, &mut acc.0, &build_job));
        }
        acc
    };

    let (jobs, high) = match scan_pool() {
        Some(pool) => pool.install(|| {
            batches
                .par_iter()
                .fold(|| (Vec::new(), 0usize), fold_batch)
                .reduce(|| (Vec::new(), 0usize), merge_scan_acc)
        }),
        None => batches.iter().fold((Vec::new(), 0usize), fold_batch),
    };
    (jobs, high, looked)
}

/// Scans disjoint descriptor `ranges`, running across [`scan_pool`] when the
/// total descriptor count reaches [`PARALLEL_SCAN_MIN`] and spans more than one
/// [`SCAN_CHUNK`]-sized work batch.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn scan_ranges<J: Send>(
    seen: &[Seen],
    start: u64,
    step: u64,
    ranges: &[(usize, usize)],
    build_job: impl Fn(usize, [u32; 3]) -> J + Sync,
) -> (Vec<J>, usize, usize) {
    scan_ranges_skip(seen, start, step, ranges, None, build_job)
}

/// Stamps queued descriptor `jobs` into `out`, reusing `out`'s allocation on
/// both the serial and parallel paths.
pub(super) fn map_jobs_into<J: Sync, R: Send>(
    jobs: &[J],
    out: &mut Vec<R>,
    f: impl Fn(&J) -> R + Sync,
) {
    if jobs.len() >= PARALLEL_STAMP_MIN
        && let Some(pool) = scan_pool()
    {
        pool.install(|| jobs.par_iter().with_min_len(32).map(&f).collect_into_vec(out));
        return;
    }
    out.clear();
    out.reserve(jobs.len());
    out.extend(jobs.iter().map(f));
}

/// Stamps queued descriptor `jobs`, using [`scan_pool`] for large batches.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn map_jobs<J: Sync, R: Send>(
    jobs: &[J],
    f: impl Fn(&J) -> R + Sync,
) -> Vec<R> {
    let mut out = Vec::new();
    map_jobs_into(jobs, &mut out, f);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_ranges_collapses_overlaps_and_drops_empty() {
        let _serial = crate::test_serial::lock();
        let merged = merge_ranges(vec![(10, 10), (20, 30), (5, 12), (12, 16), (25, 40)]);
        assert_eq!(merged, vec![(5, 16), (20, 40)]);
    }

    #[test]
    fn subtract_ranges_cuts_holes_and_ends() {
        let _serial = crate::test_serial::lock();
        let from = vec![(0, 10), (20, 30)];
        assert_eq!(subtract_ranges(from.clone(), &[]), from);
        assert_eq!(subtract_ranges(from.clone(), &[(3, 5), (8, 22)]), vec![(0, 3), (5, 8), (22, 30)]);
        assert_eq!(subtract_ranges(from, &[(0, 40)]), vec![]);
    }

    #[test]
    fn subtract_ranges_handles_disjoint_cuts_before_between_and_after() {
        let _serial = crate::test_serial::lock();
        let from = vec![(10, 20), (30, 40), (50, 60)];
        let cut = vec![(0, 5), (12, 15), (22, 25), (30, 55), (58, 70)];
        assert_eq!(subtract_ranges(from, &cut), vec![(10, 12), (15, 20), (55, 58)]);
    }

    #[test]
    fn parallel_scan_matches_sequential_over_large_range() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![[0u32; 8]; 5000];
        mem[0][0] = 1;
        mem[2048][1] = 22;
        mem[4999][2] = 99;
        let seen: Vec<Seen> = (0..mem.len())
            .map(|i| {
                if i == 0 {
                    Seen([1, 0, 0], State::Done)
                } else {
                    Seen([0; 3], State::Done)
                }
            })
            .collect();
        let ranges = vec![(0, mem.len())];
        let (jobs, high, looked) = scan_ranges(
            &seen,
            mem.as_ptr() as u64,
            32,
            &ranges,
            |i, words| (i, words),
        );
        assert_eq!(looked, 5000);
        assert_eq!(high, 5000);
        assert_eq!(jobs, vec![(2048, [0, 22, 0]), (4999, [0, 0, 99])]);
    }

    #[test]
    fn scan_ranges_packs_many_scattered_ranges_in_order() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![[0u32; 8]; 9000];
        let mut ranges = Vec::new();
        let mut expected = Vec::new();
        for i in (0..mem.len()).step_by(3) {
            mem[i][0] = i as u32 + 1;
            ranges.push((i, i + 1));
            expected.push((i, [i as u32 + 1, 0, 0]));
        }
        let seen = vec![Seen([0; 3], State::Done); mem.len()];
        let (jobs, high, looked) = scan_ranges(
            &seen,
            mem.as_ptr() as u64,
            32,
            &ranges,
            |i, words| (i, words),
        );
        assert_eq!(looked, 3000);
        assert_eq!(high, 8998);
        assert_eq!(jobs, expected);
    }

    #[test]
    fn coalesce_dirty_tail_merges_adjacent_and_overlapping_step_aligned() {
        let _serial = crate::test_serial::lock();
        let start = 0x1000u64;
        let step = 32u64;
        let mut dirty = vec![(start, 2)];
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + 2 * step, 3));
        assert_eq!(dirty, vec![(start, 5)]);
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + step, 2));
        assert_eq!(dirty, vec![(start, 5)]);
        assert!(!coalesce_dirty_tail(&mut dirty, start, step, start + 6 * step, 1));
        assert!(!coalesce_dirty_tail(&mut dirty, start, step, start + 16, 1));
        assert!(!coalesce_dirty_tail(&mut dirty, start, step, start - step, 1));

        // Interleaved writes to two separate regions coalesce instead of appending endlessly.
        dirty.push((start + 100 * step, 2));
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + 5 * step, 3));
        assert_eq!(dirty, vec![(start, 8), (start + 100 * step, 2)]);
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + 102 * step, 4));
        assert_eq!(dirty, vec![(start, 8), (start + 100 * step, 6)]);
    }

    #[test]
    fn map_jobs_runs_all_items_in_order_past_parallel_threshold() {
        let _serial = crate::test_serial::lock();
        let jobs: Vec<usize> = (0..600).collect();
        let results = map_jobs(&jobs, |&i| i * 3 + 1);
        let expected: Vec<usize> = (0..600).map(|i| i * 3 + 1).collect();
        assert_eq!(results, expected);
    }

    #[test]
    fn coalesce_dirty_tail_merges_backward_adjacent_and_overlapping() {
        let _serial = crate::test_serial::lock();
        let start = 0x1000u64;
        let step = 32u64;
        let mut dirty = vec![(start + 10 * step, 3)];
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + 8 * step, 2));
        assert_eq!(dirty, vec![(start + 8 * step, 5)]);
        assert!(coalesce_dirty_tail(&mut dirty, start, step, start + 6 * step, 4));
        assert_eq!(dirty, vec![(start + 6 * step, 7)]);
        assert!(!coalesce_dirty_tail(&mut dirty, start, step, start + 4 * step, 1));
        assert!(!coalesce_dirty_tail(&mut dirty, start, step, start + 5 * step + 16, 1));
    }

    #[test]
    fn scan_ranges_skip_bypasses_full_and_partial_transient_blocks() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![[0u32; 8]; 192];
        for (i, slot) in mem.iter_mut().enumerate() {
            slot[0] = i as u32 + 1;
        }
        let seen = vec![Seen([0; 3], State::Done); mem.len()];
        let skip = [
            std::sync::atomic::AtomicU64::new(!0u64), // 0..64: all skipped
            std::sync::atomic::AtomicU64::new(0x0000_0000_FFFF_0000), // 64..128: middle 16 skipped
            std::sync::atomic::AtomicU64::new(0u64), // 128..192: none skipped
        ];
        let (jobs, high, looked) = scan_ranges_skip(
            &seen,
            mem.as_ptr() as u64,
            32,
            &[(0, mem.len())],
            Some(&skip),
            |i, words| (i, words[0]),
        );
        assert_eq!(looked, 192);
        assert_eq!(high, 192);
        let got: Vec<usize> = jobs.into_iter().map(|(i, _)| i).collect();
        let expected: Vec<usize> = (64..80).chain(96..192).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn map_jobs_into_reuses_output_allocation_in_parallel() {
        let _serial = crate::test_serial::lock();
        let jobs: Vec<usize> = (0..512).collect();
        let mut out = Vec::with_capacity(512);
        let ptr = out.as_ptr();
        map_jobs_into(&jobs, &mut out, |&i| i * 2);
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out.len(), 512);
        assert_eq!(out[511], 1022);
    }
}
