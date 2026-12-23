//! Parallel range-merging, descriptor scanning, and slot-stamping helpers for
//! [`super::heap_roots`].

use std::sync::OnceLock;

use rayon::prelude::*;

use super::State;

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

/// Attempts to merge `(at, count)` into one of the last 8 entries of `dirty`
/// in O(1) when it overlaps or immediately follows that entry at a `step`-aligned
/// offset, preventing interleaved writes from filling `dirty` and triggering a
/// full-heap rescan.
pub(super) fn coalesce_dirty_tail(
    dirty: &mut Vec<(u64, u32)>,
    start: u64,
    step: u64,
    at: u64,
    count: u32,
) -> bool {
    const TAIL_SCAN: usize = 8;
    let first = dirty.len().saturating_sub(TAIL_SCAN);
    for entry in dirty[first..].iter_mut().rev() {
        if entry.0 < start || at < entry.0 || !(at - entry.0).is_multiple_of(step) {
            continue;
        }
        let off = (at - entry.0) / step;
        if off > u64::from(entry.1) {
            continue;
        }
        let Ok(merged) = u32::try_from(u64::from(entry.1).max(off + u64::from(count))) else {
            return false;
        };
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

fn scan_chunk_into<J>(
    seen: &[([u32; 3], State)],
    start: u64,
    step: u64,
    lo: usize,
    hi: usize,
    jobs: &mut Vec<J>,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> usize {
    let mut high = 0usize;
    let mut addr = start + lo as u64 * step;
    for (i, &(then, state)) in seen[lo..hi].iter().enumerate() {
        // SAFETY: `lo + i` is within the readable descriptor range of the heap starting at `start`.
        let words = unsafe { (addr as *const [u32; 3]).read_unaligned() };
        addr = addr.wrapping_add(step);
        let idx = lo + i;
        if (words[0] | words[1] | words[2]) != 0 {
            high = idx + 1;
        }
        if then != words || state == State::Open {
            jobs.push(build_job(idx, words));
        }
    }
    high
}

/// Scans disjoint descriptor `ranges`, running across [`scan_pool`] when the
/// total descriptor count reaches [`PARALLEL_SCAN_MIN`] and spans more than one
/// [`SCAN_CHUNK`]-sized work batch.
pub(super) fn scan_ranges<J: Send>(
    seen: &[([u32; 3], State)],
    start: u64,
    step: u64,
    ranges: &[(usize, usize)],
    build_job: impl Fn(usize, [u32; 3]) -> J + Sync,
) -> (Vec<J>, usize, usize) {
    let looked: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
    if looked == 0 {
        return (Vec::new(), 0, 0);
    }
    if looked < PARALLEL_SCAN_MIN || (ranges.len() == 1 && looked <= SCAN_CHUNK) {
        let mut jobs = Vec::new();
        let mut high = 0usize;
        for &(lo, hi) in ranges {
            high = high.max(scan_chunk_into(seen, start, step, lo, hi, &mut jobs, &build_job));
        }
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
        let mut jobs = Vec::new();
        let mut high = 0usize;
        for &(lo, hi) in &spans {
            high = high.max(scan_chunk_into(seen, start, step, lo, hi, &mut jobs, &build_job));
        }
        return (jobs, high, looked);
    }

    let scan_batch = |&(b_lo, b_hi): &(usize, usize)| -> (Vec<J>, usize) {
        let mut jobs = Vec::new();
        let mut high = 0usize;
        for &(lo, hi) in &spans[b_lo..b_hi] {
            high = high.max(scan_chunk_into(seen, start, step, lo, hi, &mut jobs, &build_job));
        }
        (jobs, high)
    };

    let partials: Vec<(Vec<J>, usize)> = match scan_pool() {
        Some(pool) => pool.install(|| batches.par_iter().map(scan_batch).collect()),
        None => batches.iter().map(scan_batch).collect(),
    };
    let total_jobs: usize = partials.iter().map(|(v, _)| v.len()).sum();
    let mut jobs = Vec::with_capacity(total_jobs);
    let mut high = 0usize;
    for (chunk_jobs, chunk_high) in partials {
        jobs.extend(chunk_jobs);
        high = high.max(chunk_high);
    }
    (jobs, high, looked)
}

/// Stamps queued descriptor `jobs`, using [`scan_pool`] for large batches.
pub(super) fn map_jobs<J: Sync, R: Send>(
    jobs: &[J],
    f: impl Fn(&J) -> R + Sync,
) -> Vec<R> {
    if jobs.len() >= PARALLEL_STAMP_MIN
        && let Some(pool) = scan_pool()
    {
        return pool.install(|| jobs.par_iter().with_min_len(32).map(&f).collect());
    }
    jobs.iter().map(f).collect()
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
        let seen: Vec<([u32; 3], State)> = (0..mem.len())
            .map(|i| {
                if i == 0 {
                    ([1, 0, 0], State::Done)
                } else {
                    ([0; 3], State::Done)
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
        let seen = vec![([0; 3], State::Done); mem.len()];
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
}
