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
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

/// The parts of the sorted, disjoint `from` that no range of the sorted, disjoint `cut` covers.
pub(super) fn subtract_ranges(from: Vec<(usize, usize)>, cut: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if cut.is_empty() {
        return from;
    }
    let mut out = Vec::with_capacity(from.len());
    for (mut lo, hi) in from {
        for &(c_lo, c_hi) in cut {
            if c_hi <= lo || c_lo >= hi {
                continue;
            }
            if c_lo > lo {
                out.push((lo, c_lo));
            }
            lo = lo.max(c_hi);
            if lo >= hi {
                break;
            }
        }
        if lo < hi {
            out.push((lo, hi));
        }
    }
    out
}

#[inline]
pub(super) fn read_descriptor(start: u64, step: u64, i: usize) -> [u32; 3] {
    // SAFETY: `i` is within the readable descriptor range of the heap starting at `start`.
    unsafe { ((start + i as u64 * step) as *const [u32; 3]).read_unaligned() }
}

fn scan_chunk<J>(
    seen: &[([u32; 3], State)],
    start: u64,
    step: u64,
    lo: usize,
    hi: usize,
    build_job: &impl Fn(usize, [u32; 3]) -> J,
) -> (Vec<J>, usize) {
    let mut jobs = Vec::new();
    let mut high = 0usize;
    for (i, &(then, state)) in seen[lo..hi].iter().enumerate() {
        let idx = lo + i;
        let words = read_descriptor(start, step, idx);
        if words != [0; 3] {
            high = idx + 1;
        }
        if then != words || state == State::Open {
            jobs.push(build_job(idx, words));
        }
    }
    (jobs, high)
}

/// Scans disjoint descriptor `ranges`, running across [`scan_pool`] when the
/// total descriptor count reaches [`PARALLEL_SCAN_MIN`].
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
    if looked < PARALLEL_SCAN_MIN {
        let mut jobs = Vec::new();
        let mut high = 0usize;
        for &(lo, hi) in ranges {
            let (chunk_jobs, chunk_high) = scan_chunk(seen, start, step, lo, hi, &build_job);
            jobs.extend(chunk_jobs);
            high = high.max(chunk_high);
        }
        return (jobs, high, looked);
    }

    let mut chunks = Vec::with_capacity(looked.div_ceil(SCAN_CHUNK));
    for &(lo, hi) in ranges {
        let mut cur = lo;
        while cur < hi {
            let end = (cur + SCAN_CHUNK).min(hi);
            chunks.push((cur, end));
            cur = end;
        }
    }
    let partials: Vec<(Vec<J>, usize)> = match scan_pool() {
        Some(pool) if chunks.len() > 1 => pool.install(|| {
            chunks
                .par_iter()
                .map(|&(lo, hi)| scan_chunk(seen, start, step, lo, hi, &build_job))
                .collect()
        }),
        _ => chunks
            .iter()
            .map(|&(lo, hi)| scan_chunk(seen, start, step, lo, hi, &build_job))
            .collect(),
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
        return pool.install(|| jobs.par_iter().map(&f).collect());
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
    fn map_jobs_runs_all_items_in_order_past_parallel_threshold() {
        let _serial = crate::test_serial::lock();
        let jobs: Vec<usize> = (0..600).collect();
        let results = map_jobs(&jobs, |&i| i * 3 + 1);
        let expected: Vec<usize> = (0..600).map(|i| i * 3 + 1).collect();
        assert_eq!(results, expected);
    }
}
