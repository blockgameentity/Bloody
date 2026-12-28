//! Walk a promotion span, combining consecutive runs into a single protection plan.

use super::{BATCH_TILES, GRANULE, MAX_ENSURE_SPAN, fast, promote_batch, win_info};

// A scattered run can be just one tile. Allow a full upload even in that
// case so contiguous VAs don't require four separate protection passes.
const MAX_COALESCED_RUNS: usize = BATCH_TILES;

pub(super) struct BatchRun {
    pub(super) run: crate::phys::PhysRun,
    pub(super) start_va: u64,
    pub(super) end_va: u64,
}

/// Returns how many additional granules from `(backing, fd, off_start, avail_bytes)` may join
/// the current batch (0 when incompatible, overlapping an earlier run's backing range, or full).
fn coalesce_budget(
    existing: &[(u64, i32, u64, u64)],
    backing: u64,
    fd: i32,
    off_start: u64,
    avail_bytes: u64,
    tiles_so_far: usize,
) -> usize {
    if tiles_so_far >= BATCH_TILES || avail_bytes < GRANULE || off_start % GRANULE != 0 {
        return 0;
    }
    let Some(&(b0, fd0, _, _)) = existing.first() else {
        return ((avail_bytes / GRANULE) as usize).min(BATCH_TILES - tiles_so_far);
    };
    if backing != b0 || fd != fd0 || existing.len() >= MAX_COALESCED_RUNS {
        return 0;
    }
    // Every `PageKey` in a batch must be unique: reject/trim against earlier backing offset ranges.
    let mut max_bytes = (avail_bytes / GRANULE) * GRANULE;
    for &(_, _, es, el) in existing {
        let ee = es.saturating_add(el);
        if off_start >= es && off_start < ee {
            return 0;
        }
        if es > off_start && es < off_start.saturating_add(max_bytes) {
            max_bytes = es - off_start;
        }
    }
    ((max_bytes / GRANULE) as usize).min(BATCH_TILES - tiles_so_far)
}

pub(in super::super) fn ensure_span(address: u64, byte_size: u64) {
    // Off (a capture run, UMA): nothing serves a tile or takes its writes, so no page may be closed for one.
    if !super::super::enabled() {
        return;
    }
    let Some((_, geom, _)) = win_info() else { return };
    let _site = super::super::reglock::scope(super::super::reglock::Site::KeepWhole);
    // A job thread's batches go through the tile pipe and it waits for their tiles once, after the last (`vram_tiles_kw`).
    let async_scope = super::super::kw::begin_async();
    let fast = fast::fast_enabled();
    let epoch0 = if fast { fast::skip_epoch() } else { 0 };
    let want = byte_size.max(1);
    let start_page = address & !(GRANULE - 1);
    let end_page = address
        .saturating_add(want.min(MAX_ENSURE_SPAN))
        .saturating_add(GRANULE - 1)
        & !(GRANULE - 1);
    let mut snap = super::super::PUBLISHED.load();
    if fast
        && fast::skip_cache_hit(start_page, end_page)
        && snap.device_room(address).is_none_or(|r| r < want)
    {
        if let Some(scope) = async_scope {
            scope.finish();
        }
        return;
    }
    let mut at = start_page;
    let mut can_cache = fast;
    let mut retries = 0;
    while at < end_page {
        if let Some(room) = snap.device_room(at) {
            can_cache = false;
            let next = at.saturating_add(room) & !(GRANULE - 1);
            at = next.max(at + GRANULE);
            continue;
        }
        if !geom.contains_range(at, GRANULE) {
            break;
        }
        let found = crate::phys::run_at(at);
        let run = match found {
            Some(r) if r.fd >= 0 && r.va.saturating_add(r.len) >= at + GRANULE => r,
            other => {
                // A coalesced worker request may contain a speculative import
                // window followed by an independently requested, mapped view.
                // Don't cool down that view without visiting it after a hole.
                if !super::super::promote::enabled() {
                    break;
                }
                can_cache = false;
                // A hole, or a run we cannot serve: cross it in one ask (`vram_tiles_walk`).
                let run_end = other.map(|r| r.va.saturating_add(r.len));
                at = super::super::walk::resume_in_books(at, run_end, end_page);
                continue;
            }
        };
        let run_end = run.va.saturating_add(run.len) & !(GRANULE - 1);
        let batch_end = end_page
            .min(run_end)
            .min(at.saturating_add((BATCH_TILES as u64) * GRANULE));
        if batch_end <= at {
            break;
        }
        let mut batch_runs = smallvec::SmallVec::<[BatchRun; 4]>::new();
        let mut seen_ranges = smallvec::SmallVec::<[(u64, i32, u64, u64); 4]>::new();
        let first_off = run.offset + (at - run.va);
        let first_len = batch_end - at;
        seen_ranges.push((run.backing, run.fd, first_off, first_len));
        let mut total_tiles = (first_len / GRANULE) as usize;
        batch_runs.push(BatchRun { run, start_va: at, end_va: batch_end });
        let mut cursor = batch_end;
        // Coalesce consecutive contiguous-VA runs sharing the same backing and fd (non-overlapping
        // offsets) so scattered backing runs from one pool memfd share one `protect_batch` (`mprotect`)
        // and one `REG` lock pair instead of stalling `mmap_lock` per run.
        if first_off % GRANULE == 0 {
            let cross_owned = super::super::smooth::coalesce_across_owned();
            while cursor < end_page && total_tiles < BATCH_TILES && batch_runs.len() < MAX_COALESCED_RUNS {
                if let Some(room) = snap.device_room(cursor) {
                    if !cross_owned {
                        break;
                    }
                    can_cache = false;
                    super::super::smooth::note_owned_span_crossed();
                    let next = cursor.saturating_add(room) & !(GRANULE - 1);
                    cursor = next.max(cursor + GRANULE);
                    continue;
                }
                if !geom.contains_range(cursor, GRANULE) {
                    break;
                }
                let Some(next) = crate::phys::run_at(cursor) else { break };
                let next_end = next.va.saturating_add(next.len) & !(GRANULE - 1);
                if next.fd < 0 || next_end < cursor + GRANULE {
                    break;
                }
                let next_off = next.offset + (cursor - next.va);
                let avail = end_page.min(next_end) - cursor;
                let take_tiles = coalesce_budget(
                    &seen_ranges,
                    next.backing,
                    next.fd,
                    next_off,
                    avail,
                    total_tiles,
                );
                if take_tiles == 0 {
                    break;
                }
                let take_len = (take_tiles as u64) * GRANULE;
                seen_ranges.push((next.backing, next.fd, next_off, take_len));
                total_tiles += take_tiles;
                let seg_end = cursor + take_len;
                batch_runs.push(BatchRun { run: next, start_va: cursor, end_va: seg_end });
                cursor = seg_end;
            }
        }
        let batch_clock = std::time::Instant::now();
        let (promoted_or_skipped, batch_cacheable) = promote_batch(&batch_runs);
        let took = batch_clock.elapsed();
        super::super::reglock::note_batch(took.as_micros() as u64);
        super::super::kw::pay_pace(took);
        if !batch_cacheable {
            can_cache = false;
        }
        snap = super::super::PUBLISHED.load();
        // 0 = `at` itself was a pending tile, now waited for: look at it again (its alias may
        // still need binding) rather than stepping over it.
        if promoted_or_skipped == 0 && retries < 4 {
            retries += 1;
            continue;
        }
        retries = 0;
        at = at.saturating_add(promoted_or_skipped.max(GRANULE));
    }
    if let Some(scope) = async_scope {
        scope.finish();
    }
    // An unmapped gap can end the walk before we inspect later pages.
    // Never use a negative result for a subspan we did not visit.
    if can_cache && at >= end_page && snap.device_room(address).is_none_or(|r| r < want) {
        fast::skip_cache_insert(start_page, end_page, epoch0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_tile_runs_fill_a_whole_protection_batch() {
        let mut runs = Vec::new();
        for n in 0..BATCH_TILES {
            let off = 2 * n as u64 * GRANULE;
            assert_eq!(coalesce_budget(&runs, 1, 7, off, GRANULE, n), 1);
            runs.push((1, 7, off, GRANULE));
        }
        assert_eq!(coalesce_budget(&runs, 1, 7, GRANULE, GRANULE, BATCH_TILES), 0);
    }

    #[test]
    fn coalesce_budget_merges_disjoint_same_backing_and_rejects_overlap() {
        let g = GRANULE;
        let base = vec![(1u64, 7i32, 4 * g, 2 * g)];
        // Different backing or fd cannot merge.
        assert_eq!(coalesce_budget(&base, 2, 7, 10 * g, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 8, 10 * g, 4 * g, 2), 0);
        // Unaligned offset or sub-granule length cannot merge.
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g + 4096, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, g - 1, 2), 0);
        // Disjoint later range merges in full (capped by remaining BATCH_TILES).
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, 4 * g, 2), 4);
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, 4 * g, BATCH_TILES - 2), 2);
        // Start inside existing range rejected; earlier range running into existing is trimmed.
        assert_eq!(coalesce_budget(&base, 1, 7, 5 * g, 4 * g, 2), 0);
        assert_eq!(coalesce_budget(&base, 1, 7, 2 * g, 5 * g, 2), 2);
        // Full batch stops coalescing.
        assert_eq!(coalesce_budget(&base, 1, 7, 10 * g, g, BATCH_TILES), 0);
    }
}
