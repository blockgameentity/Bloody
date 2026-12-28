//! Title allocation release tracking for host acceleration structures.
//! Detached structures stay in `pending_release` until a subsequent submission
//! finishes and retires; released top levels also schedule a GPU cell clear
//! (`Publish { value: 0 }`) so `named` never drops a live cell target.
use super::*;

pub(super) fn note_released(state: &mut State, rel: life::Released) {
    if rel.count == 0 {
        return;
    }
    let mut reasons = REASONS.lock();
    for key in rel.top_keys {
        reasons.released(key);
        state.pending_clears.insert(key);
    }
    drop(reasons);
    count(C::Released, rel.count as u64);
    count(C::ReleasedBytes, rel.bytes);
}

/// Retires host structures whose title destination lies in `start..end`.
#[allow(dead_code)] // Entry point for `heap_roots::on_import_retired` (outside SW-03 file scope).
pub(crate) fn release_range(start: u64, end: u64) -> usize {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return 0 };
    let rel = life::release_range(
        &mut s.objects,
        start,
        end,
        &mut s.pending_release,
        |o| o.plan.top,
        |o| o.storage.size,
    );
    let n = rel.count;
    note_released(s, rel);
    n
}

/// Retires host structures whose title destination lies in any range of `ranges`.
#[allow(dead_code)] // Entry point for `heap_roots::on_imports_retired` (outside SW-03 file scope).
pub(crate) fn release_ranges(ranges: &[(u64, u64)]) -> usize {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return 0 };
    let mut total = 0;
    for &(start, end) in ranges {
        let rel = life::release_range(
            &mut s.objects,
            start,
            end,
            &mut s.pending_release,
            |o| o.plan.top,
            |o| o.storage.size,
        );
        total += rel.count;
        note_released(s, rel);
    }
    total
}

/// Retires host structures whose title destination is no longer mapped per `is_live`.
#[allow(dead_code)] // Callable from tests and explicit arena-free hooks.
pub(crate) fn release_unmapped(is_live: impl Fn(u64) -> bool) -> usize {
    let mut guard = STATE.lock();
    let Some(s) = guard.as_mut() else { return 0 };
    let rel = life::release_where(
        &mut s.objects,
        |k, _| !is_live(k),
        &mut s.pending_release,
        |o| o.plan.top,
        |o| o.storage.size,
    );
    let n = rel.count;
    note_released(s, rel);
    n
}

/// Checks for unmapped structure destinations whenever `before_unmap()` ran.
pub(super) fn sweep_unmapped(s: &mut State) {
    let unmaps = crate::unmaps_told();
    if unmaps == s.last_unmaps_seen {
        return;
    }
    s.last_unmaps_seen = unmaps;
    if s.objects.is_empty() {
        return;
    }
    let rel = life::release_where(
        &mut s.objects,
        |dest, _| crate::maps::mapped_end(dest).is_none(),
        &mut s.pending_release,
        |o| o.plan.top,
        |o| o.storage.size,
    );
    note_released(s, rel);
}

/// Emits cell-zeroing commands for top levels released before `prepare`.
pub(super) fn take_clears(d: &'static Device, batch: &mut Submission) -> Vec<Command> {
    let mut clears = Vec::new();
    let mut guard = STATE.lock();
    let Some(state) = guard.as_mut() else { return clears };
    if state.pending_clears.is_empty() {
        return clears;
    }
    let keys = std::mem::take(&mut state.pending_clears);
    for key in keys {
        if !state.objects.contains_key(&key)
            && state.named.contains_key(&key)
            && let Some((command, publication)) = batch.publication(d, key, None)
        {
            let mut p = Prepared::only(AccelCommand::Build(Vec::new()));
            p.publish = Some((command, publication));
            clears.push(p.command(d, &mut batch.flight));
        }
    }
    clears
}
