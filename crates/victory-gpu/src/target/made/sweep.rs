//! The sweeps over the made images.

use super::*;

/// The abandoned-dirty sweep: of the marks `abandoned` (key, last write frame) those whose memory
/// still holds what the image was made from are dropped (the image stays); the rest are answered
/// for retiring. A check costs a hash of the span, so at most [`ch::SWEEP_BUDGET_US`] is spent; a
/// mark not checked in time waits for the next sweep unless it is older than `FORCE_AGE_FRAMES`.
pub(in crate::target) fn sweep_abandoned(abandoned: Vec<(usize, u64, u64)>, frame: u64) -> Vec<usize> {
    use super::super::content_hash as ch;
    if !ch::enabled() {
        return abandoned.into_iter().map(|(k, _, _)| k).collect();
    }
    let t = std::time::Instant::now();
    let mut retire = Vec::new();
    for (key, last, seq) in abandoned {
        let over = t.elapsed().as_micros() as u64 >= ch::SWEEP_BUDGET_US;
        if over {
            if frame.saturating_sub(last) >= ch::FORCE_AGE_FRAMES {
                retire.push(key);
            } else {
                ch::ABANDONED_WAITING.fetch_add(1, Ordering::Relaxed);
            }
            continue;
        }
        let rec = hash_of_made(key);
        match rec.and_then(|(s, e, h)| ch::unchanged(s, e, h)) {
            Some(true) => {
                if !super::super::dirty::forget_if_quiet(key, seq) {
                    continue;
                }
                ch::ABANDONED_SAME.fetch_add(1, Ordering::Relaxed);
            }
            Some(false) => {
                ch::ABANDONED_DIFF.fetch_add(1, Ordering::Relaxed);
                retire.push(key);
            }
            None => retire.push(key),
        }
    }
    ch::ABANDONED_RETIRED.fetch_add(retire.len() as u64, Ordering::Relaxed);
    retire
}

/// Returns all dirty keys marked on or before `max_dirty_frame`
/// (abandoned remapped/overwritten textures).
pub(in crate::target) fn abandoned_dirty(max_dirty_frame: u64) -> Vec<(usize, u64, u64)> {
    super::super::dirty::abandoned_marks(max_dirty_frame)
}

/// Samples placed entries across `BY_KEY` shards starting at `cursor` until
/// at least `limit` entries are visited (or all shards are walked), returning
/// `(next_cursor, entries)` for unmapped-memory reclamation.
pub(in crate::target) fn sample_made_window(cursor: usize, limit: usize) -> (usize, Vec<(usize, u64, u64)>) {
    if limit == 0 {
        return (cursor % KEY_SHARDS, Vec::new());
    }
    let start_shard = cursor % KEY_SHARDS;
    let mut visited = 0usize;
    let mut out = Vec::with_capacity(limit.min(2048));
    let mut next_shard = start_shard;
    for step in 0..KEY_SHARDS {
        let idx = (start_shard + step) % KEY_SHARDS;
        next_shard = (idx + 1) % KEY_SHARDS;
        let shard = &BY_KEY[idx];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(map) = guard.as_ref() {
            visited = visited.saturating_add(map.len());
            for (&key, rec) in map {
                if rec.is_placed {
                    out.push((key, rec.start, rec.end));
                }
            }
        }
        if visited >= limit {
            break;
        }
    }
    (next_shard, out)
}

/// Returns all placed read-only keys tracked in `BY_KEY`.
pub(in crate::target) fn placed_readonly_keys() -> Vec<usize> {
    let est: usize = BY_KEY
        .iter()
        .map(|s| s.count.load(Ordering::Acquire))
        .sum();
    let mut out = Vec::with_capacity(est);
    for shard in &BY_KEY {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let guard = shard.map.read();
        if let Some(map) = guard.as_ref() {
            for (&key, rec) in map {
                if rec.is_placed && !rec.writable {
                    out.push(key);
                }
            }
        }
    }
    out
}

/// Shrinks `BY_KEY` and `BUCKETS` shard backing maps if capacity far exceeds live entries.
pub(in crate::target) fn shrink() {
    for shard in &BY_KEY {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        if let Some(map) = shard.map.write().as_mut()
            && map.capacity() > map.len().saturating_mul(4).max(64)
        {
            map.shrink_to(map.len().saturating_mul(2).max(32));
        }
    }
    for shard in &BUCKETS {
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        if let Some(map) = shard.map.write().as_mut()
            && map.capacity() > map.len().saturating_mul(4).max(16)
        {
            map.shrink_to(map.len().saturating_mul(2).max(8));
        }
    }
}
