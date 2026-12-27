//! Which pipelines the boot prefetch imports, and in which order.

use super::*;

/// The graphics entries to prefetch: the waited book's first (its order is most dropped
/// binds first), then the hot book's, each once, at most `max`; entries the slow list names
/// (a build that took seconds is not a store hit) and unprefetchable shapes are left out.
pub(super) fn plan(waited: &str, hot: &str, max: usize, slow: impl Fn(&str) -> bool) -> Vec<Entry> {
    plan_scope(waited, hot, max, true, slow)
}

/// [`plan`], with the hot book left out unless `with_hot` (the default scope is the waited book only).
pub(super) fn plan_scope(waited: &str, hot: &str, max: usize, with_hot: bool, slow: impl Fn(&str) -> bool) -> Vec<Entry> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    let hot = if with_hot { parse_text(hot) } else { Vec::new() };
    for entry in parse_text(waited).into_iter().chain(hot) {
        if out.len() >= max {
            break;
        }
        if !can_prefetch(&entry) {
            continue;
        }
        let token = entry.format();
        if slow(&token) || !seen.insert(token) {
            continue;
        }
        out.push(entry);
    }
    out
}

/// The plan from the book of recent loads: its order (first binds of the newest load first), all of it up to `max`.
pub(super) fn plan_recent(recent: &[Entry], max: usize) -> Vec<Entry> {
    recent.iter().filter(|e| can_prefetch(e)).take(max).cloned().collect()
}

/// Graphics entries in the core prefix of `hot-pipelines.txt` stay near 99-100% bound across runs
/// even when they stop appearing in recent waits; demote the cold last quarter while keeping
/// waited order within each tier.
pub(super) const CORE_HOT_GRAPHICS: usize = 850;

pub(super) fn prioritize_core(entries: &mut [Entry], hot: &str) {
    let mut rank = FxHashMap::default();
    for entry in parse_text(hot) {
        if matches!(entry, Entry::Graphics { .. }) {
            let idx = rank.len();
            rank.insert(entry, idx);
        }
    }
    if rank.is_empty() {
        return;
    }
    let tail_start = (rank.len() * 3) / 4;
    entries.sort_by_key(|entry| match rank.get(entry) {
        Some(&i) if i < CORE_HOT_GRAPHICS => 0u8,
        Some(&i) if i < tail_start => 1,
        _ => 2,
    });
}

/// Puts the pipelines of `hot` that `bake` names at the front: draws the title makes once (`list::bake`) must not meet a pipeline that is
/// not made, whether an earlier run waited for them or not. How many there are.
pub(super) fn bakes_first(entries: &mut Vec<Entry>, hot: &str, bake: impl Fn(&str) -> bool) -> usize {
    let mut front: Vec<Entry> = parse_text(hot).into_iter().filter(|e| can_prefetch(e) && e.hashes().into_iter().any(&bake)).collect();
    let n = front.len();
    let known: FxHashSet<String> = front.iter().map(Entry::format).collect();
    entries.retain(|e| !known.contains(&e.format()));
    front.append(entries);
    *entries = front;
    n
}
