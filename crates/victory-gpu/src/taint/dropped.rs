//! What the dispatch hook notes for a dropped compute dispatch (pending compile or skipped by policy): the drop is counted, what it
//! would have written is tainted (a pending compile) or only noted (a policy skip under the default rules). See [`super::drop_fast`]
//! for the cheaper form of the common case, a policy skip that repeats.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::book::{DropFacts, Dropped, Extra};
use super::drop_fast::{self, Tally};
use super::{book_lock, hex, policy_free, resolve, say, walk};

/// What the book said of a dropped dispatch: its facts, and (the old lookup) the label `Arc`s, with the drop not yet counted.
pub(super) struct Found {
    facts: DropFacts,
    full: Option<Dropped>,
}

impl Found {
    /// Looked up and counted in one pass (`Book::drop_facts`).
    pub(super) fn lean(facts: DropFacts) -> Self {
        Self { facts, full: None }
    }

    /// `Book::dropped_info`: the drop is counted by [`note`].
    pub(super) fn full(d: Dropped) -> Self {
        Self { facts: DropFacts { args_producer: d.args_producer, policy: d.policy }, full: Some(d) }
    }
}

/// First non-policy dispatch drops logged unconditionally (never masked by policy-drop volume).
const NON_POLICY_LOG_LIMIT: u64 = 32;

/// A dropped dispatch of `list` in `frame`.
pub(super) fn note(list: usize, tables: &mut walk::Cache, found: Found, frame: u64) {
    let r = tables.roots();
    let DropFacts { args_producer, policy } = found.facts;
    // Policy before Dropped: `bump(Tally::Dropped, 1)` flushes the whole thread batch at FLUSH_EVERY,
    // so bumping Dropped first permanently left DROPPED - POLICY_DROPPED == +1 per active thread.
    let non_policy = if policy.is_some() {
        drop_fast::bump(Tally::Policy, 1);
        None
    } else {
        Some(super::NON_POLICY_DROPPED.fetch_add(1, Relaxed) + 1)
    };
    let n = drop_fast::bump(Tally::Dropped, 1);
    let free = policy.is_some() && policy_free();
    let (how, ranges) = resolve(&r, || args_producer);
    // A free policy skip adds notes only (the old rules' counts): when the frame's `extra` list is already full,
    // both range lists are empty, or the same ranges were already noted in this epoch, `add_extra` is a no-op.
    let q = super::quick::enabled().then(super::quick_summary);
    let full = free && q.is_some_and(|q| q.extra_full(frame));
    let empty = free && ranges.is_empty() && r.raw_inputs.is_empty() && q.is_some_and(|q| q.frame() == frame);
    let use_memo = free && !full && !empty && drop_fast::on(drop_fast::MEMO) && q.is_some();
    let repeat = full
        || empty
        || (use_memo && {
            let q = q.expect("checked");
            q.frame() == frame && drop_fast::seen(frame, q.epoch(), ranges, &r.raw_inputs)
        });
    if !repeat || found.full.is_some() {
        let mut b = book_lock();
        if let Some(d) = &found.full {
            b.count_dropped(d);
        }
        if !repeat {
            let label: Arc<str> = match &found.full {
                Some(d) => d.label.clone(),
                None => b.label_of(list).unwrap_or_else(|| "?".into()),
            };
            // What the old rules took on top: root inputs, and (when free) all of it.
            b.add_extra(frame, &label, Extra::RootInputs, &r.raw_inputs);
            if free {
                b.add_extra(frame, &label, Extra::Policy, ranges);
                if use_memo {
                    drop_fast::remember(frame, super::quick_summary().epoch(), ranges, &r.raw_inputs);
                }
            } else if how == "frame-wide" {
                b.add_wild(frame, &label);
            } else {
                b.add(frame, &label, ranges);
            }
        }
    }
    drop_fast::bump(Tally::Ranges, ranges.len() as u64);
    if let Some(np) = non_policy {
        if np <= NON_POLICY_LOG_LIMIT || say(np) {
            let (hash, label) = {
                let b = book_lock();
                let found_pair = b.hash_and_label_of(list);
                match (found_pair, &found.full) {
                    (Some((h, l)), Some(d)) => (h, d.label.clone()),
                    (Some(pair), None) => pair,
                    (None, Some(d)) => ("?".into(), d.label.clone()),
                    (None, None) => ("?".into(), "?".into()),
                }
            };
            let pipeline_state = crate::pipeline::compute::slot_state(&hash);
            tracing::warn!(
                hash = &*hash,
                name = &*label,
                list = format_args!("{list:#x}"),
                frame,
                pipeline_state,
                how,
                ranges = ?hex(ranges),
                inputs_not_tainted = ?hex(&r.raw_inputs),
                non_policy_dropped = np,
                dropped = n,
                "taint: a compute dispatch was dropped (no policy), its writes are tainted for the frame"
            );
        }
    } else if let Some(why) = policy
        && say(n)
    {
        let label: Arc<str> = match &found.full {
            Some(d) => d.label.clone(),
            None => book_lock().label_of(list).unwrap_or_else(|| "?".into()),
        };
        tracing::warn!(
            producer = &*label,
            why,
            how,
            tainted = !free,
            ranges = ?hex(ranges),
            inputs_not_tainted = ?hex(&r.raw_inputs),
            dropped = n,
            "taint: a compute dispatch was skipped by policy, not a pending compile"
        );
    }
    if top_drops_due() {
        top_drops(&book_lock());
    }
}

/// Whether the 30 s top-drops line is due (the clock is read once per 64 drops, `VICTORY_TAINT_FAST`).
fn top_drops_due() -> bool {
    use std::sync::atomic::AtomicU64;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    thread_local!(static TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    if super::index::enabled() && TICK.with(|t| { t.set(t.get().wrapping_add(1)); t.get() % 64 != 0 }) {
        return false;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let due = NEXT.load(Relaxed);
    !(now < due || NEXT.compare_exchange(due, now + 30, Relaxed, Relaxed).is_err())
}

/// Logs the most dropped producers: what to compile first.
fn top_drops(b: &super::Book) {
    let lines: Vec<String> = b.top_drops(20).iter().map(|(k, v)| format!("{v} {k}")).collect();
    tracing::warn!(top = ?lines, "taint: the 20 most dropped compute pipelines (pending compile, or skipped by policy as marked)");
}
