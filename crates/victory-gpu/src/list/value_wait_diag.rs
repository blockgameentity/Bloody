//! Diagnostics for in-list `WaitOnValue` records that are not met when their submission is
//! issued (`list::take_value_waits_any`).
//!
//! On the single graphics lane these waits order nothing: a submission is issued as the title
//! calls `ExecuteCommandLists`. Under `VICTORY_FENCE_SERIALIZE=1` every earlier submission's
//! label writes are done before the next one is issued, so an unmet wait there means the label
//! comes from a list not submitted yet (the console GPU would stall the waiting list behind it).
//! Each unmet wait is classified by who holds a write that would meet it:
//! - `same`: a list of the same submission (an earlier list meets it in order: harmless);
//! - `other`: a recorded list not submitted yet (a reorder we do not do);
//! - `none`: nothing recorded yet (a later recording, or a CPU write).
//!
//! Counters `value_wait.{unmet,same,other,none,later_met,later_met_us_max}`; log lines
//! `value wait unmet at submit` (first 40, then every 256th) and `value wait met later`.

use std::collections::HashMap;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use parking_lot::Mutex;

use super::ValueWait;
use crate::object::This;

static UNMET: AtomicU64 = AtomicU64::new(0);
static SAME: AtomicU64 = AtomicU64::new(0);
static OTHER: AtomicU64 = AtomicU64::new(0);
static NONE: AtomicU64 = AtomicU64::new(0);
static LATER_MET: AtomicU64 = AtomicU64::new(0);
static LATER_MET_US_MAX: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static CUT_SUBMITS: AtomicU64 = AtomicU64::new(0);
static CUTS: AtomicU64 = AtomicU64::new(0);

/// A submission was issued in `cuts + 1` segments (`crate::value_hold`).
pub(crate) fn cut(cuts: usize) {
    CUT_SUBMITS.fetch_add(1, Relaxed);
    CUTS.fetch_add(cuts as u64, Relaxed);
}

/// Unmet waits of class `other`/`none` by address: (queue, submission number, when, wait).
static WATCH: Mutex<Option<HashMap<u64, (usize, u64, Instant, ValueWait)>>> = Mutex::new(None);
static WATCHING: AtomicBool = AtomicBool::new(false);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in [
        ("unmet", &UNMET),
        ("same", &SAME),
        ("other", &OTHER),
        ("none", &NONE),
        ("later_met", &LATER_MET),
        ("later_met_us_max", &LATER_MET_US_MAX),
        ("cut_submissions", &CUT_SUBMITS),
        ("cuts", &CUTS),
    ] {
        out.push((format!("value_wait.{name}"), n.load(Relaxed)));
    }
}

/// A submission was issued: its number (for the log lines).
pub(crate) fn submission() -> u64 {
    SUBMITS.fetch_add(1, Relaxed) + 1
}

/// `unmet` waits of a submission of `lists` on `queue`, at its issue. Answers those a hold needs:
/// `>=` waits of class `other` or `none`.
pub(crate) fn unmet_at_submit(queue: usize, lists: &[This], unmet: &[ValueWait]) -> Vec<ValueWait> {
    unmet_at_submit_with_values(queue, lists, unmet, None)
}

/// As [`unmet_at_submit`], reusing already-read `observed` values when provided
/// (`VICTORY_FENCE_WAKE_V2=1`) so we do not re-lock `IN_FLIGHT` or re-read memory per unmet wait.
pub(crate) fn unmet_at_submit_with_values(
    queue: usize,
    lists: &[This],
    unmet: &[ValueWait],
    observed: Option<&[Option<u64>]>,
) -> Vec<ValueWait> {
    let mut holds = Vec::new();
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    let seq = SUBMITS.load(Relaxed);
    for (idx, wait) in unmet.iter().enumerate() {
        let n = UNMET.fetch_add(1, Relaxed) + 1;
        let held = crate::fence_serial::held_values_at(wait.address);
        let meets = |&(_, v): &(usize, u64)| wait.holds_for(v);
        let class = if held.iter().filter(|h| meets(h)).any(|&(l, _)| lists.iter().any(|&m| m as usize == l)) {
            SAME.fetch_add(1, Relaxed);
            "same"
        } else if held.iter().any(meets) {
            OTHER.fetch_add(1, Relaxed);
            "other"
        } else {
            NONE.fetch_add(1, Relaxed);
            "none"
        };
        if class != "same" && wait.comparison == 7 {
            holds.push(*wait);
        }
        if class != "same" {
            WATCH.lock().get_or_insert_with(HashMap::new).insert(wait.address, (queue, seq, Instant::now(), *wait));
            WATCHING.store(true, Relaxed);
        }
        if class == "none" {
            dump_events(queue, seq, lists);
        }
        if n <= 40 || n % 256 == 0 {
            let now = observed
                .and_then(|o| o.get(idx).copied())
                .unwrap_or_else(|| wait.current());
            tracing::info!(
                n,
                class,
                queue = format_args!("{queue:#x}"),
                submission = seq,
                lists = lists.len(),
                address = format_args!("{:#x}", wait.address),
                comparison = wait.comparison,
                reference = wait.reference,
                wide = wait.wide,
                now = format_args!("{now:?}"),
                held = held.len(),
                "value wait unmet at submit"
            );
        }
    }
    holds
}

/// A label write of `value` landed at `address` (held or immediate).
pub(crate) fn wrote(address: u64, value: u64) {
    if crate::fence_async::wake_v2_on() {
        crate::fence_async::wake_v2::hub().notify_addr(address);
    }
    if !WATCHING.load(Relaxed) {
        return;
    }
    let mut watch = WATCH.lock();
    let Some(map) = watch.as_mut() else { return };
    let Some(&(queue, seq, when, wait)) = map.get(&address) else { return };
    if !wait.holds_for(value) {
        return;
    }
    map.remove(&address);
    if map.is_empty() {
        WATCHING.store(false, Relaxed);
    }
    drop(watch);
    let us = when.elapsed().as_micros() as u64;
    let n = LATER_MET.fetch_add(1, Relaxed) + 1;
    LATER_MET_US_MAX.fetch_max(us, Relaxed);
    if n <= 40 || n % 256 == 0 {
        tracing::info!(
            n,
            queue = format_args!("{queue:#x}"),
            waited_submission = seq,
            submissions_since = SUBMITS.load(Relaxed).saturating_sub(seq),
            address = format_args!("{address:#x}"),
            value,
            us,
            "value wait met later"
        );
    }
}

/// Waits and label writes of each list in recording order: `(position in the list's stream,
/// 'W' wait / 'S' write, address, value or reference)`. Kept while anything is unmet-logged.
static EVENTS: Mutex<Option<HashMap<usize, Vec<(usize, char, u64, u64)>>>> = Mutex::new(None);
static EVENTS_NONEMPTY: AtomicBool = AtomicBool::new(false);

/// Whether `event` still records wait/write positions (stops after the first 8 logged submits).
#[inline]
pub(crate) fn logging_events() -> bool {
    LOGGED_SUBMITS.load(Relaxed) < 8
}

/// A wait (`'W'`) or a label write (`'S'`) was recorded on `list` at stream position `at`.
pub(crate) fn event(list: This, at: usize, kind: char, address: u64, value: u64) {
    if !logging_events() {
        return;
    }
    EVENTS.lock().get_or_insert_with(HashMap::new).entry(list as usize).or_default().push((at, kind, address, value));
    EVENTS_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

/// `list` was reset or submitted: its events go.
pub(crate) fn forget(list: This) {
    if !EVENTS_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if let Some(m) = EVENTS.lock().as_mut() {
        m.remove(&(list as usize));
        if m.is_empty() {
            EVENTS_NONEMPTY.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

static LOGGED_SUBMITS: AtomicU64 = AtomicU64::new(0);

/// The events of every list of a submission that waits for a value nothing recorded yet (first 8).
fn dump_events(queue: usize, seq: u64, lists: &[This]) {
    if LOGGED_SUBMITS.fetch_add(1, Relaxed) >= 8 {
        return;
    }
    let events = EVENTS.lock();
    for (i, &l) in lists.iter().enumerate() {
        let len = super::vulkan(l).map_or(0, |v| v.stream().len());
        let ev = events.as_ref().and_then(|m| m.get(&(l as usize))).cloned().unwrap_or_default();
        if ev.is_empty() {
            continue;
        }
        let text: Vec<String> = ev.iter().map(|(at, k, a, v)| format!("{k}@{at}:{a:#x}={v}")).collect();
        tracing::info!(queue = format_args!("{queue:#x}"), submission = seq, list = i, len, events = %text.join(" "), "value wait events of a list");
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ValueWait, label_fence, label_value};

    /// A wait reads the label for real (the Linux `host::read_into` is a stub that said "not
    /// readable", which counted every wait as met), and a label fence reads the same word.
    #[test]
    fn a_wait_reads_its_label_and_a_label_fence_reads_the_same_value() {
        let label: Box<u64> = Box::new(0x1_0000_0005);
        let address = &*label as *const u64 as u64;
        let wait = |reference, wide| ValueWait { seq: 0, address, comparison: 7, reference, wide };
        assert!(wait(0x1_0000_0005, true).met());
        assert!(!wait(0x1_0000_0006, true).met());
        // A 32-bit wait compares the low half only.
        assert!(wait(5, false).met());
        assert!(!wait(6, false).met());
        assert_eq!(wait(9, true).current(), Some(0x1_0000_0005));
        assert_eq!(label_value(label_fence(address, true)), Some(0x1_0000_0005));
        assert_eq!(label_value(label_fence(address, false)), Some(5));
        assert_eq!(label_value(0x1234), None, "an ordinary fence is no label");
        assert_eq!(wait(1, true).hold().0, label_fence(address, true));
    }
}
