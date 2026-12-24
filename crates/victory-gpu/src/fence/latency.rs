//! What the title sees of a fence, and when: the polls (`GetCompletedValue`) by title call site, and
//! how long after a fence was told the title first looked again.
//!
//! The title's `GetCompletedValue` is the one way it reads GPU progress without a callback
//! (`fence.event_*` stay 0 on a world run). A poll that finds the fence behind its highest queue
//! `Signal` starts a clock ([`polled`]); the first later poll that finds it caught up stops it:
//! `poll_seen_us` is told-to-seen, which is the title's own polling cadence when our publication is
//! prompt and ours when it is late. `fence_async.*` (publication) and `xqueue.*` (hold release)
//! counters give the other half.
//!
//! Counters: `fence.poll_seen_n|us|max_us`, and per title call site (an offset into its image, from
//! the runtime's stack probe) `fence.site.<hex>.polls|behind|seen_n|seen_us`.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

static SITE_PROBE: OnceLock<fn(usize) -> u64> = OnceLock::new();
static SEEN_N: AtomicU64 = AtomicU64::new(0);
static SEEN_US: AtomicU64 = AtomicU64::new(0);
static SEEN_MAX_US: AtomicU64 = AtomicU64::new(0);
static SITES: Mutex<Option<HashMap<u64, [u64; 4]>>> = Mutex::new(None);
const MAX_SITES: usize = 256;

/// Names the function that finds the title's call site of the hook running now (0 = unknown; the
/// argument is the address of a local of the hook's own frame, where the scan starts; the answer packs
/// two return addresses as `outer << 32 | inner`): the runtime's own stack probe. Called once, before
/// any fence exists.
pub fn use_site_probe(probe: fn(usize) -> u64) {
    let _ = SITE_PROBE.set(probe);
}

/// The title call site of the hook running now (0 = unknown), for the critical-path trace.
pub(super) fn site_of(marker: usize) -> u64 {
    SITE_PROBE.get().map_or(0, |probe| probe(marker))
}

/// One `GetCompletedValue` of the title: `behind` = it answered below the highest signalled value.
pub(super) fn polled(told_ns: &AtomicU64, behind_ns: &AtomicU64, behind: bool, marker: usize) {
    let mut seen_us = None;
    if behind {
        if behind_ns.load(Ordering::Relaxed) == 0 {
            let now = crate::mono::ns();
            let _ = behind_ns.compare_exchange(0, now, Ordering::AcqRel, Ordering::Relaxed);
        }
    } else if behind_ns.load(Ordering::Relaxed) != 0 {
        let began = behind_ns.swap(0, Ordering::AcqRel);
        if began != 0 {
            let told = told_ns.load(Ordering::Acquire);
            // Behind, then told, then seen: the title's look came after the publication.
            if told >= began {
                let now = crate::mono::ns();
                let us = now.saturating_sub(told) / 1000;
                SEEN_N.fetch_add(1, Ordering::Relaxed);
                SEEN_US.fetch_add(us, Ordering::Relaxed);
                SEEN_MAX_US.fetch_max(us, Ordering::Relaxed);
                seen_us = Some(us);
            }
        }
    }
    let site = SITE_PROBE.get().map_or(0, |probe| probe(marker));
    let mut guard = SITES.lock();
    let map = guard.get_or_insert_with(HashMap::new);
    if map.len() >= MAX_SITES && !map.contains_key(&site) {
        return;
    }
    let row = map.entry(site).or_default();
    row[0] += 1;
    row[1] += u64::from(behind);
    if let Some(us) = seen_us {
        row[2] += 1;
        row[3] += us;
    }
}

/// `<inner>` or `<inner>_<outer>` in hex (the two title return addresses of a probe), `0` = unknown.
fn site_name(site: u64) -> String {
    match (site as u32, (site >> 32) as u32) {
        (0, _) => "0".to_owned(),
        (inner, 0) => format!("{inner:x}"),
        (inner, outer) => format!("{inner:x}_{outer:x}"),
    }
}

/// `(name, value)` of the latency counters (`fence.*`).
pub(crate) fn counts() -> Vec<(String, u64)> {
    let mut out = vec![
        ("poll_seen_n".to_owned(), SEEN_N.load(Ordering::Relaxed)),
        ("poll_seen_us".to_owned(), SEEN_US.load(Ordering::Relaxed)),
        ("poll_seen_max_us".to_owned(), SEEN_MAX_US.load(Ordering::Relaxed)),
    ];
    let guard = SITES.lock();
    let mut rows: Vec<(u64, [u64; 4])> = guard.iter().flat_map(|m| m.iter().map(|(k, v)| (*k, *v))).collect();
    drop(guard);
    rows.sort_by_key(|(site, row)| (std::cmp::Reverse(row[0]), *site));
    for (site, row) in rows.into_iter().take(24) {
        for (field, v) in ["polls", "behind", "seen_n", "seen_us"].into_iter().zip(row) {
            out.push((format!("site.{}.{field}", site_name(site)), v));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_look_after_the_fence_was_told_is_measured_from_the_telling() {
        let (told, behind) = (AtomicU64::new(0), AtomicU64::new(0));
        let before = SEEN_N.load(Ordering::Relaxed);
        polled(&told, &behind, true, 0); // the title looks: behind
        assert_ne!(behind.load(Ordering::Relaxed), 0);
        std::thread::sleep(std::time::Duration::from_millis(3));
        told.store(crate::mono::ns(), Ordering::Release); // told
        std::thread::sleep(std::time::Duration::from_millis(3));
        polled(&told, &behind, false, 0); // the title sees it
        assert_eq!(behind.load(Ordering::Relaxed), 0);
        assert_eq!(SEEN_N.load(Ordering::Relaxed), before + 1);
        assert!(SEEN_MAX_US.load(Ordering::Relaxed) >= 2500);
    }

    #[test]
    fn a_fence_told_before_the_title_ever_looked_behind_is_not_a_sample() {
        let (told, behind) = (AtomicU64::new(crate::mono::ns()), AtomicU64::new(0));
        let before = SEEN_N.load(Ordering::Relaxed);
        polled(&told, &behind, false, 0);
        assert_eq!(SEEN_N.load(Ordering::Relaxed), before);
    }

    #[test]
    fn the_site_rows_name_the_title_call_in_hex() {
        let (told, behind) = (AtomicU64::new(0), AtomicU64::new(0));
        polled(&told, &behind, true, 0);
        assert!(counts().iter().any(|(n, _)| n == "site.0.polls"), "{:?}", counts());
    }

    #[test]
    fn repeated_behind_polls_keep_the_first_timestamp_and_caught_up_polls_skip_sampling() {
        let (told, behind) = (AtomicU64::new(0), AtomicU64::new(0));
        let before = SEEN_N.load(Ordering::Relaxed);
        polled(&told, &behind, false, 0);
        assert_eq!(behind.load(Ordering::Relaxed), 0);
        assert_eq!(SEEN_N.load(Ordering::Relaxed), before);
        polled(&told, &behind, true, 0);
        let first = behind.load(Ordering::Relaxed);
        assert_ne!(first, 0);
        std::thread::sleep(std::time::Duration::from_millis(2));
        polled(&told, &behind, true, 0);
        assert_eq!(behind.load(Ordering::Relaxed), first, "repeated behind polls must keep first timestamp");
        told.store(crate::mono::ns(), Ordering::Release);
        polled(&told, &behind, false, 0);
        assert_eq!(behind.load(Ordering::Relaxed), 0);
        assert_eq!(SEEN_N.load(Ordering::Relaxed), before + 1);
        polled(&told, &behind, false, 0);
        assert_eq!(SEEN_N.load(Ordering::Relaxed), before + 1);
    }
}
