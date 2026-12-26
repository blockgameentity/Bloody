//! The runtime switches that may be flipped while a run goes (`VICTORY_AB_SWITCHES`).
//!
//! A switch is here only when both of its ways leave the same state behind and it keeps nothing that the other
//! way would not keep up to date: a flip then changes the cost of the next call and nothing else. Each one's
//! owner asks [`get`] before its own variable. Everything else is refused by name ([`parse`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Live {
    ChSkipEmpty,
    ChExtraCountFirst,
    ChRootsPool,
    ChBookLean,
    ChParamsOnce,
    ChNoteGroup,
    ChEndMemo,
    TaintDropFast,
    StampPrefetch,
    BindFacts,
    RoomCache,
    CoveredFast,
    SpanMemoPage,
    TaintBindShards,
    RootWordReuse,
    PreciseDeep,
    Breadcrumbs,
    TableMirror,
}

/// Every flippable switch, by its variable.
pub const SWITCHES: &[(&str, Live)] = &[
    ("VICTORY_CH_SKIP_EMPTY", Live::ChSkipEmpty),
    ("VICTORY_CH_EXTRA_COUNT_FIRST", Live::ChExtraCountFirst),
    ("VICTORY_CH_ROOTS_POOL", Live::ChRootsPool),
    ("VICTORY_CH_BOOK_LEAN", Live::ChBookLean),
    ("VICTORY_CH_PARAMS_ONCE", Live::ChParamsOnce),
    ("VICTORY_CH_NOTE_GROUP", Live::ChNoteGroup),
    ("VICTORY_CH_END_MEMO", Live::ChEndMemo),
    ("VICTORY_TAINT_DROP_FAST", Live::TaintDropFast),
    ("VICTORY_STAMP_PREFETCH", Live::StampPrefetch),
    ("VICTORY_BIND_FACTS", Live::BindFacts),
    ("VICTORY_ROOM_CACHE", Live::RoomCache),
    ("VICTORY_COVERED_FAST", Live::CoveredFast),
    ("VICTORY_SPAN_MEMO_PAGE", Live::SpanMemoPage),
    ("VICTORY_TAINT_BIND_SHARDS", Live::TaintBindShards),
    ("VICTORY_ROOT_WORD_REUSE", Live::RootWordReuse),
    ("VICTORY_PRECISE_DEEP", Live::PreciseDeep),
    ("VICTORY_BREADCRUMBS", Live::Breadcrumbs),
    // Only off: over a run whose own value is `issue` or `issue-all`.
    ("VICTORY_TABLE_MIRROR", Live::TableMirror),
];

/// Named refusals with their reason (others: "not in the list").
const REFUSED: &[(&str, &str)] = &[
    ("VICTORY_CH_BOOK_FX", "the book's maps keep the hasher they were made with"),
    ("VICTORY_TABLE_SLOT_SKIP", "its digests are kept between calls and were not audited for a flip"),
    ("VICTORY_SLOT_WITNESS", "its witnesses are kept between calls and were not audited for a flip"),
    ("VICTORY_BACKING_IO", "it decides how mappings are made, not audited for a flip"),
    ("VICTORY_VRAM_SHADOW", "buffers already shadowed stay so"),
    ("VICTORY_VRAM_POOL", "placement of memory already made"),
    ("VICTORY_QUEUE_OVERLAP", "the ring is built once"),
    ("VICTORY_PTR_CHECK", "it changes the modules: a variant, and it is runtime-coupled"),
];

const UNSET: u8 = 0;
static OVERRIDE: [AtomicU8; SWITCHES.len()] = [const { AtomicU8::new(UNSET) }; SWITCHES.len()];
/// Set by the first [`set`]: until then [`get`] and [`latch`] cost one load.
static ARMED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LATCHED: Cell<Option<[u8; SWITCHES.len()]>> = const { Cell::new(None) };
}

/// Takes this thread's view of the switches. Called where a command list starts and where a submission
/// starts: from then until the next call every [`get`] of this thread answers the same, so no flip lands in
/// the middle of a list. A thread that never calls it reads the newest value.
#[inline]
pub fn latch() {
    if ARMED.load(Relaxed) {
        LATCHED.set(Some(std::array::from_fn(|i| OVERRIDE[i].load(Relaxed))));
    }
}

/// The in-run A/B's answer for `s`: `None` = the switch's own variable decides.
#[inline]
pub fn get(s: Live) -> Option<bool> {
    if !ARMED.load(Relaxed) {
        return None;
    }
    match LATCHED.get().map_or_else(|| OVERRIDE[s as usize].load(Relaxed), |a| a[s as usize]) {
        UNSET => None,
        v => Some(v == 2),
    }
}

pub fn set(s: Live, on: Option<bool>) {
    OVERRIDE[s as usize].store(on.map_or(UNSET, |b| 1 + u8::from(b)), Relaxed);
    ARMED.store(true, Relaxed);
}

/// `VICTORY_NAME=0|1` of an arm as `(switch, on)`; the refusal names what and why.
pub fn parse(name: &str, value: &str) -> Result<(Live, bool), String> {
    let Some(&(_, s)) = SWITCHES.iter().find(|(n, _)| *n == name) else {
        let why = REFUSED.iter().find(|(n, _)| *n == name).map_or_else(
            || {
                let list = SWITCHES.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(" ");
                format!("not a switch that may be flipped in a run (those are: {list})")
            },
            |(_, why)| (*why).to_owned(),
        );
        return Err(format!("{name}: {why}"));
    };
    match value {
        "0" | "off" => Ok((s, false)),
        "1" | "on" => Ok((s, true)),
        _ => Err(format!("{name}={value}: only 0 or 1 can be flipped in a run")),
    }
}

/// Every arm checked and resolved; a switch named by no arm is left alone.
pub fn parse_all(arms: &[super::Arm]) -> Result<Vec<Vec<(Live, bool)>>, String> {
    if arms.is_empty() || arms.iter().any(Vec::is_empty) {
        return Err("every switch arm needs at least one VICTORY_NAME=0|1".to_owned());
    }
    arms.iter().map(|arm| arm.iter().map(|(k, v)| parse(k, v)).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_and_unknown_switches_are_refused_by_name() {
        assert_eq!(parse("VICTORY_BIND_FACTS", "0"), Ok((Live::BindFacts, false)));
        assert_eq!(parse("VICTORY_SPAN_MEMO_PAGE", "0"), Ok((Live::SpanMemoPage, false)));
        assert_eq!(parse("VICTORY_TAINT_BIND_SHARDS", "1"), Ok((Live::TaintBindShards, true)));
        assert_eq!(parse("VICTORY_TABLE_MIRROR", "0"), Ok((Live::TableMirror, false)));
        assert!(parse("VICTORY_CH_BOOK_FX", "0").unwrap_err().contains("hasher"));
        assert!(parse("VICTORY_NOPE", "0").unwrap_err().contains("VICTORY_NOPE"));
        assert!(parse("VICTORY_BIND_FACTS", "7").is_err());
        assert!(parse_all(&[vec![]]).is_err());
        for (i, (_, s)) in SWITCHES.iter().enumerate() {
            assert_eq!(*s as usize, i, "the table is in the enum's order");
        }
    }

    #[test]
    fn an_override_is_unset_until_set_and_can_be_given_back() {
        // A switch nothing else in this crate reads.
        let s = Live::CoveredFast;
        assert_eq!(get(s), None);
        set(s, Some(false));
        assert_eq!(get(s), Some(false));
        set(s, Some(true));
        assert_eq!(get(s), Some(true));
        set(s, None);
        assert_eq!(get(s), None);
    }

    #[test]
    fn a_flip_waits_for_the_threads_next_latch() {
        let s = Live::RoomCache;
        set(s, Some(false));
        latch();
        set(s, Some(true));
        assert_eq!(get(s), Some(false), "mid-list: the value the list began with");
        std::thread::spawn(move || assert_eq!(get(s), Some(true), "no list here")).join().unwrap();
        latch();
        assert_eq!(get(s), Some(true));
        set(s, None);
        latch();
    }
}
