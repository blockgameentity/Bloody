//! The runtime switches that may be flipped while a run goes (`VICTORY_AB_SWITCHES`).
//!
//! A switch is here only when both of its ways leave the same state behind and it keeps nothing that the other
//! way would not keep up to date: a flip then changes the cost of the next call and nothing else. Each one's
//! owner asks [`get`] (or [`number`]) before its own variable. Everything else is refused by name ([`parse`]).
//!
//! Work that is decided on one thread and carried out on others (a submission is planned, then recorded by the
//! `vk-record` threads) takes the deciding thread's view with it: [`current`] there, [`with`] here.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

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
    StampFrameKeep,
    BindFacts,
    RoomCache,
    CoveredFast,
    SpanMemoPage,
    TaintBindShards,
    RootWordReuse,
    PreciseDeep,
    Breadcrumbs,
    TableMirror,
    IssueAhead,
    ShadowNoteQuiet,
    IndirectReadExact,
    BindOneLock,
    BarrierKeepState,
    MergeHeldBarrier,
    DepthCopyLayouts,
    SliceLines,
    GpuTimestamps,
    QueueOverlap,
    NoThp,
    LowStamp,
    StampLate,
    TexPrepLinger,
    FillAhead,
    PromoteFrontKeep,
    CritTsc,
    BindKeyCache,
    RootRangesWide,
    RecordInPlace,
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
    ("VICTORY_STAMP_FRAME_KEEP", Live::StampFrameKeep),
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
    ("VICTORY_ISSUE_AHEAD", Live::IssueAhead),
    ("VICTORY_SHADOW_NOTE_QUIET", Live::ShadowNoteQuiet),
    ("VICTORY_INDIRECT_READ_EXACT", Live::IndirectReadExact),
    ("VICTORY_BIND_ONE_LOCK", Live::BindOneLock),
    ("VICTORY_BARRIER_KEEP_STATE", Live::BarrierKeepState),
    ("VICTORY_MERGE_HELD_BARRIER", Live::MergeHeldBarrier),
    ("VICTORY_DEPTH_COPY_LAYOUTS", Live::DepthCopyLayouts),
    ("VICTORY_SLICE_LINES", Live::SliceLines),
    // Between its two ways of marking only.
    ("VICTORY_GPU_TIMESTAMPS", Live::GpuTimestamps),
    // Fewer banks of the ring that was made, never one.
    ("VICTORY_QUEUE_OVERLAP", Live::QueueOverlap),
    // Told to the kernel by [`set`] itself; nobody asks for it here.
    ("VICTORY_NO_THP", Live::NoThp),
    ("VICTORY_LOW_STAMP", Live::LowStamp),
    ("VICTORY_STAMP_LATE", Live::StampLate),
    ("VICTORY_TEX_PREP_LINGER", Live::TexPrepLinger),
    ("VICTORY_TABLE_FILL_AHEAD", Live::FillAhead),
    ("VICTORY_PROMOTE_FRONT_KEEP", Live::PromoteFrontKeep),
    ("VICTORY_CRIT_TSC", Live::CritTsc),
    ("VICTORY_BIND_KEY_CACHE", Live::BindKeyCache),
    ("VICTORY_ROOT_RANGES_WIDE", Live::RootRangesWide),
    ("VICTORY_RECORD_INPLACE", Live::RecordInPlace),
];

/// The most banks `VICTORY_QUEUE_OVERLAP` makes, and makes without the variable (`victory_gpu::overlap`).
pub const RING_DEPTH: u8 = 16;
/// [`Live::GpuTimestamps`] as a number: a mark before every pipeline bind (`1`), or two a command buffer (`submit`).
pub const MARKS_PER_BIND: u8 = 1;
pub const MARKS_PER_BUFFER: u8 = 2;

/// What `value` is for `s`; `Err` says what it takes.
fn value_of(s: Live, value: &str) -> Result<u8, &'static str> {
    let number = value.parse::<u8>().ok();
    match s {
        Live::IssueAhead => number.filter(|n| *n <= 16).ok_or("0 to 16"),
        Live::QueueOverlap => number
            .filter(|n| (2..=RING_DEPTH).contains(n))
            .ok_or("2 to 16 (0 and 1 also change when fences are told, and `auto` carries its depth from block to block)"),
        Live::GpuTimestamps => match value {
            "1" => Ok(MARKS_PER_BIND),
            "submit" => Ok(MARKS_PER_BUFFER),
            _ => Err("1 or submit (the pools are not kept up while it is off)"),
        },
        _ => match value {
            "0" | "off" => Ok(0),
            "1" | "on" => Ok(1),
            _ => Err("0 or 1"),
        },
    }
}

/// What the numbers of a run that flips `s` do not say by themselves.
pub fn note(s: Live) -> Option<&'static str> {
    match s {
        Live::IssueAhead => Some("read `ahead.used` against `ahead.marked`: with none used both arms recorded in turn"),
        Live::SliceLines => Some(
            "biased against =1: the other arm's slices are written whole once more, so =1 gains only from the second lap of the \
             65,536-slice ring in its block on. A gain is real, `not told apart` is no answer; take long blocks (60 or more)",
        ),
        Live::GpuTimestamps => Some("GPU time by pipeline covers only the blocks that marked every bind: judge the `frame` row alone"),
        Live::CritTsc => Some("it changes the cost of the measurement: the `crit` rows of the two arms do not compare, judge `frame`"),
        Live::NoThp => Some("the kernel may go on compacting for a while after a flip: take a settle of 8 or more"),
        _ => None,
    }
}

/// Named refusals with their reason (others: "not in the list").
const REFUSED: &[(&str, &str)] = &[
    ("VICTORY_CH_BOOK_FX", "the book's maps keep the hasher they were made with"),
    ("VICTORY_TABLE_SLOT_SKIP", "its digests are kept between calls and were not audited for a flip"),
    ("VICTORY_SLOT_WITNESS", "its witnesses are kept between calls and were not audited for a flip"),
    ("VICTORY_BACKING_IO", "it decides how mappings are made, not audited for a flip"),
    ("VICTORY_VRAM_SHADOW", "buffers already shadowed stay so"),
    ("VICTORY_VRAM_POOL", "placement of memory already made"),
    ("VICTORY_RING_DEPTH", "the ring is built once (VICTORY_QUEUE_OVERLAP=<n> uses fewer of its banks)"),
    ("VICTORY_SHADOW_WINDOW_HOLD", "a window displaced while it is off sends its shadow home with a ban that outlasts the block, and windows entered then are unknown to it"),
    ("VICTORY_SHADOW_EDGE_REWRITES", "a shadow demoted while it is off stays banned for 4 to 64 s, into the other arm's blocks"),
    ("VICTORY_STENCIL_LAZY", "descriptors stamped with the twin stay so, and its book of pairs must see every submission"),
    ("VICTORY_PTR_CHECK", "it changes the modules: a variant, and it is runtime-coupled"),
];

const UNSET: u8 = 0;
static OVERRIDE: [AtomicU8; SWITCHES.len()] = [const { AtomicU8::new(UNSET) }; SWITCHES.len()];
/// Set by the first [`set`]: until then [`get`] and [`latch`] cost one load.
static ARMED: AtomicBool = AtomicBool::new(false);
/// Switches that were ever [`set`], a bit each.
static TOUCHED: AtomicU64 = AtomicU64::new(0);
const _: () = assert!(SWITCHES.len() <= 64);

/// A thread's view of every switch ([`current`]).
pub type View = [u8; SWITCHES.len()];

thread_local! {
    static LATCHED: Cell<Option<View>> = const { Cell::new(None) };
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

/// This thread's view, for [`with`] on the threads that carry out what it decides.
#[inline]
pub fn current() -> Option<View> {
    ARMED.load(Relaxed).then(|| LATCHED.get().unwrap_or_else(|| std::array::from_fn(|i| OVERRIDE[i].load(Relaxed))))
}

const PACKED: usize = (SWITCHES.len() + 1).div_ceil(8);

/// A [`current`] that one thread leaves for another in shared memory (a queue's slot). A load beside a store may mix
/// two views; whoever reads must know the slot is its own.
pub struct Packed([AtomicU64; PACKED]);

impl Packed {
    #[expect(clippy::new_without_default)]
    pub const fn new() -> Packed {
        Packed([const { AtomicU64::new(0) }; PACKED])
    }

    #[inline]
    pub fn store(&self, view: Option<View>) {
        let Some(view) = view else { return self.0[0].store(0, Relaxed) };
        for (w, to) in self.0.iter().enumerate() {
            // Byte 0 says there is a view, the switches follow.
            let byte = |i: usize| if i == 0 { 1 } else { view.get(i - 1).copied().unwrap_or(0) };
            to.store(u64::from_le_bytes(std::array::from_fn(|i| byte(w * 8 + i))), Relaxed);
        }
    }

    #[inline]
    pub fn load(&self) -> Option<View> {
        if self.0[0].load(Relaxed) == 0 {
            return None;
        }
        let words: [[u8; 8]; PACKED] = std::array::from_fn(|w| self.0[w].load(Relaxed).to_le_bytes());
        Some(std::array::from_fn(|i| words.as_flattened()[i + 1]))
    }
}

/// Runs `f` under `view`, then gives this thread its own back.
#[inline]
pub fn with<R>(view: Option<View>, f: impl FnOnce() -> R) -> R {
    struct Back(Option<View>);
    impl Drop for Back {
        fn drop(&mut self) {
            LATCHED.set(self.0);
        }
    }
    let Some(view) = view else { return f() };
    let _back = Back(LATCHED.replace(Some(view)));
    f()
}

/// Whether this run may flip `s`: an arm names it (or a test has [`set`] it). For what has to be in place, or kept
/// up, whichever way the switch stands now.
pub fn named(s: Live) -> bool {
    static NAMED: OnceLock<u64> = OnceLock::new();
    let arms = *NAMED.get_or_init(|| {
        let arms = std::env::var(super::SWITCHES_ENV).ok().and_then(|v| super::parse_arms(&v).ok()).unwrap_or_default();
        let bit = |name: &str| SWITCHES.iter().position(|(n, _)| *n == name).map_or(0, |i| 1u64 << i);
        arms.iter().flatten().fold(0, |all, (name, _)| all | bit(name))
    });
    (arms | TOUCHED.load(Relaxed)) >> (s as usize) & 1 != 0
}

/// The in-run A/B's answer for `s`: `None` = the switch's own variable decides.
#[inline]
pub fn get(s: Live) -> Option<bool> {
    number(s).map(|n| n != 0)
}

/// [`get`] for a switch that takes a number.
#[inline]
pub fn number(s: Live) -> Option<u8> {
    if !ARMED.load(Relaxed) {
        return None;
    }
    match LATCHED.get().map_or_else(|| OVERRIDE[s as usize].load(Relaxed), |a| a[s as usize]) {
        UNSET => None,
        v => Some(v - 1),
    }
}

pub fn set(s: Live, value: Option<u8>) {
    TOUCHED.fetch_or(1 << s as usize, Relaxed);
    OVERRIDE[s as usize].store(value.map_or(UNSET, |n| n.saturating_add(1)), Relaxed);
    ARMED.store(true, Relaxed);
    if s == Live::NoThp {
        crate::thp::flip(value.map(|n| n != 0));
    }
}

/// `VICTORY_NAME=value` of an arm as `(switch, number)`; the refusal names what and why.
pub fn parse(name: &str, value: &str) -> Result<(Live, u8), String> {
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
    value_of(s, value.trim()).map(|n| (s, n)).map_err(|takes| format!("{name}={value}: in a run it can only be {takes}"))
}

/// Every arm checked and resolved; a switch named by no arm is left alone.
pub fn parse_all(arms: &[super::Arm]) -> Result<Vec<Vec<(Live, u8)>>, String> {
    if arms.is_empty() || arms.iter().any(Vec::is_empty) {
        return Err("every switch arm needs at least one VICTORY_NAME=value".to_owned());
    }
    arms.iter().map(|arm| arm.iter().map(|(k, v)| parse(k, v)).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_and_unknown_switches_are_refused_by_name() {
        assert_eq!(parse("VICTORY_BIND_FACTS", "0"), Ok((Live::BindFacts, 0)));
        assert_eq!(parse("VICTORY_SPAN_MEMO_PAGE", "0"), Ok((Live::SpanMemoPage, 0)));
        assert_eq!(parse("VICTORY_TAINT_BIND_SHARDS", "1"), Ok((Live::TaintBindShards, 1)));
        assert_eq!(parse("VICTORY_TABLE_MIRROR", "0"), Ok((Live::TableMirror, 0)));
        assert!(parse("VICTORY_CH_BOOK_FX", "0").unwrap_err().contains("hasher"));
        assert!(parse("VICTORY_NOPE", "0").unwrap_err().contains("VICTORY_NOPE"));
        assert!(parse("VICTORY_BIND_FACTS", "7").is_err());
        assert!(parse_all(&[vec![]]).is_err());
        for (i, (_, s)) in SWITCHES.iter().enumerate() {
            assert_eq!(*s as usize, i, "the table is in the enum's order");
        }
    }

    #[test]
    fn numbers_are_taken_where_the_switch_has_them() {
        assert_eq!(parse("VICTORY_ISSUE_AHEAD", "4"), Ok((Live::IssueAhead, 4)));
        assert_eq!(parse("VICTORY_ISSUE_AHEAD", "0"), Ok((Live::IssueAhead, 0)));
        assert_eq!(parse("VICTORY_QUEUE_OVERLAP", "8"), Ok((Live::QueueOverlap, 8)));
        assert_eq!(parse("VICTORY_GPU_TIMESTAMPS", "submit"), Ok((Live::GpuTimestamps, MARKS_PER_BUFFER)));
        for (name, value) in [
            ("VICTORY_ISSUE_AHEAD", "17"),
            ("VICTORY_QUEUE_OVERLAP", "1"),
            ("VICTORY_QUEUE_OVERLAP", "17"),
            ("VICTORY_QUEUE_OVERLAP", "auto"),
            ("VICTORY_GPU_TIMESTAMPS", "0"),
            ("VICTORY_SLICE_LINES", "2"),
        ] {
            assert!(parse(name, value).unwrap_err().contains(name), "{name}={value}");
        }
        for name in ["VICTORY_SHADOW_WINDOW_HOLD", "VICTORY_SHADOW_EDGE_REWRITES", "VICTORY_STENCIL_LAZY"] {
            assert!(!parse(name, "1").unwrap_err().contains("not a switch"), "{name} is refused with its reason");
        }
    }

    #[test]
    fn a_packed_view_comes_back_whole() {
        let packed = Packed::new();
        assert!(packed.load().is_none(), "no view was stored");
        let view: View = std::array::from_fn(|i| (i * 7 + 1) as u8);
        packed.store(Some(view));
        assert_eq!(packed.load(), Some(view));
        packed.store(Some([0; _]));
        assert_eq!(packed.load(), Some([0; _]), "a view of zeros is a view");
        packed.store(None);
        assert!(packed.load().is_none());
    }

    #[test]
    fn a_view_goes_with_the_work_and_the_thread_gets_its_own_back() {
        let s = Live::IssueAhead;
        assert_eq!(number(s), None);
        set(s, Some(4));
        assert!(named(s));
        latch();
        let view = current();
        set(s, Some(0));
        std::thread::spawn(move || {
            assert_eq!(number(s), Some(0));
            assert_eq!(with(view, || number(s)), Some(4), "as where the work was decided");
            assert_eq!(number(s), Some(0));
        })
        .join()
        .unwrap();
        set(s, None);
        latch();
        assert_eq!(number(s), None);
    }

    #[test]
    fn an_override_is_unset_until_set_and_can_be_given_back() {
        // A switch nothing else in this crate reads.
        let s = Live::CoveredFast;
        assert_eq!(get(s), None);
        set(s, Some(0));
        assert_eq!(get(s), Some(false));
        set(s, Some(1));
        assert_eq!(get(s), Some(true));
        set(s, None);
        assert_eq!(get(s), None);
    }

    #[test]
    fn a_flip_waits_for_the_threads_next_latch() {
        let s = Live::RoomCache;
        set(s, Some(0));
        latch();
        set(s, Some(1));
        assert_eq!(get(s), Some(false), "mid-list: the value the list began with");
        std::thread::spawn(move || assert_eq!(get(s), Some(true), "no list here")).join().unwrap();
        latch();
        assert_eq!(get(s), Some(true));
        set(s, None);
        latch();
    }
}
