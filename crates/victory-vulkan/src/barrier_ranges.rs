//! `VICTORY_BARRIER_RANGES`: leave out a title memory barrier between dispatches whose resolved
//! buffer ranges cannot conflict (off by default; `=census` counts without leaving any out).
//!
//! The title's UAV barriers, `sync`s and resource barriers are all recorded as one generic
//! `Barrier::Memory` (`victory-gpu/src/list.rs::record_memory_barrier`): every earlier write is
//! made visible to every later access. D3D12 says that without a UAV barrier back-to-back
//! dispatches may overlap, and the title only puts one where the second dispatch depends on the
//! first, but it does so per *pass of work*, not per buffer. The recorder (victory-gpu,
//! `dispatch_access.rs`) knows each dispatch's buffer ranges, so here a barrier is dropped when no
//! pair `(x before it, y after it)` can be a hazard.
//!
//! # The rule
//!
//! Between two kept generic barriers lies a *window* of items: a dispatch with an [`Access`]
//! (everything it reads and writes, complete), or an *opaque* item (a dispatch without one, a draw,
//! a copy, a pass edge, a non-generic barrier, anything else that is not pure state). A generic
//! barrier `p` with the items `before` (since the last kept barrier, which orders everything older)
//! and `seg` (up to the next barrier command) is dropped when
//!
//! * `seg` is not empty and neither side holds an opaque item, and
//! * no range `seg` reads overlaps one `before` writes (RAW), none it writes overlaps one `before`
//!   reads (WAR) or writes (WAW). UAV ranges count as writes, which conflict with everything.
//!
//! Dropping `p` makes the window one: `before` grows by `seg`, so the next barrier is judged against
//! everything since the last kept one (a chain of pairwise-disjoint dispatches cannot hide a hazard
//! between the first and the third). The stream starts with an opaque item (earlier submissions
//! may still run), so its first barrier stays, and the last generic barrier always stays (later
//! submissions were ordered against the work before it). Only generic `Barrier::Memory` commands
//! are judged; scoped, enhanced and image barriers are never dropped and count as opaque items.
//!
//! # What is assumed
//!
//! That the ranges are complete: that a dispatch touches buffer memory only through the root
//! signature's descriptor tables (the first 16 views of each), root descriptors and the indirect
//! record. Programs that index the resource heap, tables past 16 views, a texture UAV or a root
//! address the recorder cannot place carry no [`Access`] at all. Ranges are title (host)
//! addresses of whole buffers (an import's room for a root address): two virtual addresses of the
//! same pages are not seen as one (`xmem` aliases), the same limit the clamp's `precise` mode has.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::command::Barrier;
use crate::indirect_clamp::precise::{Range, overlap};
use crate::stream::Command;

pub mod disjoint;
pub mod enhanced;

pub use disjoint::{enabled as disjoint_elide_enabled, v2_enabled as disjoint_v2_enabled, v3_enabled as disjoint_v3_enabled};
pub use enhanced::enabled as enhanced_ranges_enabled;

/// What `VICTORY_BARRIER_RANGES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Nothing recorded, nothing judged (the default).
    Off,
    /// The plan is made and counted (`barrier_ranges_*` in the stats file); every barrier is recorded.
    Census,
    /// The plan's barriers are left out.
    On,
}

/// [`Mode`] of one `VICTORY_BARRIER_RANGES` value (`None` = unset).
pub fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1" | "on") => Mode::On,
        Some("census") => Mode::Census,
        _ => Mode::Off,
    }
}

/// The mode of this process (explicit `VICTORY_BARRIER_RANGES` value).
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_BARRIER_RANGES").ok().as_deref()))
}

/// Active mode including `VICTORY_BARRIER_TIGHT_V2=1` (explicit
/// `VICTORY_BARRIER_RANGES=0|off|census` still wins).
#[inline]
pub fn active_mode() -> Mode {
    let explicit = mode();
    if explicit != Mode::Off {
        return explicit;
    }
    if crate::command::barrier_tight_v2::enabled()
        && !std::env::var("VICTORY_BARRIER_RANGES")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    {
        Mode::On
    } else {
        Mode::Off
    }
}

/// Everything one dispatch reads and writes, as sorted disjoint byte ranges of title memory.
/// UAVs are in `writes` only (a write conflicts with any access, so they need no read entry);
/// an indirect dispatch's argument record is in `reads`.
/// When `reads_unknown` is true, the dispatch may read any byte (e.g. a bindless read-only
/// compute shader with no UAVs); `writes` remains exact.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub reads: std::sync::Arc<[Range]>,
    pub writes: std::sync::Arc<[Range]>,
    pub reads_unknown: bool,
}

impl Access {
    /// An access from unsorted ranges (empty ones dropped, overlapping ones merged).
    pub fn new(reads: Vec<Range>, writes: Vec<Range>) -> Access {
        Access { reads: normalize(reads).into(), writes: normalize(writes).into(), reads_unknown: false }
    }

    /// An access that may read unknown addresses (e.g. bindless SRVs) with exact `writes`.
    pub fn new_with_unknown_reads(reads: Vec<Range>, writes: Vec<Range>, reads_unknown: bool) -> Access {
        let reads = if reads_unknown { Vec::new() } else { normalize(reads) };
        Access { reads: reads.into(), writes: normalize(writes).into(), reads_unknown }
    }

    /// A provably read-only dispatch whose read addresses are unknown (conflicts with any write,
    /// never conflicts with another read-only dispatch).
    pub fn read_only_all() -> Access {
        Access {
            reads: std::sync::Arc::from([]),
            writes: std::sync::Arc::from([]),
            reads_unknown: true,
        }
    }

    /// Whether this dispatch writes no memory.
    #[inline]
    pub fn is_read_only(&self) -> bool {
        self.writes.is_empty()
    }
}

/// Sorted, disjoint, non-touching ranges covering the same bytes as `v`.
pub fn normalize(mut v: Vec<Range>) -> Vec<Range> {
    v.retain(|r| r.1 != 0);
    v.sort_unstable();
    let mut out: Vec<Range> = Vec::with_capacity(v.len());
    for (s, l) in v {
        let e = s.saturating_add(l);
        match out.last_mut() {
            Some(last) if s <= last.0.saturating_add(last.1) => {
                let end = e.max(last.0.saturating_add(last.1));
                last.1 = end - last.0;
            }
            _ => out.push((s, e - s)),
        }
    }
    out
}

/// Most disjoint intervals one side of a window keeps before it stands for all memory.
const MAX_INTERVALS: usize = 256;

/// A set of byte ranges, kept as sorted disjoint intervals; past [`MAX_INTERVALS`] it covers everything.
#[derive(Clone, Debug, Default)]
struct Set {
    v: Vec<Range>,
    full: bool,
}

impl Set {
    fn is_empty(&self) -> bool {
        !self.full && self.v.is_empty()
    }

    fn add(&mut self, (start, len): Range) {
        if len == 0 || self.full {
            return;
        }
        let end = start.saturating_add(len);
        // The first interval that ends at or after `start`.
        let i = self.v.partition_point(|r| r.0.saturating_add(r.1) < start);
        let (mut s, mut e) = (start, end);
        let mut j = i;
        while j < self.v.len() && self.v[j].0 <= e {
            s = s.min(self.v[j].0);
            e = e.max(self.v[j].0.saturating_add(self.v[j].1));
            j += 1;
        }
        self.v.splice(i..j, [(s, e - s)]);
        if self.v.len() > MAX_INTERVALS {
            self.v.clear();
            self.full = true;
        }
    }

    fn merge(&mut self, other: &Set) {
        if other.full { self.v.clear(); self.full = true; return; }
        if self.full || other.v.is_empty() { return; }
        if let (Some(&(ls, ll)), Some(&(os, _))) = (self.v.last(), other.v.first())
            && ls.saturating_add(ll) < os && self.v.len() + other.v.len() <= MAX_INTERVALS
        { self.v.extend_from_slice(&other.v); return; }
        if self.v.len() + other.v.len() >= 4 && victory_blood::barrier_fast_v3::enabled() {
            let mut out = [(0u64, 0u64); MAX_INTERVALS];
            match victory_blood::barrier_v2::ranges_merge_aos(&self.v, &other.v, &mut out) {
                Some(n) => { self.v.clear(); self.v.extend_from_slice(&out[..n]); }
                None => { self.v.clear(); self.full = true; }
            }
            return;
        }
        if let Some(ok) = crate::command::record_fast_blood::ranges_merge_into(&mut self.v, &other.v, MAX_INTERVALS) {
            if !ok { self.full = true; }
            return;
        }
        other.v.iter().for_each(|&r| self.add(r));
    }

    fn intersects(&self, other: &Set) -> bool {
        if self.is_empty() || other.is_empty() { return false; }
        if self.full || other.full { return true; }
        if self.v.len() + other.v.len() >= 6 && victory_blood::barrier_fast_v3::enabled() {
            return victory_blood::barrier_fast_v3::ranges_intersect_aos(&self.v, &other.v);
        }
        if let Some(hit) = crate::command::record_fast_blood::ranges_intersect(&self.v, &other.v) { return hit; }
        let (mut i, mut j) = (0, 0);
        while i < self.v.len() && j < other.v.len() {
            if overlap(self.v[i], other.v[j]) { return true; }
            if self.v[i].0.saturating_add(self.v[i].1) <= other.v[j].0.saturating_add(other.v[j].1) { i += 1; } else { j += 1; }
        }
        false
    }
}

/// An item the planner cannot judge by ranges: a dispatch with no [`Access`].
const OPAQUE_DISPATCH: u8 = 1;
/// An item the planner cannot judge by ranges: a draw, copy, pass edge, scoped barrier ...
const OPAQUE_OTHER: u8 = 2;

/// What the items of one stretch of the stream do to memory.
#[derive(Clone, Debug, Default)]
struct Summary {
    items: usize,
    /// `OPAQUE_*` bits.
    opaque: u8,
    reads: Set,
    writes: Set,
}

impl Summary {
    /// Work the stream cannot see: submissions before it may still be running.
    fn initial() -> Summary {
        Summary { items: 1, opaque: OPAQUE_OTHER, ..Summary::default() }
    }

    fn add_access(&mut self, a: &Access) {
        self.items += 1;
        if a.reads_unknown {
            self.reads.v.clear();
            self.reads.full = true;
        } else {
            a.reads.iter().for_each(|&r| self.reads.add(r));
        }
        a.writes.iter().for_each(|&r| self.writes.add(r));
    }

    fn add_opaque(&mut self, bit: u8) {
        self.items += 1;
        self.opaque |= bit;
    }

    fn merge(&mut self, other: &Summary) {
        self.items += other.items;
        self.opaque |= other.opaque;
        self.reads.merge(&other.reads);
        self.writes.merge(&other.writes);
    }
}

/// What a judged barrier was decided as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing ran since the last kept barrier: it orders nothing new.
    DropNothingBefore,
    /// No hazard across it.
    DropDisjoint,
    /// Nothing runs after it before the next barrier (or the stream ends).
    KeepEmpty,
    /// The last generic barrier of the stream.
    KeepLast,
    /// An item on a side is a dispatch the recorder could not resolve.
    KeepUnknownDispatch,
    /// An item on a side is a draw, copy, pass edge or other command (or earlier submissions).
    KeepOtherWork,
    /// A later dispatch reads what an earlier one writes.
    KeepRaw,
    /// A later dispatch writes what an earlier one reads.
    KeepWar,
    /// Both write.
    KeepWaw,
}

impl Verdict {
    const ALL: [Verdict; 9] = [
        Verdict::DropNothingBefore, Verdict::DropDisjoint, Verdict::KeepEmpty,
        Verdict::KeepLast, Verdict::KeepUnknownDispatch, Verdict::KeepOtherWork,
        Verdict::KeepRaw, Verdict::KeepWar, Verdict::KeepWaw,
    ];
    const NAMES: [&'static str; 9] = [
        "drop_nothing_before", "drop_disjoint", "keep_empty",
        "keep_last", "keep_unknown_dispatch", "keep_other_work",
        "keep_raw", "keep_war", "keep_waw",
    ];

    /// Whether the barrier is left out.
    pub fn drops(self) -> bool {
        matches!(self, Verdict::DropNothingBefore | Verdict::DropDisjoint)
    }
}

fn verdict(before: &Summary, seg: &Summary) -> Verdict {
    if seg.items == 0 {
        return Verdict::KeepEmpty;
    }
    if before.items == 0 {
        return Verdict::DropNothingBefore;
    }
    let opaque = before.opaque | seg.opaque;
    if opaque & OPAQUE_OTHER != 0 {
        return Verdict::KeepOtherWork;
    }
    if opaque & OPAQUE_DISPATCH != 0 {
        return Verdict::KeepUnknownDispatch;
    }
    if seg.reads.intersects(&before.writes) {
        Verdict::KeepRaw
    } else if seg.writes.intersects(&before.reads) {
        Verdict::KeepWar
    } else if seg.writes.intersects(&before.writes) {
        Verdict::KeepWaw
    } else {
        Verdict::DropDisjoint
    }
}

/// Whether `command` is a title memory barrier this module judges: a command of generic
/// `Barrier::Memory` entries only (or, under `VICTORY_BARRIER_TIGHT=1`, compute-only
/// `Barrier::MemoryScoped` entries as well).
pub fn is_judged(command: &Command) -> bool {
    is_judged_v2(
        command,
        crate::command::barrier_tight::enabled(),
        crate::command::barrier_tight_v2::enabled(),
    )
}

#[cfg(test)]
pub(crate) fn is_judged_with(command: &Command, tight: bool) -> bool {
    is_judged_v2(command, tight, false)
}

pub(crate) fn is_judged_v2(command: &Command, tight: bool, tight_v2: bool) -> bool {
    let has_mem = |b: &[Barrier]| {
        b.iter().any(|e| {
            (matches!(e, Barrier::Memory { .. }) && crate::stream_opt::is_generic_memory_barrier(e))
                || ((tight || tight_v2) && crate::command::barrier_tight::is_scoped_compute_barrier(e))
        })
    };
    matches!(command, Command::Barrier(b) if !b.is_empty()
        && has_mem(b)
        && b.iter().all(|e| {
            (matches!(e, Barrier::Memory { .. }) && crate::stream_opt::is_generic_memory_barrier(e))
                || ((tight || tight_v2) && crate::command::barrier_tight::is_scoped_compute_barrier(e))
                || (tight_v2 && crate::command::barrier_tight_v2::is_droppable_r2r_image_barrier(e))
        }))
}

/// Counts of one plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Judged barriers by [`Verdict`] (index = position in `Verdict::ALL`).
    pub verdicts: [u64; 9],
    /// Dispatches with an [`Access`] / without one.
    pub known: u64,
    pub unknown: u64,
}

impl Stats {
    /// How many barriers got `verdict`.
    pub fn count(&self, verdict: Verdict) -> u64 {
        Verdict::ALL.iter().position(|&v| v == verdict).map_or(0, |i| self.verdicts[i])
    }
}

/// Which barrier commands of a stream to leave out.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// Command indexes of the barriers left out, sorted.
    pub dropped: Vec<usize>,
    /// Whether the recorder applies them (`=1`) or only counts (`=census`).
    pub apply: bool,
    pub stats: Stats,
}

impl Plan {
    /// Whether the barrier command at `command` is left out.
    pub fn drops(&self, command: usize) -> bool {
        self.apply && self.dropped.binary_search(&command).is_ok()
    }
}

/// Test knob: forget what a dropped barrier's segment did (a deliberate bug the oracle must catch).
#[cfg(test)]
pub(crate) static BREAK_MERGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Decides barrier `p`: `seg` is what ran after it up to the next barrier, `before` what ran since the
/// last kept one. A dropped barrier's `seg` joins `before`; a kept one starts a new window with it.
fn settle(plan: &mut Plan, p: usize, last: bool, before: &mut Summary, seg: &mut Summary) {
    let v = if last && seg.items > 0 { Verdict::KeepLast } else { verdict(before, seg) };
    let at = Verdict::ALL.iter().position(|&x| x == v).unwrap_or(0);
    plan.stats.verdicts[at] += 1;
    if v.drops() {
        plan.dropped.push(p);
        #[cfg(test)]
        if BREAK_MERGE.load(Relaxed) {
            *seg = Summary::default();
            return;
        }
        before.merge(seg);
    } else {
        *before = std::mem::take(seg);
    }
    *seg = Summary::default();
}

/// The plan for `commands`; `enabled(command, index)` says whether the recorder records a command
/// at all (`crate::bisect`).
pub fn plan(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Plan {
    plan_v2(
        commands,
        enabled,
        crate::command::barrier_tight::enabled(),
        crate::command::barrier_tight_v2::enabled(),
    )
}

#[cfg(test)]
pub(crate) fn plan_with(
    commands: &[Command],
    enabled: impl Fn(&Command, usize) -> bool,
    tight: bool,
) -> Plan {
    plan_v2(commands, enabled, tight, false)
}

pub(crate) fn plan_v2(
    commands: &[Command],
    enabled: impl Fn(&Command, usize) -> bool,
    tight: bool,
    tight_v2: bool,
) -> Plan {
    let mut plan = Plan::default();
    let mut before = Summary::initial();
    let mut seg = Summary::default();
    let mut candidate: Option<usize> = None;
    let mut candidate_scoped = false;
        // The access of the dispatch that follows: `Some(None)` = a hint that resolved none.
    let mut hint: Option<Option<&crate::indirect_clamp::precise::DispatchHint>> = None;
    for (index, command) in commands.iter().enumerate() {
        if !enabled(command, index) {
            continue;
        }
        if let Command::DispatchHint(h) = command {
            hint = Some(Some(h));
            continue;
        }
        if crate::stream_opt::is_pure_state(command)
            || (tight_v2 && matches!(command, Command::WriteTimestamp { .. }))
            || matches!(command, Command::Barrier(b) if b.is_empty())
        {
            continue;
        }
        if is_judged_v2(command, tight, tight_v2) {
            hint = None;
            if let Some(p) = candidate.replace(index) {
                let prev_len = plan.dropped.len();
                settle(&mut plan, p, false, &mut before, &mut seg);
                if (tight || tight_v2) && candidate_scoped && plan.dropped.len() > prev_len {
                    crate::command::barrier_tight::note_scoped_ranges_dropped(1);
                    if tight_v2 {
                        crate::command::barrier_tight_v2::note_scoped_ranges_dropped(1);
                    }
                }
            }
            candidate_scoped = !is_judged_v2(command, false, false);
            continue;
        }
        let side = if candidate.is_some() { &mut seg } else { &mut before };
        match command {
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                match disjoint::resolve_dispatch_hint(command, hint.take().flatten()) {
                    Some((a, extra_args)) => {
                        plan.stats.known += 1;
                        side.add_access(a);
                        if let Some(r) = extra_args {
                            side.reads.add(r);
                        }
                    }
                    None => {
                        plan.stats.unknown += 1;
                        side.add_opaque(OPAQUE_DISPATCH);
                    }
                }
            }
            _ => {
                hint = None;
                side.add_opaque(OPAQUE_OTHER);
            }
        }
    }
    if let Some(p) = candidate {
        let prev_len = plan.dropped.len();
        settle(&mut plan, p, true, &mut before, &mut seg);
        if (tight || tight_v2) && candidate_scoped && plan.dropped.len() > prev_len {
            crate::command::barrier_tight::note_scoped_ranges_dropped(1);
            if tight_v2 {
                crate::command::barrier_tight_v2::note_scoped_ranges_dropped(1);
            }
        }
    }
    plan
}

/// The plan for a stream, when the switch is on: counted into the process totals.
pub fn plan_for(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Option<Plan> {
    let mode = active_mode();
    if mode == Mode::Off {
        return None;
    }
    let mut p = plan(commands, enabled);
    p.apply = mode == Mode::On;
    TOTALS.add(&p.stats);
    Some(p)
}

struct Totals {
    streams: AtomicU64,
    verdicts: [AtomicU64; 9],
    known: AtomicU64,
    unknown: AtomicU64,
}

impl Totals {
    fn add(&self, s: &Stats) {
        self.streams.fetch_add(1, Relaxed);
        for (t, v) in self.verdicts.iter().zip(s.verdicts) {
            if v != 0 { t.fetch_add(v, Relaxed); }
        }
        if s.known != 0 { self.known.fetch_add(s.known, Relaxed); }
        if s.unknown != 0 { self.unknown.fetch_add(s.unknown, Relaxed); }
    }
}

static TOTALS: Totals = Totals {
    streams: AtomicU64::new(0),
    verdicts: [const { AtomicU64::new(0) }; 9],
    known: AtomicU64::new(0),
    unknown: AtomicU64::new(0),
};

/// The totals as `(name, value)` fields of the stats file (`barrier_ranges_*`); nothing when the
/// switch is off.
pub fn fields() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    if active_mode() != Mode::Off {
        out.push(("barrier_ranges_streams".to_owned(), TOTALS.streams.load(Relaxed)));
        out.push(("barrier_ranges_dispatch_known".to_owned(), TOTALS.known.load(Relaxed)));
        out.push(("barrier_ranges_dispatch_unknown".to_owned(), TOTALS.unknown.load(Relaxed)));
        let mut judged = 0;
        let mut dropped = 0;
        for (i, name) in Verdict::NAMES.iter().enumerate() {
            let n = TOTALS.verdicts[i].load(Relaxed);
            judged += n;
            if Verdict::ALL[i].drops() {
                dropped += n;
            }
            out.push((format!("barrier_ranges_{name}"), n));
        }
        out.push(("barrier_ranges_judged".to_owned(), judged));
        out.push(("barrier_ranges_dropped".to_owned(), dropped));
    }
    out.extend(disjoint::fields());
    out.extend(enhanced::fields());
    out
}

#[cfg(test)]
#[path = "barrier_ranges_tests.rs"]
mod tests;
