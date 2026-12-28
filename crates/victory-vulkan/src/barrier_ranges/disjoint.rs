//! `VICTORY_BARRIER_DISJOINT_ELIDE=1` (default OFF, runtime, no warm): post-ledger
//! cross-dispatch compute-to-compute UAV barrier elision.
//!
//! Live GTA 6 (`s60-seam-only/gpu-stats-1-1.json`) showed why pre-ledger
//! `barrier_ranges::plan_for` dropped 0 disjoint barriers:
//! - Of 2,812,661 title barriers, only 197,571 (7.0%) were pure `CS -> CS` or
//!   generic `Barrier::Memory` *before* `title_barrier::ledger` ran.
//! - The other ~825,693 `barrier_mem_compute_to_compute` barriers started as wider
//!   D3D12 Enhanced Barriers (e.g. `ALL_SHADING -> ALL_SHADING`) that `ledger` +
//!   `later` narrowed to `CS -> CS [| DRAW_INDIRECT]` during recording.
//! - 71.2% of dispatches (4.73M / 6.65M) had `access == None` because bindless
//!   read-only compute shaders (zero UAVs) were rejected by `dispatch_access`.
//!
//! This module runs a conservative shadow `Ledger` over the stream to discover
//! every single-entry barrier whose *post-ledger* effective scope is compute-only
//! (`CS -> CS [| DRAW_INDIRECT]`), and drops barrier `p` only when:
//! 1. `p` sits outside any render pass and is followed by a closing barrier `next`
//!    that covers every stage and access of `p`'s effective barrier;
//! 2. neither `before` (since the last kept barrier) nor `seg` (between `p` and
//!    `next`) contains an opaque item, unknown dispatch, image barrier, draw,
//!    copy, or indirect dispatch lacking `args` (unless `reads_unknown` is true);
//! 3. `before` and `seg` have zero RAW, WAR, or WAW overlap (read-only dispatches
//!    with `reads_unknown = true, writes = empty` conflict with any write, never
//!    with each other).
//!
//! Dropping `p` merges `seg` into `before`, so a chain of pairwise-disjoint
//! dispatches cannot hide a hazard between its ends. Inside `title_barrier::judged`,
//! a runtime safety check refuses to drop `p` if the real ledger kept any
//! non-compute stage, and skipping `ledger.issued` keeps the real ledger exact.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::{OPAQUE_DISPATCH, OPAQUE_OTHER, Summary, Verdict, verdict};
use crate::command::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages};
use crate::indirect_clamp::precise::DispatchHint;
use crate::stream::Command;
use crate::title_barrier::later::Later;
use crate::title_barrier::ledger::{Ledger, Verdict as LedgerVerdict};

/// Whether `VICTORY_BARRIER_DISJOINT_ELIDE` is enabled (default ON since `r200-w1-rt-clean`; `=0|off|false` disables).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !matches!(
        std::env::var("VICTORY_BARRIER_DISJOINT_ELIDE")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false")
    );
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_BARRIER_DISJOINT_V2` is enabled (default OFF; `=1|on|true` enables;
/// also enabled automatically by `VICTORY_BARRIER_DISJOINT_V3=1`).
#[inline]
pub fn v2_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    if v3_enabled() {
        return true;
    }
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_v2_enabled(&ON),
    }
}

/// Parses a `VICTORY_BARRIER_DISJOINT_V2` value (`1|on|true`, case-insensitive).
#[inline]
pub fn parse_v2(value: Option<&str>) -> bool {
    matches!(
        value
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init_v2_enabled(slot: &AtomicU8) -> bool {
    let on = parse_v2(std::env::var("VICTORY_BARRIER_DISJOINT_V2").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_BARRIER_DISJOINT_V3` is enabled (default OFF; `=1|on|true` enables V2 + V3).
#[inline]
pub fn v3_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_v3_enabled(&ON),
    }
}

/// Parses a `VICTORY_BARRIER_DISJOINT_V3` value (`1|on|true`, case-insensitive).
#[inline]
pub fn parse_v3(value: Option<&str>) -> bool {
    parse_v2(value)
}

#[cold]
fn init_v3_enabled(slot: &AtomicU8) -> bool {
    let on = parse_v3(std::env::var("VICTORY_BARRIER_DISJOINT_V3").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Verdict counts plus safety/promotion diagnostics for one plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub verdicts: [u64; 9],
    pub keep_uncovered: u64,
    pub promoted_from_wide: u64,
    pub dispatch_known: u64,
    pub dispatch_read_only_all: u64,
    pub dispatch_reads_unknown_rw: u64,
    pub dispatch_unknown: u64,
    pub ledger_dropped_skipped: u64,
}

impl Stats {
    /// Count of barriers that received `v`.
    pub fn count(&self, v: Verdict) -> u64 {
        Verdict::ALL.iter().position(|&x| x == v).map_or(0, |i| self.verdicts[i])
    }

    fn note_verdict(&mut self, v: Verdict) {
        if let Some(i) = Verdict::ALL.iter().position(|&x| x == v) {
            self.verdicts[i] += 1;
        }
    }
}

/// Sorted command indexes of single-entry compute barriers safe to elide post-ledger.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub dropped: Vec<usize>,
    pub stats: Stats,
}

impl Plan {
    /// Whether the barrier command at `command_index` may be elided.
    #[inline]
    pub fn drops(&self, command_index: usize) -> bool {
        self.dropped.binary_search(&command_index).is_ok()
    }
}

/// Whether `b` is a compute-only memory barrier (`CS -> CS [| DRAW_INDIRECT]`).
#[inline]
pub(crate) fn is_compute_barrier(b: &Barrier) -> bool {
    crate::command::barrier_tight::is_scoped_compute_barrier(b)
}

/// Whether closing barrier `next` orders at least everything `pending` orders.
///
/// Conservative: returns `false` on unmodelled stage/access bits or `Barrier::Image`.
pub(crate) fn covers_barrier(next: &Barrier, pending: &Barrier) -> bool {
    let scope = |b: &Barrier| match *b {
        Barrier::Memory { src_access, dst_access } => {
            Some((S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access))
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            Some((src_stage, dst_stage, src_access, dst_access))
        }
        Barrier::Image { .. } => None,
    };
    let (Some((ns, nd, na, nb)), Some((ps, pd, pa, pb))) = (scope(next), scope(pending)) else {
        return false;
    };
    let stage_covers = |sup: S, sub: S| -> bool {
        if sup.contains(S::ALL_COMMANDS) {
            return true;
        }
        match (expand_stages(sup), expand_stages(sub)) {
            (Some(a), Some(b)) => a.contains(b),
            _ => false,
        }
    };
    let access_covers = |sup: A, sub: A| -> bool {
        match (expand_access(sup), expand_access(sub)) {
            (Some(a), Some(b)) => a.contains(b),
            _ => false,
        }
    };
    stage_covers(ns, ps) && stage_covers(nd, pd) && access_covers(na, pa) && access_covers(nb, pb)
}

/// Whether barrier `b` fully fences prior opaque work before subsequent compute dispatches
/// (so the `before` window may start clean after `b`).
fn fences_compute_after(b: &Barrier) -> bool {
    match *b {
        Barrier::Memory { src_access, dst_access } => {
            src_access.contains(A::MEMORY_WRITE)
                && dst_access.contains(A::MEMORY_READ | A::MEMORY_WRITE)
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            let need_src = S::ALL_COMMANDS;
            let src_ok = src_stage.contains(need_src)
                || expand_stages(src_stage).is_some_and(|s| {
                    s.contains(S::COMPUTE_SHADER | S::ALL_TRANSFER)
                        && s.contains(S::COLOR_ATTACHMENT_OUTPUT)
                });
            let dst_ok = dst_stage.contains(S::ALL_COMMANDS)
                || expand_stages(dst_stage)
                    .is_some_and(|s| s.contains(S::COMPUTE_SHADER | S::DRAW_INDIRECT));
            let sa_ok = expand_access(src_access).is_some_and(|a| a.contains(A::MEMORY_WRITE));
            let da_ok = expand_access(dst_access).is_some_and(|a| {
                a.contains(A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ)
            });
            src_ok && dst_ok && sa_ok && da_ok
        }
        Barrier::Image { .. } => false,
    }
}

/// Pending candidate barrier being judged against the next closing barrier.
struct Pending {
    index: usize,
    effective: Barrier,
}

fn settle_against(
    plan: &mut Plan,
    cand: Pending,
    closing: Option<&Barrier>,
    before: &mut Summary,
    seg: &mut Summary,
) {
    let Some(next) = closing else {
        let v = if seg.items > 0 { Verdict::KeepLast } else { verdict(before, seg) };
        plan.stats.note_verdict(v);
        *before = std::mem::take(seg);
        return;
    };
    if seg.items == 0 {
        plan.stats.note_verdict(Verdict::KeepEmpty);
        *before = std::mem::take(seg);
        return;
    }
    if !covers_barrier(next, &cand.effective) {
        plan.stats.keep_uncovered += 1;
        *before = std::mem::take(seg);
        return;
    }
    let v = verdict(before, seg);
    plan.stats.note_verdict(v);
    if v.drops() {
        plan.dropped.push(cand.index);
        before.merge(seg);
        *seg = Summary::default();
    } else {
        *before = std::mem::take(seg);
    }
}

/// Resolves the dispatch access for `command` from the preceding `DispatchHint`.
/// Rejects `DispatchIndirect` with `args == None` unless `reads_unknown` is true,
/// and guarantees `args` is included in the returned extra read range.
#[inline]
pub(crate) fn resolve_dispatch_hint<'a>(
    command: &Command,
    hint: Option<&'a DispatchHint>,
) -> Option<(&'a super::Access, Option<super::Range>)> {
    let h = hint?;
    let a = h.access.as_ref()?;
    let is_indirect = matches!(command, Command::DispatchIndirect { .. });
    if is_indirect && h.args.is_none() && !a.reads_unknown {
        return None;
    }
    Some((a, h.args.filter(|_| is_indirect)))
}

/// Plans post-ledger disjoint compute-to-compute barrier elision for `commands`.
///
/// `keeps(cmd, idx)` matches the recorder's `bisect` + upstream `ranged` filter.
/// `later` is the precomputed `title_barrier::later::Later` plan (if active).
/// `starts_batch(idx)` marks indirect-clamp batches (treated as opaque work).
pub(crate) fn plan_stream(
    commands: &[Command],
    keeps: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
    later: Option<&Later>,
    ledger_on: bool,
    tight_v2: bool,
) -> Plan {
    let mut plan = Plan::default();
    if commands.is_empty() {
        return plan;
    }
    // Bail out completely on conditional rendering or non-title render passes.
    if commands.iter().any(|c| {
        matches!(
            c,
            Command::BeginConditional { .. } | Command::EndConditional | Command::BeginRendering { .. }
        )
    }) {
        return plan;
    }
    let mut ledger = Ledger::new(ledger_on);
    let mut before = Summary::initial();
    let mut seg = Summary::default();
    let mut cand: Option<Pending> = None;
    let mut hint: Option<&DispatchHint> = None;
    let mut in_pass = false;

    for (index, command) in commands.iter().enumerate() {
        if !keeps(command, index) {
            continue;
        }
        if starts_batch(index) {
            hint = None;
            let side = if cand.is_some() { &mut seg } else { &mut before };
            side.add_opaque(OPAQUE_OTHER);
            ledger.opaque(S::COMPUTE_SHADER);
            continue;
        }
        if let Command::DispatchHint(h) = command {
            hint = Some(h);
            continue;
        }
        if crate::stream_opt::is_pure_state(command)
            || (tight_v2 && matches!(command, Command::WriteTimestamp { .. }))
            || matches!(command, Command::Barrier(b) if b.is_empty())
        {
            continue;
        }
        match command {
            Command::Barrier(entries) => {
                hint = None;
                // Only single-entry global/scoped barriers are judged; image or multi-entry
                // barriers stay opaque and close any pending compute candidate conservatively.
                if in_pass || entries.len() != 1 || matches!(entries[0], Barrier::Image { .. }) {
                    let closing = (entries.len() == 1 && !matches!(entries[0], Barrier::Image { .. }))
                        .then_some(&entries[0]);
                    if let Some(p) = cand.take() {
                        settle_against(&mut plan, p, closing, &mut before, &mut seg);
                    }
                    before.add_opaque(OPAQUE_OTHER);
                    ledger.flush();
                    for b in entries {
                        match b {
                            Barrier::Image { .. } => ledger.image(b),
                            _ => ledger.issued(b),
                        }
                    }
                    continue;
                }
                let raw = entries[0];
                let cov = later.and_then(|l| l.of(index).first().copied()).unwrap_or(0);
                let eff = if ledger_on {
                    match ledger.judge(&raw, cov) {
                        LedgerVerdict::Drop => {
                            plan.stats.ledger_dropped_skipped += 1;
                            continue;
                        }
                        LedgerVerdict::Narrow(n) => n,
                        LedgerVerdict::Keep => raw,
                    }
                } else {
                    raw
                };
                if !is_compute_barrier(&raw) && is_compute_barrier(&eff) {
                    plan.stats.promoted_from_wide += 1;
                }
                if let Some(p) = cand.take() {
                    settle_against(&mut plan, p, Some(&eff), &mut before, &mut seg);
                }
                if is_compute_barrier(&eff) {
                    // Hold `eff` out of the shadow ledger so it stays strictly conservative
                    // whether `eff` ends up dropped or kept.
                    cand = Some(Pending { index, effective: eff });
                } else {
                    // A non-compute barrier is always kept; reset `before` if it fully fences
                    // prior opaque work before later compute dispatches.
                    before = if fences_compute_after(&eff) {
                        Summary::default()
                    } else {
                        Summary::initial()
                    };
                    ledger.issued(&eff);
                }
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                let h = hint.take();
                let side = if cand.is_some() { &mut seg } else { &mut before };
                match resolve_dispatch_hint(command, h) {
                    Some((a, extra_args)) => {
                        plan.stats.dispatch_known += 1;
                        if a.reads_unknown {
                            if a.writes.is_empty() {
                                plan.stats.dispatch_read_only_all += 1;
                            } else {
                                plan.stats.dispatch_reads_unknown_rw += 1;
                            }
                        }
                        side.add_access(a);
                        if let Some(r) = extra_args {
                            side.reads.add(r);
                        }
                    }
                    None => {
                        plan.stats.dispatch_unknown += 1;
                        side.add_opaque(OPAQUE_DISPATCH);
                    }
                }
                ledger.command(command, false);
            }
            Command::BeginTarget { .. } => {
                hint = None;
                in_pass = true;
                if let Some(p) = cand.take() {
                    settle_against(&mut plan, p, None, &mut before, &mut seg);
                }
                before.add_opaque(OPAQUE_OTHER);
                ledger.opens(command);
                ledger.graphics();
            }
            Command::EndRendering => {
                hint = None;
                in_pass = false;
                if let Some(p) = cand.take() {
                    settle_against(&mut plan, p, None, &mut before, &mut seg);
                }
                before.add_opaque(OPAQUE_OTHER);
                ledger.flush();
            }
            _ => {
                hint = None;
                let side = if cand.is_some() { &mut seg } else { &mut before };
                side.add_opaque(OPAQUE_OTHER);
                if let Some(p) = cand.take() {
                    settle_against(&mut plan, p, None, &mut before, &mut seg);
                }
                ledger.command(command, false);
            }
        }
    }
    if let Some(p) = cand.take() {
        settle_against(&mut plan, p, None, &mut before, &mut seg);
    }
    plan
}

/// Plans for a stream when `VICTORY_BARRIER_DISJOINT_ELIDE=1`, updating process totals.
pub(crate) fn plan_for(
    commands: &[Command],
    keeps: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
    later: Option<&Later>,
    ledger_on: bool,
) -> Option<Plan> {
    if !enabled() {
        return None;
    }
    let p = plan_stream(
        commands,
        keeps,
        starts_batch,
        later,
        ledger_on,
        crate::command::barrier_tight_v2::enabled(),
    );
    TOTALS.add(&p.stats, p.dropped.len() as u64, v2_enabled());
    Some(p)
}

struct Totals {
    streams: AtomicU64,
    verdicts: [AtomicU64; 9],
    dropped: AtomicU64,
    v2_dropped: AtomicU64,
    keep_uncovered: AtomicU64,
    promoted_from_wide: AtomicU64,
    dispatch_known: AtomicU64,
    dispatch_read_only_all: AtomicU64,
    dispatch_reads_unknown_rw: AtomicU64,
    dispatch_unknown: AtomicU64,
    ledger_dropped_skipped: AtomicU64,
    runtime_refused: AtomicU64,
}

impl Totals {
    fn add(&self, s: &Stats, dropped: u64, v2: bool) {
        self.streams.fetch_add(1, Relaxed);
        for (t, v) in self.verdicts.iter().zip(s.verdicts) {
            t.fetch_add(v, Relaxed);
        }
        self.dropped.fetch_add(dropped, Relaxed);
        if v2 {
            self.v2_dropped.fetch_add(dropped, Relaxed);
        }
        self.keep_uncovered.fetch_add(s.keep_uncovered, Relaxed);
        self.promoted_from_wide.fetch_add(s.promoted_from_wide, Relaxed);
        self.dispatch_known.fetch_add(s.dispatch_known, Relaxed);
        self.dispatch_read_only_all.fetch_add(s.dispatch_read_only_all, Relaxed);
        self.dispatch_reads_unknown_rw.fetch_add(s.dispatch_reads_unknown_rw, Relaxed);
        self.dispatch_unknown.fetch_add(s.dispatch_unknown, Relaxed);
        self.ledger_dropped_skipped.fetch_add(s.ledger_dropped_skipped, Relaxed);
    }
}

static TOTALS: Totals = Totals {
    streams: AtomicU64::new(0),
    verdicts: [const { AtomicU64::new(0) }; 9],
    dropped: AtomicU64::new(0),
    v2_dropped: AtomicU64::new(0),
    keep_uncovered: AtomicU64::new(0),
    promoted_from_wide: AtomicU64::new(0),
    dispatch_known: AtomicU64::new(0),
    dispatch_read_only_all: AtomicU64::new(0),
    dispatch_reads_unknown_rw: AtomicU64::new(0),
    dispatch_unknown: AtomicU64::new(0),
    ledger_dropped_skipped: AtomicU64::new(0),
    runtime_refused: AtomicU64::new(0),
};

/// Records a safety-net refusal where the real ledger kept a non-compute stage.
#[inline]
pub fn note_runtime_refused() {
    TOTALS.runtime_refused.fetch_add(1, Relaxed);
}

/// Process counters (`barrier_disjoint_*`), empty when the switch is off.
pub fn fields() -> Vec<(String, u64)> {
    if !enabled() {
        return Vec::new();
    }
    let mut out = vec![
        ("barrier_disjoint_streams".to_owned(), TOTALS.streams.load(Relaxed)),
        ("barrier_disjoint_dropped".to_owned(), TOTALS.dropped.load(Relaxed)),
        ("barrier_disjoint_keep_uncovered".to_owned(), TOTALS.keep_uncovered.load(Relaxed)),
        ("barrier_disjoint_promoted_from_wide".to_owned(), TOTALS.promoted_from_wide.load(Relaxed)),
        ("barrier_disjoint_dispatch_known".to_owned(), TOTALS.dispatch_known.load(Relaxed)),
        ("barrier_disjoint_dispatch_read_only_all".to_owned(), TOTALS.dispatch_read_only_all.load(Relaxed)),
        ("barrier_disjoint_dispatch_unknown".to_owned(), TOTALS.dispatch_unknown.load(Relaxed)),
        ("barrier_disjoint_ledger_dropped_skipped".to_owned(), TOTALS.ledger_dropped_skipped.load(Relaxed)),
        ("barrier_disjoint_runtime_refused".to_owned(), TOTALS.runtime_refused.load(Relaxed)),
    ];
    let mut judged = 0;
    for (i, name) in Verdict::NAMES.iter().enumerate() {
        let n = TOTALS.verdicts[i].load(Relaxed);
        judged += n;
        out.push((format!("barrier_disjoint_{name}"), n));
    }
    if v2_enabled() {
        out.push(("barrier_disjoint_v2_dropped".to_owned(), TOTALS.v2_dropped.load(Relaxed)));
        out.push((
            "barrier_disjoint_v2_dispatch_reads_unknown_rw".to_owned(),
            TOTALS.dispatch_reads_unknown_rw.load(Relaxed),
        ));
    }
    if v3_enabled() {
        out.push(("barrier_disjoint_v3_dropped".to_owned(), TOTALS.dropped.load(Relaxed)));
        out.push((
            "barrier_disjoint_v3_dispatch_reads_unknown_rw".to_owned(),
            TOTALS.dispatch_reads_unknown_rw.load(Relaxed),
        ));
    }
    out.push(("barrier_disjoint_judged".to_owned(), judged));
    out
}

#[cfg(test)]
#[path = "tests_disjoint.rs"]
mod tests;
