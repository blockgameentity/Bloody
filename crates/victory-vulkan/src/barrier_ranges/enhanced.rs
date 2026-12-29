//! `VICTORY_BARRIER_ENHANCED_RANGES=1` (default OFF, runtime, no warm): preserve per-resource
//! VA ranges from D3D12 Enhanced Barrier groups (`kind == 1` texture 64B, `kind == 2` buffer 40B)
//! so `victory-vulkan` can drop redundant or provably disjoint per-resource barriers before
//! `later` / `ledger` / `elide` / `disjoint` plan over the stream.
//!
//! # Why this matters
//!
//! In live GTA 6 (`r200-w2-main`), 98.5% of enhanced barriers are per-resource
//! (`barrier_ask_buffer = 6,118,704`, `barrier_ask_texture = 6,049,366`,
//! `barrier_ask_global = 182,212`). Without resource identity, every barrier becomes a global
//! `Barrier::MemoryScoped` and serializes unrelated work.
//!
//! # Soundness rules
//!
//! A `Command::Barrier` carries an [`EnhancedMeta`] only when its D3D12 barrier call had:
//! - zero global barriers (`kind == 0`),
//! - every buffer/texture resource resolved to a valid non-empty host VA range (<= 64 intervals),
//! - every texture had `layout_before == layout_after`, `flags == 0`, and no depth-UAV twin.
//!
//! Before `later` / `ledger` / `elide` / `disjoint` run (so no other pass can rely on a dropped
//! barrier to order unrelated resources), this planner drops a single-entry barrier `p` with
//! [`EnhancedMeta`] only when one of:
//! - **(a) Duplicate**: an earlier *kept* barrier `c` covers `p`'s full Vulkan stages/accesses
//!   and `c.ranges` contains every byte of `p.ranges`, with no intervening write or opaque command
//!   touching `p.ranges`. Safe for both buffers and textures.
//! - **(b1) Disjoint before**: since the last *kept* global barrier `q` whose scope covers `p`,
//!   every command was a completely resolved dispatch (`dispatch_access`, which rejects texture
//!   UAVs) and `before.writes` is disjoint from `p.ranges`. Safe for both buffers and textures.
//! - **(b2) Disjoint after (buffers only)**: `p.buffer_only` is true, and between `p` and a later
//!   covering barrier `q` (pinned so `q` cannot be dropped!) every command is a completely
//!   resolved dispatch whose `reads | writes` (including indirect `args`) is disjoint from
//!   `p.ranges`. Textures never use (b2) because `dispatch_access` does not list texture SRVs.
//!
//! Known limits (same as `dispatch_access` / `barrier_ranges`): two virtual addresses mapping
//! the same physical pages (`xmem` aliases) are not detected as one. Placed resources sharing
//! a heap at overlapping offsets *do* overlap by host VA range and are handled automatically.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use smallvec::SmallVec;

use super::disjoint::{covers_barrier, resolve_dispatch_hint};
use super::{Range, Set, Summary, normalize, overlap};
use crate::command::Barrier;
use crate::indirect_clamp::precise::DispatchHint;
use crate::stream::Command;

/// Maximum disjoint VA intervals stored on one enhanced barrier before falling back to global.
pub const MAX_ENHANCED_INTERVALS: usize = 64;
/// Maximum recent kept ranged barriers remembered for duplicate elimination (a).
const MAX_COVERED: usize = 16;
/// Maximum concurrent in-flight (b2) buffer barrier candidates.
const MAX_PENDING_B2: usize = 16;

/// Parses `VICTORY_BARRIER_ENHANCED_RANGES` (`1|on|true`, case-insensitive).
#[inline]
pub fn parse_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Whether `VICTORY_BARRIER_ENHANCED_RANGES` is enabled (default OFF, cached).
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
    let on = parse_flag(std::env::var("VICTORY_BARRIER_ENHANCED_RANGES").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Per-barrier VA range metadata preserved from D3D12 Enhanced Barrier groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnhancedMeta {
    /// Sorted, disjoint, non-empty byte ranges of title memory touched by this barrier.
    pub ranges: Arc<[Range]>,
    /// True if every entry was a buffer barrier (`kind == 2`).
    /// When false (contains at least one texture barrier), rule (b2) is disabled.
    pub buffer_only: bool,
    /// True if every entry was strictly read-only with no writes, no COMMON, no DS_READ,
    /// no indirect-arg access, same layout (textures), and `flags == 0` (textures).
    pub read_only: bool,
    /// True if any entry had `SYNC_NONE` (`0`) on either side.
    pub has_zero_sync: bool,
}

impl EnhancedMeta {
    /// Builds metadata from unsorted ranges; returns `None` if empty or past [`MAX_ENHANCED_INTERVALS`].
    pub fn from_ranges(
        raw: Vec<Range>,
        buffer_only: bool,
        read_only: bool,
        has_zero_sync: bool,
    ) -> Option<Self> {
        let norm = normalize(raw);
        if norm.is_empty() || norm.len() > MAX_ENHANCED_INTERVALS {
            return None;
        }
        Some(Self {
            ranges: norm.into(),
            buffer_only,
            read_only,
            has_zero_sync,
        })
    }

    /// Unions two coalesced barriers' metadata; returns `None` if the union exceeds
    /// [`MAX_ENHANCED_INTERVALS`] (caller falls back conservatively to global).
    pub fn merge(&self, other: &Self) -> Option<Self> {
        let mut combined = Vec::with_capacity(self.ranges.len() + other.ranges.len());
        combined.extend_from_slice(&self.ranges);
        combined.extend_from_slice(&other.ranges);
        Self::from_ranges(
            combined,
            self.buffer_only && other.buffer_only,
            self.read_only && other.read_only,
            self.has_zero_sync || other.has_zero_sync,
        )
    }
}

/// Returns `true` if `sup` (sorted, disjoint) completely covers every byte in `sub` (sorted, disjoint).
fn ranges_cover(sup: &[Range], sub: &[Range]) -> bool {
    if sup.len() >= 8 && victory_blood::barrier_fast_v3::enabled() {
        return victory_blood::barrier_fast_v3::ranges_cover_aos(sup, sub);
    }
    if let Some(ok) = crate::command::record_fast_blood::ranges_cover(sup, sub) { return ok; }
    let mut i = 0;
    for &(bs, bl) in sub {
        if bl == 0 { continue; }
        let be = bs.saturating_add(bl);
        while i < sup.len() && sup[i].0.saturating_add(sup[i].1) <= bs { i += 1; }
        if i >= sup.len() || sup[i].0 > bs || sup[i].0.saturating_add(sup[i].1) < be { return false; }
    }
    true
}

/// Returns `true` if any range in `ranges` overlaps any range in `set`.
fn ranges_intersect_set(ranges: &[Range], set: &Set) -> bool {
    if ranges.is_empty() || set.is_empty() { return false; }
    if set.full { return true; }
    if (ranges.len() + set.v.len()) >= 6 && victory_blood::barrier_fast_v3::enabled() {
        return victory_blood::barrier_fast_v3::ranges_intersect_aos(ranges, &set.v);
    }
    if let Some(hit) = crate::command::record_fast_blood::ranges_intersect(ranges, &set.v) { return hit; }
    let (mut i, mut j) = (0, 0);
    while i < ranges.len() && j < set.v.len() {
        if overlap(ranges[i], set.v[j]) { return true; }
        if ranges[i].0.saturating_add(ranges[i].1) <= set.v[j].0.saturating_add(set.v[j].1) { i += 1; } else { j += 1; }
    }
    false
}

/// Per-stream verdict counts for [`plan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub judged: u64,
    pub dropped_dup: u64,
    pub dropped_disjoint_before: u64,
    pub dropped_disjoint_after: u64,
    pub dropped_empty_before_covering: u64,
    pub kept_no_fence: u64,
    pub kept_opaque: u64,
    pub kept_overlap_before: u64,
    pub kept_pinned: u64,
}

/// Sorted command indices dropped by [`plan`].
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub dropped: Vec<usize>,
    pub stats: Stats,
}

impl Plan {
    #[inline]
    pub fn drops(&self, command_index: usize) -> bool {
        self.dropped.binary_search(&command_index).is_ok()
    }
}

struct CoveredEntry {
    ranges: Arc<[Range]>,
    barrier: Barrier,
}

struct PendingB2 {
    index: usize,
    meta: EnhancedMeta,
    barrier: Barrier,
    seg: Summary,
}

/// Plans per-resource enhanced barrier elision for `commands`.
///
/// `enhanced_ranges` is sorted by 0-based `Command::Barrier` ordinal (counting every
/// `Command::Barrier` in `commands`, including ones skipped by `enabled`).
pub fn plan(
    commands: &[Command],
    enhanced_ranges: &[(usize, EnhancedMeta)],
    enabled_cmd: impl Fn(&Command, usize) -> bool,
) -> Plan {
    let mut plan = Plan::default();
    if commands.is_empty() || enhanced_ranges.is_empty() {
        return plan;
    }
    // Bail conservatively on conditional rendering or non-title render passes.
    if commands.iter().any(|c| {
        matches!(
            c,
            Command::BeginConditional { .. }
                | Command::EndConditional
                | Command::BeginRendering { .. }
        )
    }) {
        return plan;
    }

    let tight_v2 = crate::command::barrier_tight_v2::enabled();
    let mut before = Summary::initial();
    let mut before_barrier: Option<Barrier> = None;
    let mut covered: SmallVec<[CoveredEntry; MAX_COVERED]> = SmallVec::new();
    let mut pending_b2: SmallVec<[PendingB2; MAX_PENDING_B2]> = SmallVec::new();
    let mut hint: Option<&DispatchHint> = None;
    let mut barrier_ord: usize = 0;
    let mut er_cursor: usize = 0;

    for (index, command) in commands.iter().enumerate() {
        let cur_meta: Option<&EnhancedMeta> = if matches!(command, Command::Barrier(_)) {
            let ord = barrier_ord;
            barrier_ord += 1;
            while er_cursor < enhanced_ranges.len() && enhanced_ranges[er_cursor].0 < ord {
                er_cursor += 1;
            }
            if er_cursor < enhanced_ranges.len() && enhanced_ranges[er_cursor].0 == ord {
                let m = &enhanced_ranges[er_cursor].1;
                er_cursor += 1;
                Some(m)
            } else {
                None
            }
        } else {
            None
        };

        if !enabled_cmd(command, index) {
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
                let single_mem = (entries.len() == 1 && !matches!(entries[0], Barrier::Image { .. }))
                    .then_some(entries[0]);
                let mut q_pinned = false;

                // First settle any in-flight (b2) candidates that this barrier covers.
                if let Some(q_bar) = single_mem {
                    let q_is_global = cur_meta.is_none();
                    let mut keep_pending: SmallVec<[PendingB2; MAX_PENDING_B2]> = SmallVec::new();
                    for cand in pending_b2.drain(..) {
                        let cov_stage = covers_barrier(&q_bar, &cand.barrier);
                        let cov_range = q_is_global
                            || cur_meta.is_some_and(|m| ranges_cover(&m.ranges, &cand.meta.ranges));
                        if cov_stage && cov_range && cand.seg.opaque == 0 {
                            let touch_r = ranges_intersect_set(&cand.meta.ranges, &cand.seg.reads);
                            let touch_w = ranges_intersect_set(&cand.meta.ranges, &cand.seg.writes);
                            if cand.seg.items == 0 {
                                plan.dropped.push(cand.index);
                                plan.stats.dropped_empty_before_covering += 1;
                                q_pinned = true;
                                continue;
                            }
                            if !touch_r && !touch_w {
                                plan.dropped.push(cand.index);
                                plan.stats.dropped_disjoint_after += 1;
                                q_pinned = true;
                                continue;
                            }
                        } else if !q_is_global && cand.seg.opaque == 0 {
                            // An unrelated ranged barrier does not touch `cand`'s range;
                            // keep checking until a covering barrier or opaque command arrives.
                            let touch_r = ranges_intersect_set(&cand.meta.ranges, &cand.seg.reads);
                            let touch_w = ranges_intersect_set(&cand.meta.ranges, &cand.seg.writes);
                            if !touch_r && !touch_w {
                                keep_pending.push(cand);
                            }
                        }
                    }
                    pending_b2 = keep_pending;
                } else {
                    pending_b2.clear();
                }

                // Now evaluate this barrier itself if it is a single-entry ranged barrier.
                let mut dropped = false;
                if let (Some(eff), Some(meta)) = (single_mem, cur_meta) {
                    plan.stats.judged += 1;
                    if q_pinned {
                        plan.stats.kept_pinned += 1;
                    } else if covered.iter().any(|c| {
                        covers_barrier(&c.barrier, &eff) && ranges_cover(&c.ranges, &meta.ranges)
                    }) {
                        plan.dropped.push(index);
                        plan.stats.dropped_dup += 1;
                        dropped = true;
                    } else if before.opaque == 0
                        && before_barrier.is_some_and(|fb| covers_barrier(&fb, &eff))
                        && !ranges_intersect_set(&meta.ranges, &before.writes)
                    {
                        plan.dropped.push(index);
                        plan.stats.dropped_disjoint_before += 1;
                        dropped = true;
                    } else {
                        if before_barrier.is_none() {
                            plan.stats.kept_no_fence += 1;
                        } else if before.opaque != 0 {
                            plan.stats.kept_opaque += 1;
                        } else {
                            plan.stats.kept_overlap_before += 1;
                        }
                        if meta.buffer_only && pending_b2.len() < MAX_PENDING_B2 {
                            pending_b2.push(PendingB2 {
                                index,
                                meta: meta.clone(),
                                barrier: eff,
                                seg: Summary::default(),
                            });
                        }
                    }
                }

                if !dropped {
                    match (single_mem, cur_meta) {
                        (Some(eff), Some(meta)) => {
                            if covered.len() >= MAX_COVERED {
                                covered.remove(0);
                            }
                            covered.push(CoveredEntry {
                                ranges: Arc::clone(&meta.ranges),
                                barrier: eff,
                            });
                        }
                        (Some(eff), None) => {
                            // Kept global barrier: resets the `before` window with its scope.
                            before = Summary::default();
                            before_barrier = Some(eff);
                        }
                        (None, _) => {
                            // Image or multi-entry barrier: conservative reset.
                            covered.clear();
                            before = Summary::initial();
                            before_barrier = None;
                        }
                    }
                }
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                match resolve_dispatch_hint(command, hint.take()) {
                    Some((a, extra_args)) => {
                        before.add_access(a);
                        if let Some(r) = extra_args {
                            before.reads.add(r);
                        }
                        // Invalidate duplicate entries whose ranges were written by this dispatch.
                        if !a.writes.is_empty() {
                            let mut wset = Set::default();
                            for &r in a.writes.iter() {
                                wset.add(r);
                            }
                            covered.retain(|c| !ranges_intersect_set(&c.ranges, &wset));
                        }
                        for p in &mut pending_b2 {
                            p.seg.add_access(a);
                            if let Some(r) = extra_args {
                                p.seg.reads.add(r);
                            }
                        }
                    }
                    None => {
                        before.add_opaque(super::OPAQUE_DISPATCH);
                        covered.clear();
                        pending_b2.clear();
                    }
                }
            }
            _ => {
                hint = None;
                before.add_opaque(super::OPAQUE_OTHER);
                covered.clear();
                pending_b2.clear();
            }
        }
    }

    plan.dropped.sort_unstable();
    plan
}

/// Plans for a stream when `VICTORY_BARRIER_ENHANCED_RANGES=1`, updating process totals.
pub fn plan_for(
    commands: &[Command],
    enhanced_ranges: &[(usize, EnhancedMeta)],
    enabled_cmd: impl Fn(&Command, usize) -> bool,
) -> Option<Plan> {
    if !enabled() || enhanced_ranges.is_empty() || crate::command::omissions_possible() {
        return None;
    }
    let p = plan(commands, enhanced_ranges, enabled_cmd);
    TOTALS.add_plan(&p);
    Some(p)
}

#[derive(Default)]
struct Totals {
    streams: AtomicU64,
    judged: AtomicU64,
    dropped_dup: AtomicU64,
    dropped_disjoint_before: AtomicU64,
    dropped_disjoint_after: AtomicU64,
    dropped_empty_before_covering: AtomicU64,
    kept_no_fence: AtomicU64,
    kept_opaque: AtomicU64,
    kept_overlap_before: AtomicU64,
    kept_pinned: AtomicU64,
    // Recorder-side counters (victory-gpu):
    r2r_dropped_pure: AtomicU64,
    r2r_dropped_zero_sync: AtomicU64,
    res_resolved_buffer: AtomicU64,
    res_resolved_texture: AtomicU64,
    res_bailed_global: AtomicU64,
    res_bailed_null_or_unknown: AtomicU64,
    res_bailed_layout_change: AtomicU64,
    res_bailed_tex_flags: AtomicU64,
    res_bailed_depth_twin: AtomicU64,
    res_bailed_too_many: AtomicU64,
    coalesced_dropped: AtomicU64,
}

impl Totals {
    fn add_plan(&self, p: &Plan) {
        self.streams.fetch_add(1, Relaxed);
        self.judged.fetch_add(p.stats.judged, Relaxed);
        self.dropped_dup.fetch_add(p.stats.dropped_dup, Relaxed);
        self.dropped_disjoint_before.fetch_add(p.stats.dropped_disjoint_before, Relaxed);
        self.dropped_disjoint_after.fetch_add(p.stats.dropped_disjoint_after, Relaxed);
        self.dropped_empty_before_covering.fetch_add(p.stats.dropped_empty_before_covering, Relaxed);
        self.kept_no_fence.fetch_add(p.stats.kept_no_fence, Relaxed);
        self.kept_opaque.fetch_add(p.stats.kept_opaque, Relaxed);
        self.kept_overlap_before.fetch_add(p.stats.kept_overlap_before, Relaxed);
        self.kept_pinned.fetch_add(p.stats.kept_pinned, Relaxed);
    }
}

static TOTALS: Totals = Totals {
    streams: AtomicU64::new(0),
    judged: AtomicU64::new(0),
    dropped_dup: AtomicU64::new(0),
    dropped_disjoint_before: AtomicU64::new(0),
    dropped_disjoint_after: AtomicU64::new(0),
    dropped_empty_before_covering: AtomicU64::new(0),
    kept_no_fence: AtomicU64::new(0),
    kept_opaque: AtomicU64::new(0),
    kept_overlap_before: AtomicU64::new(0),
    kept_pinned: AtomicU64::new(0),
    r2r_dropped_pure: AtomicU64::new(0),
    r2r_dropped_zero_sync: AtomicU64::new(0),
    res_resolved_buffer: AtomicU64::new(0),
    res_resolved_texture: AtomicU64::new(0),
    res_bailed_global: AtomicU64::new(0),
    res_bailed_null_or_unknown: AtomicU64::new(0),
    res_bailed_layout_change: AtomicU64::new(0),
    res_bailed_tex_flags: AtomicU64::new(0),
    res_bailed_depth_twin: AtomicU64::new(0),
    res_bailed_too_many: AtomicU64::new(0),
    coalesced_dropped: AtomicU64::new(0),
};

/// Recorder counter: reasons a barrier group did not preserve per-resource ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bail {
    Global,
    NullOrUnknown,
    LayoutChange,
    TexFlags,
    DepthTwin,
    TooMany,
}

#[inline]
pub fn note_r2r_dropped_pure(has_zero_sync: bool) {
    TOTALS.r2r_dropped_pure.fetch_add(1, Relaxed);
    if has_zero_sync {
        TOTALS.r2r_dropped_zero_sync.fetch_add(1, Relaxed);
    }
}

#[inline]
pub fn note_resolved(buffer_only: bool) {
    if buffer_only {
        TOTALS.res_resolved_buffer.fetch_add(1, Relaxed);
    } else {
        TOTALS.res_resolved_texture.fetch_add(1, Relaxed);
    }
}

#[inline]
pub fn note_bail(why: Bail) {
    let c = match why {
        Bail::Global => &TOTALS.res_bailed_global,
        Bail::NullOrUnknown => &TOTALS.res_bailed_null_or_unknown,
        Bail::LayoutChange => &TOTALS.res_bailed_layout_change,
        Bail::TexFlags => &TOTALS.res_bailed_tex_flags,
        Bail::DepthTwin => &TOTALS.res_bailed_depth_twin,
        Bail::TooMany => &TOTALS.res_bailed_too_many,
    };
    c.fetch_add(1, Relaxed);
}

#[inline]
pub fn note_coalesced_dropped() {
    TOTALS.coalesced_dropped.fetch_add(1, Relaxed);
}

/// Process counters (`barrier_enhanced_ranges_*`), empty when the switch is off.
pub fn fields() -> Vec<(String, u64)> {
    if !enabled() {
        return Vec::new();
    }
    let d_dup = TOTALS.dropped_dup.load(Relaxed);
    let d_bef = TOTALS.dropped_disjoint_before.load(Relaxed);
    let d_aft = TOTALS.dropped_disjoint_after.load(Relaxed);
    let d_emp = TOTALS.dropped_empty_before_covering.load(Relaxed);
    let d_r2r = TOTALS.r2r_dropped_pure.load(Relaxed);
    vec![
        ("barrier_enhanced_ranges_streams".to_owned(), TOTALS.streams.load(Relaxed)),
        ("barrier_enhanced_ranges_judged".to_owned(), TOTALS.judged.load(Relaxed)),
        ("barrier_enhanced_ranges_dropped_dup".to_owned(), d_dup),
        ("barrier_enhanced_ranges_dropped_disjoint_before".to_owned(), d_bef),
        ("barrier_enhanced_ranges_dropped_disjoint_after".to_owned(), d_aft),
        ("barrier_enhanced_ranges_dropped_empty_before_covering".to_owned(), d_emp),
        ("barrier_enhanced_ranges_dropped_total".to_owned(), d_dup + d_bef + d_aft + d_emp + d_r2r),
        ("barrier_enhanced_ranges_kept_no_fence".to_owned(), TOTALS.kept_no_fence.load(Relaxed)),
        ("barrier_enhanced_ranges_kept_opaque".to_owned(), TOTALS.kept_opaque.load(Relaxed)),
        ("barrier_enhanced_ranges_kept_overlap_before".to_owned(), TOTALS.kept_overlap_before.load(Relaxed)),
        ("barrier_enhanced_ranges_kept_pinned".to_owned(), TOTALS.kept_pinned.load(Relaxed)),
        ("barrier_enhanced_ranges_r2r_dropped_pure".to_owned(), d_r2r),
        ("barrier_enhanced_ranges_r2r_dropped_zero_sync".to_owned(), TOTALS.r2r_dropped_zero_sync.load(Relaxed)),
        ("barrier_enhanced_ranges_res_resolved_buffer".to_owned(), TOTALS.res_resolved_buffer.load(Relaxed)),
        ("barrier_enhanced_ranges_res_resolved_texture".to_owned(), TOTALS.res_resolved_texture.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_global".to_owned(), TOTALS.res_bailed_global.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_null_or_unknown".to_owned(), TOTALS.res_bailed_null_or_unknown.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_layout_change".to_owned(), TOTALS.res_bailed_layout_change.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_tex_flags".to_owned(), TOTALS.res_bailed_tex_flags.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_depth_twin".to_owned(), TOTALS.res_bailed_depth_twin.load(Relaxed)),
        ("barrier_enhanced_ranges_res_bailed_too_many".to_owned(), TOTALS.res_bailed_too_many.load(Relaxed)),
        ("barrier_enhanced_ranges_coalesced_dropped".to_owned(), TOTALS.coalesced_dropped.load(Relaxed)),
    ]
}

#[cfg(test)]
#[path = "tests_enhanced.rs"]
mod tests;
