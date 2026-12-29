//! `VICTORY_VRAM_SHADOW` (default on since w137: 10.5 fps / GPU 77 ms vs plain 8.3-9.4 / 88-91 ms; `=0` = off): a GPU-written byte range of title memory served from its own
//! device-local buffer, whatever 64 KiB page seams it has.
//!
//! **The case.** `CS_Primary_GatherCopy`'s 6 MiB UAV, `fa264909`'s LightClusters UAV and every other
//! GPU-written view start unaligned inside a title arena. The 64 KiB page holding the start (and the one
//! holding the end) is shared with an allocation the CPU writes, so a tile of it cools and the whole view
//! stays a host import read and written over PCIe (`eed314ce` 27.4 ms against 0.007 ms in VRAM; `g14_real`
//! `fa264909` 3.9 ms against 0.046 ms). Binding host memory into the sparse window does not work on this
//! driver (G15), and the CPU-bound-page route (`VICTORY_VRAM_TILES_HOSTBIND`) keeps the seam page on PCIe.
//!
//! **The rule.** A shadow is a byte range `[start, end)`, not a set of pages. Its buffer holds every byte of
//! the range; the title's own pages behind it are stale while it lives. Every device-address resolution of a
//! title address inside the range answers the shadow (`resource::devmem_publish` puts the window into the
//! import table over the host import, byte-exact: descriptor stamps, root pointers, vertex/index/indirect
//! binds, the pointer guard's table all see it). The neighbour bytes on the seam page stay in host memory.
//!
//! **Coherence** (`coherence.rs`, `model.rs`): the whole 4 KiB pages inside the range are `PROT_NONE`, so a
//! CPU touch faults and the shadow goes home (retract the window, wait for the GPU, read the bytes back into
//! the backing, unprotect). The under-4 KiB edges of the range share a page with CPU-written neighbours and
//! cannot be trapped: their host copy is overwritten with a poison at creation and compared once a tick, so a
//! CPU store of any value is seen (lag: one tick) and sends the shadow home keeping the CPU's bytes. A CPU
//! *read* of an edge byte returns the poison and is not seen: the one hole, counted by nothing. Creation
//! needs the GPU idle (`Mover::wait_gpu`), the range physical pages, no tile and no texture on it.
//!
//! **Edge adoption (w138, `edge.rs`, `VICTORY_VRAM_SHADOW_EDGE=adopt` default, `home`/`0` = the rule above).** A changed edge no longer
//! sends the shadow home with a ban (w137 side 1: both of `fa264909`'s 6 MB UAVs, banned for the run): the changed bytes go into
//! the shadow, the baseline follows the host (`_EDGE_MAX`, 8 adoptions per shadow, then home). Every change is reported once
//! (`edge bytes changed in the host copy`: runs, old/new bytes, how many equal the shadow's own, a shadow on the same page, age) and
//! counted (`vram_shadow.edge.*`). `VICTORY_VRAM_SHADOW_MEDIUM` (default on, `=0` off): with SMALL and an explicit `_SMALL_KERNELS`
//! list, ranges of 16 KiB up to `_MIN_KIB` that are above `_SMALL_MAX_KIB` (`fa264909`'s 183 KiB UAV) are shadowed as large ones.
//!
//! **Bans end (w140, `bans.rs`, `VICTORY_VRAM_SHADOW_RETRY=0` = for the run).** A range the CPU stored into or whose edge it rewrote was banned for the
//! run (w138 side 0: `CS_Primary_GatherCopy`'s 6 MiB UAV, 8.6 ms/frame for 50 s). A ban now ends after `_RETRY_MS` (4000), x4 per further ban (a
//! store counts twice), for the run after `_RETRY_MAX` (4) strikes; a copy that cannot finish stays banned. The retry is the candidate list
//! as before: a range some dispatch still writes in `_MIN_HITS` distinct frames is proposed again.
//!
//! **Trap counts are released once (w141, `hold.rs`, `VICTORY_SHADOW_TRAP_ONCE=0` = old).** An overtaken creation gave its pages back once per
//! touching thread plus once for the creator; the trap counts are per 2 MiB bucket and floor at 0, so the extra releases took other holders'
//! counts (tile granules, a neighbouring shadow) and a later title write to their `PROT_NONE` page was an unhandled access violation
//! (`vcruntime140.dll` memcpy crashes of w140, w143, w146). `vram_shadow.trap_redundant_releases` counts the releases that were no-ops.
//!
//! **Small ranges** (`VICTORY_VRAM_SHADOW_SMALL=1`, off): a view of 1 KiB..32 KiB (`_SMALL_MIN`, `_SMALL_MAX_KIB`) has no
//! whole 4 KiB page to trap, and its page is the CPU's constants arena (`fa264909` 3072 B UAV: 4.1 of its 4.2 ms;
//! `CS_Primary_GatherCopy` 2.5-3.5 KiB UAVs). Nothing is trapped and nothing is poisoned: the host bytes are the
//! baseline of the once-a-tick compare (a CPU store sends the shadow home, CPU bytes kept, range banned) and the
//! tick copies the shadow into the host every `_SMALL_REFRESH` (4) ticks, so a CPU or telemetry read sees data at
//! most ~1 s old, never poison. Known holes, both on GPU scratch the CPU does not touch: a CPU store of the value
//! the host already holds since the last refresh is invisible, and a store racing the refresh is lost.
//! `_SMALL_KERNELS=hash,..` restricts which programs propose ranges, `_SMALL_CAP` (64) the live count. A view
//! straddling a small shadow sends it home; the second time bans it.
//!
//! **Stalls and races (w106, w122).** `=1` died twice: w106 with a SIGSEGV in our own code 0.04 s after the shadow over
//! that address went home (a thread parked on a trapped page was answered after the demotion: `recent.rs` now answers
//! "retry"), w122 on the title's 30 s hang watchdog at the world's first frame with the GPU and every fault service
//! thread idle (cause not read from that log). The waits that can block are bounded and named: a service thread gives up
//! on the gate after `_GATE_MS` (3000), a demotion defers its import-table retract after `_RETRACT_MS` (50), both GPU
//! waits give up after `_GPU_WAIT_MS` (5000), and `watch.rs` logs every operation open for `_SLOW_MS` (1000) with its
//! thread, phase and range (`a shadow operation is still waiting`; counters `vram_shadow.slow_waits`, `gate_timeouts`,
//! `gpu_wait_timeouts`, `faults_retried_after_home`).
//!
//! **w131 side 3 (the stall, fixed in `home.rs`).** The 174 MiB command-chunk span `0xf5200000` was a candidate (a
//! dispatch's UAV extent is the whole buffer, not the bytes it writes); a job thread wrote it 0.1 s after the pages
//! were trapped, waited out the creation (GPU idle + upload), then a 174 MiB readback of unchanged bytes held it past the
//! title's 30 s watchdog. Now: a touch during `Creating` aborts the creation (no gate wait, no readback); a readback is
//! on its own thread and abandoned after `_HOME_MS` (4000); the copy in is bounded by `_FILL_MS` (4000);
//! `screen.rs` refuses a range the tile books show the CPU writing (`_CPU_SCREEN=0` = off); `_MAX_MIB` fell 256 -> 64
//! (every shadow that was worth having in w131 was <= 12.6 MiB).
//!
//! Counters `vram_shadow.*` (`aborted_creations`, `abandoned`, `refused_cpu_written` are new). Knobs:
//! `VICTORY_VRAM_SHADOW_MIN_KIB` (256), `_MAX_MIB` (64), `_BUDGET_MIB` (a 16th of the card's memory, at most 1024: `budget.rs`), `_MIN_HITS` (2), `_DELAY_MS` (1500),
//! `_HOME_MS` (4000, 0 = unbounded), `_FILL_MS` (4000), `_CPU_SCREEN` (1), `_CENSUS_MS` (3000: the thread census of a stuck op).

mod bans;
mod batch;
mod cands;
mod cands_large;
pub(crate) mod large_move;
mod budget;
mod calm;
mod coherence;
pub(crate) mod counters;
mod edge;
mod device;
mod gpu_wait;
mod hold;
mod home;
mod life;
mod making;
pub(crate) mod named;
mod places;
mod plan;
pub(crate) mod quiet;
pub(crate) mod raybin;
mod recent;
mod refresh;
pub(crate) mod audit;
mod admit;
pub(crate) mod args;
pub(crate) mod scratch;
mod screen;
pub(crate) mod seal;
mod standing;
pub(crate) mod steady;
mod table;
pub(in crate::phys) mod tiled;
mod together;
mod verdict;
mod watch;
mod read_back;
mod wide;
mod wchan;
mod window;
#[cfg(test)]
mod model;
#[cfg(test)]
mod tests_edge;
#[cfg(test)]
mod tests_gather;
#[cfg(test)]
mod tests_group;
#[cfg(test)]
mod tests_model;
#[cfg(test)]
mod tests_orphan;
#[cfg(test)]
mod tests_small;
#[cfg(test)]
mod tests_window;
#[cfg(test)]
mod tests_scratch_window;
#[cfg(test)]
mod tests_edge_ban;
#[cfg(test)]
mod tests_arming;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, OnceLock};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_devmem::park::Fault;

use admit::{Kernel, Made, kernel_kind};
use budget::budget;
use coherence::Cause;
use life::Shadow;
use plan::Cover;
use table::Snapshot;

mod knobs;
mod no_hitch;
pub(crate) use knobs::enabled;
pub(super) use knobs::{min_hits, small_cap, small_enabled, small_max, small_min, small_refresh_ticks};
use knobs::{MIN_PAGES, delay_ms, is_medium_len, is_small_len, kernel_allowed, knob, max_bytes, medium_kernels, min_bytes, small_kernels, small_only};
mod noted_slots;
mod notes;
pub(crate) use notes::{note_dispatch, note_dispatch_after_ring, note_dispatch_quiet};
pub(super) use notes::{RangeCfg, range_cfg};
use notes::{CANDS, Cand, Cands, SEEN_CLEARS, propose, ripe};
#[cfg(test)]
use notes::note_dispatch_now;
#[cfg(test)]
use notes::kernel_filter_matters;

/// The live shadows by id, the ranges that may not be shadowed again, and the bytes held.
#[derive(Default)]
struct Reg {
    by_id: HashMap<u64, Arc<Shadow>>,
    banned: bans::Bans,
    bytes: u64,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(Default::default);
/// The ranges of `REG`, for lock-free lookups. Written under `REG`.
static PUBLISHED: LazyLock<ArcSwap<Snapshot>> = LazyLock::new(|| ArcSwap::from_pointee(Snapshot::default()));
static PUB_SEQ: AtomicU64 = AtomicU64::new(0);
static PUB_DONE_SEQ: AtomicU64 = AtomicU64::new(0);
static TRAPPED_EYTZ: LazyLock<ArcSwap<(u64, victory_blood::range_scan::EytzRanges)>> =
    LazyLock::new(|| ArcSwap::from_pointee((u64::MAX, victory_blood::range_scan::EytzRanges::default())));
static LIVE: AtomicU64 = AtomicU64::new(0);
static SHADOW_MIN_VA: AtomicU64 = AtomicU64::new(u64::MAX);
static SHADOW_MAX_VA: AtomicU64 = AtomicU64::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Generation counter started before a shadow snapshot publish (matches `pub_done_seq()` when quiescent).
#[inline]
pub(crate) fn pub_seq() -> u64 {
    PUB_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// Generation counter stored after `PUBLISHED` finishes updating.
#[inline]
pub(crate) fn pub_done_seq() -> u64 {
    PUB_DONE_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
fn may_overlap(start: u64, len: u64) -> bool {
    if LIVE.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let end = start.saturating_add(len.max(1));
    let min_va = SHADOW_MIN_VA.load(std::sync::atomic::Ordering::Acquire);
    let max_va = SHADOW_MAX_VA.load(std::sync::atomic::Ordering::Acquire);
    end > min_va && start < max_va
}

/// Adds a shadow over `start..start + len` to the published table, with no memory behind it.
#[cfg(test)]
pub(crate) fn publish_for_test(start: u64, len: u64) {
    let _reg = REG.lock();
    let snap = PUBLISHED.load().as_ref().clone();
    let id = snap.len() as u64 + 1;
    publish(snap.with(plan::Plan::of(start, len, 4096, 1 << 30, 1).expect("a plan"), id).expect("no overlap"));
}

/// Replaces the published snapshot (the caller holds `REG`).
fn publish(snap: Snapshot) {
    use std::sync::atomic::Ordering::{AcqRel, Release};
    let all = snap.overlapping(0, u64::MAX);
    let new_min = all.first().map_or(u64::MAX, |(p, _)| p.start);
    let new_max = all.iter().map(|(p, _)| p.end).max().unwrap_or(0);
    let seq = PUB_SEQ.fetch_add(1, AcqRel).wrapping_add(1);
    SHADOW_MIN_VA.fetch_min(new_min, Release);
    SHADOW_MAX_VA.fetch_max(new_max, Release);
    if crate::resource::range_blood::enabled() {
        let eytz = victory_blood::range_scan::EytzRanges::from_spans(snap.trapped_spans());
        TRAPPED_EYTZ.store(Arc::new((seq, eytz)));
    }
    LIVE.store(snap.len() as u64, Release);
    PUBLISHED.store(Arc::new(snap));
    SHADOW_MIN_VA.store(new_min, Release);
    SHADOW_MAX_VA.store(new_max, Release);
    PUB_DONE_SEQ.store(seq, Release);
}

// ---- counters ----
static C_CANDIDATES: AtomicU64 = AtomicU64::new(0);
static C_CREATED: AtomicU64 = AtomicU64::new(0);
static C_REFUSED: AtomicU64 = AtomicU64::new(0);
static C_FAILED: AtomicU64 = AtomicU64::new(0);
static C_BYTES_UP: AtomicU64 = AtomicU64::new(0);
static C_BYTES_BACK: AtomicU64 = AtomicU64::new(0);
static C_DEMOTED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static C_FAULTS_TITLE: AtomicU64 = AtomicU64::new(0);
static C_FAULTS_OURS: AtomicU64 = AtomicU64::new(0);
static C_EDGE_CHECKS: AtomicU64 = AtomicU64::new(0);
static C_BACKING_UPLOADS: AtomicU64 = AtomicU64::new(0);
static C_LOST: AtomicU64 = AtomicU64::new(0);
static C_SMALL_CREATED: AtomicU64 = AtomicU64::new(0);
static C_SMALL_REFRESHES: AtomicU64 = AtomicU64::new(0);
static C_ABORTED: AtomicU64 = AtomicU64::new(0);
static C_ABANDONED: AtomicU64 = AtomicU64::new(0);
static C_REFUSED_CPU: AtomicU64 = AtomicU64::new(0);
static C_EDGE_BAN: AtomicU64 = AtomicU64::new(0);

fn counts(out: &mut Vec<(String, u64)>) {
    let reg = REG.lock();
    out.push(("vram_shadow.live".into(), reg.by_id.len() as u64));
    out.push(("vram_shadow.live_bytes".into(), reg.bytes));
    let now = bans::now_ms();
    out.push(("vram_shadow.banned".into(), reg.banned.live(now) as u64));
    out.push(("vram_shadow.ban_lifted".into(), reg.banned.lifted(now) as u64));
    out.push(("vram_shadow.ban_retried".into(), reg.banned.retried));
    drop(reg);
    for (n, v) in [
        ("candidates", &C_CANDIDATES),
        ("created", &C_CREATED),
        ("refused", &C_REFUSED),
        ("failed", &C_FAILED),
        ("upload_bytes", &C_BYTES_UP),
        ("readback_bytes", &C_BYTES_BACK),
        ("faults_by_title", &C_FAULTS_TITLE),
        ("faults_by_us", &C_FAULTS_OURS),
        ("edge_checks", &C_EDGE_CHECKS),
        ("backing_uploads", &C_BACKING_UPLOADS),
        ("lost", &C_LOST),
        ("small_created", &C_SMALL_CREATED),
        ("small_refreshes", &C_SMALL_REFRESHES),
        ("aborted_creations", &C_ABORTED),
        ("abandoned", &C_ABANDONED),
        ("refused_cpu_written", &C_REFUSED_CPU),
        ("edge_ban_tolerated", &C_EDGE_BAN),
    ] {
        out.push((format!("vram_shadow.{n}"), v.load(Relaxed)));
    }
    for (n, v) in ["cpu_read", "cpu_write", "edge_write", "straddle", "remap"].iter().zip(&C_DEMOTED) {
        out.push((format!("vram_shadow.demoted.{n}"), v.load(Relaxed)));
    }
    verdict::counts(out);
    edge::counts(out);
    scratch::counts(out);
    window::counts(out);
    audit::counts(out);
    watch::counts(out);
    gpu_wait::counts(out);
    calm::counts(out);
    named::counts(out);
    standing::counts(out);
    steady::counts(out);
    quiet::counts(out);
    seal::counts(out);
    batch::counts(out);
    large_move::counts(out);
    args::counts(out);
    wide::counts(out);
    recent::counts(out);
    tiled::counts(out);
    no_hitch::counts(out);
    out.push(("vram_shadow.trap_redundant_releases".into(), hold::C_REDUNDANT.load(Relaxed)));
}

// ---- candidates: the exact buffer extents a dispatch writes ----

/// Tests: the trapped-page plan a large range gets under the configured limits, as `(start, end)`.
#[cfg(test)]
pub(crate) fn plan_of_ring(start: u64, len: u64) -> Option<(u64, u64)> {
    let cfg = range_cfg();
    let plan = plan::Plan::of(start, len, cfg.min_bytes, cfg.max_bytes, MIN_PAGES).ok()?;
    (cfg.is_candidate_len(len) && plan.edges().is_empty()).then_some((plan.start, plan.end))
}

// ---- hooks ----

/// Whether the 64 KiB page at `va` must stay off the tile promoter: a shadow's bytes touch its granule (a tile
/// of an edge granule would answer the view's edge bytes before the shadow's window does).
#[inline]
pub(crate) fn keep_off_tiles(va: u64) -> bool {
    let g = va / GRANULE;
    may_overlap(g * GRANULE, GRANULE) && PUBLISHED.load().owns_granule(g, GRANULE)
}

/// Whether a live shadow serves every byte of `[start, start + len)` (the placement census: VRAM).
#[inline]
pub(crate) fn serves(start: u64, len: u64) -> bool {
    #[cfg(test)]
    if large_move::stand_in::serves(start, len, false).is_some() {
        return true;
    }
    may_overlap(start, len) && PUBLISHED.load().cover(start, len).0 == Cover::Inside
}

/// Why [`serves`] refused `[start, start + len)` (the placement census; reads only).
pub(crate) fn why_not_serving(start: u64, len: u64) -> &'static str {
    match PUBLISHED.load().cover(start, len).0 {
        Cover::Inside => "shadowed_since",
        Cover::Straddles => "straddles",
        Cover::Outside => match REG.lock().banned.blocks(start, start.saturating_add(len), bans::now_ms()) {
            true => "banned",
            false => "no_shadow",
        },
    }
}

/// Whether a live shadow serves a byte of `[start, start + len)`: the title's memory may not hold its newest bytes.
#[inline]
pub(crate) fn may_hold(start: u64, len: u64) -> bool {
    may_overlap(start, len) && PUBLISHED.load().cover(start, len).0 != Cover::Outside
}

/// The shadow `id`, with `REG` released before the caller goes on. Never write `if let Some(sh) =
/// REG.lock()...` and demote inside: the guard lives through the whole `if let` body and the demotion takes
/// `REG` again to unlist the shadow, a self-deadlock (w132/w133: `guest-19` parked in `Unlist` on a straddle
/// demotion until the title's 30 s watchdog).
fn shadow(id: u64) -> Option<Arc<Shadow>> {
    let reg = REG.lock();
    reg.by_id.get(&id).cloned()
}

struct LocalCheck {
    seq: u64,
    spans: Vec<(u64, u64)>,
}

thread_local! {
    static LOCAL_CHECK: std::cell::RefCell<LocalCheck> = const {
        std::cell::RefCell::new(LocalCheck { seq: u64::MAX, spans: Vec::new() })
    };
}

/// Equivalent to `Snapshot::cover(start, len).0 == Cover::Straddles` over sorted disjoint `(start, end)` spans.
#[inline]
fn straddles_any(spans: &[(u64, u64)], start: u64, len: u64) -> bool {
    let end = start.saturating_add(len.max(1));
    let i = spans.partition_point(|&(_, p_end)| p_end <= start);
    match spans.get(i) {
        Some(&(p_start, p_end)) if p_start < end => !(start >= p_start && end <= p_end),
        _ => false,
    }
}

#[cold]
fn check_view_miss(start: u64, len: u64, seq: u64) {
    use std::sync::atomic::Ordering::Acquire;
    let done = PUB_DONE_SEQ.load(Acquire);
    let snap = PUBLISHED.load();
    let straddles = if done == seq && PUB_SEQ.load(Acquire) == seq {
        let all = snap.overlapping(0, u64::MAX);
        LOCAL_CHECK.with(|lc| {
            let mut lc = lc.borrow_mut();
            lc.spans.clear();
            lc.spans.extend(all.iter().map(|(p, _)| (p.start, p.end)));
            lc.seq = seq;
            straddles_any(&lc.spans, start, len)
        })
    } else {
        let (cover, hit) = snap.cover(start, len);
        cover == Cover::Straddles && hit.is_some()
    };
    drop(snap);
    if straddles {
        demote_straddling(start, len);
    }
}

#[cold]
fn demote_straddling(start: u64, len: u64) {
    for (_, id) in PUBLISHED.load().overlapping(start, len) {
        if let Some(sh) = shadow(id) {
            standing::note(start, len, &sh.plan);
            // w137 side 2: 30 straddles and no line (the demotion log stops at 32): which view undid which shadow?
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 48 {
                tracing::info!(
                    view = format_args!("{start:#x}+{len}"),
                    shadow = format_args!("{:#x}+{}", sh.plan.start, sh.plan.len()),
                    small = sh.plan.is_small(),
                    "VICTORY_VRAM_SHADOW: a view straddles a shadow; the shadow goes home"
                );
            }
            life::demote(&sh, Cause::Straddle, false);
        }
    }
}

/// A view or root `[start, start + len)` is about to be resolved (`keep_whole`): one that has bytes both
/// inside and outside a shadow has no single address, the shadow goes home first.
#[inline]
pub(crate) fn check_view(start: u64, len: u64) {
    if !may_overlap(start, len) {
        return;
    }
    let seq = PUB_SEQ.load(std::sync::atomic::Ordering::Acquire);
    let cached = LOCAL_CHECK.with(|lc| {
        let lc = lc.borrow();
        (lc.seq == seq).then(|| straddles_any(&lc.spans, start, len))
    });
    match cached {
        Some(false) => {}
        Some(true) => demote_straddling(start, len),
        None => check_view_miss(start, len, seq),
    }
}

/// Whether a writer of ours must write `[start, start + len)` through its backing (a trapped page).
#[inline]
pub(crate) fn owns(start: u64, len: u64) -> bool {
    may_overlap(start, len) && PUBLISHED.load().traps_any(start, len)
}

/// `maps::readable_end` for a span: cut before the first trapped page (a host import over one fails).
#[inline]
pub(crate) fn readable_cap(address: u64, end: Option<u64>) -> Option<u64> {
    let end = end?;
    if !may_overlap(address, end.saturating_sub(address)) {
        return Some(end);
    }
    if crate::resource::range_blood::enabled() {
        let seq = PUB_SEQ.load(std::sync::atomic::Ordering::Acquire);
        let snap = TRAPPED_EYTZ.load();
        if snap.0 == seq {
            return Some(snap.1.cap_one(address, end));
        }
    }
    Some(PUBLISHED.load().readable_end(address, end))
}

/// The last resort for a fault nothing answered (`devmem/trap.rs`, after the executor): a shadow over `addr` went home
/// after the thread faulted, so the page is plain memory and the access is retried (`recent.rs`).
pub(crate) fn went_home_recently(addr: u64) -> bool {
    recent::retry(addr).is_some()
}

/// A fault on a trapped page of a shadow: the CPU touched GPU-owned bytes, the shadow goes home.
pub(crate) fn on_fault(addr: u64, held: bool, f: Fault) -> Option<bool> {
    if LIVE.load(Relaxed) == 0 {
        return None;
    }
    let (_, id) = PUBLISHED.load().trapping(addr)?;
    let Some(sh) = REG.lock().by_id.get(&id).cloned() else { return Some(true) };
    let ours = f.rip != 0 && super::vram_fault::place_of(f.rip).0;
    (if ours { &C_FAULTS_OURS } else { &C_FAULTS_TITLE }).fetch_add(1, Relaxed);
    no_hitch::note_store_fault(sh.plan.start, sh.plan.len(), f.write, ours);
    if no_hitch::should_log_fault(&sh.life) {
        life::log_fault(&sh, addr, f, ours);
    }
    life::demote(&sh, Cause::Cpu { write: f.write, ours }, !held);
    Some(true)
}

/// The title mapped other pages at `[start, start + len)`: the bytes are gone, nothing is copied back.
pub(crate) fn on_remapped(start: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    for (_, id) in PUBLISHED.load().overlapping(start, len) {
        if let Some(sh) = shadow(id) {
            life::demote(&sh, Cause::Remap, false);
        }
    }
}

/// Bytes `offset..offset+len` of `backing` were written through the backing (DirectStorage): the shadows
/// over them get them.
pub(crate) fn on_backing_written(backing: u64, offset: u64, len: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let all: Vec<Arc<Shadow>> = REG.lock().by_id.values().cloned().collect();
    for sh in all {
        life::backing_written(&sh, backing, offset, len);
    }
}

fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
}

/// Whether lists recorded before the shadow of `plan` was made were looked at.
fn moves_watched(plan: &plan::Plan) -> bool {
    plan.is_small() || counters::watches_medium(plan.len()) || large_move::watches(plan.len())
}

/// Only a live shadow whose move was watched ([`moves_watched`]) and that holds the whole view is eligible for the late table repair.
pub(crate) fn moved_device(start: u64, len: u64) -> Option<u64> {
    #[cfg(test)]
    if let Some((_, device)) = large_move::stand_in::serves(start, len, true) {
        return Some(device);
    }
    let (plan, id) = PUBLISHED.load().at(start)?;
    if !moves_watched(&plan) || plan.cover(start, len) != Cover::Inside {
        return None;
    }
    let sh = shadow(id)?;
    sh.life.is_live().then(|| sh.buf.first() + (start - plan.start))
}

#[cfg(test)]
mod check_view_cache_tests;
