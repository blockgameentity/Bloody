//! `VICTORY_SHADOW_SCRATCH` (default on, `=0` = old): GPU-scratch shadows survive their edge writes.
//!
//! `fa264909` `CS_ComputeDerivedLightClusters` (40 console instructions, 23,400 x 64 threads) copies a 5.99 MB
//! cluster-mask array `A` (`table0+0xe0`, SRV) through a 12-entry mask table into a 5.99 MB array `B`
//! (`table1+0x20`, UAV): 12 MB of streaming, 4.1 ms while `A` and `B` are host imports read over PCIe and 0.05-0.11 ms
//! while both are VRAM shadows (g14_real 3.91 -> 0.046; w222 last window 0.11 ms/dispatch). The shadows exist and are
//! fine; **what kept them off is the edge policy** (w222, `run-1-1.log`):
//!
//! | time (UTC) | range | event |
//! |---|---|---|
//! | 01:57:03.68 | `B` `0x734e06d210` | edge changed in 183 runs (232 bytes, mask words `4d01`...) > `MAX_RUNS` 64: `went home cause=EdgeWrite ban=true` |
//! | 01:57:08.26 | `A` `0x734dab6a10` | 9th change (40 runs, `5f`/`3f` bit masks), `adopted_before=8` = `_EDGE_MAX`: home, ban |
//! | 01:57:09.35 | `B` | 118 runs: home again; the second ban waits 16 s (`bans.rs`: x4 per strike) |
//! | 01:57:27.9 | `B` | shadowed for the rest of the run (the last window: 0.11 ms) |
//!
//! `B` was a host import from :03.7 to :27.9 and `A` from :08.3 to :14.3: the kernel ran 4.07-4.12 ms/dispatch in every
//! window until :24 and 0.11 ms in the last (`perf gpu` of the run: 2.64 ms/frame, the top GPU cost).
//!
//! **What the changed bytes are.** Not a CPU rewrite of the head and tail edges (`first_at=4`, then 420, 1460 = 4 + 416 k: dword index 1 mod 13,
//! one byte of a mask word changing per run, values `7d 3d 1f 3f 5f 4d 5d`: the cluster bit masks this very kernel family
//! computes; 13 words per cluster = 1 header + 12 masks). Only the first 1,520 and last 528 bytes of the range are edges (the
//! 4 KiB page a neighbour shares); the GPU writes them through a host-addressed view while the shadow serves the rest.
//! Which writer keeps the host address (a table slot the title copied without a restamp, or a list recorded before the shadow and
//! issued after it) is **not proven on the CPU**; the host edge holds the *newest* mask, the shadow the one before (`new=3d00
//! shadow=7d01`), so adopting the host's changed bytes (what `edge.rs` does) is the right direction for GPU scratch. The 8-adoption
//! and 64-run caps of `edge.rs` exist to catch a CPU rewrite of a range the CPU owns (w137: `guest-26` clearing 2 MiB scratch);
//! they are wrong for a range only a named GPU kernel writes.
//!
//! **The change.** A dispatch of a kernel in `VICTORY_SHADOW_SCRATCH_KERNELS` (default `fa264909`) marks every UAV extent it writes of
//! shadow size (`min_bytes()` ..= `max_bytes()`) as scratch ([`note`], called from `taint::on_dispatch` beside `note_ranges`; one
//! range-set hash probe per call after the first answer of a frame). A shadow made over a marked range takes
//! [`EDGE_MAX`] (4096) adoptions and [`RUNS_MAX`] (4096) runs per change instead of 8 and 64 (`VICTORY_SHADOW_SCRATCH_EDGE_MAX`,
//! `..._RUNS`). Nothing else changes: a CPU fault in the trapped interior, a straddling view, a remap and a hard ban still send the
//! shadow home exactly as before, the adoption still writes exactly the changed runs, and a range no listed kernel writes keeps 8 / 64.
//! Cost of an adoption: one small transfer-queue upload per 250 ms tick that saw a change.
//!
//! Known price (same as `edge.rs`): a GPU store through the host edge that equals the baseline is invisible, and a consumer that
//! reads those edge bytes through the shadow in the tick before they are adopted sees the previous frame's mask (the first ~29 and last ~10
//! clusters of the grid, one tick at most).

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use parking_lot::RwLock;
use rustc_hash::FxHashSet;

use crate::phys::note_repeat::Repeat;

/// Adoptions a scratch shadow takes before it is called CPU-written (`VICTORY_SHADOW_SCRATCH_EDGE_MAX`).
pub(super) const EDGE_MAX: u64 = 4096;
/// Runs one change of a scratch shadow's edges may have and still be adopted (`VICTORY_SHADOW_SCRATCH_RUNS`).
pub(super) const RUNS_MAX: usize = 4096;
/// Most marked ranges kept.
const MARKS_MAX: usize = 256;

/// Program hash prefixes of the scratch writers when the variable is not set.
const DEFAULT_KERNELS: &str = "fa264909";

/// Whether the preset applies (`VICTORY_SHADOW_SCRATCH` not `0`, shadows on, not unified memory).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = |n: &str| std::env::var_os(n).is_some_and(|v| v == "0");
        let on = !off("VICTORY_SHADOW_SCRATCH") && !off("VICTORY_VRAM_SHADOW");
        if on && !crate::devmem::unified_memory() {
            tracing::info!(kernels = %kernels().join(","), "VICTORY_SHADOW_SCRATCH: shadows over the ranges these programs write keep their edge adoptions (=0: off)");
        }
        on
    }) && !crate::devmem::unified_memory()
}

pub(super) fn parse_kernels(v: Option<&str>) -> Vec<String> {
    v.unwrap_or(DEFAULT_KERNELS).split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()
}

pub(crate) fn kernels() -> &'static [String] {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| parse_kernels(std::env::var("VICTORY_SHADOW_SCRATCH_KERNELS").ok().as_deref()))
}

fn env_num(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// `(adoption cap, runs cap)` of a shadow: its own, or the scratch values when `scratch` (and the preset) say so.
pub(super) fn limits(scratch: bool, cap: u64, runs: usize) -> (u64, usize) {
    static V: OnceLock<(u64, usize)> = OnceLock::new();
    let s = *V.get_or_init(|| {
        (env_num("VICTORY_SHADOW_SCRATCH_EDGE_MAX").unwrap_or(EDGE_MAX), env_num("VICTORY_SHADOW_SCRATCH_RUNS").map_or(RUNS_MAX, |n| n as usize))
    });
    limits_with(scratch, cap, runs, s)
}

pub(super) fn limits_with(scratch: bool, cap: u64, runs: usize, scratch_limits: (u64, usize)) -> (u64, usize) {
    if scratch { (cap.max(scratch_limits.0), runs.max(scratch_limits.1)) } else { (cap, runs) }
}

static MARKS: RwLock<Option<FxHashSet<(u64, u64)>>> = RwLock::new(None);
static C_MARKED: AtomicU64 = AtomicU64::new(0);
static C_SHADOWS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Per-thread snapshot of `MARKS` (`(C_MARKED gen, marks)`): `MARKS` is append-only and capped at `MARKS_MAX`.
    static LOCAL_MARKS: RefCell<(u64, FxHashSet<(u64, u64)>)> = RefCell::new((0, FxHashSet::default()));
}

/// Runs `f` with this thread's up-to-date snapshot of `MARKS` without touching the global `RwLock` once synced.
fn with_marks<R>(mark_gen: u64, f: impl FnOnce(&FxHashSet<(u64, u64)>) -> R) -> R {
    LOCAL_MARKS.with(|lm| {
        let mut lm = lm.borrow_mut();
        if lm.0 != mark_gen {
            let g = MARKS.read();
            let new_gen = C_MARKED.load(Acquire);
            lm.1.clear();
            if let Some(m) = g.as_ref() {
                lm.1.extend(m.iter().copied());
            }
            lm.0 = new_gen;
        }
        f(&lm.1)
    })
}

/// Whether `(start, len)` was marked as a scratch range.
pub(crate) fn is_marked(start: u64, len: u64) -> bool {
    let mark_gen = C_MARKED.load(Acquire);
    mark_gen != 0 && with_marks(mark_gen, |m| m.contains(&(start, len)))
}

/// Whether a shadow made now over `(start, len)` is scratch (counted once per shadow).
pub(super) fn claim(start: u64, len: u64) -> bool {
    let on = enabled() && is_marked(start, len);
    if on {
        C_SHADOWS.fetch_add(1, Relaxed);
    }
    on
}

pub(super) fn mark(start: u64, len: u64) -> bool {
    let mut g = MARKS.write();
    let m = g.get_or_insert_with(FxHashSet::default);
    if m.len() >= MARKS_MAX || !m.insert((start, len)) {
        return false;
    }
    C_MARKED.fetch_add(1, Release);
    true
}

/// Tests: no mark (they are bounded).
#[cfg(test)]
pub(super) fn test_reset() {
    let mut g = MARKS.write();
    *g = None;
    C_MARKED.fetch_add(1, Release);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.scratch.marked".into(), C_MARKED.load(Relaxed)));
    out.push(("vram_shadow.scratch.shadows".into(), C_SHADOWS.load(Relaxed)));
    audit_counts(out);
}

thread_local! {
    /// Range sets of a dispatch of another program, answered this frame.
    static OTHER: Repeat = const { Repeat::new() };
}

/// A dispatch of `list` writes `ranges`: when its program is a scratch writer, every shadow-sized range of it is marked.
pub(crate) fn note(list: usize, ranges: &[(u64, u64)]) {
    if ranges.is_empty() || !enabled() {
        return;
    }
    let cfg = super::range_cfg();
    note_with(list, ranges, cfg.min_bytes, cfg.max_bytes, None);
}

/// [`note`] with caller-loaded `enabled` check, `(lo, hi)` bounds, and optional pre-fetched bound program
/// (`Some(bound)` skips re-reading the list's shader; `None` looks it up when needed). `true`: it did nothing, and would not for these
/// ranges and this program however often it is asked (marks are never taken back). An answer of [`OTHER`] is `false`: it names the list, not
/// the program.
pub(super) fn note_with(list: usize, ranges: &[(u64, u64)], lo: u64, hi: u64, program: Option<Option<&std::sync::Arc<str>>>) -> bool {
    if ranges.is_empty() || !enabled() {
        return true;
    }
    let filter = kernels();
    if filter.is_empty() {
        return true;
    }
    let mark_gen = C_MARKED.load(Acquire);
    let mut todo = [(0u64, 0u64); 8];
    let mut n = 0;
    if mark_gen == 0 {
        for &(start, len) in ranges {
            if start >= 0x10000 && len >= lo && len <= hi {
                todo[n] = (start, len);
                n += 1;
                if n == todo.len() {
                    break;
                }
            }
        }
    } else if ranges.iter().any(|&(start, len)| start >= 0x10000 && len >= lo && len <= hi) {
        with_marks(mark_gen, |m| {
            for &(start, len) in ranges {
                if start >= 0x10000 && len >= lo && len <= hi && !m.contains(&(start, len)) {
                    todo[n] = (start, len);
                    n += 1;
                    if n == todo.len() {
                        break;
                    }
                }
            }
        });
    }
    if n == 0 {
        return true;
    }
    let todo = &todo[..n];
    // The list is part of the key: another program's dispatch of the same ranges must not answer for this one.
    let (key, epoch) = (Repeat::key(todo) ^ (list as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, crate::frame::current());
    if OTHER.with(|r| r.seen(key, epoch)) {
        return false;
    }
    let matched = match program {
        Some(bound) => bound.is_some_and(|h| filter.iter().any(|k| h.starts_with(k))),
        None => crate::indirect_audit::matching_compute(list, filter, false).is_some(),
    };
    if !matched {
        OTHER.with(|r| r.remember(key, epoch));
        return true;
    }
    for &(start, len) in todo {
        mark(start, len);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_kernel_is_the_light_cluster_program() {
        assert_eq!(parse_kernels(None), vec!["fa264909".to_string()]);
        assert_eq!(parse_kernels(Some(" FA264909, ,b2c93c42")), vec!["fa264909".to_string(), "b2c93c42".into()]);
        assert!(parse_kernels(Some("")).is_empty());
    }

    #[test]
    fn a_scratch_shadow_gets_the_larger_caps_and_never_less_than_its_own() {
        let s = (EDGE_MAX, RUNS_MAX);
        assert_eq!(limits_with(false, 8, 64, s), (8, 64));
        assert_eq!(limits_with(true, 8, 64, s), (4096, 4096));
        // An explicit larger base value stays; the scratch values only raise.
        assert_eq!(limits_with(true, 10_000, 9_000, s), (10_000, 9_000));
        assert_eq!(limits_with(true, 8, 64, (1, 1)), (8, 64));
    }

    #[test]
    fn marks_are_exact_ranges_and_bounded() {
        let base = 0x7000_0000_0000u64;
        assert!(!is_marked(base, 5_990_400));
        assert!(mark(base, 5_990_400));
        assert!(!mark(base, 5_990_400), "already marked");
        assert!(is_marked(base, 5_990_400));
        assert!(!is_marked(base, 5_990_401), "a range of another length is another range");
        assert!(!is_marked(base + 16, 5_990_400));
        for i in 0..2 * MARKS_MAX as u64 {
            mark(base + 0x100_0000 + i * 0x1000, 1 << 20);
        }
        assert!(MARKS.read().as_ref().unwrap().len() <= MARKS_MAX);
    }
}

#[cfg(test)]
mod tests_note {
    use super::*;

    const LIST_SCRATCH: usize = 0x5c4a_7c01;
    const LIST_OTHER: usize = 0x5c4a_7c02;

    #[test]
    fn a_dispatch_of_the_listed_program_marks_its_big_ranges_and_another_program_does_not() {
        if !enabled() {
            return; // VICTORY_SHADOW_SCRATCH=0 / VICTORY_VRAM_SHADOW=0 in the environment
        }
        crate::indirect_audit::note_compute_pipeline(LIST_SCRATCH, "fa264909039d99a6", true);
        crate::indirect_audit::note_compute_pipeline(LIST_OTHER, "151fe94a551b2bbe", true);
        let (a, b, c, small) = (0x7e00_0000_0000u64, 0x7e00_0100_0000u64, 0x7e00_0200_0000u64, 0x7e00_0300_0000u64);
        let ranges = [(a, 5_990_400), (b, 5_990_400), (small, 3072), (c, 187_200)];
        // Another program: nothing marked, and asking again in the same frame answers from the memo.
        note(LIST_OTHER, &ranges);
        note(LIST_OTHER, &ranges);
        assert!(!is_marked(a, 5_990_400) && !is_marked(b, 5_990_400));
        note(LIST_SCRATCH, &ranges);
        assert!(is_marked(a, 5_990_400) && is_marked(b, 5_990_400), "both 5.99 MB UAVs");
        assert!(!is_marked(small, 3072), "a 3 KiB range is not a large shadow's");
        assert!(claim(a, 5_990_400) && !claim(a, 5_990_401));
    }

    #[test]
    fn only_an_answer_that_names_the_program_is_final() {
        if !enabled() {
            return;
        }
        let (list, other) = (LIST_SCRATCH + 16, LIST_OTHER + 16);
        crate::indirect_audit::note_compute_pipeline(list, "fa264909039d99a6", true);
        crate::indirect_audit::note_compute_pipeline(other, "151fe94a551b2bbe", true);
        let r = [(0x7e30_0000_0000u64, 5_990_400u64)];
        let note = |l| note_with(l, &r, 256 << 10, 64 << 20, None);
        assert!(note(other), "the program was asked");
        assert!(!note(other), "the memo was: it would say the same after a rebind of the list");
        assert!(!note(list), "it marked");
        assert!(note(list) && note(other), "marked for good");
    }

    #[test]
    fn note_with_uses_prefetched_program_instead_of_rereading_list() {
        if !enabled() {
            return;
        }
        let list = LIST_SCRATCH + 24;
        let r1 = [(0x7e31_0000_0000u64, 5_990_400u64)];
        let r2 = [(0x7e31_0100_0000u64, 5_990_400u64)];
        let scratch_prog: std::sync::Arc<str> = std::sync::Arc::from("fa264909039d99a6");
        let other_prog: std::sync::Arc<str> = std::sync::Arc::from("151fe94a551b2bbe");

        // List is bound to an unlisted program, but caller passes the scratch program: must treat as scratch (not quiet).
        crate::indirect_audit::note_compute_pipeline(list, "151fe94a551b2bbe", true);
        assert!(!note_with(list, &r1, 256 << 10, 64 << 20, Some(Some(&scratch_prog))));

        // List is bound to the scratch program, but caller passes an unlisted program: must treat as unlisted (quiet).
        crate::indirect_audit::note_compute_pipeline(list, "fa264909039d99a6", true);
        assert!(note_with(list, &r2, 256 << 10, 64 << 20, Some(Some(&other_prog))));
    }

    #[test]
    fn a_range_below_the_shadow_minimum_or_above_the_maximum_is_never_marked() {
        if !enabled() {
            return;
        }
        let list = LIST_SCRATCH + 8;
        crate::indirect_audit::note_compute_pipeline(list, "fa264909039d99a6", true);
        let (big, tiny) = (0x7e10_0000_0000u64, 0x7e10_1000_0000u64);
        note(list, &[(tiny, 4096), (big, 1 << 40), (0x8000, 5_990_400)]);
        assert!(!is_marked(tiny, 4096) && !is_marked(big, 1 << 40) && !is_marked(0x8000, 5_990_400));
    }

    #[test]
    fn cross_thread_marks_become_visible_via_local_cache() {
        let base = 0x7e20_0000_0000u64;
        assert!(!is_marked(base, 1 << 20));
        // Mark from another thread and verify our already-initialized LOCAL_MARKS picks it up.
        let (target, inserted) = std::thread::spawn(move || {
            if mark(base, 1 << 20) {
                ((base, 1 << 20), true)
            } else {
                // Another test already filled MARKS to MARKS_MAX: verify sync against an existing entry.
                let existing = *MARKS.read().as_ref().unwrap().iter().next().unwrap();
                (existing, false)
            }
        })
        .join()
        .unwrap();
        assert!(is_marked(target.0, target.1), "inserted={inserted}");
        assert!(!is_marked(base + 4096, 1 << 20));
    }
}

/// Whether any range was marked yet (one load: the per-dispatch audit's first test).
pub(crate) fn any_marked() -> bool {
    C_MARKED.load(Relaxed) != 0
}

// ---- what a dispatch's table slots held (`list/roots/scratch_audit.rs`) ----

/// What one marked range's table slot was stamped with, against the shadow and the import table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stamped {
    /// The shadow's own device address: the dispatch reads VRAM.
    Served,
    /// No live shadow over exactly this range (one went home, or none was made yet).
    NoShadow,
    /// The slot holds another address and the import table no longer answers the shadow at `host` either:
    /// the window was overwritten (`resource/window_check.rs`).
    HostTable,
    /// The slot holds another address while the import table answers the shadow: a stale stamp (a cache, a copied slot).
    HostStale,
}

/// `stamped`: the address in the slot; `live`: a live shadow's first byte; `table`: the import table's answer for `host`.
pub(crate) fn classify(stamped: u64, live: Option<u64>, table: u64) -> Stamped {
    match live {
        None => Stamped::NoShadow,
        Some(l) if stamped == l => Stamped::Served,
        Some(l) if table != l => Stamped::HostTable,
        Some(_) => Stamped::HostStale,
    }
}

static C_SERVED: AtomicU64 = AtomicU64::new(0);
static C_NO_SHADOW: AtomicU64 = AtomicU64::new(0);
static C_HOST_TABLE: AtomicU64 = AtomicU64::new(0);
static C_HOST_STALE: AtomicU64 = AtomicU64::new(0);
static C_AUDITED: AtomicU64 = AtomicU64::new(0);

/// Counts one audited slot; `true` when it was not served and the caller may log it.
pub(crate) fn tally(c: Stamped) -> bool {
    let (n, served) = match c {
        Stamped::Served => (&C_SERVED, true),
        Stamped::NoShadow => (&C_NO_SHADOW, false),
        Stamped::HostTable => (&C_HOST_TABLE, false),
        Stamped::HostStale => (&C_HOST_STALE, false),
    };
    C_AUDITED.fetch_add(1, Relaxed);
    n.fetch_add(1, Relaxed) < 12 && !served
}

pub(super) fn audit_counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("audited", &C_AUDITED),
        ("served", &C_SERVED),
        ("host", &C_HOST_TABLE),
        ("host_stale", &C_HOST_STALE),
        ("no_shadow", &C_NO_SHADOW),
    ] {
        out.push((format!("vram_shadow.scratch.{n}"), v.load(Relaxed)));
    }
}

/// The first byte of the live shadow over exactly `start..start+len` (any size).
pub(crate) fn live_device(start: u64, len: u64) -> Option<u64> {
    let (plan, id) = super::PUBLISHED.load().at(start)?;
    if plan.start != start || plan.len() != len {
        return None;
    }
    let sh = super::shadow(id)?;
    sh.life.is_live().then(|| sh.buf.first())
}
