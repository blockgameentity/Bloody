//! Who reads what the `bvh_skinning` kernels write? The safety net of `VICTORY_SKIP_BVH_SKINNING` (default `auto`).
//!
//! The `bvh_skinning:CSComputeSkinning*Velocity` kernels (w122: 14 ms of 102 ms GPU per frame, every input a
//! host-memory view read over PCIe) write the skinned float3 positions (stride 12, ~37.7 MB) and, through
//! bindless typed UAVs, packed normals that the title hands to `BuildRaytracingAccelerationStructure`. The
//! raster path skins in `ped_skinning_cs:*` (`skin_alloc.rs`) and in the vertex/mesh programs. With ray tracing
//! off nothing builds a BVH, so the kernels are dropped (`pipeline::pc_graphics::skip_bvh_skinning`).
//!
//! That conclusion rests on the title's data flow, which no existing dump covers for every program. This module
//! checks it on the run itself, on census frames (`placement`: one frame in 16, one draw in 8): every
//! `bvh_skinning` dispatch registers its written ranges (the views are resolved before the dispatch is dropped,
//! so a skipped producer still names its output), and every other dispatch or sampled draw is tested against
//! them by the rules of [`crate::bvh_audit_table`]: a range counts until another dispatch writes it, only within
//! [`window`] frames of its producer, only for a *read*, and on [`confirm`] distinct frames. A consumer sets
//! [`consumed`]; in `auto` mode the kernels then run again from the next bind on.
//! `VICTORY_BVH_AUDIT_PRECISE=0` is the first audit (any overlap of any view, at once; w138-w140 tripped in
//! every run within seconds on address reuse).
//! Not covered: vertex/index buffers bound through the input assembler, `CopyBufferRegion` sources and
//! the typed UAVs reached through the resource heap (they are written by the same dispatches as the positions).
//!
//! Counters `bvh_audit.{producer_dispatches,ranges,consumer_dispatches,consumer_draws,checked,consumed}` and, in the
//! precise mode, `reuse_writes` (dispatches that overwrote a range), `stale_reads`, `live_reads`, `pending`
//! (live reads short of the confirmations), `frames` (distinct sighting frames); log lines `bvh-audit|consumer`,
//! `|pending`, `|reuse`, `|stale` (first [`LOGGED`] distinct each). `VICTORY_BVH_AUDIT=1` runs the audit with the
//! kernels left running (`VICTORY_SKIP_BVH_SKINNING=0`): the A/B side that proves "no consumer" with real data.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Once;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::bvh_audit_table::{Audit, Outcome, Read};

/// Distinct events logged per kind.
const LOGGED: usize = 24;

/// Cached classification of a compute shader hash.
const CLASS_CHECK: u8 = 0;
const CLASS_PRODUCER: u8 = 1;
const CLASS_EXEMPT: u8 = 2;

static AUDIT: Mutex<Audit> = Mutex::new(Audit::new(true, 1, 2));
static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
/// Set with `Release` inside `AUDIT.lock()` once any `bvh_skinning` producer adds a range.
/// Non-producers skip `AUDIT.lock()` completely while this is `false`.
static HAS_PRODUCED: AtomicBool = AtomicBool::new(false);
static CONSUMED: AtomicBool = AtomicBool::new(false);
static PRODUCERS: AtomicU64 = AtomicU64::new(0);
static CONSUMER_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static CONSUMER_DRAWS: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static REUSE: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static PENDING: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// `(list, hash)` of the last compute bind on this thread: no lock and no allocation per bind.
    static COMPUTE: Cell<(usize, [u8; 16])> = const { Cell::new((0, [0; 16])) };
    /// `(list, vertex-or-mesh hash, pixel hash)` of the last graphics bind on this thread.
    static GRAPHICS: Cell<(usize, [u8; 16], [u8; 16])> = const { Cell::new((0, [0; 16], [0; 16])) };
    /// Per-thread cache of compute shader hash -> `CLASS_*` (populated only once names are loaded).
    static COMPUTE_CLASS: RefCell<FxHashMap<[u8; 16], u8>> = RefCell::new(FxHashMap::default());
}

fn hash16(hash: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    if hash.len() == 16 {
        out.copy_from_slice(hash.as_bytes());
    }
    out
}

fn hash_str(h: &[u8; 16]) -> &str {
    std::str::from_utf8(h).unwrap_or("")
}

/// How `VICTORY_SKIP_BVH_SKINNING` is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `0`: the kernels run.
    Off,
    /// `1`: always dropped with ray tracing off (the old opt-in).
    On,
    /// Unset or `auto`: dropped until the audit sees a consumer.
    Auto,
}

pub(crate) fn mode_from(v: Option<&str>) -> Mode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => Mode::Off,
        Some("1" | "on" | "true") => Mode::On,
        _ => Mode::Auto,
    }
}

pub(crate) fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| mode_from(std::env::var("VICTORY_SKIP_BVH_SKINNING").ok().as_deref()))
}

/// `VICTORY_BVH_AUDIT_PRECISE` (default on, `=0` = the first audit), `_WINDOW` (frames, default 1), `_CONFIRM`
/// (distinct sighting frames, default 2).
pub(crate) fn settings_from(precise: Option<&str>, window: Option<&str>, confirm: Option<&str>) -> (bool, u64, usize) {
    let precise = !matches!(precise.map(str::trim), Some("0" | "off" | "false"));
    let window = window.and_then(|v| v.trim().parse().ok()).unwrap_or(1);
    let confirm = confirm.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(2).max(1);
    (precise, window, confirm)
}

fn settings() -> (bool, u64, usize) {
    static S: std::sync::OnceLock<(bool, u64, usize)> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok();
        let s = settings_from(env("VICTORY_BVH_AUDIT_PRECISE").as_deref(), env("VICTORY_BVH_AUDIT_WINDOW").as_deref(), env("VICTORY_BVH_AUDIT_CONFIRM").as_deref());
        *AUDIT.lock() = Audit::new(s.0, s.1, s.2);
        s
    })
}

/// Whether a consumer of the kernels' output was seen.
pub(crate) fn consumed() -> bool {
    CONSUMED.load(Relaxed)
}

/// Whether the kernels are dropped now (ray tracing off is the caller's test).
pub(crate) fn skipping() -> bool {
    match mode() {
        Mode::Off => false,
        Mode::On => true,
        // No census, no net: `auto` then runs the kernels as before.
        Mode::Auto => crate::placement::census_enabled() && !consumed(),
    }
}

fn active() -> bool {
    static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *A.get_or_init(|| {
        let on = mode() != Mode::Off || std::env::var("VICTORY_BVH_AUDIT").is_ok_and(|v| v.trim() == "1");
        if on {
            settings();
        }
        on
    })
}

fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    let (ranges, frames) = {
        let a = AUDIT.lock();
        (a.ranges.len() as u64, a.sighted_frames() as u64)
    };
    out.push(("bvh_audit.producer_dispatches".into(), PRODUCERS.load(Relaxed)));
    out.push(("bvh_audit.ranges".into(), ranges));
    out.push(("bvh_audit.consumer_dispatches".into(), CONSUMER_DISPATCHES.load(Relaxed)));
    out.push(("bvh_audit.consumer_draws".into(), CONSUMER_DRAWS.load(Relaxed)));
    out.push(("bvh_audit.checked".into(), CHECKED.load(Relaxed)));
    out.push(("bvh_audit.consumed".into(), u64::from(consumed())));
    out.push(("bvh_audit.reuse_writes".into(), REUSE.load(Relaxed)));
    out.push(("bvh_audit.stale_reads".into(), STALE.load(Relaxed)));
    out.push(("bvh_audit.live_reads".into(), LIVE.load(Relaxed)));
    out.push(("bvh_audit.pending".into(), PENDING.load(Relaxed)));
    out.push(("bvh_audit.frames".into(), frames));
}

/// A compute pipeline was bound on `list`.
#[inline]
pub(crate) fn note_compute_bind(list: usize, hash: &str) {
    if active() {
        COMPUTE.set((list, hash16(hash)));
    }
}

/// A graphics pipeline was bound on `list`.
#[inline]
pub(crate) fn note_graphics_bind<'a>(list: usize, stages: impl Iterator<Item = (&'a str, &'a str)>) {
    if !active() {
        return;
    }
    let (mut first, mut pixel) = ([0u8; 16], [0u8; 16]);
    for (stage, hash) in stages {
        match stage {
            "pixel" => pixel = hash16(hash),
            "mesh" | "vertex" => first = hash16(hash),
            _ => {}
        }
    }
    GRAPHICS.set((list, first, pixel));
}

/// A program that may legitimately read the kernels' output: the kernels themselves and ray tracing (BVH
/// builders have no name in the archive).
fn exempt(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(n) => crate::pipeline::pc_graphics::is_bvh_skinning_name(n) || crate::pipeline::pc_graphics::is_skipped_when_rt_off(n),
    }
}

/// Logs `line` once per `key` (first [`LOGGED`] keys of its kind).
fn say(kind: &str, key: String, line: impl FnOnce() -> String) {
    let mut said = SAID.lock();
    let said = said.get_or_insert_with(HashSet::new);
    if said.len() < LOGGED * 4 && said.iter().filter(|k| k.starts_with(kind)).count() < LOGGED && said.insert(format!("{kind}|{key}")) {
        tracing::warn!("bvh-audit|{kind} {}", line());
    }
}

/// Counts and logs what the audit made of one event of `kind` (`dispatch`/`draw`) by `what`.
fn report(kind: &str, what: &str, frame: u64, out: &Outcome) {
    if let Some((view, range)) = out.reuse {
        REUSE.fetch_add(1, Relaxed);
        say("reuse", format!("{kind} {what}"), || {
            format!(
                "kind={kind} {what} writes view={:#x}+{} over bvh_skinning output {:#x}..{:#x} (producer frame {}, now {frame}): \
                 the memory was reused, not read",
                view.0, view.1, range.start, range.end, range.seen
            )
        });
    }
    match out.read {
        Read::None => {}
        Read::Stale { view, range } => {
            STALE.fetch_add(1, Relaxed);
            say("stale", format!("{kind} {what}"), || {
                format!(
                    "kind={kind} {what} reads view={:#x}+{} in bvh_skinning output {:#x}..{:#x} written in frame {} (now {frame}): stale, not this frame's skinning",
                    view.0, view.1, range.start, range.end, range.seen
                )
            });
        }
        Read::Live { view, range, frames } => {
            LIVE.fetch_add(1, Relaxed);
            let counter = if kind == "draw" { &CONSUMER_DRAWS } else { &CONSUMER_DISPATCHES };
            counter.fetch_add(1, Relaxed);
            if out.trip {
                CONSUMED.store(true, Relaxed);
                say("consumer", format!("{kind} {what}"), || {
                    format!(
                        "kind={kind} {what} view={:#x}+{} overlaps bvh_skinning output {:#x}..{:#x} (producer frame {} seq {}, now {frame}, \
                         {frames} frame(s)): VICTORY_SKIP_BVH_SKINNING=auto runs the kernels from now on",
                        view.0, view.1, range.start, range.end, range.seen, range.seq
                    )
                });
            } else {
                PENDING.fetch_add(1, Relaxed);
                say("pending", format!("{kind} {what}"), || {
                    format!(
                        "kind={kind} {what} reads view={:#x}+{} in bvh_skinning output {:#x}..{:#x} (producer frame {} seq {}, now {frame}, {frames} frame(s)): not confirmed yet",
                        view.0, view.1, range.start, range.end, range.seen, range.seq
                    )
                });
            }
        }
    }
}

fn classify_name(name: Option<&str>) -> u8 {
    match name {
        None => CLASS_EXEMPT,
        Some(n) if crate::pipeline::pc_graphics::is_bvh_skinning_name(n) => CLASS_PRODUCER,
        Some(n) if crate::pipeline::pc_graphics::is_skipped_when_rt_off(n) => CLASS_EXEMPT,
        Some(_) => CLASS_CHECK,
    }
}

#[inline]
fn classify_compute(hash: [u8; 16]) -> u8 {
    if !victory_shaders::names::loaded() {
        return classify_name(victory_shaders::names::name_of(hash_str(&hash)).as_deref());
    }
    if let Some(class) = COMPUTE_CLASS.with(|c| c.borrow().get(&hash).copied()) {
        return class;
    }
    let class = classify_name(victory_shaders::names::name_of(hash_str(&hash)).as_deref());
    COMPUTE_CLASS.with(|c| {
        c.borrow_mut().insert(hash, class);
    });
    class
}

fn dispatch_classified(class: u8, hash: &str, writes: &[(u64, u64)], reads: &[(u64, u64)], frame: u64) {
    match class {
        CLASS_PRODUCER => {
            register();
            PRODUCERS.fetch_add(1, Relaxed);
            let mut audit = AUDIT.lock();
            audit.produce(writes, frame);
            if !audit.ranges.is_empty() {
                HAS_PRODUCED.store(true, Release);
            }
        }
        CLASS_EXEMPT => {}
        _ => {
            CHECKED.fetch_add(1, Relaxed);
            if !HAS_PRODUCED.load(Acquire) {
                return;
            }
            let out = AUDIT.lock().dispatch(writes, reads, frame);
            if out.read != Read::None || out.reuse.is_some() {
                let name = victory_shaders::names::name_of(hash);
                report("dispatch", &format!("{hash}({})", name.unwrap_or_default()), frame, &out);
            }
        }
    }
}

/// A compute dispatch of `list` on a census frame resolved these views.
pub(crate) fn on_dispatch(list: usize, writes: &[(u64, u64)], reads: &[(u64, u64)]) {
    if !active() {
        return;
    }
    let (bound, hash) = COMPUTE.get();
    if bound != list {
        return;
    }
    let class = classify_compute(hash);
    if class == CLASS_EXEMPT {
        return;
    }
    dispatch_classified(class, hash_str(&hash), writes, reads, crate::frame::current());
}

/// A sampled draw of `list` on a census frame resolved these read views.
pub(crate) fn on_draw(list: usize, reads: &[(u64, u64)]) {
    if !active() {
        return;
    }
    CHECKED.fetch_add(1, Relaxed);
    if !HAS_PRODUCED.load(Acquire) {
        return;
    }
    let frame = crate::frame::current();
    let out = AUDIT.lock().draw(reads, frame);
    if out.read != Read::None {
        let (bound, first, pixel) = GRAPHICS.get();
        let what = if bound == list {
            format!("{} + {}", label(&first), label(&pixel))
        } else {
            "list unknown".into()
        };
        report("draw", &what, frame, &out);
    }
}

fn label(h: &[u8; 16]) -> String {
    victory_shaders::names::label(hash_str(h))
}

/// Test hook: the audit as a fresh table with `precise`/`window`/`confirm`, the flags and counters reset.
#[cfg(test)]
pub(crate) fn reset_for_test(precise: bool, window: u64, confirm: usize) {
    *AUDIT.lock() = Audit::new(precise, window, confirm);
    *SAID.lock() = None;
    HAS_PRODUCED.store(false, Release);
    CONSUMED.store(false, Relaxed);
    COMPUTE_CLASS.with(|c| c.borrow_mut().clear());
}

#[cfg(test)]
#[path = "bvh_audit_tests.rs"]
mod tests;

#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn classify_name_distinguishes_producer_exempt_and_check() {
        assert_eq!(classify_name(None), CLASS_EXEMPT);
        assert_eq!(classify_name(Some("bvh_skinning:CSComputeSkinningRigidVelocity")), CLASS_PRODUCER);
        assert_eq!(classify_name(Some("standard_vehicle:CS_RaytracingResolve")), CLASS_EXEMPT);
        assert_eq!(classify_name(Some("ped_skinning_cs:CS_PedStandardSkinning_0")), CLASS_CHECK);
    }

    #[test]
    fn non_producer_skips_audit_lock_until_a_producer_writes() {
        let _serial = crate::test_serial::lock();
        reset_for_test(true, 1, 2);
        let checked_before = CHECKED.load(Relaxed);

        // Hold AUDIT on this thread and verify a non-producer dispatch on another thread completes
        // without blocking on AUDIT.lock().
        let (tx, rx) = mpsc::channel();
        {
            let _held = AUDIT.lock();
            std::thread::spawn(move || {
                dispatch_classified(CLASS_CHECK, "0123456789abcdef", &[(0x2000_0000, 0x100)], &[(0x2000_0000, 0x100)], 1);
                let _ = tx.send(());
            });
            rx.recv_timeout(Duration::from_secs(2))
                .expect("on_dispatch acquired AUDIT.lock() before any producer wrote");
        }
        assert_eq!(CHECKED.load(Relaxed), checked_before + 1);
        assert!(!HAS_PRODUCED.load(Acquire));
        assert!(!consumed());

        // Empty/invalid producer writes leave HAS_PRODUCED false.
        dispatch_classified(CLASS_PRODUCER, "aaaaaaaaaaaaaaaa", &[], &[], 1);
        assert!(!HAS_PRODUCED.load(Acquire));

        // A valid producer write sets HAS_PRODUCED and enables exact consumer detection across two frames.
        dispatch_classified(CLASS_PRODUCER, "aaaaaaaaaaaaaaaa", &[(0x2000_0000, 0x100)], &[], 10);
        assert!(HAS_PRODUCED.load(Acquire));
        dispatch_classified(CLASS_CHECK, "0123456789abcdef", &[], &[(0x2000_0000, 0x10)], 10);
        assert!(!consumed(), "single frame sighting stays pending");
        dispatch_classified(CLASS_CHECK, "0123456789abcdef", &[], &[(0x2000_0000, 0x10)], 11);
        assert!(consumed(), "second frame confirms consumer");

        reset_for_test(true, 1, 2);
    }
}
