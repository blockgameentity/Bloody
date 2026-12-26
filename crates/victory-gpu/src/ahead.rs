//! `VICTORY_ISSUE_AHEAD=<n>` (off by default; runtime, no warm): the submissions behind the one the release
//! worker issues are recorded meanwhile, up to `n` at a time with that one.
//!
//! The worker (`xqueue-release`) records and submits one submission after the other. Before it issues one
//! it looks at what is queued behind it ([`look`]) and marks the next few. Their layouts are planned here, on
//! the worker, in order (the only thing a recording takes from the ones before it,
//! `victory_vulkan::target_layout::Chain`), and the `vk-record` threads record them. Everything
//! else stays where it was, serial and in order: stamps, slot waits, table and guard publishes, waits,
//! the submit, timeline values, labels. When a marked submission is issued its recording is used only if
//! what it was planned on is what is there ([`commit`]); if not, it is recorded as without the switch.
//!
//! Only submissions with another call queued behind them are marked, so what is merged
//! (`xqueue::batch`) does not change. Whatever changes a stream at issue, or records with state of its
//! own across lists, keeps this off ([`possible`]).
//!
//! `docs/status/issue-ahead-2026-12-26.md`; counters `ahead.*`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_core::ab::live::{self, Live};
use victory_vulkan::command::ahead::{Ahead, Ready, Spare};
use victory_vulkan::device::Device;
use victory_vulkan::stream::Stream;
use victory_vulkan::target_layout::{Chain, Mismatch};

use crate::queue_issue::Pending;
use crate::record::QueueLane;
use crate::record::xqueue::model::{Model, Ticket};

/// More images than this in a chain that never ran dry: begin a new one.
const CHAIN_IMAGES: usize = 1 << 14;

static CHAIN: Mutex<Option<Chain>> = Mutex::new(None);
/// Submissions marked and not taken yet.
static OUT: AtomicUsize = AtomicUsize::new(0);
/// The chain no longer says what comes: nothing more is marked until all that are have been issued.
static STALE: AtomicBool = AtomicBool::new(false);

static MARKED: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
static OVERTAKEN: AtomicU64 = AtomicU64::new(0);
static PLAN_NS: AtomicU64 = AtomicU64::new(0);
static FINISH_NS: AtomicU64 = AtomicU64::new(0);
const REASONS: [&str; 4] = ["image", "unplanned", "world", "failed"];
static DISCARDED: [AtomicU64; REASONS.len()] = [const { AtomicU64::new(0) }; REASONS.len()];

/// The switch: submissions in the window, the one being issued among them (`0`, `1`: off). The in-run A/B may
/// move it between two calls of [`look`]: what is marked is taken at its own turn whatever the window is then, and a
/// window of 0 only marks nothing new ([`mark_window`] still sees what goes past).
fn depth() -> usize {
    live::number(Live::IssueAhead).map_or_else(own, usize::from)
}

/// The run's own setting.
fn own() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| setting(std::env::var("VICTORY_ISSUE_AHEAD").ok().as_deref()))
}

/// Whether the worker is to call [`look`] at all: the switch is on, or an arm of the in-run A/B may turn it on.
pub(crate) fn wanted() -> bool {
    let wanted = own() > 1 || live::named(Live::IssueAhead);
    if wanted {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(counts));
    }
    wanted
}

fn setting(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(16)
}

fn counts(out: &mut Vec<(String, u64)>) {
    let us = |ns: &AtomicU64| ns.load(Relaxed) / 1000;
    out.push(("ahead.marked".into(), MARKED.load(Relaxed)));
    out.push(("ahead.used".into(), USED.load(Relaxed)));
    out.push(("ahead.overtaken".into(), OVERTAKEN.load(Relaxed)));
    out.push(("ahead.plan_us".into(), us(&PLAN_NS)));
    out.push(("ahead.finish_us".into(), us(&FINISH_NS)));
    for (name, n) in REASONS.iter().zip(&DISCARDED) {
        out.push((format!("ahead.discarded.{name}"), n.load(Relaxed)));
    }
}

/// Nothing rewrites streams between their call and their recording, and the recorder keeps nothing of its
/// own from one list to the next.
fn possible() -> bool {
    use victory_vulkan::{breadcrumbs, draw_stats, ptr_pagedir, repeat_probe, timestamps};
    #[cfg(target_arch = "x86_64")]
    let scenes = crate::dxr_host::enabled();
    #[cfg(not(target_arch = "x86_64"))]
    let scenes = false;
    let rewritten = scenes || crate::isolator::active() || crate::args_snap::rewrites() || crate::target::twin_window::on();
    let watched = crate::framecap::armed() || crate::frame_dump::enabled() || crate::fence_serial::on() || breadcrumbs::enabled();
    let stateful = ptr_pagedir::requested()
        || repeat_probe::enabled()
        || repeat_probe::draws::enabled()
        || draw_stats::enabled()
        || timestamps::hot_top() != 0;
    !(rewritten || watched || stateful || crate::record::async_compute_enabled())
}

enum Stage {
    Marked(Vec<Stream>),
    Started(Ahead),
    Gone,
}

/// Shared by the backlog's item and the worker that plans it with the backlog's lock let go.
struct Spec(Mutex<Stage>);

impl Spec {
    fn start(&self, chain: &mut Chain, device: &Arc<Device>) {
        let mut stage = self.0.lock();
        match std::mem::replace(&mut *stage, Stage::Gone) {
            Stage::Marked(streams) => {
                let steps = crate::record::records_in_parallel(&streams);
                *stage = match Ahead::start(streams, steps, victory_vulkan::timestamps::enabled(), chain, device) {
                    Ok(ahead) => Stage::Started(ahead),
                    Err(streams) => {
                        STALE.store(true, Relaxed);
                        Stage::Marked(streams)
                    }
                };
            }
            // Its queue was released since: what follows it was going to be planned on it.
            other => {
                STALE.store(true, Relaxed);
                *stage = other;
            }
        }
    }
}

/// The streams of a submission that is recorded ahead. Dropped with its queue, it waits for the threads
/// recording it: what its lists name may be freed next.
pub(crate) struct Marked(Arc<Spec>);

impl Marked {
    fn new(streams: Vec<Stream>) -> Marked {
        OUT.fetch_add(1, Relaxed);
        MARKED.fetch_add(1, Relaxed);
        Marked(Arc::new(Spec(Mutex::new(Stage::Marked(streams)))))
    }

    /// The streams, and their recordings if there are any.
    pub(crate) fn take(self) -> (Vec<Stream>, Option<Ready>) {
        let stage = std::mem::replace(&mut *self.0.0.lock(), Stage::Gone);
        match stage {
            Stage::Marked(streams) => (streams, None),
            Stage::Gone => (Vec::new(), None),
            Stage::Started(ahead) => {
                let began = std::time::Instant::now();
                let (streams, ready) = ahead.finish();
                FINISH_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                let ready = ready.inspect_err(|why| {
                    tracing::warn!(%why, "recording ahead failed; recorded again in turn");
                    discarded(3);
                });
                (streams, ready.ok())
            }
        }
    }
}

impl Drop for Marked {
    fn drop(&mut self) {
        *self.0.0.lock() = Stage::Gone;
        OUT.fetch_sub(1, Relaxed);
    }
}

fn mark(p: &mut Pending) -> Arc<Spec> {
    let marked = Marked::new(std::mem::take(&mut p.streams));
    let spec = Arc::clone(&marked.0);
    p.ahead = Some(marked);
    spec
}

fn discarded(reason: usize) {
    DISCARDED[reason].fetch_add(1, Relaxed);
    STALE.store(true, Relaxed);
}

/// The command buffers of a submission of `n` lists, at its turn, if they hold what would be recorded now.
pub(crate) fn commit(ready: Ready, n: usize) -> Option<Vec<Spare>> {
    if ready.len() != n {
        discarded(3);
        return None;
    }
    match ready.commit() {
        Ok(lists) => {
            USED.fetch_add(1, Relaxed);
            Some(lists)
        }
        Err(why) => {
            discarded(match why {
                Mismatch::Image => 0,
                Mismatch::Unplanned => 1,
                Mismatch::World => 2,
            });
            None
        }
    }
}

/// The worker is about to issue `t`: marks what follows it, and answers the planning to do.
pub(crate) fn look(model: &mut Model<Pending>, t: &mut Ticket<Pending>) -> Option<Box<dyn FnOnce()>> {
    // Planned below and recorded by other threads under what is seen here.
    live::latch();
    if !possible() {
        return None;
    }
    let (specs, restart) = mark_window(depth(), model, t)?;
    Some(Box::new(move || {
        let Some(shared) = crate::record::shared() else { return };
        let began = std::time::Instant::now();
        plan(&specs, restart, &shared.device_arc());
        PLAN_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }))
}

fn plan(specs: &[Arc<Spec>], restart: bool, device: &Arc<Device>) {
    let mut chain = CHAIN.lock();
    let chain = chain.get_or_insert_default();
    if restart {
        chain.restart();
    }
    for spec in specs {
        spec.start(chain, device);
    }
    if chain.len() > CHAIN_IMAGES {
        STALE.store(true, Relaxed);
    }
}

/// Marks submissions until `depth` are out, in the order they are expected to be issued in; `true`: the
/// first of them follows what is issued, not what is planned.
fn mark_window(depth: usize, model: &mut Model<Pending>, t: &mut Ticket<Pending>) -> Option<(Vec<Arc<Spec>>, bool)> {
    let out = OUT.load(Relaxed);
    let plain = t.payload.ahead.is_none() && !t.payload.streams.is_empty();
    if out == 0 {
        STALE.store(false, Relaxed);
    } else if plain {
        // It comes before some that were planned without it.
        OVERTAKEN.fetch_add(1, Relaxed);
        STALE.store(true, Relaxed);
    }
    if STALE.load(Relaxed) {
        return None;
    }
    let room = depth.saturating_sub(out.max(1));
    if room == 0 {
        return None;
    }
    let mut specs = Vec::new();
    model.look_ahead(t.queue, |p, lane, last| {
        if p.ahead.is_some() {
            // Behind one that is new to the chain: the order is not what it was.
            return specs.is_empty();
        }
        if last || lane != QueueLane::Graphics {
            return false;
        }
        if !p.streams.is_empty() {
            specs.push(mark(p));
        }
        specs.len() < room
    });
    if specs.is_empty() {
        return None;
    }
    if plain {
        specs.insert(0, mark(&mut t.payload));
    }
    Some((specs, out == 0))
}

#[cfg(test)]
#[path = "ahead_tests.rs"]
mod tests;
