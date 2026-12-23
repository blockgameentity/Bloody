//! Views that keep straddling shadows (`VICTORY_VRAM_SHADOW_STANDING`, default on, `=0` = the old behaviour: nothing is remembered).
//!
//! **The evidence (w238 and both w239 loads).** The title binds one root view `0xf5200000+182452224` (its 174 MiB command and constant arena) from every
//! job thread, every frame. GPU-written ranges of 512 KiB and 1 MiB inside that arena were shadowed once they were hot, and the next
//! resolution of the arena view had bytes inside and outside the new shadow: it went home **on the job thread**, with a backlog wait, a
//! wait for both GPU lanes and a readback, while every other job thread that resolved the view queued on the shadow's gate. A straddle does
//! not ban its range (rightly: the range is not at fault), so the worker made the next one 1.5 s later, at another address of the same
//! arena: all 48 logged straddles of each of the three runs were this one view. In w239 it was the 405 ms stall of frame 19926
//! (`list_record.set_pipeline.roots`, three shadows sent home one after the other) and the 129 ms one of frame 19611.
//!
//! **The rule.** It is the *view* that is remembered. While its time runs, no shadow is made that this view would straddle ([`Standing::blocks`]):
//! not one inside the arena, but still one that contains the view whole, and any range the view does not touch. The first straddle of a view
//! counts for [`BASE_MS`], each further one for four times longer up to [`MAX_MS`]; a view that holds the whole shadow inside it (an arena,
//! not a neighbour that touches an edge) starts at the second step. Never for the run: a view the title stopped using costs a range its
//! shadow for at most [`MAX_MS`]. Straddles while the time runs (the other job threads of the same event) are the same event.
//!
//! What it cannot change: which bytes a view sees. A range without a shadow is a host import or tiles, as before its first shadow. Small
//! shadows keep their own rule (`life::straddled_twice`).
//!
//! Counters `vram_shadow.standing.{on,views,strikes,refused}`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::plan::{Cover, Plan};

/// How long the first straddle of a view keeps shadows from under it.
pub(super) const BASE_MS: u64 = 4_000;
/// The longest a view is remembered after its last straddle.
pub(super) const MAX_MS: u64 = 256_000;
const GROWTH: u64 = 4;
/// Views kept; past it the one whose time ends first goes.
const KEEP: usize = 128;

#[derive(Clone, Copy, Debug)]
struct View {
    start: u64,
    len: u64,
    strikes: u32,
    until: u64,
}

/// The views that straddled a shadow lately.
#[derive(Debug, Default)]
pub(super) struct Standing {
    views: Vec<View>,
}

fn hold_ms(strikes: u32) -> u64 {
    BASE_MS.saturating_mul(GROWTH.saturating_pow(strikes.saturating_sub(1))).min(MAX_MS)
}

impl Standing {
    pub(super) const fn new() -> Standing {
        Standing { views: Vec::new() }
    }

    /// The view `[start, start + len)` straddled the shadow `plan` at `now` (ms). `true`: a new event, not one more thread of a running one.
    pub(super) fn note(&mut self, start: u64, len: u64, plan: &Plan, now: u64) -> bool {
        if let Some(v) = self.views.iter_mut().find(|v| v.start == start && v.len == len) {
            if now < v.until {
                return false;
            }
            v.strikes = v.strikes.saturating_add(1);
            v.until = now.saturating_add(hold_ms(v.strikes));
            return true;
        }
        if self.views.len() >= KEEP
            && let Some(i) = (0..self.views.len()).min_by_key(|&i| self.views[i].until)
        {
            self.views.swap_remove(i);
        }
        let arena = start <= plan.start && start.saturating_add(len) >= plan.end;
        let strikes = if arena { 2 } else { 1 };
        self.views.push(View { start, len, strikes, until: now.saturating_add(hold_ms(strikes)) });
        true
    }

    /// Whether a remembered view would straddle a shadow `plan` made at `now`.
    pub(super) fn blocks(&self, plan: &Plan, now: u64) -> bool {
        self.views.iter().any(|v| now < v.until && plan.cover(v.start, v.len) == Cover::Straddles)
    }
}

static BOOK: Mutex<Standing> = Mutex::new(Standing::new());
static STRIKES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_STANDING").map_or(true, |v| v.trim() != "0"))
}

/// A view is about to send the shadow `plan` home.
pub(super) fn note(start: u64, len: u64, plan: &Plan) {
    if enabled() && !plan.is_small() && BOOK.lock().note(start, len, plan, super::bans::now_ms()) {
        STRIKES.fetch_add(1, Relaxed);
    }
}

/// Whether no shadow may be made over `plan` now, because a view in use would send it home again.
pub(super) fn blocks(plan: &Plan) -> bool {
    let blocked = enabled() && !plan.is_small() && BOOK.lock().blocks(plan, super::bans::now_ms());
    REFUSED.fetch_add(u64::from(blocked), Relaxed);
    blocked
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    let views = BOOK.lock().views.len() as u64;
    for (n, v) in [("on", u64::from(enabled())), ("views", views), ("strikes", STRIKES.load(Relaxed)), ("refused", REFUSED.load(Relaxed))] {
        out.push((format!("vram_shadow.standing.{n}"), v));
    }
}

#[cfg(test)]
#[path = "tests_standing.rs"]
mod tests;
