//! Keeps a live shadow's window in the import table (`resource/window_check.rs`).
//!
//! A host import made over a shadow's range (`register_import` overlays whatever it overlaps) rewrites the window:
//! `serves` and the placement census still say "shadow", the stamps say host (w224: `fa264909`'s two scratch shadows
//! lived and the dispatch stayed at 4.1 ms/bind). The 250 ms tick looks at each live shadow's range in the table and
//! enters the window again when a byte of it answers something else. Scratch shadows by default
//! (`VICTORY_SHADOW_WINDOW_KEEP=all`: every shadow, `=0`: off), so `VICTORY_SHADOW_SCRATCH=0` is the old behaviour.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::life::{Shadow, retract_limit};
use crate::resource::window_check::{Window, window_state};

static C_CHECKS: AtomicU64 = AtomicU64::new(0);
static C_BUSY: AtomicU64 = AtomicU64::new(0);
static C_LOST: AtomicU64 = AtomicU64::new(0);
static C_REPUBLISHED: AtomicU64 = AtomicU64::new(0);
static C_GONE: AtomicU64 = AtomicU64::new(0);
static C_GAP: AtomicU64 = AtomicU64::new(0);
static C_BYTES: AtomicU64 = AtomicU64::new(0);

/// A shadow younger than this is left alone: its creation publishes the window after the gate is released.
const SETTLE_MS: u128 = 1000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Scratch,
    All,
}

fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("VICTORY_SHADOW_WINDOW_KEEP").ok().as_deref() {
        Some("0") => Mode::Off,
        Some("all") => Mode::All,
        _ => Mode::Scratch,
    })
}

fn applies(sh: &Shadow) -> bool {
    match mode() {
        Mode::Off => false,
        Mode::Scratch => sh.scratch,
        Mode::All => true,
    }
}

/// One look at `sh`'s window; call without the gate (the table may be busy with a thread parked on it).
pub(super) fn check(sh: &Arc<Shadow>) {
    if !applies(sh) || !sh.life.is_live() || sh.born.elapsed().as_millis() < SETTLE_MS {
        return;
    }
    let (start, len) = (sh.plan.start, sh.plan.len());
    let Some(state) = window_state(start, len, sh.buf.buffer, sh.buf.first()) else {
        C_BUSY.fetch_add(1, Relaxed);
        return;
    };
    C_CHECKS.fetch_add(1, Relaxed);
    let Window::Displaced { at, by } = state else { return };
    let n = C_LOST.fetch_add(1, Relaxed);
    if by.is_none() {
        C_GAP.fetch_add(1, Relaxed);
    }
    C_BYTES.fetch_add(len - (at - start), Relaxed);
    if n < 24 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            at = format_args!("{at:#x}"),
            by = ?by.map(|(a, b, buf, dev)| format!("{a:#x}..{b:#x} buffer={buf:#x} device={dev:#x}")),
            shadow = format_args!("{:#x}", sh.buf.first()),
            scratch = sh.scratch,
            age_ms = sh.born.elapsed().as_millis() as u64,
            "VICTORY_VRAM_SHADOW: a host import overwrote a live shadow's window; entering it again"
        );
    }
    crate::resource::devmem_republish(start, len, sh.buf.buffer, sh.buf.first(), sh.buf.lead);
    C_REPUBLISHED.fetch_add(1, Relaxed);
    // Gone meanwhile (a demotion retracted before the window was back in): it must not outlive the shadow.
    if !sh.life.is_live() {
        crate::resource::devmem_retract_for(start, len, retract_limit());
        C_GONE.fetch_add(1, Relaxed);
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("checks", &C_CHECKS),
        ("busy", &C_BUSY),
        ("lost", &C_LOST),
        ("lost_gap", &C_GAP),
        ("lost_bytes", &C_BYTES),
        ("republished", &C_REPUBLISHED),
        ("gone_meanwhile", &C_GONE),
    ] {
        out.push((format!("vram_shadow.window.{n}"), v.load(Relaxed)));
    }
}
