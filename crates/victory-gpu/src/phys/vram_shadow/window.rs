//! Keeps a live shadow's window in the import table (`resource/window_check.rs`).
//!
//! A host import made over a shadow's range (`register_import` overlays whatever it overlaps) rewrites the window:
//! `serves` and the placement census still say "shadow", the stamps say host (w224: `fa264909`'s two scratch shadows
//! lived and the dispatch stayed at 4.1 ms/bind). The 250 ms tick looks at each live shadow's range in the table and
//! enters the window again when a byte of it answers something else.
//!
//! **Every shadow by default** (`VICTORY_SHADOW_WINDOW_KEEP=scratch`: only scratch shadows, the 2026-12-21 first version;
//! `=0`: off). The first version covered scratch shadows only, and the hair solver's two 2.8 MB shadows (w226, `4105abc0`
//! 3.3 ms/bind for 110 s with the same events as the fast w227) were not scratch: whether their window was overwritten
//! could not be seen. A window is entered at creation exactly as it is entered again, so nothing is served that a
//! creation would not serve; the price is one shared table read per live shadow per tick (`window.checks`) and, when a
//! window was lost, one `devmem_republish` (it bumps the stamp generation: every memo misses once).
//!
//! **Bounded.** A shadow whose window is overwritten again and again (a neighbour that re-imports every few ticks) would
//! bump the stamp generation four times a second for good: after [`REPUBLISH_MAX`] re-entries
//! (`VICTORY_SHADOW_WINDOW_MAX`) a shadow is left alone and `window.capped` counts it. `window.outranked` counts a window
//! that is whole in the table while `device_address_for` answers another address (a tile or mirror ranks before the
//! import table): not repaired here, it is the next suspect when `vram_shadow.audit.outranked` is non-zero.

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
static C_CAPPED: AtomicU64 = AtomicU64::new(0);
static C_OUTRANKED: AtomicU64 = AtomicU64::new(0);
static C_DISPLACED_ON_HOME: AtomicU64 = AtomicU64::new(0);

/// A shadow younger than this is left alone: its creation publishes the window after the gate is released.
const SETTLE_MS: u128 = 1000;

/// Re-entries of one shadow's window before it is left alone (`VICTORY_SHADOW_WINDOW_MAX`).
pub(super) const REPUBLISH_MAX: u32 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Scratch,
    All,
}

pub(super) fn parse_mode(v: Option<&str>) -> Mode {
    match v {
        Some("0") => Mode::Off,
        Some("scratch") => Mode::Scratch,
        _ => Mode::All,
    }
}

fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| parse_mode(std::env::var("VICTORY_SHADOW_WINDOW_KEEP").ok().as_deref()))
}

pub(super) fn applies_in(mode: Mode, scratch: bool) -> bool {
    match mode {
        Mode::Off => false,
        Mode::Scratch => scratch,
        Mode::All => true,
    }
}

fn cap() -> u32 {
    static C: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("VICTORY_SHADOW_WINDOW_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(REPUBLISH_MAX))
}

/// One look at `sh`'s window; call without the gate (the table may be busy with a thread parked on it).
pub(super) fn check(sh: &Arc<Shadow>) {
    if !applies_in(mode(), sh.scratch) || !sh.life.is_live() || sh.born.elapsed().as_millis() < SETTLE_MS {
        return;
    }
    let (start, len) = (sh.plan.start, sh.plan.len());
    let Some(state) = window_state(start, len, sh.buf.buffer, sh.buf.first()) else {
        C_BUSY.fetch_add(1, Relaxed);
        return;
    };
    C_CHECKS.fetch_add(1, Relaxed);
    let Window::Displaced { at, by } = state else {
        // Whole in the import table; a tile or mirror that ranks before it would still win the stamp.
        if crate::resource::device_address_for(start, len) != sh.buf.first() {
            let n = C_OUTRANKED.fetch_add(1, Relaxed);
            if n < 12 {
                tracing::info!(start = format_args!("{start:#x}"), len, shadow = format_args!("{:#x}", sh.buf.first()), "VICTORY_VRAM_SHADOW: a live shadow's window is whole but another table ranks before it");
            }
        }
        return;
    };
    let n = C_LOST.fetch_add(1, Relaxed);
    if by.is_none() {
        C_GAP.fetch_add(1, Relaxed);
    }
    C_BYTES.fetch_add(len - (at - start), Relaxed);
    let again = sh.republished.fetch_add(1, Relaxed);
    if n < 24 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            at = format_args!("{at:#x}"),
            by = ?by.map(|(a, b, buf, dev)| format!("{a:#x}..{b:#x} buffer={buf:#x} device={dev:#x}")),
            shadow = format_args!("{:#x}", sh.buf.first()),
            scratch = sh.scratch,
            age_ms = sh.born.elapsed().as_millis() as u64,
            again,
            "VICTORY_VRAM_SHADOW: a host import overwrote a live shadow's window; entering it again"
        );
    }
    if again >= cap() {
        C_CAPPED.fetch_add(1, Relaxed);
        return;
    }
    crate::resource::devmem_republish(start, len, sh.buf.buffer, sh.buf.first(), sh.buf.lead);
    C_REPUBLISHED.fetch_add(1, Relaxed);
    // Gone meanwhile (a demotion retracted before the window was back in): it must not outlive the shadow.
    if !sh.life.is_live() {
        crate::resource::devmem_retract_for(start, len, retract_limit());
        C_GONE.fetch_add(1, Relaxed);
    }
}

/// Read-only check right before an `EdgeWrite` demotion so a displaced window is never hidden by `Outcome::Home`.
pub(super) fn note_displaced_on_home(sh: &Arc<Shadow>) {
    if !applies_in(mode(), sh.scratch) || !sh.life.is_live() {
        return;
    }
    let (start, len) = (sh.plan.start, sh.plan.len());
    if let Some(Window::Displaced { at, by }) = window_state(start, len, sh.buf.buffer, sh.buf.first()) {
        let n = C_DISPLACED_ON_HOME.fetch_add(1, Relaxed);
        if n < 24 {
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                at = format_args!("{at:#x}"),
                by = ?by.map(|(a, b, buf, dev)| format!("{a:#x}..{b:#x} buffer={buf:#x} device={dev:#x}")),
                shadow = format_args!("{:#x}", sh.buf.first()),
                age_ms = sh.born.elapsed().as_millis() as u64,
                "VICTORY_VRAM_SHADOW: window was displaced when EdgeWrite sent the shadow home"
            );
        }
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    crate::resource::window_hold::counts(out);
    for (n, v) in [
        ("checks", &C_CHECKS),
        ("busy", &C_BUSY),
        ("lost", &C_LOST),
        ("lost_gap", &C_GAP),
        ("lost_bytes", &C_BYTES),
        ("republished", &C_REPUBLISHED),
        ("gone_meanwhile", &C_GONE),
        ("capped", &C_CAPPED),
        ("outranked", &C_OUTRANKED),
        ("displaced_on_home", &C_DISPLACED_ON_HOME),
    ] {
        out.push((format!("vram_shadow.window.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shadow_is_kept_unless_told_otherwise() {
        assert_eq!(parse_mode(None), Mode::All);
        assert_eq!(parse_mode(Some("all")), Mode::All);
        assert_eq!(parse_mode(Some("scratch")), Mode::Scratch);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert!(applies_in(Mode::All, false) && applies_in(Mode::All, true));
        assert!(!applies_in(Mode::Scratch, false) && applies_in(Mode::Scratch, true));
        assert!(!applies_in(Mode::Off, true));
    }
}
