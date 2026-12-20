//! One fixed budget for the host memory a diagnostic dump may hold, and a check that a dump
//! round does not start when the process has no room left under its PSS ceiling.
//!
//! p1-hair and p2-hair (2026-12-19) were stopped by the soak's 20 GiB PSS ceiling in the middle
//! of a dump round: the image dump held every image of a draw at once in one power-of-two host
//! staging buffer (256 MiB, kept in a pool for good) while the pass-target dump began a host
//! buffer for each of ~16 targets. A plain load already sits at 19.4-20.1 GiB by 60-70 s.
//!
//! * `VICTORY_DUMP_MEM_MIB` (default 256, `0` = no limit and no check, the old behaviour): the
//!   most host bytes the dumps hold at once. Every dump buffer takes a [`Reservation`] first, and
//!   a dump that does not fit is skipped and logged instead of growing the process.
//! * `VICTORY_DUMP_HEADROOM_MIB` (default 192): a round also needs this much PSS room *beyond*
//!   its own bytes ([`admit`]), for what the process grows by meanwhile (a plain load adds
//!   ~25 MiB a second at 60 s). The ceiling is `VICTORY_PSS_CEILING_MIB`, which the soak sets
//!   from `--max-rss`; with none known there is no check.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The default of `VICTORY_DUMP_MEM_MIB`.
const DEFAULT_MIB: u64 = 256;
/// The default of `VICTORY_DUMP_HEADROOM_MIB`.
const DEFAULT_HEADROOM_MIB: u64 = 192;

fn env_mib(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
}

/// Bytes held by reservations, and what they are measured against.
#[derive(Debug)]
pub(crate) struct Ledger {
    /// `0` = unlimited.
    budget: u64,
    held: AtomicU64,
    peak: AtomicU64,
    refused: AtomicU64,
}

impl Ledger {
    pub(crate) const fn new(budget: u64) -> Ledger {
        Ledger { budget, held: AtomicU64::new(0), peak: AtomicU64::new(0), refused: AtomicU64::new(0) }
    }

    /// Takes `bytes` if they fit, else says how many are held and the budget.
    pub(crate) fn reserve(&'static self, bytes: u64) -> Result<Reservation, Refusal> {
        let mut held = self.held.load(Relaxed);
        loop {
            let after = held.saturating_add(bytes);
            if self.budget != 0 && after > self.budget {
                self.refused.fetch_add(1, Relaxed);
                return Err(Refusal { wanted: bytes, held, budget: self.budget });
            }
            match self.held.compare_exchange_weak(held, after, Relaxed, Relaxed) {
                Ok(_) => {
                    self.peak.fetch_max(after, Relaxed);
                    return Ok(Reservation { ledger: self, bytes });
                }
                Err(now) => held = now,
            }
        }
    }

    /// Bytes held now.
    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        self.held.load(Relaxed)
    }

    /// The most bytes held at once.
    pub(crate) fn peak(&self) -> u64 {
        self.peak.load(Relaxed)
    }

    /// Reservations refused.
    pub(crate) fn refused(&self) -> u64 {
        self.refused.load(Relaxed)
    }

    /// The budget in bytes (`0` = unlimited).
    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }
}

/// Bytes taken from a [`Ledger`]; dropping it gives them back.
#[must_use = "dropping a reservation gives its bytes back at once"]
#[derive(Debug)]
pub(crate) struct Reservation {
    ledger: &'static Ledger,
    bytes: u64,
}

impl Reservation {
    /// The bytes this holds.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.ledger.held.fetch_sub(self.bytes, Relaxed);
    }
}

/// Why a reservation was not made.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) wanted: u64,
    pub(crate) held: u64,
    pub(crate) budget: u64,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} MiB wanted with {} of {} MiB held (VICTORY_DUMP_MEM_MIB raises the budget)",
            self.wanted.div_ceil(1 << 20),
            self.held >> 20,
            self.budget >> 20
        )
    }
}

/// The host bytes dumps may hold at once.
pub(crate) fn host() -> &'static Ledger {
    static L: std::sync::OnceLock<Ledger> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        crate::counters::register_provider(fields);
        Ledger::new(env_mib("VICTORY_DUMP_MEM_MIB", DEFAULT_MIB) << 20)
    })
}

/// The device memory dump staging may hold at once (`VICTORY_DUMP_VRAM_MIB`, default 768, `0` =
/// no limit). Not process memory: it does not count against the PSS ceiling.
pub(crate) fn device() -> &'static Ledger {
    static L: std::sync::OnceLock<Ledger> = std::sync::OnceLock::new();
    L.get_or_init(|| Ledger::new(env_mib("VICTORY_DUMP_VRAM_MIB", 768) << 20))
}

/// Whether a round that holds `need` bytes may start with `pss` MiB in use under `ceiling` MiB.
/// `Err` carries the room that is left. No `ceiling` = no check.
pub(crate) fn room(pss: Option<u64>, ceiling: Option<u64>, need: u64, headroom: u64) -> Result<(), u64> {
    let (Some(pss), Some(ceiling)) = (pss, ceiling.filter(|&c| c != 0)) else { return Ok(()) };
    let left = ceiling.saturating_sub(pss);
    let wanted = need.div_ceil(1 << 20) + headroom;
    if left >= wanted { Ok(()) } else { Err(left) }
}

/// The ceiling the soak gave this child (`VICTORY_PSS_CEILING_MIB`).
fn ceiling_mib() -> Option<u64> {
    std::env::var("VICTORY_PSS_CEILING_MIB").ok()?.trim().parse().ok()
}

/// Checks the live PSS against the ceiling for a round of `need` host bytes. `Err` is the line to
/// log: the round is skipped, nothing was allocated. The PSS read is cached for a second (a round
/// asks once per matching draw and `smaps_rollup` walks every mapping).
pub(crate) fn admit(need: u64) -> Result<(), String> {
    if host().budget() == 0 {
        return Ok(());
    }
    static CACHE: AtomicU64 = AtomicU64::new(0);
    static AT_MS: AtomicU64 = AtomicU64::new(0);
    let now = monotonic_ms();
    let pss = if now.wrapping_sub(AT_MS.load(Relaxed)) < 1000 && AT_MS.load(Relaxed) != 0 {
        Some(CACHE.load(Relaxed))
    } else {
        let read = crate::host_os::own_pss_mib();
        if let Some(p) = read {
            CACHE.store(p, Relaxed);
            AT_MS.store(now.max(1), Relaxed);
        }
        read
    };
    let headroom = env_mib("VICTORY_DUMP_HEADROOM_MIB", DEFAULT_HEADROOM_MIB);
    room(pss, ceiling_mib(), need, headroom).map_err(|left| {
        format!(
            "dump round skipped: {left} MiB of PSS room under the {} MiB ceiling (PSS {} MiB), {} MiB held + {headroom} MiB headroom wanted \
             (VICTORY_DUMP_HEADROOM_MIB lowers the headroom)",
            ceiling_mib().unwrap_or(0),
            pss.unwrap_or(0),
            need.div_ceil(1 << 20)
        )
    })
}

/// Logs `why` for the first and each power-of-two-th time (a spec re-asks every matching draw).
pub(crate) fn note_skip(why: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(skipped = n, "{why}");
    }
}

/// Milliseconds since the first call.
fn monotonic_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// `dump_mem.*` for the counters file.
fn fields(out: &mut Vec<(String, u64)>) {
    let (h, d) = (host(), device());
    out.push(("dump_mem.host_peak".into(), h.peak()));
    out.push(("dump_mem.host_refused".into(), h.refused()));
    out.push(("dump_mem.device_peak".into(), d.peak()));
    out.push(("dump_mem.device_refused".into(), d.refused()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaked(budget: u64) -> &'static Ledger {
        Box::leak(Box::new(Ledger::new(budget)))
    }

    #[test]
    fn a_reservation_counts_until_dropped() {
        let l = leaked(100);
        let a = l.reserve(60).unwrap();
        assert_eq!(l.held(), 60);
        assert_eq!(l.reserve(50).unwrap_err(), Refusal { wanted: 50, held: 60, budget: 100 });
        let b = l.reserve(40).unwrap();
        assert_eq!((l.held(), l.peak()), (100, 100));
        drop(a);
        assert_eq!(l.held(), 40);
        let c = l.reserve(60).unwrap();
        assert_eq!(l.peak(), 100);
        drop((b, c));
        assert_eq!((l.held(), l.refused()), (0, 1));
    }

    #[test]
    fn rounds_in_sequence_leak_nothing() {
        let l = leaked(256 << 20);
        for round in 0..50u64 {
            let mut held = Vec::new();
            // Each round fills the budget exactly, one image after another, and releases it.
            while let Ok(r) = l.reserve((1 + round % 7) << 20) {
                held.push(r);
            }
            assert!(l.held() <= l.budget() && l.held() + (8 << 20) > l.budget() - (7 << 20));
            held.clear();
            assert_eq!(l.held(), 0, "round {round} left bytes behind");
        }
        assert!(l.peak() <= l.budget());
    }

    #[test]
    fn a_zero_budget_is_unlimited() {
        let l = leaked(0);
        let r = l.reserve(u64::MAX / 4).unwrap();
        assert_eq!(r.bytes(), u64::MAX / 4);
    }

    #[test]
    fn headroom_is_the_ceiling_less_pss_against_need_and_margin() {
        // 20480 ceiling, 19961 in use: 519 MiB left.
        assert_eq!(room(Some(19961), Some(20480), 256 << 20, 512), Err(519));
        assert_eq!(room(Some(19000), Some(20480), 256 << 20, 512), Ok(()));
        assert_eq!(room(Some(19712), Some(20480), 256 << 20, 512), Ok(()), "768 MiB left of 768 wanted");
        assert_eq!(room(Some(19713), Some(20480), 256 << 20, 512), Err(767));
        // Over the ceiling already: nothing left, never an underflow.
        assert_eq!(room(Some(21000), Some(20480), 1, 0), Err(0));
        // Unknown ceiling or unreadable PSS: no check.
        assert_eq!(room(Some(99999), None, 1 << 30, 512), Ok(()));
        assert_eq!(room(Some(99999), Some(0), 1 << 30, 512), Ok(()));
        assert_eq!(room(None, Some(20480), 1 << 30, 512), Ok(()));
    }
}
