//! The compute dispatch hook chain, one function for the direct `Dispatch` and the indirect dispatch kinds, so both are timed by
//! [`compute_phase`](crate::compute_phase) (`t.ch.*`). The order is the order the two call sites had: audit, device-memory ledger
//! (direct only), taint, placement census (after the taint hook: it reuses its walk), skin alloc.

use victory_core::ab::live::Live;

use crate::compute_phase::{self as phase, Phase};

/// The hooks of a compute dispatch recorded on `list`; `direct` = the title's `Dispatch` (the indirect path never took the ledger).
pub(crate) fn run(list: usize, direct: bool) {
    let _call = phase::begin();
    crate::indirect_audit::note_compute_dispatch(list);
    phase::mark(Phase::Audit);
    if direct {
        crate::devmem::on_dispatch(list, true);
        phase::mark(Phase::Devmem);
    }
    crate::taint::on_dispatch(list);
    crate::placement::on_dispatch(list);
    phase::mark(Phase::Placement);
    crate::skin_alloc::on_dispatch(list);
    phase::mark(Phase::Skin);
}

/// A runtime switch of one cut of the chain: on unless `VICTORY_CH_<NAME>=0`; tests force it.
pub(crate) struct Switch {
    var: &'static str,
    /// Its in-run A/B override (`victory_core::ab::live`).
    live: Option<Live>,
    on: std::sync::OnceLock<bool>,
    #[cfg(test)]
    force: std::sync::atomic::AtomicU8,
}

impl Switch {
    pub(crate) const fn new(var: &'static str, live: Option<Live>) -> Self {
        Self {
            var,
            live,
            on: std::sync::OnceLock::new(),
            #[cfg(test)]
            force: std::sync::atomic::AtomicU8::new(0),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        self.var
    }

    #[inline]
    pub(crate) fn on(&self) -> bool {
        #[cfg(test)]
        match self.force.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        if let Some(on) = self.live.and_then(victory_core::ab::live::get) {
            return on;
        }
        *self.on.get_or_init(|| std::env::var_os(self.var).is_none_or(|v| v != "0"))
    }

    /// Tests and benches: `Some(on)` overrides the switch, `None` gives it back.
    #[cfg(test)]
    pub(crate) fn force(&self, on: Option<bool>) {
        self.force.store(on.map_or(0, |b| 1 + u8::from(!b)), std::sync::atomic::Ordering::Relaxed);
    }
}

/// `VICTORY_CH_SKIP_EMPTY`: a tile / shadow note of an empty range list is not made (it changes nothing).
pub(crate) static SKIP_EMPTY: Switch = Switch::new("VICTORY_CH_SKIP_EMPTY", Some(Live::ChSkipEmpty));
/// `VICTORY_CH_EXTRA_COUNT_FIRST`: `extra_compute_uavs` asks a table's slot count before its readable end.
pub(crate) static EXTRA_COUNT_FIRST: Switch = Switch::new("VICTORY_CH_EXTRA_COUNT_FIRST", Some(Live::ChExtraCountFirst));
/// `VICTORY_CH_ROOTS_POOL`: a dispatch's walk results are built in recycled vectors.
pub(crate) static ROOTS_POOL: Switch = Switch::new("VICTORY_CH_ROOTS_POOL", Some(Live::ChRootsPool));
/// `VICTORY_CH_BOOK_FX`: the book's maps hash with Fx instead of SipHash.
pub(crate) static BOOK_FX: Switch = Switch::new("VICTORY_CH_BOOK_FX", None);
/// `VICTORY_CH_BOOK_LEAN`: a dropped dispatch does not ask the book `any` / `clears` (only a ready one reads them).
pub(crate) static BOOK_LEAN: Switch = Switch::new("VICTORY_CH_BOOK_LEAN", Some(Live::ChBookLean));
/// `VICTORY_CH_PARAMS_ONCE`: a dispatch's two table walks share one read of the list's root addresses.
pub(crate) static PARAMS_ONCE: Switch = Switch::new("VICTORY_CH_PARAMS_ONCE", Some(Live::ChParamsOnce));
