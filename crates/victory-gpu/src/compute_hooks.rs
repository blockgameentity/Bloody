//! The compute dispatch hook chain, one function for the direct `Dispatch` and the indirect dispatch kinds, so both are timed by
//! [`compute_phase`](crate::compute_phase) (`t.ch.*`). The order is the order the two call sites had: audit, device-memory ledger
//! (direct only), taint, placement census (after the taint hook: it reuses its walk), skin alloc.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_core::ab::live::Live;

use crate::compute_phase::{self as phase, Phase};

/// Lazily initialized `bool` backed by a single relaxed atomic load on the hot path.
struct CachedFlag(AtomicU8);

impl CachedFlag {
    const fn new() -> Self {
        Self(AtomicU8::new(0))
    }

    #[inline]
    fn get(&self, init: impl FnOnce() -> bool) -> bool {
        match self.0.load(Relaxed) {
            1 => false,
            2 => true,
            _ => self.init(init),
        }
    }

    #[cold]
    fn init(&self, init: impl FnOnce() -> bool) -> bool {
        let on = init();
        self.0.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
}

static AUDIT_ACTIVE: CachedFlag = CachedFlag::new();
static PLACEMENT_ACTIVE: CachedFlag = CachedFlag::new();
static SKIN_ACTIVE: CachedFlag = CachedFlag::new();
static TEX_TRACE_ACTIVE: CachedFlag = CachedFlag::new();

#[inline]
fn audit_active() -> bool {
    AUDIT_ACTIVE.get(|| {
        crate::frame_dump::enabled()
            || crate::args_snap::enabled()
            || crate::args_snap::tex_trace::active()
    })
}

#[inline]
fn placement_active() -> bool {
    PLACEMENT_ACTIVE.get(crate::placement::census_enabled)
}

#[inline]
fn skin_active() -> bool {
    SKIN_ACTIVE.get(|| {
        std::env::var("VICTORY_SKIN_ALLOC").is_ok_and(|v| matches!(v.trim(), "1" | "overlap"))
    })
}

/// Whether `VICTORY_TEX_TRACE` is set (single relaxed atomic load after init).
#[inline]
pub(crate) fn tex_trace_active() -> bool {
    TEX_TRACE_ACTIVE.get(crate::args_snap::tex_trace::active)
}

/// The hooks of a compute dispatch recorded on `list`; `direct` = the title's `Dispatch` (the indirect path never took the ledger).
pub(crate) fn run(list: usize, direct: bool) {
    let _call = phase::begin();
    if crate::list::hooks_memo_v3::enabled() && run_memo_v3(list, direct) {
        return;
    }
    if audit_active() {
        crate::indirect_audit::note_compute_dispatch(list);
    }
    phase::mark(Phase::Audit);
    if direct {
        crate::devmem::on_dispatch(list, true);
        phase::mark(Phase::Devmem);
    }
    crate::taint::on_dispatch(list);
    if placement_active() {
        crate::placement::on_dispatch(list);
    }
    if crate::phys::vram_shadow::audit::consumers_active() {
        crate::phys::vram_shadow::audit::on_dispatch(list);
    }
    phase::mark(Phase::Placement);
    if skin_active() {
        crate::skin_alloc::on_dispatch(list);
    }
    phase::mark(Phase::Skin);
}

#[inline]
fn placement_due_now() -> bool {
    static CFG: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let &(every, mask) = CFG.get_or_init(|| {
        let e = if std::env::var("VICTORY_PLACEMENT_STATS").ok().as_deref() == Some("0") {
            0
        } else {
            std::env::var("VICTORY_PLACEMENT_EVERY")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(crate::placement::DEFAULT_EVERY)
        };
        (e, if e.is_power_of_two() { e - 1 } else { u64::MAX })
    });
    if every == 0 {
        return false;
    }
    let f = crate::frame::current();
    if mask != u64::MAX { f & mask == 0 } else { f % every == 0 }
}

#[inline]
fn run_memo_v3(list: usize, direct: bool) -> bool {
    // Note: `vram_tiles_wait::ledger_on()` (enabled globally under `VICTORY_FAULT_FAST_V2=1`)
    // intentionally stays eligible: `record_list` accumulates the union of written ranges per
    // list until `Reset` (which also calls `roots::reset_list` -> `meta.mark_reset()`), so on a
    // memo hit those exact ranges were already recorded on the preceding miss.
    if audit_active()
        || (direct && crate::devmem::mode() != victory_devmem::Mode::Off)
        || placement_due_now()
        || crate::phys::vram_shadow::audit::consumers_active()
        || skin_active()
    {
        return false;
    }
    use crate::list::hooks_memo_v3::{self as memo, HookProbe};
    let Some((epochs, probe)) = memo::probe_hooks(list) else {
        // Outer guards already proved audit, devmem, placement census, shadow audit,
        // and skin alloc are inactive for this dispatch; run only taint directly
        // instead of bouncing back through the full hook chain (~959k wasted calls in
        // r200-w10-all-warm when a pending compute pipeline poisoned PENDING_FRAME).
        crate::taint::on_dispatch(list);
        return true;
    };
    if probe == HookProbe::Hit {
        phase::mark(Phase::Handoff);
        return true;
    }
    let before = memo::begin_hooks_miss(list);
    crate::taint::on_dispatch(list);
    memo::finish_hooks_miss(list, epochs, before);
    true
}

/// Whether the dispatch about to be recorded on `list` never runs and nothing of it is to be noted: the caller leaves (`taint::dead`).
#[inline]
pub(crate) fn dead(list: usize) -> bool {
    !audit_active() && !skin_active() && crate::taint::dead::dispatch(list)
}

/// A runtime switch of one cut of the chain: on unless `VICTORY_CH_<NAME>=0`, or off unless `=1` ([`Switch::opt_in`]); tests force it.
pub(crate) struct Switch {
    var: &'static str,
    /// Its in-run A/B override (`victory_core::ab::live`).
    live: Option<Live>,
    default: bool,
    on: CachedFlag,
    #[cfg(test)]
    force: AtomicU8,
}

impl Switch {
    pub(crate) const fn new(var: &'static str, live: Option<Live>) -> Self {
        Self {
            var,
            live,
            default: true,
            on: CachedFlag::new(),
            #[cfg(test)]
            force: AtomicU8::new(0),
        }
    }

    /// Off unless the variable is set, and not to `0`.
    pub(crate) const fn opt_in(mut self) -> Self {
        self.default = false;
        self
    }

    pub(crate) fn name(&self) -> &'static str {
        self.var
    }

    #[inline]
    pub(crate) fn on(&self) -> bool {
        #[cfg(test)]
        match self.force.load(Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        if let Some(on) = self.live.and_then(victory_core::ab::live::get) {
            return on;
        }
        self.on.get(|| std::env::var_os(self.var).map_or(self.default, |v| v != "0"))
    }

    /// Tests and benches: `Some(on)` overrides the switch, `None` gives it back.
    #[cfg(test)]
    pub(crate) fn force(&self, on: Option<bool>) {
        self.force.store(on.map_or(0, |b| 1 + u8::from(!b)), Relaxed);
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
/// `VICTORY_CH_NOTE_GROUP=1` (off: no gain in w362): a dispatch's shadow and tile notes have one memo (`taint::note_group`).
pub(crate) static NOTE_GROUP: Switch = Switch::new("VICTORY_CH_NOTE_GROUP", Some(Live::ChNoteGroup)).opt_in();
/// `VICTORY_LIST_HOOKS_V2` (default ON; `=0` disables): a table's constant buffer views are no part of its walk's key (`taint::walk::split`), the shadow notes of a
/// dispatch have one memo (`taint::note_group`), and what the kernel lists say of a program is kept (`vram_shadow::admit`).
pub(crate) static LIST_HOOKS_V2: Switch = Switch::new("VICTORY_LIST_HOOKS_V2", None);
/// `VICTORY_CH_END_MEMO`: how far a root table is readable is asked once a stretch (`readable_memo`).
pub(crate) static END_MEMO: Switch = Switch::new("VICTORY_CH_END_MEMO", Some(Live::ChEndMemo));
