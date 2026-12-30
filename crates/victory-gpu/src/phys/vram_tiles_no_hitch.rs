//! `VICTORY_TILE_NO_HITCH=1` (accepts `1|on|true`, default off): preemptive anti-hitch policy for
//! `vram_tiles`, `vram_shadow`, and `indirect_args` arenas.
//!
//! Root causes measured in `r200-native4k-3200` and `r200-reflex2-4k-v2`:
//! 1. Multiple guest threads concurrently fault-demoting the same 64 KiB tile (`page 41568`, `41626`,
//!    `11875`, `11915`, `41579`) emitted duplicate WARNs, ran duplicate `REG` lookups/demote paths, and
//!    queued behind `tile.gate` held across up to 64-tile GPU waits (`wait.tile_gate` 1.15 ms/f job +
//!    0.37 ms/f submit, max 99 ms).
//! 2. Scattered bulk CPU writes (e.g. `0x73d033..0x73d06e`, 22 pages; `vcruntime140.dll`,
//!    `+0x50e23ed`, `+0x5384ff5`, `+0x4dac795`) bypassed sequential-only `write_ahead` and faulted page
//!    by page.
//! 3. `0x73915ad800+1144064` started inside `0x73915a0000` (already fault-demoted 4x by `vram_tiles`
//!    at `+0x50e23ed`), yet `vram_shadow` still shadowed it because 1 hostile granule stayed under
//!    `EDGE_SLACK + granules / 16`.
//! 4. `indirect_args` pages rotated through `0xf5200000..0xf6e00000` (47+ distinct 64 KiB pages in
//!    one run, hitting `CS_ScreenProbes_*`, `CS_ComputeDerivedLightClusters`, `bvh_skinning:*`) and
//!    appeared with `reason=indirect_args ... cooling=1`.

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicU8,
    Ordering::{Acquire, Relaxed, Release},
};

use parking_lot::{MutexGuard, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use victory_devmem::GRANULE;

/// 1 MiB window for preemptive CPU-fault neighborhood quarantine.
pub(crate) const WINDOW_BYTES: u64 = 1 << 20;
/// 2 MiB arena for preemptive dynamic `indirect_args` ring classification.
pub(crate) const ARENA_BYTES: u64 = 2 << 20;
/// Distinct faulted granules in one window within `WINDOW_BURST_FRAMES` that trigger quarantine.
pub(crate) const WINDOW_BURST_GRANULES: usize = 2;
/// Frame window for grouping scattered CPU faults inside one 1 MiB window.
pub(crate) const WINDOW_BURST_FRAMES: u64 = 60;
/// Distinct faulted granules from one guest RIP before it counts as a bulk CPU writer.
pub(crate) const BULK_RIP_GRANULES: usize = 2;
/// Distinct `indirect_args` pages in one 2 MiB arena before the arena is kept host whole.
pub(crate) const ARGS_ARENA_PAGES: usize = 3;
/// Escalating quarantine holds (frames) before a window stays permanently host.
pub(crate) const HOLD_FIRST_FRAMES: u64 = 600;
pub(crate) const HOLD_MAX_FRAMES: u64 = 9600;
/// Episodes before a relapsing window is banned for the run.
pub(crate) const MAX_EPISODES: u32 = 3;
/// Bounded `GATED` tile-gate batch size under `VICTORY_TILE_NO_HITCH=1`.
pub(crate) const NO_HITCH_GATED: usize = 16;
/// Spin attempts before falling back to blocking `__futex_wait` on `tile.gate`.
pub(crate) const GATE_SPIN_ITERS: u32 = 64;

const MAX_WINDOWS: usize = 4096;
const MAX_RIPS: usize = 1024;
const MAX_STRUCK: usize = 8192;
const MAX_ARENAS: usize = 512;

/// Test hook: 0 = env decides, 1 = forced on, 2 = forced off.
#[cfg(test)]
pub(crate) static FORCE: AtomicU8 = AtomicU8::new(0);

#[inline]
pub(crate) fn parse_switch(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true")
    )
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_switch(std::env::var("VICTORY_TILE_NO_HITCH").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Release);
    on
}

/// Whether `VICTORY_TILE_NO_HITCH` is active (default off; accepts `1|on|true`).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Acquire) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[derive(Default)]
struct WindowEntry {
    granules: smallvec::SmallVec<[u64; 4]>,
    first_frame: u64,
    until: u64,
    episodes: u32,
}

#[derive(Default)]
pub(crate) struct State {
    windows: FxHashMap<u64, WindowEntry>,
    rip_granules: FxHashMap<u64, smallvec::SmallVec<[u64; 4]>>,
    bulk_rips: FxHashSet<u64>,
    struck_write_granules: FxHashSet<u64>,
    struck_write_subpages: FxHashMap<u64, u16>,
    args_arena_pages: FxHashMap<u64, smallvec::SmallVec<[u64; 4]>>,
    args_arenas: FxHashSet<u64>,
}

impl State {
    pub(crate) fn record_fault(&mut self, va: u64, rip: u64, write: bool, ours: bool, frame: u64) -> bool {
        if ours || va < 0x10000 {
            return false;
        }
        let g = va / GRANULE;
        if write {
            if self.struck_write_granules.len() >= MAX_STRUCK && !self.struck_write_granules.contains(&g) {
                self.struck_write_granules.clear();
                self.struck_write_subpages.clear();
            }
            self.struck_write_granules.insert(g);
            let sub_bit = 1u16 << (((va % GRANULE) / crate::phys::vram_shadow::args::split::SUBPAGE_BYTES) as u32);
            *self.struck_write_subpages.entry(g).or_default() |= sub_bit;
        }
        let mut is_bulk_rip = false;
        if rip != 0 {
            if self.rip_granules.len() >= MAX_RIPS && !self.rip_granules.contains_key(&rip) {
                self.rip_granules.clear();
                self.bulk_rips.clear();
            }
            let seen = self.rip_granules.entry(rip).or_default();
            if !seen.contains(&g) && seen.len() < BULK_RIP_GRANULES + 2 {
                seen.push(g);
            }
            if seen.len() >= BULK_RIP_GRANULES {
                self.bulk_rips.insert(rip);
                is_bulk_rip = true;
            }
        }
        let w = va / WINDOW_BYTES;
        if self.windows.len() >= MAX_WINDOWS && !self.windows.contains_key(&w) {
            self.windows.retain(|_, e| e.until == u64::MAX || frame < e.until);
            if self.windows.len() >= MAX_WINDOWS {
                self.windows.clear();
            }
        }
        let entry = self.windows.entry(w).or_insert_with(|| WindowEntry {
            granules: smallvec::SmallVec::new(),
            first_frame: frame,
            until: 0,
            episodes: 0,
        });
        if entry.until == u64::MAX {
            return false;
        }
        if frame < entry.until {
            return false;
        }
        if frame.saturating_sub(entry.first_frame) > WINDOW_BURST_FRAMES {
            entry.granules.clear();
            entry.first_frame = frame;
        }
        if !entry.granules.contains(&g) {
            entry.granules.push(g);
        }
        if entry.granules.len() >= WINDOW_BURST_GRANULES || (write && is_bulk_rip) {
            entry.episodes = entry.episodes.saturating_add(1);
            entry.until = if entry.episodes >= MAX_EPISODES {
                u64::MAX
            } else {
                let shift = (entry.episodes - 1).saturating_mul(2).min(8);
                let hold = HOLD_FIRST_FRAMES.saturating_mul(1 << shift).min(HOLD_MAX_FRAMES);
                frame.saturating_add(hold)
            };
            entry.granules.clear();
            entry.first_frame = frame;
            return true;
        }
        false
    }

    pub(crate) fn is_window_quarantined(&self, va: u64, frame: u64) -> bool {
        self.windows.get(&(va / WINDOW_BYTES)).is_some_and(|e| frame < e.until)
    }

    pub(crate) fn has_struck_write_in(&self, start: u64, len: u64) -> bool {
        if len == 0 || self.struck_write_granules.is_empty() {
            return false;
        }
        let lo = start / GRANULE;
        let hi = start.saturating_add(len.max(1) - 1) / GRANULE;
        if hi.saturating_sub(lo) <= 256 {
            (lo..=hi).any(|g| self.struck_write_granules.contains(&g))
        } else {
            self.struck_write_granules.iter().any(|&g| g >= lo && g <= hi)
        }
    }

    pub(crate) fn has_struck_write_subpage_in(&self, start: u64, len: u64) -> bool {
        if len == 0 || self.struck_write_subpages.is_empty() {
            return false;
        }
        let end = start.saturating_add(len);
        let lo = start / GRANULE;
        let hi = end.saturating_sub(1) / GRANULE;
        let span_pages = hi.saturating_sub(lo);
        let mask_fn = crate::phys::vram_shadow::args::split::subpage_mask_in_granule;
        if span_pages > 64 && (self.struck_write_subpages.len() as u64) < span_pages {
            self.struck_write_subpages
                .iter()
                .any(|(&g, &mask)| g >= lo && g <= hi && (mask & mask_fn(g, start, end)) != 0)
        } else {
            (lo..=hi).any(|g| {
                self.struck_write_subpages
                    .get(&g)
                    .is_some_and(|&mask| (mask & mask_fn(g, start, end)) != 0)
            })
        }
    }

    pub(crate) fn record_args_range(&mut self, start: u64, len: u64) -> bool {
        if len == 0 || start < 0x10000 {
            return false;
        }
        if super::args::split_wire::enabled() && len >= super::args::split_wire::large_buffer_exempt_bytes() {
            return false;
        }
        let lo = start / GRANULE;
        let hi = start.saturating_add(len.max(1) - 1) / GRANULE;
        let mut promoted_arena = false;
        for g in lo..=hi.min(lo.saturating_add(64)) {
            let va = g * GRANULE;
            let a = va / ARENA_BYTES;
            if self.args_arenas.contains(&a) {
                continue;
            }
            if self.args_arena_pages.len() >= MAX_ARENAS && !self.args_arena_pages.contains_key(&a) {
                self.args_arena_pages.clear();
            }
            let pages = self.args_arena_pages.entry(a).or_default();
            if !pages.contains(&g) && pages.len() < ARGS_ARENA_PAGES + 1 {
                pages.push(g);
            }
            if pages.len() >= ARGS_ARENA_PAGES {
                self.args_arenas.insert(a);
                promoted_arena = true;
            }
        }
        promoted_arena
    }

    pub(crate) fn in_args_arena(&self, va: u64) -> bool {
        self.args_arenas.contains(&(va / ARENA_BYTES))
    }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        self.windows.clear();
        self.rip_granules.clear();
        self.bulk_rips.clear();
        self.struck_write_granules.clear();
        self.struck_write_subpages.clear();
        self.args_arena_pages.clear();
        self.args_arenas.clear();
    }
}

static STATE: RwLock<Option<State>> = RwLock::new(None);
static ANY_WINDOWS: AtomicBool = AtomicBool::new(false);
static ANY_STRUCK: AtomicBool = AtomicBool::new(false);
static ANY_ARENAS: AtomicBool = AtomicBool::new(false);

static WINDOWS_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static WINDOW_SKIPS: AtomicU64 = AtomicU64::new(0);
static ARENAS_CLASSIFIED: AtomicU64 = AtomicU64::new(0);
static ARENA_SKIPS: AtomicU64 = AtomicU64::new(0);
static ARENA_SPECULATIVE_SKIPS: AtomicU64 = AtomicU64::new(0);
static SHADOW_SUBPAGE_ALLOWS: AtomicU64 = AtomicU64::new(0);
static SHADOW_SUBPAGE_BLOCKS: AtomicU64 = AtomicU64::new(0);
static DEDUP_FAULTS: AtomicU64 = AtomicU64::new(0);
static GATE_SPINS_WON: AtomicU64 = AtomicU64::new(0);
static GATE_CONTENDED: AtomicU64 = AtomicU64::new(0);
static ARGS_HOST_DEMOTES: AtomicU64 = AtomicU64::new(0);

/// Records a guest CPU fault on a promoted tile (`vram_tiles_sync::on_fault`).
pub(crate) fn note_fault(va: u64, rip: u64, write: bool, ours: bool) {
    if !enabled() || ours || va < 0x10000 {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    let frame = crate::frame::current();
    let mut guard = STATE.write();
    let st = guard.get_or_insert_with(State::default);
    let q = st.record_fault(va, rip, write, ours, frame);
    if write && !st.struck_write_granules.is_empty() {
        ANY_STRUCK.store(true, Release);
    }
    if q {
        ANY_WINDOWS.store(true, Release);
    }
    drop(guard);
    if q {
        WINDOWS_QUARANTINED.fetch_add(1, Relaxed);
        super::super::fast::bump_skip_epoch();
    }
}

/// Records an `indirect_args` range; promotes its 2 MiB arena once `ARGS_ARENA_PAGES` distinct pages appear.
pub(crate) fn note_args_range(start: u64, len: u64) {
    if !enabled() || len == 0 || start < 0x10000 {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
    let promoted = {
        let mut guard = STATE.write();
        let st = guard.get_or_insert_with(State::default);
        let p = st.record_args_range(start, len);
        if p {
            ANY_ARENAS.store(true, Release);
        }
        p
    };
    if promoted {
        ARENAS_CLASSIFIED.fetch_add(1, Relaxed);
        super::super::fast::bump_skip_epoch();
    }
}

/// Demotes live tiles overlapping an `indirect_args` range with permanent `MarkHost` under `VICTORY_TILE_NO_HITCH=1`.
pub(crate) fn demote_args_range(start: u64, len: u64) -> u64 {
    if !enabled() {
        return super::super::sync::demote_written_range(start, len);
    }
    let _tag = super::super::reglock::tag(super::super::reglock::Site::Demote);
    let keys = super::super::REG
        .lock_for(super::super::remap_fast::Inflight::None)
        .live_keys_in_va_range(start, len);
    if keys.is_empty() {
        return 0;
    }
    super::super::fast::bump_skip_epoch();
    let d = super::super::demote::demote_keys_batch(&keys, super::super::demote::DemotePolicy::MarkHost) as u64;
    ARGS_HOST_DEMOTES.fetch_add(d, Relaxed);
    d
}

/// Lock-free-guarded check for `written::keep_on_host` / `any_on_host`.
#[inline]
pub(crate) fn keep_on_host(va: u64) -> bool {
    if !enabled() {
        return false;
    }
    let check_arena = ANY_ARENAS.load(Acquire);
    let check_win = ANY_WINDOWS.load(Acquire);
    if !check_arena && !check_win {
        return false;
    }
    let guard = STATE.read();
    let Some(st) = guard.as_ref() else { return false };
    if check_arena && st.in_args_arena(va) {
        if super::args::split_wire::enabled() && !super::args::split_wire::arena_blocks_page(va) {
            ARENA_SPECULATIVE_SKIPS.fetch_add(1, Relaxed);
        } else {
            ARENA_SKIPS.fetch_add(1, Relaxed);
            return true;
        }
    }
    if check_win && st.is_window_quarantined(va, crate::frame::current()) {
        WINDOW_SKIPS.fetch_add(1, Relaxed);
        return true;
    }
    false
}

#[inline]
pub(crate) fn any_on_host(vas: &[u64]) -> bool {
    if !enabled() || vas.is_empty() {
        return false;
    }
    let check_arena = ANY_ARENAS.load(Acquire);
    let check_win = ANY_WINDOWS.load(Acquire);
    if !check_arena && !check_win {
        return false;
    }
    let guard = STATE.read();
    let Some(st) = guard.as_ref() else { return false };
    let now = crate::frame::current();
    for &va in vas {
        if check_arena && st.in_args_arena(va) {
            if super::args::split_wire::enabled() && !super::args::split_wire::arena_blocks_page(va) {
                ARENA_SPECULATIVE_SKIPS.fetch_add(1, Relaxed);
            } else {
                ARENA_SKIPS.fetch_add(1, Relaxed);
                return true;
            }
        }
        if check_win && st.is_window_quarantined(va, now) {
            WINDOW_SKIPS.fetch_add(1, Relaxed);
            return true;
        }
    }
    false
}

/// Diagnostic reason for `first_uncovered_reason` (`vram_tiles_evict.rs`).
#[inline]
pub(crate) fn reason(va: u64) -> Option<&'static str> {
    if !enabled() {
        return None;
    }
    let check_arena = ANY_ARENAS.load(Acquire);
    let check_win = ANY_WINDOWS.load(Acquire);
    if !check_arena && !check_win {
        return None;
    }
    let guard = STATE.read();
    let st = guard.as_ref()?;
    if check_arena && st.in_args_arena(va) {
        if !super::args::split_wire::enabled() || super::args::split_wire::arena_blocks_page(va) {
            return Some("indirect_args_arena");
        }
    }
    if check_win && st.is_window_quarantined(va, crate::frame::current()) {
        return Some("cpu_fault_quarantine");
    }
    None
}

/// Whether `[start, start + len)` intersects a classified `indirect_args` arena (for `placement_kernels`).
#[inline]
pub(crate) fn overlaps_args_arena(start: u64, len: u64) -> bool {
    if !enabled() || !ANY_ARENAS.load(Acquire) || len == 0 {
        return false;
    }
    let lo = start / ARENA_BYTES;
    let hi = start.saturating_add(len.max(1) - 1) / ARENA_BYTES;
    let in_arena = {
        let guard = STATE.read();
        guard.as_ref().is_some_and(|st| (lo..=hi).any(|a| st.args_arenas.contains(&a)))
    };
    if !in_arena {
        return false;
    }
    if super::args::split_wire::enabled() {
        return super::args::split_wire::arena_blocks_range(start, len);
    }
    true
}

/// Cross-system handoff to `vram_shadow`: refuse to shadow ranges with a guest CPU write fault.
#[inline]
pub(crate) fn blocks_shadow(start: u64, len: u64) -> bool {
    if !enabled() || !ANY_STRUCK.load(Acquire) || len == 0 {
        return false;
    }
    let guard = STATE.read();
    let Some(st) = guard.as_ref() else { return false };
    if super::args::split_wire::enabled() {
        if st.has_struck_write_subpage_in(start, len) {
            SHADOW_SUBPAGE_BLOCKS.fetch_add(1, Relaxed);
            return true;
        }
        if st.has_struck_write_in(start, len) {
            SHADOW_SUBPAGE_ALLOWS.fetch_add(1, Relaxed);
        }
        return false;
    }
    st.has_struck_write_in(start, len)
}

/// Batch gate limit for `vram_tiles_demote::demote_group`.
#[inline]
pub(crate) fn gated_limit(default: usize) -> usize {
    if enabled() { default.min(NO_HITCH_GATED) } else { default }
}

/// Records a duplicate concurrent fault on an already-dead tile (winner is already demoting/opening).
#[inline]
pub(crate) fn note_dedup_fault() {
    DEDUP_FAULTS.fetch_add(1, Relaxed);
}

/// Spin-then-park acquisition for `tile.gate` to avoid `__futex_wait` on brief holds.
#[inline]
pub(crate) fn lock_gate(gate: &parking_lot::Mutex<()>) -> MutexGuard<'_, ()> {
    if let Some(g) = gate.try_lock() {
        return g;
    }
    if enabled() {
        for _ in 0..GATE_SPIN_ITERS {
            std::hint::spin_loop();
            if let Some(g) = gate.try_lock() {
                GATE_SPINS_WON.fetch_add(1, Relaxed);
                return g;
            }
        }
        GATE_CONTENDED.fetch_add(1, Relaxed);
    }
    let _span = crate::critspan::WAIT_TILE_GATE.span();
    let in_svc = crate::devmem::svc::in_service();
    if in_svc {
        crate::devmem::svc::phase(crate::devmem::svc::Phase::TileGate);
    }
    let g = gate.lock();
    if in_svc {
        crate::devmem::svc::phase(crate::devmem::svc::Phase::Answer);
    }
    g
}

fn counts(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("on", u64::from(enabled())),
        ("windows_quarantined", WINDOWS_QUARANTINED.load(Relaxed)),
        ("window_skips", WINDOW_SKIPS.load(Relaxed)),
        ("arenas_classified", ARENAS_CLASSIFIED.load(Relaxed)),
        ("arena_skips", ARENA_SKIPS.load(Relaxed)),
        ("arena_speculative_skips", ARENA_SPECULATIVE_SKIPS.load(Relaxed)),
        ("shadow_subpage_allows", SHADOW_SUBPAGE_ALLOWS.load(Relaxed)),
        ("shadow_subpage_blocks", SHADOW_SUBPAGE_BLOCKS.load(Relaxed)),
        ("dedup_faults", DEDUP_FAULTS.load(Relaxed)),
        ("gate_spins_won", GATE_SPINS_WON.load(Relaxed)),
        ("gate_contended", GATE_CONTENDED.load(Relaxed)),
        ("args_host_demotes", ARGS_HOST_DEMOTES.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.no_hitch.{name}"), val));
    }
}

#[cfg(test)]
pub(crate) fn test_reset() {
    if let Some(st) = STATE.write().as_mut() {
        st.clear();
    }
    ANY_WINDOWS.store(false, Release);
    ANY_STRUCK.store(false, Release);
    ANY_ARENAS.store(false, Release);
}

#[cfg(test)]
#[path = "vram_tiles_no_hitch_tests.rs"]
mod tests;
