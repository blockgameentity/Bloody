//! Dynamic `vram_tiles` slab cap (`VICTORY_TILES_DYNAMIC_CAP`, default OFF).
//!
//! Accepts `1|on|true` (trimmed ASCII case-insensitive, cached `AtomicU8`, no shader cache key).
//! Sizes the `TileSlabPool` byte ceiling from real Vulkan `VK_EXT_memory_budget` headroom and
//! `vram_ledger::Ledger` usage while honoring platform scaling rules:
//! - Unified memory / Steam Deck (16 GiB UMA): cap `0` (`CapTier::UmaOff`).
//! - Small discrete GPUs (`<= 8 GiB`, e.g. GTX 1060 6 GiB): capped at `<= 1 GiB` and headroom-aware.
//! - Medium discrete GPUs (`8..=18 GiB`): up to `3 GiB` leaving `>= 3 GiB` headroom.
//! - Large discrete GPUs (`> 18 GiB`, e.g. RTX 4090 24 GiB): up to `4 GiB` leaving `>= 4 GiB` headroom.
//!
//! Optional `VICTORY_TILES_DYNAMIC_MAX_MIB` overrides the tier target (never raising `<= 8 GiB`
//! cards above `1 GiB` and never eating into the headroom reserve).
//! Every slab byte remains accounted in `vram_ledger::Ledger` under `sparse_window_slabs_copy`.

use std::sync::atomic::{
    AtomicU8, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::time::Duration;

use victory_vulkan::sparse_window::slabs::{SLAB_SIZE, TileSlabPool};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

const SMALL_DISCRETE_LIMIT: u64 = 8 * GIB;
const MEDIUM_DISCRETE_LIMIT: u64 = 18 * GIB;

const SMALL_MAX_BYTES: u64 = GIB;
const MEDIUM_MAX_BYTES: u64 = 3 * GIB;
const LARGE_MAX_BYTES: u64 = 4 * GIB;

const SMALL_MIN_RESERVE: u64 = GIB;
const MEDIUM_RESERVE: u64 = 3 * GIB;
const LARGE_RESERVE: u64 = 4 * GIB;

/// Cold-drain batch scaling when dynamic cap is active and slabs have room.
pub(super) const DEFAULT_COLD_TILES: u64 = 256;
pub(super) const DEFAULT_COLD_TURN: u64 = 4;
const MID_COLD_TILES: u64 = 512;
const HIGH_COLD_TILES: u64 = 1024;
const HIGH_COLD_TURN: u64 = 2;

const HIGH_ROOM_BYTES: u64 = GIB;
const MID_ROOM_BYTES: u64 = 256 * MIB;

/// Adaptive pause durations when the cap is reached or headroom is tight.
const PAUSE_INITIAL: Duration = Duration::from_millis(100);
const PAUSE_MAX: Duration = Duration::from_millis(500);

/// Hardware tier classification reported in `vram_tiles.dynamic_cap.tier`.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CapTier {
    Off = 0,
    UmaOff = 1,
    SmallDiscrete = 2,
    MediumDiscrete = 3,
    LargeDiscrete = 4,
}

/// Pure inputs for [`compute_cap`] (unit-testable without Vulkan).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CapInputs {
    pub is_uma: bool,
    pub device_local_bytes: u64,
    pub driver_budget_bytes: u64,
    pub driver_usage_bytes: u64,
    pub driver_exact: bool,
    pub ledger_total_bytes: u64,
    pub ledger_slab_bytes: u64,
    pub ledger_image_block_bytes: u64,
    pub current_slab_bytes: u64,
    pub override_max_bytes: Option<u64>,
}

/// Pure output of [`compute_cap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CapDecision {
    pub tier: CapTier,
    pub cap_bytes: u64,
    pub non_slab_used_bytes: u64,
    pub headroom_reserve_bytes: u64,
    pub free_headroom_bytes: u64,
    pub available_bytes: u64,
    pub cold_batch_tiles: u64,
    pub cold_turn: u64,
    pub tight_headroom: bool,
    pub cap_reached: bool,
}

/// Parses `VICTORY_TILES_DYNAMIC_CAP` (`1|on|true`, trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn parse_switch(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Parses optional `VICTORY_TILES_DYNAMIC_MAX_MIB`. `0`, empty, invalid, or overflow => `None`.
pub(crate) fn parse_max_mib(v: Option<&str>) -> Option<u64> {
    let raw = v.map(str::trim).filter(|s| !s.is_empty())?;
    let mib = raw.parse::<u64>().ok()?;
    if mib == 0 {
        return None;
    }
    mib.checked_mul(MIB)
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = parse_switch(std::env::var("VICTORY_TILES_DYNAMIC_CAP").ok().as_deref());
    cell.store(if on { 2 } else { 1 }, Release);
    on
}

/// Whether `VICTORY_TILES_DYNAMIC_CAP` is enabled (default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Acquire) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_max_override(cell: &AtomicU64) -> Option<u64> {
    let bytes = parse_max_mib(std::env::var("VICTORY_TILES_DYNAMIC_MAX_MIB").ok().as_deref()).unwrap_or(0);
    cell.store(bytes, Release);
    (bytes != 0).then_some(bytes)
}

#[inline]
fn max_override_bytes() -> Option<u64> {
    static OVERRIDE: AtomicU64 = AtomicU64::new(u64::MAX);
    match OVERRIDE.load(Acquire) {
        u64::MAX => init_max_override(&OVERRIDE),
        0 => None,
        v => Some(v),
    }
}

#[inline]
fn align_down_slab(bytes: u64) -> u64 {
    bytes - (bytes % SLAB_SIZE)
}

/// Computes the dynamic slab byte ceiling and cold-drain scaling from live device/ledger inputs.
pub(super) fn compute_cap(inp: &CapInputs) -> CapDecision {
    if inp.is_uma || inp.device_local_bytes == 0 {
        return CapDecision {
            tier: CapTier::UmaOff,
            cap_bytes: 0,
            non_slab_used_bytes: 0,
            headroom_reserve_bytes: 0,
            free_headroom_bytes: 0,
            available_bytes: 0,
            cold_batch_tiles: 0,
            cold_turn: 0,
            tight_headroom: true,
            cap_reached: true,
        };
    }

    let (tier, tier_max, reserve) = if inp.device_local_bytes <= SMALL_DISCRETE_LIMIT {
        (CapTier::SmallDiscrete, SMALL_MAX_BYTES, (inp.device_local_bytes / 4).max(SMALL_MIN_RESERVE))
    } else if inp.device_local_bytes <= MEDIUM_DISCRETE_LIMIT {
        (CapTier::MediumDiscrete, MEDIUM_MAX_BYTES, MEDIUM_RESERVE)
    } else {
        (CapTier::LargeDiscrete, LARGE_MAX_BYTES, LARGE_RESERVE)
    };

    let effective_budget = if inp.driver_budget_bytes != 0 {
        inp.driver_budget_bytes.min(inp.device_local_bytes)
    } else {
        inp.device_local_bytes
    };

    // Never double-count slabs already included in driver usage; always protect ledger image blocks.
    let slab_accounted = inp.current_slab_bytes.max(inp.ledger_slab_bytes);
    let ledger_non_slab = inp
        .ledger_total_bytes
        .saturating_sub(inp.ledger_slab_bytes)
        .max(inp.ledger_image_block_bytes);
    let non_slab_used = if inp.driver_exact {
        inp.driver_usage_bytes.saturating_sub(slab_accounted).max(ledger_non_slab)
    } else {
        ledger_non_slab
    };

    let free_after_reserve = effective_budget.saturating_sub(non_slab_used).saturating_sub(reserve);
    let upper = match inp.override_max_bytes {
        // Never allow <= 8 GiB cards (e.g. GTX 1060 6 GiB) to exceed 1 GiB even with an override.
        Some(ov) if tier == CapTier::SmallDiscrete => ov.min(SMALL_MAX_BYTES),
        Some(ov) => ov,
        None => tier_max,
    };

    let cap_bytes = align_down_slab(free_after_reserve.min(upper));
    let free_headroom_bytes = effective_budget.saturating_sub(non_slab_used.saturating_add(cap_bytes));
    let available_bytes = cap_bytes.saturating_sub(inp.current_slab_bytes);
    let tight_headroom = free_after_reserve < reserve.min(SLAB_SIZE * 32) || cap_bytes == 0;
    let cap_reached = cap_bytes == 0 || inp.current_slab_bytes.saturating_add(SLAB_SIZE) > cap_bytes;

    let (cold_batch_tiles, cold_turn) = if cap_reached || tight_headroom {
        (DEFAULT_COLD_TILES, DEFAULT_COLD_TURN)
    } else if available_bytes >= HIGH_ROOM_BYTES {
        (HIGH_COLD_TILES, HIGH_COLD_TURN)
    } else if available_bytes >= MID_ROOM_BYTES {
        (MID_COLD_TILES, DEFAULT_COLD_TURN)
    } else {
        (DEFAULT_COLD_TILES, DEFAULT_COLD_TURN)
    };

    CapDecision {
        tier,
        cap_bytes,
        non_slab_used_bytes: non_slab_used,
        headroom_reserve_bytes: reserve,
        free_headroom_bytes,
        available_bytes,
        cold_batch_tiles,
        cold_turn,
        tight_headroom,
        cap_reached,
    }
}

/// Bounded sleep backoff when the dynamic cap is reached or headroom is tight.
pub(super) struct DrainPause {
    next: Duration,
}

impl Default for DrainPause {
    fn default() -> Self {
        Self::new()
    }
}

impl DrainPause {
    pub(super) const fn new() -> Self {
        Self { next: PAUSE_INITIAL }
    }

    pub(super) fn next_sleep(&mut self) -> Duration {
        let cur = self.next;
        self.next = (self.next * 2).min(PAUSE_MAX);
        cur
    }

    pub(super) fn reset(&mut self) {
        self.next = PAUSE_INITIAL;
    }
}

static TIER: AtomicU64 = AtomicU64::new(0);
static CAP_BYTES: AtomicU64 = AtomicU64::new(0);
static MAX_OVERRIDE_BYTES: AtomicU64 = AtomicU64::new(0);
static DEVICE_LOCAL_BYTES: AtomicU64 = AtomicU64::new(0);
static DRIVER_BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
static DRIVER_USAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static DRIVER_EXACT: AtomicU64 = AtomicU64::new(0);
static LEDGER_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
static LEDGER_SLAB_BYTES: AtomicU64 = AtomicU64::new(0);
static LEDGER_IMAGE_BLOCK_BYTES: AtomicU64 = AtomicU64::new(0);
static NON_SLAB_USED_BYTES: AtomicU64 = AtomicU64::new(0);
static HEADROOM_RESERVE_BYTES: AtomicU64 = AtomicU64::new(0);
static FREE_HEADROOM_BYTES: AtomicU64 = AtomicU64::new(0);
static SLAB_BYTES: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_BYTES: AtomicU64 = AtomicU64::new(0);
static COLD_BATCH_TILES: AtomicU64 = AtomicU64::new(DEFAULT_COLD_TILES);
static COLD_TURN: AtomicU64 = AtomicU64::new(DEFAULT_COLD_TURN);
static TIGHT_HEADROOM: AtomicU64 = AtomicU64::new(0);
static CAP_REACHED: AtomicU64 = AtomicU64::new(0);
static REFRESHES: AtomicU64 = AtomicU64::new(0);
static CAP_CHANGES: AtomicU64 = AtomicU64::new(0);
static CAP_DENIALS: AtomicU64 = AtomicU64::new(0);
static CAP_PAUSED_DRAINS: AtomicU64 = AtomicU64::new(0);
static CAP_PAUSED_MS: AtomicU64 = AtomicU64::new(0);
static FRUITLESS_AT_CAP: AtomicU64 = AtomicU64::new(0);

fn read_ledger_bytes() -> (u64, u64, u64) {
    let (mut total, mut slabs, mut image_blocks) = (0u64, 0u64, 0u64);
    for (name, val) in victory_vulkan::vram_ledger::fields() {
        match name.as_str() {
            "vram_alloc.total.bytes" => total = val,
            "vram_alloc.sparse_window_slabs_copy.bytes" => slabs = val,
            "vram_alloc.image_block.bytes" => image_blocks = val,
            _ => {}
        }
    }
    (total, slabs, image_blocks)
}

/// Refreshes the dynamic slab cap from live Vulkan memory budget and `vram_ledger::Ledger`.
pub(super) fn refresh_runtime(pool: &TileSlabPool) -> CapDecision {
    let (is_uma, device_local_bytes) = if let Some(q) = crate::record::shared() {
        let (_, heaps) = q.device().memory_summary();
        let local = heaps.iter().filter(|h| h.1).map(|h| h.0).max().unwrap_or(0);
        (crate::devmem::unified_memory(), local)
    } else {
        (crate::devmem::unified_memory(), 0)
    };
    victory_vulkan::budget::refresh();
    let sample = victory_vulkan::budget::current();
    let (driver_budget_bytes, driver_usage_bytes, driver_exact) =
        sample.map_or((0, 0, false), |s| (s.budget, s.usage, s.exact));
    let (ledger_total_bytes, ledger_slab_bytes, ledger_image_block_bytes) = read_ledger_bytes();
    let current_slab_bytes = pool.stats().2;
    let override_max_bytes = max_override_bytes();

    let decision = compute_cap(&CapInputs {
        is_uma,
        device_local_bytes,
        driver_budget_bytes,
        driver_usage_bytes,
        driver_exact,
        ledger_total_bytes,
        ledger_slab_bytes,
        ledger_image_block_bytes,
        current_slab_bytes,
        override_max_bytes,
    });
    let prev_cap = pool.dynamic_cap();
    pool.set_dynamic_cap(Some(decision.cap_bytes));
    if prev_cap != Some(decision.cap_bytes) {
        CAP_CHANGES.fetch_add(1, Relaxed);
        tracing::info!(
            tier = ?decision.tier,
            cap_mib = decision.cap_bytes >> 20,
            slab_mib = current_slab_bytes >> 20,
            avail_mib = decision.available_bytes >> 20,
            non_slab_mib = decision.non_slab_used_bytes >> 20,
            reserve_mib = decision.headroom_reserve_bytes >> 20,
            free_headroom_mib = decision.free_headroom_bytes >> 20,
            cold_tiles = decision.cold_batch_tiles,
            cold_turn = decision.cold_turn,
            "vram_tiles dynamic slab cap updated"
        );
    }

    REFRESHES.fetch_add(1, Relaxed);
    TIER.store(decision.tier as u64, Relaxed);
    CAP_BYTES.store(decision.cap_bytes, Relaxed);
    MAX_OVERRIDE_BYTES.store(override_max_bytes.unwrap_or(0), Relaxed);
    DEVICE_LOCAL_BYTES.store(device_local_bytes, Relaxed);
    DRIVER_BUDGET_BYTES.store(driver_budget_bytes, Relaxed);
    DRIVER_USAGE_BYTES.store(driver_usage_bytes, Relaxed);
    DRIVER_EXACT.store(u64::from(driver_exact), Relaxed);
    LEDGER_TOTAL_BYTES.store(ledger_total_bytes, Relaxed);
    LEDGER_SLAB_BYTES.store(ledger_slab_bytes, Relaxed);
    LEDGER_IMAGE_BLOCK_BYTES.store(ledger_image_block_bytes, Relaxed);
    NON_SLAB_USED_BYTES.store(decision.non_slab_used_bytes, Relaxed);
    HEADROOM_RESERVE_BYTES.store(decision.headroom_reserve_bytes, Relaxed);
    FREE_HEADROOM_BYTES.store(decision.free_headroom_bytes, Relaxed);
    SLAB_BYTES.store(current_slab_bytes, Relaxed);
    AVAILABLE_BYTES.store(decision.available_bytes, Relaxed);
    COLD_BATCH_TILES.store(decision.cold_batch_tiles, Relaxed);
    COLD_TURN.store(decision.cold_turn, Relaxed);
    TIGHT_HEADROOM.store(u64::from(decision.tight_headroom), Relaxed);
    CAP_REACHED.store(u64::from(decision.cap_reached), Relaxed);
    CAP_DENIALS.store(pool.dynamic_cap_denials(), Relaxed);
    decision
}

/// Active `(cold_tiles, cold_turn)` for `hot::order` (defaults when switch is OFF).
#[inline]
pub(in super::super) fn drain_budget() -> (u64, u64) {
    if !enabled() {
        return (DEFAULT_COLD_TILES, DEFAULT_COLD_TURN);
    }
    (COLD_BATCH_TILES.load(Relaxed).max(DEFAULT_COLD_TILES), COLD_TURN.load(Relaxed).max(1))
}

/// Pauses before draining when the dynamic cap is reached and no free slots remain in existing
/// slabs, avoiding wasted fruitless walks and wakeups. Returns `true` if the drain was paused.
pub(super) fn pause_if_full(pool: &TileSlabPool, pause: &mut DrainPause) -> bool {
    let decision = refresh_runtime(pool);
    if decision.cap_reached && pool.free_slots_existing() == 0 {
        let nap = pause.next_sleep();
        CAP_PAUSED_DRAINS.fetch_add(1, Relaxed);
        CAP_PAUSED_MS.fetch_add(nap.as_millis() as u64, Relaxed);
        std::thread::sleep(nap);
        return true;
    }
    false
}

/// Called after a drain that promoted nothing while dynamic cap is active.
pub(super) fn note_fruitless_drain(pause: &mut DrainPause) {
    if CAP_REACHED.load(Relaxed) != 0 || TIGHT_HEADROOM.load(Relaxed) != 0 {
        let nap = pause.next_sleep();
        FRUITLESS_AT_CAP.fetch_add(1, Relaxed);
        CAP_PAUSED_MS.fetch_add(nap.as_millis() as u64, Relaxed);
        std::thread::sleep(nap);
    }
}

/// Called after a drain that promoted at least one range.
pub(super) fn note_fruitful_drain(pause: &mut DrainPause) {
    pause.reset();
}

/// Exports `vram_tiles.dynamic_cap.*` counters.
pub(super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, val) in [
        ("on", u64::from(enabled())),
        ("tier", TIER.load(Relaxed)),
        ("cap_bytes", CAP_BYTES.load(Relaxed)),
        ("max_override_bytes", MAX_OVERRIDE_BYTES.load(Relaxed)),
        ("device_local_bytes", DEVICE_LOCAL_BYTES.load(Relaxed)),
        ("driver_budget_bytes", DRIVER_BUDGET_BYTES.load(Relaxed)),
        ("driver_usage_bytes", DRIVER_USAGE_BYTES.load(Relaxed)),
        ("driver_exact", DRIVER_EXACT.load(Relaxed)),
        ("ledger_total_bytes", LEDGER_TOTAL_BYTES.load(Relaxed)),
        ("ledger_slab_bytes", LEDGER_SLAB_BYTES.load(Relaxed)),
        ("ledger_image_block_bytes", LEDGER_IMAGE_BLOCK_BYTES.load(Relaxed)),
        ("non_slab_used_bytes", NON_SLAB_USED_BYTES.load(Relaxed)),
        ("headroom_reserve_bytes", HEADROOM_RESERVE_BYTES.load(Relaxed)),
        ("free_headroom_bytes", FREE_HEADROOM_BYTES.load(Relaxed)),
        ("slab_bytes", SLAB_BYTES.load(Relaxed)),
        ("available_bytes", AVAILABLE_BYTES.load(Relaxed)),
        ("cold_batch_tiles", COLD_BATCH_TILES.load(Relaxed)),
        ("cold_turn", COLD_TURN.load(Relaxed)),
        ("tight_headroom", TIGHT_HEADROOM.load(Relaxed)),
        ("cap_reached", CAP_REACHED.load(Relaxed)),
        ("refreshes", REFRESHES.load(Relaxed)),
        ("cap_changes", CAP_CHANGES.load(Relaxed)),
        ("cap_denials", CAP_DENIALS.load(Relaxed)),
        ("cap_paused_drains", CAP_PAUSED_DRAINS.load(Relaxed)),
        ("cap_paused_ms", CAP_PAUSED_MS.load(Relaxed)),
        ("fruitless_at_cap", FRUITLESS_AT_CAP.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.dynamic_cap.{name}"), val));
    }
}

#[cfg(test)]
#[path = "vram_tiles_slab_cap_tests.rs"]
mod tests;
