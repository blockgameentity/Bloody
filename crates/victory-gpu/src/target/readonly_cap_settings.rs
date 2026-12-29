//! Environment switches of the read-only texture cap (`readonly_cap`).

use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::*;

/// Tighter defaults when `VICTORY_MEM_BUDGET_V2=1` and user has not overridden env vars.
/// Tuned from `r200-w6-rt-all-v2`: `2048/2560 MiB` with `300f` age thrashed at 34-44% reopen
/// (613/933 reopened) because the live bindless set is ~2.8-3.0 GiB. `2816/3584 MiB` with
/// `450f` age reclaims genuinely idle textures while avoiding reopen storms and hole growth.
pub(super) const V2_DEFAULT_CAP_MIB: u64 = 2816;
pub(super) const V2_DEFAULT_MAX_CAP_MIB: u64 = 3584;
pub(super) const V2_DEFAULT_MIN_AGE_FRAMES: u64 = 450;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    pub(super) cap_bytes: u64,
    pub(super) max_cap_bytes: u64,
    pub(super) min_age_frames: u64,
    pub(super) thrash_guard: bool,
}

fn parse_mib(val: Option<&str>, default_mib: u64) -> u64 {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => match s.parse::<u64>() {
            Ok(0) => 0,
            Ok(mib) => mib.checked_mul(1 << 20).unwrap_or(default_mib << 20),
            Err(_) => default_mib << 20,
        },
        None => default_mib << 20,
    }
}

pub(super) fn parse_settings(cap_mib: Option<&str>, min_age: Option<&str>) -> Settings {
    parse_settings_full(cap_mib, None, min_age, None)
}

pub(super) fn parse_settings_full(
    cap_mib: Option<&str>,
    max_cap_mib: Option<&str>,
    min_age: Option<&str>,
    thrash_guard: Option<&str>,
) -> Settings {
    parse_settings_with_v2(cap_mib, max_cap_mib, min_age, thrash_guard, false)
}

pub(super) fn parse_settings_with_v2(
    cap_mib: Option<&str>,
    max_cap_mib: Option<&str>,
    min_age: Option<&str>,
    thrash_guard: Option<&str>,
    v2: bool,
) -> Settings {
    let default_cap = if v2 { V2_DEFAULT_CAP_MIB } else { DEFAULT_CAP_MIB };
    let default_max_cap = if v2 { V2_DEFAULT_MAX_CAP_MIB } else { DEFAULT_MAX_CAP_MIB };
    let default_min_age = if v2 { V2_DEFAULT_MIN_AGE_FRAMES } else { DEFAULT_MIN_AGE_FRAMES };
    let cap_bytes = parse_mib(cap_mib, default_cap);
    let parsed_max = match max_cap_mib.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .and_then(|mib| mib.checked_mul(1 << 20))
            .unwrap_or(default_max_cap << 20),
        None => default_max_cap << 20,
    };
    let max_cap_bytes = parsed_max.max(cap_bytes);
    let min_age_frames = min_age
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default_min_age);
    let thrash_guard = thrash_guard
        .map(str::trim)
        .is_none_or(|s| s != "0");
    Settings {
        cap_bytes,
        max_cap_bytes,
        min_age_frames,
        thrash_guard,
    }
}

#[cold]
fn init_settings(
    cap_slot: &AtomicU64,
    max_cap_slot: &AtomicU64,
    age_slot: &AtomicU64,
    guard_slot: &AtomicU64,
) -> Settings {
    let v2 = crate::pipeline::cold_evict::mem_budget_v2();
    let s = parse_settings_with_v2(
        std::env::var("VICTORY_TEX_READONLY_CAP_MIB").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_MAX_CAP_MIB").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_MIN_AGE").ok().as_deref(),
        std::env::var("VICTORY_TEX_READONLY_THRASH_GUARD").ok().as_deref(),
        v2,
    );
    cap_slot.store(s.cap_bytes, Relaxed);
    max_cap_slot.store(s.max_cap_bytes, Relaxed);
    guard_slot.store(u64::from(s.thrash_guard), Relaxed);
    age_slot.store(s.min_age_frames, Release);
    tracing::info!(
        cap_mib = s.cap_bytes >> 20,
        max_cap_mib = s.max_cap_bytes >> 20,
        min_age_frames = s.min_age_frames,
        thrash_guard = s.thrash_guard,
        mem_budget_v2 = v2,
        "cold read-only texture cap configured (VICTORY_TEX_READONLY_CAP_MIB=0 to disable)"
    );
    s
}

#[inline]
pub(super) fn settings() -> Settings {
    static CAP: AtomicU64 = AtomicU64::new(0);
    static MAX_CAP: AtomicU64 = AtomicU64::new(0);
    static AGE: AtomicU64 = AtomicU64::new(0);
    static GUARD: AtomicU64 = AtomicU64::new(1);
    let age = AGE.load(Acquire);
    if age == 0 {
        return init_settings(&CAP, &MAX_CAP, &AGE, &GUARD);
    }
    Settings {
        cap_bytes: CAP.load(Relaxed),
        max_cap_bytes: MAX_CAP.load(Relaxed),
        min_age_frames: age,
        thrash_guard: GUARD.load(Relaxed) != 0,
    }
}

