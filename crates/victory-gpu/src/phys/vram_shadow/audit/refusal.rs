//! Why a view the audit saw is not in a shadow (and not in a tile): the shadow's own creation rules asked again, one by one,
//! without touching their counters or logs.

use crate::phys::vram_shadow as shadow;
use super::{Class, Where};

/// Explains why a view is not served by a shadow (and its tile refusal reason when not `shadow`).
/// Side-effect-free: does not touch counters or logs.
pub(super) fn refusal_rule(hash: &str, host: u64, len: u64, at: Where, class: Class) -> String {
    match class {
        Class::Served => return "-".to_owned(),
        Class::Cut => return "shadow.window_cut".to_owned(),
        Class::HostStale => return "shadow.host_stale".to_owned(),
        Class::Outranked => return "shadow.outranked".to_owned(),
        Class::HostTable => return "shadow.host_table".to_owned(),
        _ => {}
    }
    let shadow_why: String = match at {
        Where::Creating => "shadow.creating".to_owned(),
        Where::Partial => "shadow.partial".to_owned(),
        Where::Inside { .. } => "shadow.inside_unserved".to_owned(),
        Where::Outside => shadow_refusal_outside(hash, host, len),
    };
    if matches!(class, Class::Tile) {
        return format!("tile;{shadow_why}");
    }
    let tile_why = crate::phys::vram_tiles::uncovered_reason(host, len);
    format!("{shadow_why};tile={tile_why}")
}

fn shadow_refusal_outside(hash: &str, host: u64, len: u64) -> String {
    let cfg = shadow::range_cfg();
    let trap_min = shadow::MIN_PAGES * shadow::plan::PAGE;
    if len == 0 {
        return "shadow.zero_len".to_owned();
    }
    if len > cfg.max_bytes {
        return "shadow.too_big".to_owned();
    }
    if cfg.steady && let Some((is_steady, is_rb)) = shadow::steady::status(host, len) {
        if is_rb {
            return "shadow.steady_read_back".to_owned();
        }
        if !is_steady {
            return "shadow.steady_unsteady".to_owned();
        }
    }
    let plan = if cfg.steady && len >= 4 && len < cfg.min_bytes {
        match shadow::steady::plan(host, len) {
            Some(p) => p,
            None => return "shadow.steady_no_plan".to_owned(),
        }
    } else if len < cfg.min_bytes {
        if !cfg.small_enabled {
            return "shadow.small_off".to_owned();
        }
        if len < cfg.small_min {
            return "shadow.below_small_min".to_owned();
        }
        if len <= cfg.small_max {
            if !shadow::kernel_allowed(shadow::small_kernels(), hash) {
                return "shadow.small_kernel_not_listed".to_owned();
            }
            match shadow::plan::Plan::small(host, len, cfg.small_min, cfg.small_max) {
                Ok(p) => p,
                Err(r) => return format!("shadow.plan_{r:?}"),
            }
        } else if len <= shadow::wide::max_of(hash) {
            if shadow::wide::refused(host, len) {
                return "shadow.wide_refused".to_owned();
            }
            match shadow::plan::Plan::small(host, len, cfg.small_min, shadow::steady::SMALL_MAX) {
                Ok(p) => p,
                Err(r) => return format!("shadow.plan_{r:?}"),
            }
        } else if len < trap_min {
            return "shadow.gap_small_to_medium".to_owned();
        } else if !cfg.medium_enabled {
            return "shadow.medium_off".to_owned();
        } else if !shadow::kernel_allowed(shadow::medium_kernels(), hash) {
            return "shadow.medium_kernel_not_listed".to_owned();
        } else {
            match shadow::plan::Plan::of(host, len, len, cfg.max_bytes, shadow::MIN_PAGES) {
                Ok(p) => p,
                Err(r) => return format!("shadow.plan_{r:?}"),
            }
        }
    } else if cfg.small_only {
        return "shadow.small_only".to_owned();
    } else {
        match shadow::plan::Plan::of(host, len, cfg.min_bytes, cfg.max_bytes, shadow::MIN_PAGES) {
            Ok(p) => p,
            Err(r) => return format!("shadow.plan_{r:?}"),
        }
    };
    let (banned, overlap, over_budget, small_cap_full) = {
        let reg = shadow::REG.lock();
        let now = shadow::bans::now_ms();
        let banned = reg.banned.blocks(plan.start, plan.end, now);
        let overlap = !shadow::PUBLISHED.load().overlapping(host, len).is_empty();
        let over_budget = reg.bytes.saturating_add(len) > shadow::budget();
        let small_cap_full =
            plan.is_small() && reg.by_id.values().filter(|s| s.plan.is_small()).count() >= shadow::small_cap();
        (banned, overlap, over_budget, small_cap_full)
    };
    if banned {
        return "shadow.banned".to_owned();
    }
    if overlap {
        return "shadow.overlap".to_owned();
    }
    if over_budget {
        return "shadow.budget".to_owned();
    }
    if small_cap_full {
        return "shadow.small_cap".to_owned();
    }
    if shadow::standing::would_block(&plan) {
        return "shadow.standing".to_owned();
    }
    if plan.is_small() && shadow::standing::in_arena(host, len) {
        return "shadow.standing_arena".to_owned();
    }
    if shadow::screen::would_ban(host, len, plan.is_small()) {
        return "shadow.excluded".to_owned();
    }
    if !plan.is_small() && shadow::screen::enabled() {
        let (granules, excluded, hostile, collateral) = crate::phys::vram_tiles::cpu_census(plan.start, plan.len());
        if shadow::screen::cpu_written(granules, excluded, hostile) {
            return format!("shadow.cpu_written(g={granules},ex={excluded},ho={hostile},co={collateral})");
        }
    }
    if shadow::device::segments(host, len, &|a| crate::phys::run_at(a)).is_none() {
        return "shadow.not_physical".to_owned();
    }
    if shadow::steady::reads_back(hash) {
        return "shadow.kernel_read_back".to_owned();
    }
    "shadow.eligible_not_created".to_owned()
}
