//! The switches and size limits of the shadows.

#[path = "promote_v4.rs"]
pub(super) mod promote_v4;

use super::*;

/// Whether the switch is on and a discrete GPU can serve shadows.
#[inline]
pub(crate) fn enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        s => init_enabled(&STATE, s),
    }
}

#[cold]
fn init_enabled(state: &std::sync::atomic::AtomicU8, cur: u8) -> bool {
    if cur == 0 {
        if std::env::var_os("VICTORY_VRAM_SHADOW").is_some_and(|v| v == "0") {
            state.store(1, Relaxed);
            return false;
        }
        state.store(3, Relaxed);
    }
    // Decided once a device exists (`unified_memory` answers false before that).
    if crate::record::shared().is_none() {
        return false;
    }
    let ok = !crate::devmem::unified_memory();
    tracing::info!(on = ok, "VICTORY_VRAM_SHADOW: GPU-written byte ranges are served from device-local shadows");
    state.store(if ok { 2 } else { 1 }, Relaxed);
    ok
}

pub(super) fn knob(name: &str, default: u64) -> u64 {
    raybin::var(name).and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(super) fn min_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MIN_KIB", 256) << 10)
}

pub(super) fn max_bytes() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MAX_MIB", 64) << 20)
}

pub(in crate::phys) fn min_hits() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_MIN_HITS", 2) as u32)
}

pub(super) fn delay_ms() -> u64 {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    if let Some(v) = *V.get_or_init(|| raybin::var("VICTORY_VRAM_SHADOW_DELAY_MS").and_then(|v| v.trim().parse().ok())) {
        return v;
    }
    if promote_v4::enabled() { promote_v4::DELAY_MS } else { 1500 }
}

/// Whole pages a range needs to be worth trapping.
pub(super) const MIN_PAGES: u64 = 4;

// ---- small ranges (`VICTORY_VRAM_SHADOW_SMALL=1`) ----
//
// `fa264909`'s 3072-byte UAV and `CS_Primary_GatherCopy`'s 2.5-3.5 KiB UAVs lie inside one 64 KiB page of
// CPU-written constants: no tile (the page cools), no whole 4 KiB page to trap, so the range was host
// memory and every atomic crossed PCIe (g14_real: that one UAV alone costs 4.1 of fa264909's 4.2 ms).

/// Whether ranges below the trapped-page minimum may get a shadow (default off; needs `VICTORY_VRAM_SHADOW=1`).
/// Nothing is trapped: the host copy is the baseline of a once-a-tick compare (a CPU store sends the shadow
/// home) and is refreshed from the shadow every `VICTORY_VRAM_SHADOW_SMALL_REFRESH` ticks, so a CPU read
/// sees bytes at most that stale, not poison.
pub(in crate::phys) fn small_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| raybin::var("VICTORY_VRAM_SHADOW_SMALL").is_some_and(|v| v == "1" || v == "only"))
}

/// `VICTORY_VRAM_SHADOW_SMALL=only`: small shadows without the page-trapping ones. w106 `2-vram_shadow-1`: with
/// `=1` the large mode shadowed 184 MB in its first seconds, one title access hit a trapped page and the
/// process died 26 s in, before any small shadow was made.
pub(super) fn small_only() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| raybin::var("VICTORY_VRAM_SHADOW_SMALL").is_some_and(|v| v == "only"))
}

pub(in crate::phys) fn small_min() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_SMALL_MIN", 1024))
}

pub(in crate::phys) fn small_max() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_SMALL_MAX_KIB", 32) << 10)
}

/// Most small shadows alive at once.
pub(in crate::phys) fn small_cap() -> usize {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(v) = *V.get_or_init(|| raybin::var("VICTORY_VRAM_SHADOW_SMALL_CAP").and_then(|v| v.trim().parse().ok())) {
        return if steady::enabled() { steady::SMALL_CAP } else { v };
    }
    if steady::enabled() || promote_v4::enabled() { promote_v4::SMALL_CAP } else { 64 }
}

/// Ticks (250 ms each) between refreshes of a small shadow's host copy.
pub(in crate::phys) fn small_refresh_ticks() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_SMALL_REFRESH", 4).max(1))
}

/// `VICTORY_VRAM_SHADOW_SMALL_KERNELS=hash,hash`: only dispatches of these compute programs (hash prefixes)
/// propose small ranges; empty = every program.
pub(super) fn small_kernels() -> &'static [String] {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| prefixes(raybin::var("VICTORY_VRAM_SHADOW_SMALL_KERNELS").as_deref()))
}

/// `VICTORY_VRAM_SHADOW_MEDIUM_KERNELS`: the programs that propose medium ranges (unset = those of the small ones).
pub(super) fn medium_kernels() -> &'static [String] {
    static V: OnceLock<Option<Vec<String>>> = OnceLock::new();
    V.get_or_init(|| raybin::var("VICTORY_VRAM_SHADOW_MEDIUM_KERNELS").map(|s| prefixes(Some(&s)))).as_deref().unwrap_or_else(|| small_kernels())
}

/// The hash prefixes of a comma list, sorted, none a prefix of another ([`kernel_allowed`] searches them).
pub(super) fn prefixes(list: Option<&str>) -> Vec<String> {
    let mut v: Vec<String> = list.unwrap_or_default().split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
    v.sort();
    v.dedup_by(|b, a| b.starts_with(a.as_str()));
    v
}

/// Whether `hash` passes a kernel filter.
pub(super) fn kernel_allowed(filter: &[String], hash: &str) -> bool {
    // Every prefix of `hash` sorts at or before it, and nothing sorts between unless it starts with that prefix.
    let i = filter.partition_point(|p| p.as_str() <= hash);
    filter.is_empty() || (i > 0 && hash.starts_with(filter[i - 1].as_str()))
}

/// Whether a range of `len` bytes is proposed as a small shadow (by the lists of programs; longer ones: `wide.rs`, any program's: `steady.rs`).
pub(super) fn is_small_len(len: u64) -> bool {
    small_enabled() && len >= small_min() && len <= small_max() && len < min_bytes()
}

/// Whether a range between the small maximum and the large minimum is proposed (`VICTORY_VRAM_SHADOW_MEDIUM`, default
/// on, `=0` = old). w137: `fa264909`'s 187,200-byte UAV (`0x734e623a10`) is above `_SMALL_MAX_KIB` (32) and below
/// `_MIN_KIB` (256), so no switch of that A/B could reach it. It needs the SMALL mode with an explicit `_SMALL_KERNELS`
/// list (a medium range of every program would be hundreds of GPU-idle creations) and holds whole pages to trap: a
/// large-style shadow of fewer pages.
pub(super) fn is_medium_len(len: u64) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| small_enabled() && !small_kernels().is_empty() && raybin::var("VICTORY_VRAM_SHADOW_MEDIUM").is_none_or(|v| v != "0"));
    on && len > small_max() && len < min_bytes() && len >= MIN_PAGES * 4096
}
