//! The switch of the fast write path and the counter rows.

use super::*;

#[cold]
fn init_fast_write(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_PHYS_CACHE_FAST_WRITE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `record`, `detach_va`, and `invalidate_written_range` probe under
/// `PHYS_IMAGES.read()` before taking the global write lock (default ON;
/// `VICTORY_PHYS_CACHE_FAST_WRITE=0` disables).
#[inline]
pub(super) fn fast_write_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_fast_write(&ON),
    }
}

pub(super) fn skip_ro_from(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false"))
}

#[cold]
fn init_skip_ro(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = skip_ro_from(std::env::var("VICTORY_PHYS_CACHE_SKIP_RO").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether read-only placed textures bypass `phys_cache` recording/lookup
/// (default ON; `VICTORY_PHYS_CACHE_SKIP_RO=0` disables).
#[inline]
pub(super) fn skip_ro_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_skip_ro(&ON),
    }
}

#[cold]
fn register_counters_slow() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        crate::counters::register_provider(fields);
        STATS_REGISTERED.store(true, Relaxed);
    });
}

#[inline]
pub(super) fn register_counters() {
    if !STATS_REGISTERED.load(Relaxed) {
        register_counters_slow();
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    let entries = PHYS_IMAGES.read().as_ref().map_or(0, |c| c.len() as u64);
    out.push(("phys_cache.hits_placed".into(), STATS[ST_HITS_PLACED].load(Relaxed)));
    out.push(("phys_cache.hits_target".into(), STATS[ST_HITS_TARGET].load(Relaxed)));
    out.push(("phys_cache.saved_mip0_bytes".into(), STATS[ST_SAVED_MIP0].load(Relaxed)));
    out.push(("phys_cache.saved_vram_bytes".into(), STATS[ST_SAVED_VRAM].load(Relaxed)));
    out.push(("phys_cache.written_evicts".into(), STATS[ST_WRITTEN_EVICTS].load(Relaxed)));
    out.push(("phys_cache.written_evicts_ro".into(), STATS[ST_WRITTEN_EVICTS_RO].load(Relaxed)));
    out.push(("phys_cache.written_evicts_rw".into(), STATS[ST_WRITTEN_EVICTS_RW].load(Relaxed)));
    out.push(("phys_cache.lookups_placed".into(), LOOKUPS_PLACED.get()));
    out.push(("phys_cache.lookups_target".into(), LOOKUPS_TARGET.get()));
    out.push(("phys_cache.miss_absent_target".into(), MISS_ABSENT_TARGET.get()));
    out.push(("phys_cache.miss_ro_target".into(), MISS_RO_TARGET.get()));
    out.push(("phys_cache.miss_from_target".into(), MISS_FROM_TARGET.get()));
    out.push(("phys_cache.miss_dead_target".into(), MISS_DEAD_TARGET.get()));
    out.push(("phys_cache.records_ro".into(), RECORDS_RO.get()));
    out.push(("phys_cache.records_rw".into(), RECORDS_RW.get()));
    out.push(("phys_cache.entries".into(), entries));
}
