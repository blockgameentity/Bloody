//! No multi-VMA span import over the title's VRAM alias pool.
//!
//! The pool's views are `PROT_NONE` by design while a chunk of their backing lives in VRAM
//! (`phys::vram`: a CPU touch faults and is served from a snapshot), and `readable_end_in` lets a
//! span that starts *inside* one protected view run to that view's end. A host import
//! (`VK_EXT_external_memory_host`) over such pages cannot be pinned: the driver logs `Cannot map
//! memory with base addr ..` three to six times, answers `ERROR_OUT_OF_DEVICE_MEMORY`, and now and
//! then also `NVRM: dmaAllocMapping_GM107: can't update VA space` (the VA it reserved for the
//! abandoned import). `span_fail` only backs off *after* the first refusal; this refuses the
//! attempt before it reaches the driver and sends the request to the single-run / pool path.
//!
//! Skipped when the span touches the pool while `phys::vram` serves the pool from VRAM, or when
//! any granule of it is a protected view of ours. `VICTORY_SPAN_POOL=1` = old (always asked).
//! Counter: `span_pool.skipped`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn ask_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPAN_POOL").is_some_and(|v| v == "1"))
}

/// The rule: a span is not offered to the driver when its ends or its first byte are pool
/// addresses served from VRAM, or any granule of it is protected.
pub(crate) fn refuses(pool_vram: bool, protected: bool) -> bool {
    pool_vram || protected
}

/// Whether the span `start..end` (for a request at `address`) must not be imported across VMAs.
pub(crate) fn skip(address: u64, start: u64, end: u64) -> bool {
    if ask_always() {
        return false;
    }
    let touches_pool = |a: u64| crate::devmem::pool::contains(a);
    let pool_vram = (touches_pool(address) || touches_pool(start) || touches_pool(end.saturating_sub(1)))
        && crate::phys::vram::config().is_ok()
        // Under tile promotion, the protected check below names the resident
        // pages precisely. Pool reservation alone does not mean VRAM ownership.
        && !crate::phys::vram_tiles::whole_views();
    let protected = crate::phys::vram::owns(start, end.saturating_sub(start));
    // A seamed view whose chunks `VICTORY_VRAM_SEAM` marked or demoted to the host is plain host
    // memory: the span import is how the view becomes one device range (b38d: demote alone did not
    // lift the cut because this refused the span).
    let pool_vram = pool_vram && (protected || !crate::phys::vram_seam::all_host(address, end.saturating_sub(address)));
    if !refuses(pool_vram, protected) {
        return false;
    }
    register();
    if SKIPPED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            end = format_args!("{end:#x}"),
            "a multi-VMA span over the VRAM alias pool is served by the single-run import (VICTORY_SPAN_POOL=1 asks the driver)"
        );
    }
    true
}

fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(|out| out.push(("span_pool.skipped".into(), SKIPPED.load(Relaxed))));
    });
}

#[cfg(test)]
#[path = "span_pool_tests.rs"]
mod tests;
