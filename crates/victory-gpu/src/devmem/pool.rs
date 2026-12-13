//! The title's alias pool, tracked always (`phys::vram` places it in VRAM by default on a discrete
//! GPU, `VICTORY_VRAM_POOL`). `VICTORY_DEVMEM_POOL=1` (off by default; needs `VICTORY_DEVMEM=1 VICTORY_DEVMEM_EXEC=1` to move
//! anything): the title's alias pool (`victory_devmem::title`, reservation protection `0x2404`,
//! attributes `0x23`) is GPU-only memory by the title's own declaration. Its granules get the ledger
//! class `GpuPool`: planned on their first GPU access, exempt from the "write-combined = CPU-written"
//! rule and from the CPU-write scan's warm-up (the pool has many alias views, which the scan would
//! walk every second for nothing). The executor's PROT_NONE trap still serves a CPU touch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::RwLock;
use victory_devmem::title::{Reservations, is_gpu_pool};

static POOL: RwLock<Reservations> = RwLock::new(Reservations::new());
/// Reservations ever classified as the pool, and a lock-free "any live" hint for the hot path.
static SEEN: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DEVMEM_POOL").is_some_and(|v| v == "1"))
}

/// A title reservation (from `counters::memory::reserved`): remembered when it is the alias pool.
pub(crate) fn reserved(at: u64, size: u64, protect: u32, attributes: u64) {
    if !is_gpu_pool(protect, attributes) || size == 0 {
        return;
    }
    victory_vulkan::sparse_window::note_pool(at, size);
    let mut p = POOL.write();
    p.add(at, size);
    SEEN.fetch_add(1, Relaxed);
    LIVE.store(p.bytes(), Relaxed);
    tracing::info!(at = format_args!("{at:#x}"), size, "the title's alias pool (GPU-only by declaration)");
}

pub(crate) fn released(at: u64) {
    if LIVE.load(Relaxed) == 0 {
        return;
    }
    let mut p = POOL.write();
    if p.remove(at) {
        LIVE.store(p.bytes(), Relaxed);
    }
}

/// Whether `address` lies in the alias pool. Lock-free `false` while no pool is known.
pub(crate) fn contains(address: u64) -> bool {
    LIVE.load(Relaxed) != 0 && POOL.read().contains(address, 0)
}

/// Whether all of `address..address+len` lies in the alias pool.
pub(crate) fn contains_range(address: u64, len: u64) -> bool {
    LIVE.load(Relaxed) != 0 && POOL.read().contains(address, len)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_title_reservation_hook_classifies_the_alias_pool_only() {
        let _serial = crate::test_serial::lock();
        // SAFETY: nextest runs each test in its own process; set before the switch is first read.
        unsafe { std::env::set_var("VICTORY_DEVMEM_POOL", "1") };
        let (pool, heap) = (0xf0_86c0_0000u64, 0xf2_0000_0000u64);
        crate::counters::memory::reserved(pool, 3_542_286_336, 0x2404, 0x23);
        crate::counters::memory::reserved(heap, 2_305_818_624, 0x2404, 0x283);
        assert!(super::contains(pool + 0x1234_5678));
        assert!(!super::contains(heap + 0x10), "the write-combined heap is CPU-written");
        assert_eq!(super::super::class(pool + 0x10000), victory_devmem::ledger::Class::GpuPool);
        assert_eq!(super::super::class(heap + 0x10000), victory_devmem::ledger::Class::WriteCombined);
        crate::counters::memory::released(pool);
        assert!(!super::contains(pool + 0x10));
    }
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("devmem.pool.reservations_seen".into(), SEEN.load(Relaxed)));
    out.push(("devmem.pool.reserved_bytes".into(), LIVE.load(Relaxed)));
}
