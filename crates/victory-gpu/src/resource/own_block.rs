//! Title memory from our own allocator: what [`super::Memory`] falls back to when neither the title's
//! allocator nor a device mapping (`Mirror`) gives it, and the counters of both.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static BLOCKS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Zeroed memory; [`free`] gives it back. `None` for a size of zero or when there is none left.
pub(super) fn allocate(layout: Layout) -> Option<NonNull<u8>> {
    if layout.size() == 0 {
        return None;
    }
    // SAFETY: the size is not zero.
    let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })?;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    BLOCKS.fetch_add(1, Relaxed);
    BYTES.fetch_add(layout.size() as u64, Relaxed);
    Some(ptr)
}

/// # Safety
/// `ptr` came from [`allocate`] with this layout and nothing uses it any more.
pub(super) unsafe fn free(ptr: NonNull<u8>, layout: Layout) {
    BLOCKS.fetch_sub(1, Relaxed);
    BYTES.fetch_sub(layout.size() as u64, Relaxed);
    // SAFETY: the caller's.
    unsafe { dealloc(ptr.as_ptr(), layout) };
}

/// A device that refused a mapping for `bytes` of title memory. Before 2026-12-26 a second try could
/// succeed for 1 MiB and more, and then the block of ours was never freed.
pub(super) fn refused(bytes: u64) {
    REFUSED.fetch_add(1, Relaxed);
    REFUSED_BYTES.fetch_add(bytes, Relaxed);
}

/// Blocks of ours that are live, and their bytes.
pub(super) fn live() -> (u64, u64) {
    (BLOCKS.load(Relaxed), BYTES.load(Relaxed))
}

fn fields(out: &mut Vec<(String, u64)>) {
    let (n, bytes) = live();
    out.push(("title_memory.own_n".into(), n));
    out.push(("title_memory.own_bytes".into(), bytes));
    out.push(("title_memory.mirror_refused_n".into(), REFUSED.load(Relaxed)));
    out.push(("title_memory.mirror_refused_bytes".into(), REFUSED_BYTES.load(Relaxed)));
}
