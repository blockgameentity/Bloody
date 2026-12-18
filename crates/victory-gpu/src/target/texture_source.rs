//! CPU visibility and GPU coverage are independent for sparse textures.
//! Give GPU detile first use of resident pages. Only snapshot on CPU fallback.

use crate::phys::vram_tiles;

pub(super) struct Source {
    addr: u64,
    span: u64,
    end: Option<u64>,
    protected: bool,
}

impl Source {
    pub(super) fn new(addr: u64, span: u64) -> Self {
        keep_out_of_tiles(addr, span);
        Self {
            addr,
            span,
            end: crate::resource::readable_end(addr),
            protected: vram_tiles::protected(addr, span),
        }
    }

    pub(super) fn can_try_gpu(&self, minimum: u64) -> bool {
        // GPU detile checks coverage of the entire layout before dispatch.
        self.protected || self.covers(minimum)
    }

    pub(super) fn covers(&self, len: u64) -> bool {
        self.addr.checked_add(len).zip(self.end).is_some_and(|(hi, end)| hi <= end)
    }

    pub(super) fn available(&self) -> Option<u64> {
        self.end.map(|end| end.saturating_sub(self.addr))
    }

    pub(super) fn prepare_host(&mut self) -> bool {
        // Resolving a GPU source can itself promote previously readable pages.
        self.protected |= vram_tiles::protected(self.addr, self.span);
        self.prepare_with(vram_tiles::prepare_cpu_read, crate::resource::readable_end)
    }

    fn prepare_with(&mut self, snapshot: impl FnOnce(u64, u64), probe: impl FnOnce(u64) -> Option<u64>) -> bool {
        if !self.protected {
            return true;
        }
        snapshot(self.addr, self.span);
        self.end = probe(self.addr);
        // A failed snapshot must never become a cached zero image, nor a
        // linear upload of tiled bytes when only the packed mip fits.
        self.covers(self.span)
    }
}

/// A texture's bytes become a VRAM image of their own: promoting the same memory to tiles holds it
/// twice and turns every later image build or content hash into a GPU readback (`w36-tiles8`:
/// 4,768 tile snapshots, 268 MB read back, heap publishes 51.7 s). The first build from a 64 KiB
/// page keeps its range out of promotion (a live tile there is demoted once); repeats are skipped.
fn keep_out_of_tiles(addr: u64, span: u64) {
    if !victory_vulkan::sparse_window::tiles_requested()
        || span == 0
        || crate::devmem::pool::is_gpu_writable(addr)
    {
        return;
    }
    let Some((lo, len)) = interior_tile_range(addr, span) else {
        return;
    };
    thread_local! {
        static SEEN: std::cell::RefCell<rustc_hash::FxHashSet<(u64, u64)>> = Default::default();
    }
    let key = vram_tiles::host_pages(lo, len);
    let fresh = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() >= 16384 {
            s.clear();
        }
        s.insert(key)
    });
    if fresh {
        vram_tiles::exclude_host_range(lo, len);
    }
}

/// Strictly interior whole 64 KiB pages wholly owned by `[addr, addr + span)`.
/// Partial head/tail boundary pages may be shared with neighboring compute buffers.
fn interior_tile_range(addr: u64, span: u64) -> Option<(u64, u64)> {
    const G: u64 = victory_devmem::GRANULE;
    let end = addr.checked_add(span)?;
    let lo = addr.checked_next_multiple_of(G)?;
    let hi = end & !(G - 1);
    (hi > lo).then_some((lo, hi - lo))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protected_tail_needs_full_layout_even_if_packed_mip_fits() {
        let mut src = Source { addr: 0x10000, span: 0x30000, end: Some(0x20000), protected: true };
        assert!(src.can_try_gpu(0x20000));
        assert!(!src.prepare_with(|a, n| assert_eq!((a, n), (0x10000, 0x30000)), |_| Some(0x30000)));
        assert!(src.prepare_with(|_, _| {}, |_| Some(0x40000)));
        assert!(src.covers(0x30000));
    }

    #[test]
    fn protected_start_and_missing_mapping_have_different_fallbacks() {
        let mut src = Source { addr: 0x10000, span: 4096, end: None, protected: true };
        assert!(src.can_try_gpu(4096));
        assert!(!src.prepare_with(|_, _| {}, |_| None));
        src.protected = false;
        assert!(!src.can_try_gpu(4096));
        assert!(src.prepare_with(|_, _| unreachable!(), |_| unreachable!()));
        assert!(!src.covers(4096));
    }
}
