//! Unified-memory detection. On an APU (Steam Deck: RDNA2, LPDDR5 shared by CPU and GPU) there is
//! no PCIe and no separate VRAM, so title buffers stay zero-copy: devmem placement would only
//! cost memory and copies. `VICTORY_DEVMEM` is forced off there.

/// One `VkMemoryHeap` with what its memory types allow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemHeap {
    pub size: u64,
    pub device_local: bool,
    /// Some memory type of this heap is HOST_VISIBLE.
    pub host_visible: bool,
}

/// `integrated`: `VkPhysicalDeviceType::INTEGRATED_GPU`. Otherwise UMA means a single
/// DEVICE_LOCAL heap that is also HOST_VISIBLE and covers at least half of system memory
/// (a discrete card has a separate host heap, and its ReBAR window is one heap among several).
pub fn is_uma(integrated: bool, heaps: &[MemHeap], system_ram: u64) -> bool {
    if integrated {
        return true;
    }
    matches!(heaps, [h] if h.device_local && h.host_visible && h.size >= system_ram / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    fn heap(size: u64, device_local: bool, host_visible: bool) -> MemHeap {
        MemHeap { size, device_local, host_visible }
    }

    #[test]
    fn an_integrated_gpu_is_uma_whatever_its_heaps_say() {
        assert!(is_uma(true, &[heap(GIB, true, false), heap(8 * GIB, false, true)], 16 * GIB));
    }

    #[test]
    fn one_big_device_local_host_visible_heap_is_uma() {
        assert!(is_uma(false, &[heap(14 * GIB, true, true)], 16 * GIB));
    }

    #[test]
    fn a_discrete_card_with_rebar_is_not() {
        // RTX 4090: 24 GiB VRAM (host-visible through ReBAR) plus a separate system heap.
        assert!(!is_uma(false, &[heap(24 * GIB, true, true), heap(15 * GIB, false, true)], 31 * GIB));
        // Even a lone ReBAR heap too small for the machine's RAM.
        assert!(!is_uma(false, &[heap(8 * GIB, true, true)], 31 * GIB));
        assert!(!is_uma(false, &[], 16 * GIB));
    }
}
