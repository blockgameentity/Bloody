//! How much video memory the shadows may hold (`VICTORY_VRAM_SHADOW_BUDGET_MIB`).
//!
//! 1 GiB is 4 % of a 24 GiB card and a sixth of a 6 GiB one, on top of the quarter the VRAM tiles take. The default is a
//! share of the largest device-local heap, and 1 GiB from 16 GiB on, as it was.

use std::sync::OnceLock;

/// The default never passes this, and is this on a card of 16 GiB or more.
const MOST: u64 = 1024 << 20;
/// Room for two shadows of the largest size (`_MAX_MIB`, 64), however small the card.
const LEAST: u64 = 128 << 20;
/// The share of the largest device-local heap.
const SHARE: u64 = 16;

/// The default for a card whose largest device-local heap has `heap` bytes. A driver reports a little less than the card's
/// nominal size, so the heap is rounded up to a whole GiB.
fn default_for(heap: u64) -> u64 {
    (heap.div_ceil(1 << 30) * ((1 << 30) / SHARE)).clamp(LEAST, MOST)
}

/// Bytes all live shadows may hold together. Decided once a device exists.
pub(super) fn budget() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    if let Some(&v) = V.get() {
        return v;
    }
    let asked = super::raybin::var("VICTORY_VRAM_SHADOW_BUDGET_MIB").and_then(|v| v.trim().parse::<u64>().ok());
    if let Some(mib) = asked {
        return *V.get_or_init(|| mib << 20);
    }
    let Some(queue) = crate::record::shared() else { return MOST };
    let (_, heaps) = queue.device().memory_summary();
    let heap = heaps.iter().filter(|h| h.1).map(|h| h.0).max().unwrap_or(0);
    *V.get_or_init(|| default_for(heap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_follows_the_card_and_stays_at_a_gib_on_a_big_one() {
        const MIB: u64 = 1 << 20;
        // What the drivers report: RTX 4090, a 16 GiB card, RTX 3060, GTX 1060, a 1 GiB card.
        for (heap, budget) in [(24_564, 1024), (16_376, 1024), (12_288, 768), (6_144, 384), (6_077, 384), (1_024, 128), (0, 128)] {
            assert_eq!(default_for(heap * MIB), budget * MIB, "{heap} MiB");
        }
    }
}
