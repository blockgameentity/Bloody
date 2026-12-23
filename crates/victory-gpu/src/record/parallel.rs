//! Shared break-even point for per-list CPU preparation and Vulkan recording.
//! A lower threshold opts smaller submissions into the existing per-slot workers.
#[inline]
pub(crate) fn worthwhile(lengths: impl Iterator<Item = usize>) -> bool {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static MIN: AtomicUsize = AtomicUsize::new(usize::MAX);
    let min = MIN.load(Relaxed);
    let min = if min != usize::MAX { min } else { init_min(&MIN) };
    reaches(lengths, min)
}

#[cold]
fn init_min(slot: &std::sync::atomic::AtomicUsize) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let min = std::env::var("VICTORY_PARALLEL_RECORD_MIN_CMDS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(64usize)
        .min(usize::MAX - 1);
    slot.store(min, Relaxed);
    min
}

pub(super) fn reaches(lengths: impl Iterator<Item = usize>, min: usize) -> bool {
    let mut total = 0usize;
    let mut seen = false;
    for len in lengths.filter(|&len| len != 0) {
        total = total.saturating_add(len);
        if seen && total >= min {
            return true;
        }
        seen = true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::reaches;

    #[test]
    fn threshold_never_parallelizes_one_active_list() {
        assert!(!reaches([0, 100, 0].into_iter(), 0));
        assert!(!reaches([0, 0].into_iter(), 0));
        assert!(reaches([1, 0, 1].into_iter(), 0));
        assert!(!reaches([32, 31].into_iter(), 64));
        assert!(reaches([32, 31, 1].into_iter(), 64));
    }
}
