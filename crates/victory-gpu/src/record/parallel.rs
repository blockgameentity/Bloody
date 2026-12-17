//! Shared break-even point for per-list CPU preparation and Vulkan recording.
//! A lower threshold opts smaller submissions into the existing per-slot workers.
pub(crate) fn worthwhile(lengths: impl Iterator<Item = usize>) -> bool {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("VICTORY_PARALLEL_RECORD_MIN_CMDS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    });
    reaches(lengths, min)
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
