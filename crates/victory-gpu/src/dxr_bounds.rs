//! Bounds of a batched build: no element's result may overlap another
//! element's in the same call.
//!
//! The builder writes a structure up to the maximum size it told the title
//! for that input shape ([`super::dxr`]). Two elements of one call are both
//! live, so a destination whose `[dest, dest + size)` overlaps an earlier
//! element's (a title copy that ran over its neighbour, or a size it got
//! stale) would have the builder write one structure over another. Such an
//! element is left out of the call handed to the builder. Two elements with
//! the same destination are one structure rebuilt (or refit), not an overlap.
//!
//! Only elements of one call are compared: the title frees and reuses
//! acceleration-structure memory without telling us, so a structure of an
//! earlier call may be dead by now.

/// Which of `spans` (destination, size; `None` = size unknown) to refuse:
/// the ones that overlap an earlier span that was not refused.
pub fn refused(spans: &[(u64, Option<u64>)]) -> Vec<usize> {
    let mut kept: Vec<(u64, u64)> = Vec::new();
    let mut out = Vec::new();
    for (k, &(dest, size)) in spans.iter().enumerate() {
        let Some(size) = size else { continue };
        let end = dest.saturating_add(size);
        let overlaps = kept.iter().any(|&(d, e)| d != dest && dest < e && d < end);
        if overlaps {
            out.push(k);
        } else {
            kept.push((dest, end));
        }
    }
    out
}

/// `VICTORY_BVH_BOUNDS` (on unless `0`).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_BVH_BOUNDS").is_ok_and(|v| v.trim() == "0"))
}

#[cfg(test)]
mod tests {
    use super::refused;

    #[test]
    fn an_element_over_another_is_refused() {
        let _serial = crate::test_serial::lock();
        let spans = [(0x1000, Some(0x800)), (0x1400, Some(0x100)), (0x1800, Some(0x100)), (0x17ff, Some(0x10))];
        assert_eq!(refused(&spans), [1, 3]);
    }

    #[test]
    fn neighbours_and_rebuilds_pass() {
        let _serial = crate::test_serial::lock();
        let spans = [(0x1000, Some(0x800)), (0x1800, Some(0x800)), (0x1000, Some(0x800)), (0x9000, None)];
        assert!(refused(&spans).is_empty());
    }

    #[test]
    fn a_refused_element_blocks_nothing_after_it() {
        let _serial = crate::test_serial::lock();
        let spans = [(0x1000, Some(0x100)), (0x1080, Some(0x100)), (0x1100, Some(0x100))];
        assert_eq!(refused(&spans), [1]);
    }
}
