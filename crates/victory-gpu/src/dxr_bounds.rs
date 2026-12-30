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

#[derive(Default)]
struct OverlapScratch {
    dests: Vec<u64>,
    ends: Vec<u64>,
    has_size: Vec<u8>,
    kept_dests: Vec<u64>,
    kept_ends: Vec<u64>,
    out_refused: Vec<u32>,
}

/// Which of `spans` (destination, size; `None` = size unknown) to refuse:
/// the ones that overlap an earlier span that was not refused.
pub fn refused(spans: &[(u64, Option<u64>)]) -> Vec<usize> {
    let use_v2 = spans.len() >= 16 && victory_blood::dxr_fast_v2::enabled();
    let use_v1 = !use_v2 && spans.len() >= 16 && victory_blood::dxr_fast::enabled();
    if use_v2 || use_v1 {
        std::thread_local! {
            static SCRATCH: std::cell::RefCell<OverlapScratch> = std::cell::RefCell::new(OverlapScratch::default());
        }
        let fast = SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let s = &mut *guard;
            let n = spans.len();
            s.dests.clear();
            s.ends.clear();
            s.has_size.clear();
            s.dests.reserve(n);
            s.ends.reserve(n);
            s.has_size.reserve(n);
            for &(dest, size) in spans {
                s.dests.push(dest);
                s.ends.push(size.map_or(0, |sz| dest.saturating_add(sz)));
                s.has_size.push(u8::from(size.is_some()));
            }
            if s.kept_dests.len() < n {
                s.kept_dests.resize(n, 0);
                s.kept_ends.resize(n, 0);
                s.out_refused.resize(n, 0);
            }
            let got = if use_v2 {
                victory_blood::dxr_fast_v2::refused_overlaps(
                    &s.dests,
                    &s.ends,
                    &s.has_size,
                    n,
                    &mut s.kept_dests,
                    &mut s.kept_ends,
                    &mut s.out_refused,
                )
            } else {
                victory_blood::dxr_fast::refused_overlaps(
                    &s.dests,
                    &s.ends,
                    &s.has_size,
                    n,
                    &mut s.kept_dests,
                    &mut s.kept_ends,
                    &mut s.out_refused,
                )
            }?;
            Some(s.out_refused[..got].iter().map(|&k| k as usize).collect())
        });
        if let Some(out) = fast {
            return out;
        }
    }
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

    #[test]
    fn large_batch_blood_path_matches_scalar() {
        let _serial = crate::test_serial::lock();
        let mut spans: Vec<(u64, Option<u64>)> = (0..64).map(|i| (0x1000 + i * 0x400, Some(0x200))).collect();
        spans[17] = (0x1000 + 3 * 0x400 + 0x100, Some(0x80)); // overlaps #3
        spans[33] = (0x1000 + 17 * 0x400, Some(0x80)); // #17 was refused, does not block
        spans[40] = (0x1000 + 5 * 0x400, Some(0x200)); // same dest rebuild
        spans[50] = (0x50_0000, None);
        assert_eq!(refused(&spans), [17]);
    }
}
