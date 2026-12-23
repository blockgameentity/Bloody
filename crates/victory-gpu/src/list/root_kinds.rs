//! Which root slots were last set as root *UAVs* (`Set*RootUnorderedAccessView`),
//! per bind point, mirroring `roots::parameters`' "last set" snapshot.
//!
//! A root SRV or CBV is an input: a dispatch that is dropped does not fail to
//! write it. `taint` only widens root UAVs into written ranges.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A line of its own for each: every recording thread reads one at each root set.
#[repr(align(64))]
struct Line(AtomicU64);

static LAST_UAV: [Line; 2] = [Line(AtomicU64::new(0)), Line(AtomicU64::new(0))];

/// `slot` of the graphics or compute bind point was set; `uav` when as a root UAV.
pub(crate) fn note(compute: bool, slot: u32, uav: bool) {
    if slot >= 64 {
        return;
    }
    let bit = 1u64 << slot;
    let w = &LAST_UAV[usize::from(compute)].0;
    // A load first: the word is one line every recording thread shares, and almost every set leaves its bit as it is.
    let now = w.load(Relaxed) & bit != 0;
    if uav && !now {
        w.fetch_or(bit, Relaxed);
    } else if !uav && now {
        w.fetch_and(!bit, Relaxed);
    }
}

/// Whether `slot` was last set as a root UAV.
pub(crate) fn is_uav(compute: bool, slot: u32) -> bool {
    slot < 64 && LAST_UAV[usize::from(compute)].0.load(Relaxed) & (1u64 << slot) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_a_uav_until_set_as_something_else() {
        let _serial = crate::test_serial::lock();
        note(true, 40, true);
        assert!(is_uav(true, 40));
        assert!(!is_uav(false, 40));
        note(true, 40, false);
        assert!(!is_uav(true, 40));
        note(true, 70, true);
        assert!(!is_uav(true, 70));
    }
}
