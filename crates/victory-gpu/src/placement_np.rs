//! Why a `not_promoted` host view is not a tile yet: its first uncovered page's state in the promotion queue.
//!
//! w134 plain: 396 MB read and 226 MB written a frame were `not_promoted` ("nothing prevents promotion").
//! This splits them (`placement.np.<read|write>.<state>_{bytes,views}`, same census frames and weights as
//! `placement.*`): `pending` = waiting for the `vram-promote` worker (the promotion rate), `in_flight` = being
//! walked, `quiet` = walked lately and left alone until its retry (fruitless walk, or a page that is no tile
//! now), `unasked` = not queued (never requested, the ask expired, or the stamp's negative cache answered).

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rustc_hash::FxHashMap;

use crate::phys::vram_tiles::hot::{AskState, ask_state};
use crate::placement::Access;

const STATES: [(&str, AskState); 4] = [
    ("pending", AskState::Pending),
    ("in_flight", AskState::InFlight),
    ("quiet", AskState::Quiet),
    ("unasked", AskState::Unasked),
];

static BYTES: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
static VIEWS: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

thread_local! {
    /// Ranges classified `not_promoted` this frame on this thread, and their queue state.
    static STATE: RefCell<FxHashMap<(u64, u64), usize>> = RefCell::new(FxHashMap::default());
}

fn index(s: AskState) -> usize {
    STATES.iter().position(|&(_, x)| x == s).unwrap_or(3)
}

/// Forgets the frame's states (the census memo started a new frame).
pub(crate) fn reset() {
    STATE.with(|m| m.borrow_mut().clear());
}

/// `[address, address + len)` was classified `not_promoted`; `page` is its first uncovered page.
pub(crate) fn record(address: u64, len: u64, page: u64) {
    let state = ask_state(page);
    if state == AskState::Quiet && crate::phys::pcie_slim_v3::enabled() {
        crate::phys::pcie_slim_v3::diagnose_quiet(page, len);
    }
    STATE.with(|m| m.borrow_mut().insert((address, len), index(state)));
}

/// Adds the bytes of the census' views that were recorded `not_promoted`, `weight` times.
pub(crate) fn count(writes: &[(u64, u64)], reads: &[(u64, u64)], weight: u64) {
    STATE.with(|m| {
        let m = m.borrow();
        if m.is_empty() {
            return;
        }
        for (list, access) in [(writes, Access::Write), (reads, Access::Read)] {
            for &(a, n) in list {
                if let Some(&s) = m.get(&(a, n)) {
                    BYTES[access as usize][s].fetch_add(n.saturating_mul(weight), Relaxed);
                    VIEWS[access as usize][s].fetch_add(weight, Relaxed);
                }
            }
        }
    });
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (a, name) in ["read", "write"].iter().enumerate() {
        for (s, (state, _)) in STATES.iter().enumerate() {
            let (b, v) = (BYTES[a][s].load(Relaxed), VIEWS[a][s].load(Relaxed));
            if v != 0 {
                out.push((format!("placement.np.{name}.{state}_bytes"), b));
                out.push((format!("placement.np.{name}.{state}_views"), v));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_recorded_not_promoted_are_counted_by_access_and_weight() {
        let before = |a: usize, s: usize| (BYTES[a][s].load(Relaxed), VIEWS[a][s].load(Relaxed));
        let (rb, rv) = before(0, 3);
        let (wb, wv) = before(1, 3);
        reset();
        // No queue in this test binary's process state for these pages: `unasked`.
        record(0x7e00_0000_0000, 1 << 20, 0x7e00_0000_0000);
        record(0x7e00_1000_0000, 4096, 0x7e00_1000_0000);
        count(&[(0x7e00_1000_0000, 4096)], &[(0x7e00_0000_0000, 1 << 20), (0x1234, 99)], 8);
        assert_eq!(BYTES[0][3].load(Relaxed) - rb, 8 << 20);
        assert_eq!(VIEWS[0][3].load(Relaxed) - rv, 8);
        assert_eq!(BYTES[1][3].load(Relaxed) - wb, 8 * 4096);
        assert_eq!(VIEWS[1][3].load(Relaxed) - wv, 8);
        // A range nobody recorded (a tile, a pool view, another reason) adds nothing.
        reset();
        count(&[(0x7e00_1000_0000, 4096)], &[], 1);
        assert_eq!(BYTES[1][3].load(Relaxed) - wb, 8 * 4096);
    }
}
