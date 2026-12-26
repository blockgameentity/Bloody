//! What a dispatch hook tells the tile and shadow books about the buffers its tables write (the ledger, the shadow candidates,
//! the tile demotion), after the walk of its tables.

use super::walk;
use crate::compute_hooks::SKIP_EMPTY;
use crate::compute_phase::{Phase as P, mark};

/// The notes for `list`'s dispatch. A note of no range changes no book (`VICTORY_CH_SKIP_EMPTY=0` makes it anyway: the memo probe
/// and the counter of a skipped repeat).
pub(super) fn run(list: usize, tables: &mut walk::Cache) {
    if crate::phys::vram_tiles_wait::ledger_on() {
        let w = |v: &[(u64, u64)]| crate::phys::vram_tiles_wait::record_list(list, v);
        let (r, extra) = tables.both();
        w(&r.uav);
        w(&r.raw_full);
        w(&r.uav_placed);
        w(extra);
        mark(P::Ledger);
    }
    let shadows = crate::phys::vram_shadow::enabled();
    let tracking = crate::phys::vram_tiles::written::tracking();
    if tracking || shadows {
        let skip = SKIP_EMPTY.on();
        let some = |v: &[(u64, u64)]| !skip || !v.is_empty();
        let (r, extra) = tables.both();
        if shadows {
            // The exact extents of the buffers a dispatch writes (`VICTORY_VRAM_SHADOW`).
            for ranges in [&r.uav, &r.uav_placed, extra] {
                if some(ranges) {
                    crate::phys::vram_shadow::note_dispatch(list, ranges);
                }
            }
            crate::phys::vram_shadow::named::note(list);
            mark(P::Shadow);
        }
        // A write no frame repeats keeps its page where it is until it has run (`VICTORY_VRAM_TILES_RARE_WRITES`).
        for ranges in [&r.uav, &r.uav_placed, extra] {
            crate::phys::vram_tiles::rare::note(ranges);
            crate::out_witness::note(list, ranges);
        }
        if tracking {
            let w = |v: &[(u64, u64)]| if some(v) { crate::phys::vram_tiles::written::note(v) } else { 0 };
            let demoted = w(&r.uav) + w(&r.raw_full) + w(&r.uav_placed) + w(extra);
            if demoted != 0 {
                crate::list::roots::refresh_compute_roots(list as crate::object::This);
                tables.forget();
            }
            mark(P::Written);
        }
    }
}
