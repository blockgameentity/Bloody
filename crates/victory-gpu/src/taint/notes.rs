//! What a dispatch hook tells the tile and shadow books about the buffers its tables write (the ledger, the shadow candidates,
//! the tile demotion), after the walk of its tables.

use super::note_group::{self, Lists};
use super::walk;
use crate::compute_hooks::{LIST_HOOKS_V2, NOTE_GROUP, SKIP_EMPTY};
use crate::compute_phase::{Phase as P, mark};
use crate::phys::vram_shadow::{self, quiet::Quiet};
use crate::phys::vram_tiles::written;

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
    let shadows = vram_shadow::enabled();
    let tracking = written::tracking();
    if tracking || shadows {
        let (r, extra) = tables.both();
        let lists = Lists { uav: &r.uav, raw_full: &r.raw_full, placed: &r.uav_placed, extra };
        if tell(list, &lists, shadows, tracking) != 0 {
            crate::list::roots::refresh_compute_roots(list as crate::object::This);
            tables.forget();
        }
        if tracking {
            mark(P::Written);
        }
    }
}

/// Tells the shadow book (`shadows`) and the tile book (`tracking`) of `lists`. Returns the live tiles sent home.
pub(crate) fn tell(list: usize, lists: &Lists, shadows: bool, tracking: bool) -> u64 {
    let skip = SKIP_EMPTY.on();
    let some = |v: &[(u64, u64)]| !skip || !v.is_empty();
    let written_through = [lists.uav, lists.placed, lists.extra];
    let any = written_through.iter().any(|v| !v.is_empty());
    if crate::list::dispatch_lean::enabled() && !any && lists.raw_full.is_empty() {
        if shadows {
            vram_shadow::named::note(list);
            mark(P::Shadow);
        }
        return 0;
    }
    let fast = victory_vulkan::pipeline::root_dispatch_fast();
    // `VICTORY_LIST_HOOKS_V2`: the shadow half alone; the tile notes go on in one batch.
    let shadow_only = fast && !NOTE_GROUP.on() && LIST_HOOKS_V2.on();
    let grouped = if shadow_only { any && shadows } else { (any || !lists.raw_full.is_empty()) && NOTE_GROUP.on() };
    let group = grouped.then(|| {
        if shadows && any {
            // Before the memo is asked: it may add to the ring or send tiles home, and then no answer stands.
            crate::skin_alloc::keep_ring_host(list);
        }
        note_group::ask(lists, note_group::bound_word(list), shadows && any, tracking && !shadow_only)
    });
    let mut quiet = None;
    if shadows {
        // The exact extents of the buffers a dispatch writes (`VICTORY_VRAM_SHADOW`).
        match &group {
            Some(g) if g.shadow || !any => {}
            Some(_) => {
                let q = written_through.into_iter().map(|v| vram_shadow::note_dispatch_quiet(list, v));
                quiet = Some(q.fold(Quiet::Always, Quiet::min));
            }
            None if fast => {
                if any {
                    // Hoist once across all three write lists instead of repeating per slice.
                    crate::skin_alloc::keep_ring_host(list);
                    for ranges in written_through.into_iter().filter(|v| some(v)) {
                        vram_shadow::note_dispatch_after_ring(list, ranges);
                    }
                }
            }
            None => {
                for ranges in written_through.into_iter().filter(|v| some(v)) {
                    vram_shadow::note_dispatch(list, ranges);
                }
            }
        }
        vram_shadow::named::note(list);
        mark(P::Shadow);
    }
    // A write no frame repeats keeps its page where it is until it has run (`VICTORY_VRAM_TILES_RARE_WRITES`).
    for ranges in written_through {
        if fast && ranges.is_empty() {
            continue;
        }
        crate::phys::vram_tiles::rare::note(ranges);
        crate::out_witness::note(list, ranges);
    }
    let (mut demoted, mut settled) = (0, None);
    if tracking && !group.as_ref().is_some_and(|g| g.tile) {
        if fast {
            let (n, known) = written::note_told_batch(&[lists.uav, lists.raw_full, lists.placed, lists.extra]);
            demoted += n;
            settled = Some(known);
        } else {
            let mut all = true;
            for ranges in [lists.uav, lists.raw_full, lists.placed, lists.extra].into_iter().filter(|v| some(v)) {
                let (n, known) = written::note_told(ranges);
                demoted += n;
                all &= known;
            }
            settled = Some(all);
        }
    }
    if let Some(g) = &group {
        note_group::learn(g, quiet, settled.filter(|_| !shadow_only));
    }
    demoted
}
