//! `vram_shadow.scratch.{served,host,host_stale,no_shadow}`: what each dispatch of a scratch kernel's table slots hold.
//!
//! `placement-kernel` lines say a view is `shadow` from the *shadow table* (`serves`); they never read what a table
//! slot was stamped with, and w224 showed the two apart (both of `fa264909`'s buffers `shadow`, the kernel at 4.1 ms).
//! This reads the slots of every dispatch of a `VICTORY_SHADOW_SCRATCH_KERNELS` program at record time and compares
//! each slot over a marked range with the live shadow and the import table. `served` = stamped with the shadow,
//! `host` = the import table itself no longer answers the shadow there (a window overwritten by a host import:
//! `vram_shadow.window.*`), `host_stale` = the table answers the shadow and the slot holds something else (a
//! stamp cache or a copied slot), `no_shadow` = no live shadow over exactly that range.
//!
//! The named kernels' audit (`vram_shadow.audit.*`, `shadow-audit|` lines) looks at one frame in `VICTORY_SHADOW_AUDIT_EVERY`
//! (default `1` = every dispatch, `0` = off). w309 audited 5.17M views on the title's recording threads.
//! For cheaper diagnostics, `17` samples each phase of a 2 to 16 buffer ring over time.
//! Scratch kernels' own audit (`vram_shadow.scratch.*`) still sees every dispatch.
use super::{Root, which, with_list};
use crate::phys::vram_shadow::scratch::{self, live_device};

/// Named audits: one frame in this many (`VICTORY_SHADOW_AUDIT_EVERY`).
const DEFAULT_EVERY: u64 = 1;

fn every_from(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_EVERY)
}

fn every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| every_from(std::env::var("VICTORY_SHADOW_AUDIT_EVERY").ok().as_deref()))
}

/// Whether the named kernels' dispatches recorded in `frame` are audited.
#[inline]
fn named_due(frame: u64, every: u64) -> bool {
    crate::placement::due(frame, every)
}

/// Returns the deep slots (`slot >= 64` and `slot < max`) to scan for a named kernel when `VICTORY_SHADOW_AUDIT_ALL=1`.
fn deep_slots_to_scan(all: bool, max: u64, named_deep: &[u64]) -> Vec<u64> {
    if !all {
        return Vec::new();
    }
    let mut out: Vec<u64> = named_deep.iter().copied().filter(|&s| s >= 64 && s < max).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Whether the kernel may write through `view`.
fn is_written(view: Option<&crate::descriptor::View>) -> bool {
    use crate::descriptor::View;
    matches!(view, Some(View::Unordered(..) | View::Placed(true, ..)))
}

/// Reads slot `slot` of root table `base` and passes its view to `vram_shadow::audit::view`.
fn audit_named_slot(label: &str, id: usize, base: u64, root: usize, slot: u64) {
    let at = base + slot * 32;
    // SAFETY: callers limit `slot < max` from `max_slots_at(base)`.
    let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
    let view = crate::descriptor::view_of_record([words[0], words[1], words[2]]);
    let written = is_written(view.as_ref());
    let (Some(host), Some(len)) = crate::frame_dump::host_and_full(view) else { return };
    if host < 0x10000 {
        return;
    }
    let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
    crate::phys::vram_shadow::audit::view(label, id, root, slot, host, len, stamped, written);
}

/// Also feeds `vram_shadow.audit.*` for every kernel `VICTORY_PLACEMENT_KERNELS` names (each view, not only marked ranges),
/// on the frames [`named_due`] picks.
pub(super) fn after_flush(id: usize) {
    let may_scratch = scratch::any_marked() && crate::indirect_audit::any_scratch_bound() && scratch::enabled();
    let may_named = crate::placement_kernels::has_kernels() && named_due(crate::frame::current(), every());
    if !may_scratch && !may_named {
        return;
    }
    let scratch_on = may_scratch && crate::indirect_audit::matching_compute(id, scratch::kernels(), false).is_some();
    let named = if may_named { crate::placement_kernels::named_label_arc(id) } else { None };
    if !scratch_on && named.is_none() {
        return;
    }
    crate::list::stamp_late::settle(crate::list::stamp_late::Why::Audit);
    let audit_all = named.is_some() && crate::phys::vram_shadow::audit::all_enabled();
    let named_hash = named.as_deref().map(|l| l.split('(').next().unwrap_or(l));
    let w = which(true);
    let Some((roots, mask)) = with_list(id, |lists| lists.get(&id).map(|e| (e.roots[w], e.table_mask[w]))) else { return };
    for (root, value) in roots.iter().enumerate() {
        let Root::Address(base) = *value else { continue };
        if mask & (1u64 << root) == 0 || base < 0x10000 {
            continue;
        }
        let Some(max) = crate::list::table_cache::max_slots_at(base) else { continue };
        let count = crate::list::count_at(base);
        for slot in 0..max.min(count.unwrap_or(128)).min(64) {
            let at = base + slot * 32;
            // SAFETY: max_slots_at limits the scan to complete readable slots.
            let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
            let view = crate::descriptor::view_of_record([words[0], words[1], words[2]]);
            let written = is_written(view.as_ref());
            let (Some(host), Some(len)) = crate::frame_dump::host_and_full(view) else { continue };
            if host < 0x10000 {
                continue;
            }
            let stamped = u64::from(words[4]) | (u64::from(words[5]) << 32);
            if let Some(label) = &named {
                crate::phys::vram_shadow::audit::view(label, id, root, slot, host, len, stamped, written);
            }
            if !scratch_on || !scratch::is_marked(host, len) {
                continue;
            }
            let live = live_device(host, len);
            let table = crate::resource::device_address_for(host, len);
            let class = scratch::classify(stamped, live, table);
            if scratch::tally(class) {
                let state = live.map(|l| crate::resource::window_check::window_state(host, len, 0, l));
                tracing::info!(
                    "scratch-audit|frame={}|list={id:#x}|root={root}|slot={slot}|host={host:#x}+{len}|stamped={stamped:#x}|shadow={live:x?}|table={table:#x}|class={class:?}|window={state:?}",
                    crate::frame::current(),
                );
            }
        }
        if audit_all
            && let (Some(label), Some(hash)) = (&named, named_hash)
        {
            let named_deep = crate::phys::vram_shadow::audit::deep_slots_for_root(hash, root);
            for slot in deep_slots_to_scan(true, max, &named_deep) {
                audit_named_slot(label, id, base, root, slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rate_is_read_and_junk_is_the_default() {
        assert_eq!(every_from(None), DEFAULT_EVERY);
        assert_eq!(every_from(Some("junk")), DEFAULT_EVERY);
        assert_eq!(every_from(Some(" 1 ")), 1);
        assert_eq!(every_from(Some("0")), 0);
    }

    #[test]
    fn one_is_every_frame_and_zero_is_none() {
        assert!((0..100).all(|f| named_due(f, 1)));
        assert!(!(0..100).any(|f| named_due(f, 0)));
    }

    /// A view the title places in one of `ring` buffers in turn is audited in each of them.
    #[test]
    fn sampling_every_seventeenth_frame_sees_every_phase_of_a_ring() {
        for ring in 2..=16u64 {
            let mut seen = vec![false; ring as usize];
            for f in (0..17 * ring).filter(|&f| named_due(f, 17)) {
                seen[(f % ring) as usize] = true;
            }
            assert!(seen.iter().all(|&s| s), "ring of {ring}: {seen:?}");
        }
    }

    #[test]
    fn default_is_full_and_sampling_is_explicit() {
        assert_eq!(every_from(None), 1);
        assert_eq!((0..17 * 100).filter(|&f| named_due(f, 17)).count(), 100);
    }

    #[test]
    fn deep_slots_are_scanned_only_with_audit_all_and_only_as_named() {
        let named = [1, 63, 185, 185, 250];
        // Default: never scans past 64.
        assert!(deep_slots_to_scan(false, 256, &named).is_empty());
        // With VICTORY_SHADOW_AUDIT_ALL=1: scans only named slots >= 64 and < max, deduplicated.
        assert_eq!(deep_slots_to_scan(true, 256, &named), vec![185, 250]);
        assert_eq!(deep_slots_to_scan(true, 200, &named), vec![185]);
        assert!(deep_slots_to_scan(true, 185, &named).is_empty());
    }

    #[test]
    fn deep_slots_for_root_lookup_matches_registered_program_slots() {
        let _serial = crate::test_serial::lock();
        let hash = "5c2aea34de44d827";
        crate::phys::vram_shadow::audit::test_set_deep_slots(hash, vec![(0, 185), (2, 70)]);
        assert_eq!(crate::phys::vram_shadow::audit::deep_slots_for_root(hash, 0), vec![185]);
        assert!(crate::phys::vram_shadow::audit::deep_slots_for_root(hash, 1).is_empty());
        assert_eq!(crate::phys::vram_shadow::audit::deep_slots_for_root(hash, 2), vec![70]);
        crate::phys::vram_shadow::audit::test_clear_deep_slots(hash);
    }

    #[test]
    fn only_unordered_access_views_are_written() {
        use crate::descriptor::View;
        assert!(is_written(Some(&View::Unordered(1, 0, None))));
        assert!(is_written(Some(&View::Placed(true, [0; 14], [0; 16]))));
        assert!(!is_written(Some(&View::Placed(false, [0; 14], [0; 16]))));
        assert!(!is_written(Some(&View::Shader(1, None))));
        assert!(!is_written(Some(&View::Constant(0x10000, 64))));
        assert!(!is_written(None));
    }
}
